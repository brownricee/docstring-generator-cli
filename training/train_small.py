import argparse
import math
import pathlib
import random

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from docgen.model import TARGET_MODULES, apply_lora, fuse_lora
from docgen.prompt import build_prompt
from training.data import DATA_DIR, load_jsonl

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B"
OUT_DIR = pathlib.Path(__file__).resolve().parent.parent / "checkpoints" / "merged-0.5b"

# Attention-only adapters do not give a model this small enough capacity.
TARGETS = TARGET_MODULES + ("gate_proj", "up_proj", "down_proj")
RANK = 32
LR = 2e-4
BATCH_SIZE = 8
WARMUP_STEPS = 100
MAX_LENGTH = 768

# Limits that keep a run inside 8 GB of GPU memory. Neither changes the gradients.
MAX_PADDED_TOKENS = 2000  # per forward pass
LOGIT_CHUNK = 192  # scored positions per lm_head call

CALIBRATION_EXAMPLES = 400


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # Two epochs overfit: validation loss went from 1.87 to 1.96.
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, help="stop early, to try the script out")
    return parser.parse_args()


def trainable_fraction(model) -> tuple[int, int]:
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def collate(batch, tokenizer):
    """Tokenize a batch, and hide the prompt from the loss.

    Each example is prompt + docstring. Score the whole thing and most of the
    loss comes from re-typing the function the model was just handed. So set
    every prompt position in `labels` to -100, a value both
    nn.CrossEntropyLoss and HuggingFace skip when averaging.

    How: tokenize the prompt alone to get its token count n, tokenize
    prompt + docstring for input_ids, copy those to labels, set labels[:n] =
    -100.
    """
    prompts = [build_prompt(ex["code"]) for ex in batch]
    # Append eos so the model is supervised to stop. Padding reuses eos_token, but
    # pad positions are masked out below, so without this the model never sees a
    # scored end-of-sequence and generates past the docstring at inference. A row
    # that hits MAX_LENGTH loses its eos to truncation -- rare enough to accept.
    texts = [
        prompt + ex["docstring"] + tokenizer.eos_token
        for prompt, ex in zip(prompts, batch)
    ]

    encoded = tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_LENGTH
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    labels = input_ids.clone()

    for i, prompt in enumerate(prompts):
        n = len(tokenizer(prompt, truncation=True, max_length=MAX_LENGTH)["input_ids"])
        # If truncation cut a row at or before the end of its prompt, masking the
        # whole prompt would leave the row with zero supervised tokens -- and
        # cross-entropy over zero elements is nan, which the next backward()
        # writes into every LoRA weight. Always leave one token scored.
        n = min(n, input_ids.shape[1] - 1)
        labels[i, :n] = -100
    labels[attention_mask == 0] = -100

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def make_batches(data: list[dict], rng: random.Random) -> list[list[dict]]:
    """Shuffle data into batches of similar length, so little of a batch is padding."""
    order = data[:]
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), BATCH_SIZE * 64):
        group = sorted(
            order[start : start + BATCH_SIZE * 64],
            key=lambda ex: len(ex["code"]) + len(ex["docstring"]),
        )
        batches += [group[i : i + BATCH_SIZE] for i in range(0, len(group), BATCH_SIZE)]
    rng.shuffle(batches)
    return batches


def summed_loss(model, tokenizer, rows: list[dict]) -> tuple[torch.Tensor, int]:
    """Return the summed loss over the docstring tokens of rows, and their count."""
    batch = {k: v.to(model.device) for k, v in collate(rows, tokenizer).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).last_hidden_state
        labels = batch["labels"][:, 1:]
        scored = labels != -100
        hidden, labels = hidden[:, :-1][scored], labels[scored]

        def chunk_loss(h, y):
            return F.cross_entropy(model.lm_head(h).float(), y, reduction="sum")

        loss = sum(
            checkpoint(chunk_loss, h, y, use_reentrant=False)
            for h, y in zip(hidden.split(LOGIT_CHUNK), labels.split(LOGIT_CHUNK))
        )
    return loss, len(labels)


def backward(model, tokenizer, rows: list[dict], params) -> float:
    """Accumulate the mean-loss gradient of rows, and return that loss."""
    # About 3 characters per token, plus the prompt's fixed text.
    longest = max(len(r["code"]) + len(r["docstring"]) for r in rows) / 3 + 40
    size = max(1, min(len(rows), int(MAX_PADDED_TOKENS // longest)))
    total = count = 0
    for i in range(0, len(rows), size):
        loss, n = summed_loss(model, tokenizer, rows[i : i + size])
        loss.backward()
        total += loss.item()
        count += n
    for p in params:
        p.grad /= count
    return total / count


def validation_loss(model, tokenizer, data: list[dict]) -> float:
    model.eval()
    with torch.no_grad():
        results = [summed_loss(model, tokenizer, [row]) for row in data]
    model.train()
    return sum(loss.item() for loss, _ in results) / sum(n for _, n in results)


def main():
    """Fine-tune the 0.5B model that the CLI ships, and save it merged.

    Needs a CUDA GPU with 8 GB. One epoch took 25 minutes on an RTX 3070.
    """
    args = parse_args()
    torch.manual_seed(0)
    rng = random.Random(0)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    # Adapters train in float32. bf16 is used only under autocast.
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to("cuda")
    assert apply_lora(model, r=RANK, alpha=2 * RANK, targets=TARGETS) > 0
    model.config.use_cache = False
    trainable, total = trainable_fraction(model)
    print(f"trainable params: {trainable}/{total} ({100 * trainable / total:.2f}%)")

    train_data = load_jsonl(DATA_DIR / "train.jsonl")
    val_data = load_jsonl(DATA_DIR / "val.jsonl")
    steps = args.steps or args.epochs * math.ceil(len(train_data) / BATCH_SIZE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)

    def lr_scale(step):
        """Linear warmup times a cosine decay to 5%."""
        cosine = 0.5 * (1 + math.cos(math.pi * min(1, step / steps)))
        return min(1, (step + 1) / WARMUP_STEPS) * (0.05 + 0.95 * cosine)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    model.train()
    step = 0
    recent = []
    while step < steps:
        for rows in make_batches(train_data, rng)[: steps - step]:
            recent.append(backward(model, tokenizer, rows, params))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{steps}: loss {sum(recent) / len(recent):.4f}", flush=True)
                recent.clear()
        print(f"step {step}: val {validation_loss(model, tokenizer, val_data):.4f}", flush=True)

    assert fuse_lora(model) > 0
    model.config.use_cache = True
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    # Text for llama-imatrix. It comes from the training set, never the test set.
    sample = random.Random(1).sample(train_data, CALIBRATION_EXAMPLES)
    text = "\n\n".join(build_prompt(ex["code"]) + ex["docstring"] for ex in sample)
    (OUT_DIR / "calibration.txt").write_text(text, encoding="utf-8", newline="\n")
    print(f"saved merged model to {OUT_DIR}")


if __name__ == "__main__":
    main()
