from docgen.lora import LoRALinear

# The attention part of every Qwen layer. training/train_small.py adds the
# feed-forward modules.
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def apply_lora(model, r: int = 16, alpha: int = 32, targets=TARGET_MODULES) -> int:
    """Replace every targeted nn.Linear with a LoRALinear wrapping it.

    Returns how many were replaced. Check it is not zero: wrapping nothing
    trains nothing, and that looks exactly like a bad learning rate.
    """
    to_replace = []
    for parent in model.modules():
        for child_name, child in parent.named_children():
            if child_name in targets:
                to_replace.append((parent, child_name, child))

    for parent, child_name, child in to_replace:
        setattr(parent, child_name, LoRALinear(child, r, alpha))

    for name, param in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            param.requires_grad = False

    return len(to_replace)


def fuse_lora(model) -> int:
    """Replace every LoRALinear with its fused nn.Linear equivalent.

    Returns how many were fused. Call only after the adapter's weights are
    loaded and finalized -- fusing before that bakes in the untrained init
    instead of the trained correction.
    """
    to_fuse = []
    for parent in model.modules():
        for child_name, child in parent.named_children():
            if isinstance(child, LoRALinear):
                to_fuse.append((parent, child_name, child))

    for parent, child_name, child in to_fuse:
        setattr(parent, child_name, child.fuse())

    return len(to_fuse)
