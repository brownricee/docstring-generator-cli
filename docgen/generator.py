import ast
import hashlib
import importlib.metadata
import inspect
import logging
import os
import pathlib
import re
import ssl
import sys
import urllib.error
import urllib.request

from docgen.astutils import (
    FuncDef,
    has_params,
    has_section,
    is_generator,
    raises_exception,
    returns_value,
    sections_match,
)
from docgen.prompt import build_prompt

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 200

# llama-cpp-python defaults to 512, which a function near scanner.MAX_CODE_CHARS
# (2000 chars) plus the prompt plus MAX_NEW_TOKENS can overflow.
N_CTX = 2048

MODEL_URL = (
    "https://github.com/brownricee/docstring-generator-cli/releases/download/"
    "gguf-v2/docgen-0.5b-q5_k_m.gguf"
)
# Pinned so a truncated or tampered download is never cached and trusted.
MODEL_SHA256 = "6cad2a3f4fed623729ff34868011fe74a5305be6980b68bb9011732b724b0201"


def _cache_dir() -> pathlib.Path:
    if "XDG_CACHE_HOME" in os.environ:
        base = pathlib.Path(os.environ["XDG_CACHE_HOME"])
    elif sys.platform == "win32" and "LOCALAPPDATA" in os.environ:
        base = pathlib.Path(os.environ["LOCALAPPDATA"])
    else:
        base = pathlib.Path.home() / ".cache"
    return base / "docgen"


CACHE_DIR = _cache_dir()

_FENCE = re.compile(r"^\s*```")

# Anchored at column 0 with no indent allowance on purpose: Google sections are
# indented, and a `>>> def f()` inside an Example: block is prefixed. These only
# fire when the model has genuinely stopped writing a docstring and resumed
# emitting top-level code -- which is what it does when it misses EOS.
_STOP = re.compile(r"^(?:```|@|def |async def |class |if __name__|Write a Google-style)")

_QUOTES = ('"""', "'''")


def _strip_quotes(text: str) -> str:
    """Remove a wrapping triple-quoted literal the model emitted anyway.

    The prompt says "no quotes", but the model was trained on code and reaches
    for them regardless.
    """
    text = text.strip()
    for quote in _QUOTES:
        if text.startswith(quote):
            text = text[len(quote):]
            end = text.find(quote)
            return (text[:end] if end != -1 else text).strip()
    for quote in _QUOTES:
        if text.endswith(quote):
            return text[: -len(quote)].strip()
    return text


def postprocess(raw: str) -> str:
    """Turn a raw model continuation into docstring text.

    Args:
        raw: The decoded text generated after the prompt.

    Returns:
        str: Cleaned docstring text, without quotes or a common indent.
    """
    # The inserter writes the file's own line endings, so text carries only \n.
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = raw.split("\n")

    # Drop an opening code fence BEFORE the stop scan. If the scan ran first, a
    # leading ```python would match _STOP at index 0 and truncate to nothing.
    if lines and _FENCE.match(lines[0]):
        lines = lines[1:]

    kept = []
    for line in lines:
        if _STOP.match(line):
            break
        kept.append(line)

    # Quote stripping after the stop scan: when the model does close its
    # literal, that closing quote is the better truncation point.
    text = _strip_quotes("\n".join(kept))

    # Last, and the same normalization the training targets went through, so
    # the gate below judges text in the representation the model was taught.
    return inspect.cleandoc(text)


def is_usable(text: str, fn: FuncDef) -> bool:
    """True if text is safe to insert and consistent with fn's signature.

    Gates on sections_match rather than is_google_style: requiring at least one
    Args/Returns/Yields section is a training-corpus rule, and a real no-argument
    void function could never satisfy it.
    """
    if not text:
        return False
    # The inserter cannot quote these; reject here so it is reported as a skip
    # with a reason rather than silently dropped later.
    if any(quote in text for quote in _QUOTES) or text.endswith("\\"):
        return False

    # Python source cannot contain NUL, even inside a string literal.
    if "\0" in text:
        return False

    # Raises is checked one way only: documenting an exception a function has
    # no raise statement for is invented, but omitting Raises from a function
    # that does raise is a normal, common docstring. Observed failure this
    # catches: an __init__ with no arguments, no return and no raise -- which
    # the corpus filter excluded, so the model never saw one -- came back with
    # a confident "Raises: ValueError: if the total is not a positive integer."
    if has_section(text, "Raises") and not raises_exception(fn):
        return False

    return sections_match(text, fn)


def _stop_strings(fn: FuncDef) -> list[str]:
    """Headings that is_usable would reject on fn, as llama-cpp stop strings.

    Stopping there keeps the good text before an invented section, and saves
    the tokens after it. The corpus had no function without arguments and
    return value, so the model invents a section on most of those.
    """
    allowed = {
        "Args": has_params(fn),
        "Returns": returns_value(fn),
        "Yields": is_generator(fn),
        "Raises": raises_exception(fn),
    }
    return [f"\n{name}:\n" for name, ok in allowed.items() if not ok]


def _is_looping(tokens) -> bool:
    """True if tokens end in the same 8 or more tokens three times in a row.

    Greedy decoding rarely leaves such a loop, so it runs to MAX_NEW_TOKENS and
    is refused anyway. No docstring in data/test.jsonl repeats like this.
    """
    tail = [int(token) for token in tokens[-MAX_NEW_TOKENS:]]
    return any(
        tail[-period:] == tail[-2 * period:-period] == tail[-3 * period:-2 * period]
        for period in range(8, len(tail) // 3 + 1)
    )


class Generator:
    """Wraps a loaded llama_cpp.Llama to produce docstrings for a batch."""

    def __init__(self, llm):
        self.llm = llm

    def generate_batch(self, codes: list[str]) -> list[str | None]:
        """Generate raw docstring continuations for a batch of functions.

        llama-cpp-python's completion API runs one sequence at a time, so this
        loops.

        Args:
            codes: Each function's source, dedented to column 0.

        Returns:
            list[str | None]: One decoded continuation per input, in the same
            order. An entry is "" if that generation repeated itself or ran past
            its token budget without stopping, and None if the function has too
            many tokens for the model.
        """
        results = []
        for code in codes:
            looped = False

            def stop_on_loop(tokens, logits):
                nonlocal looped
                looped = _is_looping(tokens)
                return looped

            # temperature=0 is greedy. repeat_penalty=1.0 is required: llama-cpp's
            # default of 1.1 is not greedy decoding and changes the output.
            try:
                out = self.llm(
                    build_prompt(code),
                    max_tokens=MAX_NEW_TOKENS,
                    temperature=0.0,
                    repeat_penalty=1.0,
                    stop=_stop_strings(ast.parse(code).body[0]),
                    stopping_criteria=stop_on_loop,
                )
            except ValueError:  # the prompt does not fit in N_CTX
                results.append(None)
                continue
            # llama-cpp reports this as a normal "stop".
            if looped:
                logger.warning("generation repeated itself")
                results.append("")
                continue
            choice = out["choices"][0]
            # "length" means it never emitted eos: a half-written docstring.
            # Refuse it rather than insert a truncated one.
            if choice["finish_reason"] == "length":
                logger.warning("generation hit the %d-token cap", MAX_NEW_TOKENS)
                results.append("")
                continue
            results.append(choice["text"])
        return results


def _download(url: str, tmp: pathlib.Path) -> str:
    """Stream url to tmp, printing progress. Returns the SHA-256 hex digest."""
    digest = hashlib.sha256()
    # The Windows store can hold a root and an intermediate with the same name.
    # Python loads them in random order, and OpenSSL 1.1.1 fails if it picks the
    # intermediate and that one's own root is missing. This flag, the default
    # since Python 3.13, accepts the intermediate.
    context = ssl.create_default_context()
    context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    with urllib.request.urlopen(url, context=context) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(1 << 20):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    return digest.hexdigest()


def resolve_model(override: pathlib.Path | None = None) -> pathlib.Path:
    """Return a local path to the GGUF model, downloading it on first use."""
    if override is not None:
        return override

    dest = CACHE_DIR / MODEL_URL.rsplit("/", 1)[1]
    if dest.exists():
        return dest

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"downloading model (420 MB, first run only) -> {dest}")

    # Download to .part and rename. os.replace is atomic, so a Ctrl-C partway
    # through leaves no half-written file that later runs would trust as cached.
    tmp = dest.with_suffix(".part")
    try:
        digest = _download(MODEL_URL, tmp)
    except (urllib.error.URLError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"error: could not download the model ({exc}).\n"
            f"Download it manually from {MODEL_URL}\n"
            f"and pass it with --model PATH."
        )
    if digest != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            "error: downloaded model failed its checksum (corrupt or incomplete); "
            "please retry."
        )
    os.replace(tmp, dest)

    return dest


def load_generator(model_path: pathlib.Path | None = None) -> Generator:
    """Load the fine-tuned GGUF model, downloading it if it is not cached."""
    try:
        from llama_cpp import Llama
    except ImportError:
        requirement = next(
            r for r in importlib.metadata.requires("docstring-generator-cli")
            if r.startswith("llama-cpp-python")
        )
        raise SystemExit(
            "error: llama-cpp-python is not installed. Install it with a prebuilt wheel:\n"
            f'  pip install "{requirement}" '
            "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu"
        )

    path = resolve_model(model_path)
    print("loading model...")
    return Generator(Llama(model_path=str(path), n_ctx=N_CTX, verbose=False))
