import ast
import io
import logging
import os
import shutil
import textwrap
import tokenize
from pathlib import Path

from docgen.astutils import FuncDef, scan_source, split_lines

logger = logging.getLogger(__name__)

# is_reasonable_length's own bound, reused deliberately: the model provably
# never saw a function longer than this, so prompting with one is out of
# distribution (and slow).
MAX_CODE_CHARS = 2000


class Unsupported(Exception):
    """A function the tool cannot handle. The message is the reason to report."""


SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "__pycache__",
    "node_modules", "site-packages", "build", "dist", ".tox", ".nox",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
})


def iter_py_files(path: Path) -> list[Path]:
    """Return the .py files under path, or path itself if it is a file.

    Directories in SKIP_DIRS (virtualenvs, VCS metadata, build output, ...) are
    not descended into: `fill --write` must never rewrite vendored or generated
    code. A path given explicitly is always honored.
    """
    if path.is_file():
        return [path]
    found = []
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        found.extend(Path(root) / f for f in files if f.endswith(".py"))
    return sorted(found)


def read_source(path: Path) -> str:
    """Read Python source in its declared encoding without translating line endings.

    newline="" keeps CRLF as CRLF. Path.read_text would collapse it to \\n and
    the matching write would then rewrite every line ending in the file, turning
    a three-line docstring insertion into a whole-file diff.
    """
    data = path.read_bytes()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    return data.decode(encoding)


def write_source(path: Path, source: str) -> None:
    """Write a file without translating its line endings (see read_source).

    A write that fails leaves the original text in place.
    """
    target = Path(os.path.realpath(path))  # keep a symlink, write what it points to
    if target.exists():
        with target.open("rb") as f:
            encoding, _ = tokenize.detect_encoding(f.readline)
    else:
        encoding = "utf-8"
    data = source.encode(encoding)
    # On POSIX, os.replace would overwrite a read-only file. Opening it raises.
    open(target, "ab").close()
    if not _replace(target, data):
        _overwrite(target, data)


def _replace(target: Path, data: bytes) -> bool:
    """Swap in a new file holding data, so even a killed process loses nothing.

    Returns False, with target untouched, if a new file cannot stand in for it:
    the folder refuses new files, target is open elsewhere (Windows) or a mount
    point, or the swap would change its owner or split its hard links.
    """
    # Not tempfile: on Windows it retries for minutes in a folder it cannot write to.
    tmp = target.with_name(f".{target.name}.docgen-{os.getpid()}")
    try:
        f = open(tmp, "xb")
    except PermissionError:
        return False
    try:
        with f:
            shutil.copymode(target, tmp)
            f.write(data)
        old, new = target.stat(), tmp.stat()
        if old.st_nlink > 1 or (old.st_uid, old.st_gid) != (new.st_uid, new.st_gid):
            return False
        try:
            os.replace(tmp, target)
        except OSError:
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def _overwrite(target: Path, data: bytes) -> None:
    """Write data into the existing file, and put the old bytes back on failure."""
    old = target.read_bytes()
    try:
        # "r+b", not "wb": the old bytes keep their disk space, so a full disk
        # cannot also stop them from being put back.
        with open(target, "r+b") as f:
            f.write(data)
            f.truncate()
    except BaseException:
        with open(target, "r+b") as f:
            f.write(old)
            f.truncate()
        raise


def scan_file(path: Path) -> tuple[str, list[dict], int] | None:
    """Read and scan one file.

    Args:
        path: The .py file to read.

    Returns:
        tuple: The source text, the records for functions with no docstring,
        and the total number of functions found. None if the file could not be
        read or parsed.
    """
    try:
        source = read_source(path)
    except (UnicodeDecodeError, SyntaxError, OSError):
        logger.debug("unreadable file: %s", path)
        return None

    try:
        records = scan_source(source, str(path))
    except SyntaxError:
        logger.debug("unparseable file: %s", path)
        return None

    return source, [r for r in records if not r["has_docstring"]], len(records)


def function_source(source: str, record: dict) -> str:
    """Return the function's own source text, dedented to column 0.

    Slices from the `def` line, so decorators are excluded -- matching
    CodeSearchNet's func_code_string, which is what the model was trained on.

    Line endings become \\n. textwrap.dedent takes the \\r of a blank CRLF line
    for text at column 0 and then strips no indent, and the model answers in
    CRLF when it is shown CRLF.
    """
    lines = split_lines(source)
    code = "".join(lines[record["lineno"] - 1 : record["end_lineno"]])
    return textwrap.dedent(code.replace("\r\n", "\n").replace("\r", "\n"))


def prepare(source: str, record: dict) -> tuple[str, FuncDef]:
    """Return (code, parsed function) ready to prompt with.

    Raises:
        Unsupported: If this function should be skipped, with the reason.
    """
    code = function_source(source, record)

    if len(code) >= MAX_CODE_CHARS:
        raise Unsupported("function too long")

    try:
        fn = ast.parse(code).body[0]
    except SyntaxError:
        # IndentationError subclasses SyntaxError, and is what dedent leaves
        # behind when a nested function's snippet has no common indent to strip
        # (e.g. it contains a multi-line string starting at column 0).
        raise Unsupported("could not parse in isolation") from None

    if not isinstance(fn, FuncDef):
        raise Unsupported("not a function definition")

    # `def f(): return 1` -- the body shares the def's line, so there is no
    # line of its own to insert a docstring into without reformatting the code.
    if fn.body[0].lineno == fn.lineno:
        raise Unsupported("one-line body")

    return code, fn
