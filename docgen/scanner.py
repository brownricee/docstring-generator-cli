import ast
import ctypes
import errno
import io
import os
import shutil
import threading
import tokenize
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from docgen.astutils import BOM, FuncDef, scan_source, split_lines

# is_reasonable_length's own bound, reused deliberately: the model provably
# never saw a function longer than this, so prompting with one is out of
# distribution (and slow).
MAX_CODE_CHARS = 2000

# Windows refuses 256 MB.
PARSER_STACK_BYTES = 255 * 1024 * 1024


class Unsupported(Exception):
    """A file or function the tool cannot handle. The message is the reason to report."""


SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", "env", ".env", "__pycache__",
    "node_modules", "site-packages", "build", "dist", ".tox", ".nox",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
})


def _is_loop(folder: str) -> bool:
    """True if folder is a link to one of the folders that contain it."""
    parent, target = os.path.split(folder)[0], os.path.realpath(folder)
    return Path(os.path.realpath(parent)).is_relative_to(target)


def iter_py_files(path: Path, onerror=None) -> list[Path]:
    """Return the .py and .pyw files under path, or path itself if it is a file.

    Directories in SKIP_DIRS (virtualenvs, VCS metadata, build output, ...) are
    not descended into: `fill --write` must never rewrite vendored or generated
    code. A path given explicitly is always honored.

    onerror is called with the OSError for each folder that cannot be listed.
    """
    if path.is_file():
        return [path]
    found = []
    for root, dirs, files in os.walk(path, onerror=onerror):
        dirs[:] = [
            d for d in dirs
            if d not in SKIP_DIRS
            and not d.endswith(".egg-info")
            and not _is_loop(os.path.join(root, d))
        ]
        found.extend(Path(root) / f for f in files if f.lower().endswith((".py", ".pyw")))
    return sorted(found)


def _detect_encoding(data: bytes) -> str:
    """Return the encoding named by data's `coding:` line, or utf-8."""
    encoding = tokenize.detect_encoding(io.BytesIO(data).readline)[0]
    # utf-8-sig would drop a byte order mark on read. utf-8 keeps it in the text.
    return "utf-8" if encoding == "utf-8-sig" else encoding


def source_encoding(source: str) -> str:
    """Return the encoding named by source's `coding:` line, or utf-8."""
    return _detect_encoding(source.encode("utf-8"))


def can_encode(text: str, encoding: str) -> bool:
    """True if text can be written in encoding and reads back the same.

    Encoding without an error is not enough: shift_jis turns a yen sign into a
    backslash.
    """
    try:
        return text.encode(encoding).decode(encoding) == text
    except UnicodeError:
        return False


def read_source(path: Path) -> str:
    """Read a file in the encoding it declares, keeping its line endings and BOM.

    Path.read_text would collapse CRLF to \\n and the matching write would then
    rewrite every line ending in the file, turning a three-line docstring
    insertion into a whole-file diff.

    Raises:
        UnicodeError: If write_source could not give back the same bytes.
    """
    data = path.read_bytes()
    try:
        source = data.decode(_detect_encoding(data))
        exact = source.encode(source_encoding(source)) == data
    except (SyntaxError, LookupError) as exc:  # a coding line Python rejects too
        raise UnicodeError(f"unusable coding line: {exc}") from None
    if not exact:
        raise UnicodeError("text does not encode back to the same bytes")
    return source


def write_source(path: Path, source: str) -> None:
    """Write source in the encoding it declares, keeping its line endings.

    A write that fails leaves the original text in place.
    """
    data = source.encode(source_encoding(source))
    target = Path(os.path.realpath(path))  # keep a symlink, write what it points to
    # On POSIX, os.replace would overwrite a read-only file. Opening it raises.
    open(target, "ab").close()
    if not _replace(target, data):
        _overwrite(target, data)


def _replace(target: Path, data: bytes) -> bool:
    """Swap in a new file holding data, so even a killed process loses nothing.

    Returns False, with target untouched, if a new file cannot stand in for it:
    the folder refuses new files, the temporary path is too long, target is
    open elsewhere (Windows) or a mount point, or the swap would change its
    owner or Windows permissions, or split its hard links.
    """
    # Not tempfile: on Windows it retries for minutes in a folder it cannot write to.
    tmp = target.with_name(f".{target.name}.docgen-{os.getpid()}")
    try:
        f = open(tmp, "xb")
    except PermissionError:
        return False
    except OSError as exc:
        # Windows reports an overlong path as ENOENT, and an overlong name in a
        # \\?\ path as EINVAL. The target has already been opened for writing,
        # so fall back to updating it in place.
        if exc.errno in (errno.ENOENT, errno.ENAMETOOLONG, errno.EINVAL):
            return False
        raise
    try:
        with f:
            shutil.copymode(target, tmp)
            # Before the write, so other users cannot read data from tmp.
            if os.name == "nt" and not _same_windows_security(target, tmp):
                return False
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


def _same_windows_security(a: Path, b: Path) -> bool:
    """True if both files have the same owner, group and permissions.

    False if Windows does not let us read them.
    """
    get = ctypes.WinDLL("advapi32").GetFileSecurityW
    info = 0x1 | 0x2 | 0x4  # owner, group, access list
    descriptors = []
    for path in (a, b):
        size = ctypes.c_ulong()
        get(str(path), info, None, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not get(str(path), info, buffer, size, ctypes.byref(size)):
            return False
        descriptors.append(buffer.raw)
    return descriptors[0] == descriptors[1]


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


def with_parser_stack(func, *args):
    """Return func(*args), run in a thread whose stack is PARSER_STACK_BYTES.

    On a default stack, a long expression overflows Python's parser or libcst in
    native code, which kills the process instead of raising an exception.
    """
    previous = threading.stack_size(PARSER_STACK_BYTES)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(func, *args).result()
    finally:
        threading.stack_size(previous)


def scan_file(path: Path) -> tuple[str, list[dict], int]:
    """Read and scan one file.

    Args:
        path: The .py file to read.

    Returns:
        tuple: The source text, the records for functions with no docstring,
        and the total number of functions found.

    Raises:
        Unsupported: If the file could not be read or parsed, with the reason.
    """
    try:
        source = read_source(path)
    except OSError as exc:
        raise Unsupported(f"could not read the file ({exc.strerror})") from None
    except UnicodeError as exc:
        raise Unsupported(f"could not read the file ({exc})") from None

    try:
        records = with_parser_stack(scan_source, source, str(path))
    except (SyntaxError, ValueError) as exc:  # Python 3.10 raises ValueError for a NUL
        raise Unsupported(f"could not parse the file ({exc})") from None
    except (RecursionError, MemoryError):  # MemoryError: Python's parser stack is full
        raise Unsupported("code is nested too deeply") from None

    return source, [r for r in records if not r["has_docstring"]], len(records)


def function_source(source: str, record: dict) -> str:
    """Return the function's own source text, dedented to column 0.

    Slices from the `def` line, so decorators are excluded -- matching
    CodeSearchNet's func_code_string, which is what the model was trained on.

    Line endings become \\n so the model also answers in LF.
    """
    lines = split_lines(source.removeprefix(BOM))
    lines = lines[record["lineno"] - 1 : record["end_lineno"]]
    lines = [line.replace("\r\n", "\n").replace("\r", "\n") for line in lines]
    code = "".join(lines)
    first_line = lines[0]
    indent = first_line.removesuffix(first_line.lstrip(" \t\f"))

    # A comment or a literal can extend to the left of the def line. Remove
    # the def line's indent where present, leaving literal content intact.
    literal_lines = set()
    fstring_starts = []
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        start_line = token.start[0]
        # Python 3.12+ splits an f-string into several tokens. Keep all of its
        # lines, because `{x = }` puts the spaces around x in the string.
        name = tokenize.tok_name[token.type]
        if name.endswith("STRING_START"):
            fstring_starts.append(start_line)
        elif name.endswith("STRING_END"):
            start_line = fstring_starts.pop()
        literal_lines.update(range(start_line + 1, token.end[0] + 1))

    def dedent(line: str) -> str:
        # Spaces on a blank line would count toward MAX_CODE_CHARS.
        return line.removeprefix(indent) if line.strip() else "\n"

    return "".join(
        line if lineno in literal_lines else dedent(line)
        for lineno, line in enumerate(lines, start=1)
    )


def prepare(source: str, record: dict) -> tuple[str, FuncDef]:
    """Return (code, parsed function) ready to prompt with.

    Raises:
        Unsupported: If this function should be skipped, with the reason.
    """
    try:
        code = function_source(source, record)
    except (SyntaxError, tokenize.TokenError):
        raise Unsupported("could not parse in isolation") from None

    if len(code) >= MAX_CODE_CHARS:
        raise Unsupported("function too long")

    try:
        fn = ast.parse(code).body[0]
    except SyntaxError:
        raise Unsupported("could not parse in isolation") from None

    if not isinstance(fn, FuncDef):
        raise Unsupported("not a function definition")

    # `def f(): return 1` -- the body shares the signature's last line, so there
    # is no line to insert a docstring into without reformatting the code.
    # col_offset counts utf-8 bytes.
    first = fn.body[0]
    if split_lines(code)[first.lineno - 1].encode()[:first.col_offset].strip():
        raise Unsupported("one-line body")

    return code, fn
