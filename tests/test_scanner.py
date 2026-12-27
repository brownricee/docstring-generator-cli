import ast
import errno
import os
import subprocess
from pathlib import Path

import pytest

from docgen import scanner
from docgen.astutils import scan_source
from docgen.scanner import (
    Unsupported,
    function_source,
    iter_py_files,
    prepare,
    read_source,
    scan_file,
    write_source,
)

SOURCE = (
    'def documented(a):\n'
    '    """Has one.\n\n    Args:\n        a: A.\n    """\n'
    "    return a\n"
    "\n"
    "def bare(x):\n"
    "    return x * 2\n"
    "\n"
    "class Thing:\n"
    "    @staticmethod\n"
    "    def method(y):\n"
    "        return y\n"
    "\n"
    "    async def fetch(self):\n"
    "        return 1\n"
    "\n"
    "def one_liner(): return 1\n"
)


def write(tmp_path, source, name="m.py"):
    path = tmp_path / name
    write_source(path, source)
    return path


def test_scan_file_reports_missing_and_total(tmp_path):
    source, missing, total = scan_file(write(tmp_path, SOURCE))
    assert total == 5
    assert {r["qualname"] for r in missing} == {
        "bare",
        "Thing.method",
        "Thing.fetch",
        "one_liner",
    }


def test_scan_file_rejects_unparseable(tmp_path):
    with pytest.raises(Unsupported, match="could not parse"):
        scan_file(write(tmp_path, "def f(:\n"))


def test_function_source_dedents_a_method(tmp_path):
    source, missing, _ = scan_file(write(tmp_path, SOURCE))
    record = next(r for r in missing if r["qualname"] == "Thing.method")
    code = function_source(source, record)
    assert code.startswith("def method(y):")
    assert ast.parse(code)  # parses standalone only because it was dedented


def test_function_source_excludes_the_decorator(tmp_path):
    source, missing, _ = scan_file(write(tmp_path, SOURCE))
    record = next(r for r in missing if r["qualname"] == "Thing.method")
    assert "@staticmethod" not in function_source(source, record)


def test_prepare_rejects_one_line_body(tmp_path):
    source, missing, _ = scan_file(write(tmp_path, SOURCE))
    record = next(r for r in missing if r["qualname"] == "one_liner")
    with pytest.raises(Unsupported, match="one-line body"):
        prepare(source, record)


def test_prepare_rejects_a_long_function(tmp_path):
    body = "\n".join(f"    x{i} = {i}" for i in range(400))
    source = f"def big(a):\n{body}\n    return a\n"
    src, missing, _ = scan_file(write(tmp_path, source))
    with pytest.raises(Unsupported, match="too long"):
        prepare(src, missing[0])


def test_prepare_returns_code_and_node(tmp_path):
    source, missing, _ = scan_file(write(tmp_path, SOURCE))
    record = next(r for r in missing if r["qualname"] == "bare")
    code, fn = prepare(source, record)
    assert code == "def bare(x):\n    return x * 2\n"
    assert fn.name == "bare"


def test_iter_py_files_accepts_a_file_or_a_directory(tmp_path):
    a = write(tmp_path, "def f():\n    pass\n", "a.py")
    (tmp_path / "pkg").mkdir()
    b = write(tmp_path / "pkg", "def g():\n    pass\n", "b.py")
    (tmp_path / "notes.txt").write_text("ignored")

    assert iter_py_files(a) == [a]
    assert set(iter_py_files(tmp_path)) == {a, b}


def test_iter_py_files_skips_vendored_and_build_dirs(tmp_path):
    keep = write(tmp_path, "def f():\n    pass\n", "a.py")
    for name in (".venv", "node_modules", "build", "pkg.egg-info", ".git"):
        (tmp_path / name).mkdir()
        write(tmp_path / name, "def g():\n    pass\n", "x.py")
    (tmp_path / "lib" / "site-packages").mkdir(parents=True)
    write(tmp_path / "lib" / "site-packages", "def h():\n    pass\n", "y.py")

    assert iter_py_files(tmp_path) == [keep]


@pytest.mark.parametrize("name", ["gui.pyw", "OLD.PY"])
def test_iter_py_files_finds_every_python_extension(tmp_path, name):
    path = write(tmp_path, "def f():\n    pass\n", name)
    assert iter_py_files(tmp_path) == [path]


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows feature")
def test_iter_py_files_does_not_loop_through_a_junction(tmp_path):
    path = write(tmp_path, "def f():\n    pass\n", "a.py")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(tmp_path / "loop"), str(tmp_path)], check=True)
    errors = []
    assert iter_py_files(tmp_path, onerror=errors.append) == [path]
    assert errors == []


def test_read_write_source_preserve_crlf(tmp_path):
    path = write(tmp_path, "def f(a):\r\n    return a\r\n")
    source = read_source(path)
    assert source == "def f(a):\r\n    return a\r\n"
    write_source(path, source)
    assert path.read_bytes() == b"def f(a):\r\n    return a\r\n"


def test_crlf_function_with_a_blank_line_is_prepared(tmp_path):
    source = "class A:\r\n    def m(self):\r\n        x = 1\r\n\r\n        return x\r\n"
    path = write(tmp_path, source)
    source, missing, _ = scan_file(path)

    # The prompt is LF whatever the file uses, so the model answers in LF.
    assert prepare(source, missing[0])[0] == "def m(self):\n    x = 1\n\n    return x\n"


@pytest.mark.parametrize("prefix", ["\f\n\f\n\f\n", "SEP = '\u2028\u2028\u2028'\n"])
def test_characters_only_splitlines_breaks_on_do_not_shift_the_function(tmp_path, prefix):
    path = write(tmp_path, prefix + "def a(x):\n    return x\n\ndef b(y):\n    return -y\n")
    source, missing, _ = scan_file(path)

    codes = [prepare(source, record)[0] for record in missing]
    assert codes == ["def a(x):\n    return x\n", "def b(y):\n    return -y\n"]


def test_failed_write_leaves_the_original_file(tmp_path):
    path = write(tmp_path, "x = 1\n")
    with pytest.raises(UnicodeEncodeError):
        write_source(path, "y = 2\n\ud800")  # a lone surrogate cannot be encoded
    assert path.read_bytes() == b"x = 1\n"
    assert list(tmp_path.iterdir()) == [path]


def test_write_source_refuses_a_read_only_file(tmp_path):
    path = write(tmp_path, "x = 1\n")
    path.chmod(0o444)
    with pytest.raises(PermissionError):
        write_source(path, "y = 2\n")
    path.chmod(0o644)
    assert path.read_bytes() == b"x = 1\n"


@pytest.mark.skipif(os.name == "nt", reason="symlinks and mode bits are POSIX behavior")
def test_write_source_keeps_the_mode_and_the_symlink(tmp_path):
    path = write(tmp_path, "x = 1\n")
    path.chmod(0o755)
    link = tmp_path / "link.py"
    link.symlink_to(path)
    write_source(link, "y = 2\n")
    assert link.is_symlink()
    assert path.read_bytes() == b"y = 2\n"
    assert path.stat().st_mode & 0o777 == 0o755


@pytest.mark.skipif(os.name != "nt", reason="uses icacls")
def test_write_source_keeps_windows_permissions(tmp_path):
    path = write(tmp_path, "x = 1\n")

    def icacls(*args):
        return subprocess.run(["icacls", path, *args], check=True, capture_output=True).stdout

    icacls("/inheritance:r", "/grant:r", "*S-1-1-0:F")  # only Everyone, nothing from the folder
    before = icacls()
    write_source(path, "y = 2\n")
    assert icacls() == before
    assert path.read_bytes() == b"y = 2\n"
    assert list(tmp_path.iterdir()) == [path]


def test_write_source_updates_every_hard_link(tmp_path):
    path = write(tmp_path, "x = 1\n")
    other = tmp_path / "other.py"
    os.link(path, other)
    write_source(path, "y = 2\n")
    assert path.read_bytes() == other.read_bytes() == b"y = 2\n"


def test_write_source_writes_a_file_that_is_open_elsewhere(tmp_path):
    path = write(tmp_path, "x = 1\n")
    with open(path, "rb"):  # on Windows this blocks os.replace
        write_source(path, "y = 2\n")
    assert path.read_bytes() == b"y = 2\n"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("error", [errno.ENOENT, errno.ENAMETOOLONG, errno.EINVAL])
def test_write_source_falls_back_when_the_temp_path_is_too_long(tmp_path, monkeypatch, error):
    path = write(tmp_path, "x = 1\n")

    def open_with_path_limit(filename, mode):
        if mode == "xb":
            # The longer sibling name crosses the path limit, but the target fits.
            raise OSError(error, os.strerror(error), filename)
        return open(filename, mode)

    monkeypatch.setattr(scanner, "open", open_with_path_limit, raising=False)
    write_source(path, "y = 2\n")

    assert path.read_bytes() == b"y = 2\n"
    assert list(tmp_path.iterdir()) == [path]


def test_write_source_writes_a_file_with_the_longest_allowed_name(tmp_path):
    # The \\?\ prefix lifts Windows's path limit, but not its limit on one name.
    folder = Path(f"\\\\?\\{tmp_path}") if os.name == "nt" else tmp_path
    path = write(folder, "x = 1\n", name="b" * 252 + ".py")
    write_source(path, "y = 2\n")
    assert path.read_bytes() == b"y = 2\n"
    assert os.listdir(folder) == [path.name]


@pytest.mark.skipif(os.name == "nt", reason="chmod does not protect a folder on Windows")
def test_write_source_works_in_a_folder_that_refuses_new_files(tmp_path):
    path = write(tmp_path, "x = 1\n")
    tmp_path.chmod(0o555)
    try:
        write_source(path, "y = 2\n")
    finally:
        tmp_path.chmod(0o755)
    assert path.read_bytes() == b"y = 2\n"


@pytest.mark.skipif(os.name != "nt", reason="uses a Windows byte-range lock")
def test_failed_write_into_an_open_file_restores_it(tmp_path):
    import msvcrt

    path = write(tmp_path, "x = 1\n")
    with open(path, "rb+") as other:
        other.seek(8)  # past the old end, inside the new text
        msvcrt.locking(other.fileno(), msvcrt.LK_NBLCK, 1)
        with pytest.raises(PermissionError):
            write_source(path, "x = 1\ny = 2\n")
        other.seek(8)
        msvcrt.locking(other.fileno(), msvcrt.LK_UNLCK, 1)
    assert path.read_bytes() == b"x = 1\n"


def test_prepare_rejects_a_one_line_body_after_a_multiline_signature():
    """Otherwise the model runs, and the inserter then refuses its answer."""
    source = "def f(\n    x,\n) -> int: ...\n"
    with pytest.raises(Unsupported, match="one-line body"):
        prepare(source, {"lineno": 1, "end_lineno": 3})


def test_function_source_drops_spaces_on_blank_lines_but_not_in_strings():
    source = 'def f():\n    x = 1\n    \n    return """\n    \n"""\n'
    record = scan_source(source, "x.py")[0]
    assert function_source(source, record) == (
        'def f():\n    x = 1\n\n    return """\n    \n"""\n'
    )
