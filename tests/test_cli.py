import ast
import codecs
import io
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from docgen.cli import app
from docgen.scanner import read_source, write_source

REPO_ROOT = Path(__file__).resolve().parent.parent

SOURCE = (
    "def double(x):\n"
    '    """Double a number.\n'
    "\n"
    "    Args:\n"
    "        x: The number.\n"
    "\n"
    "    Returns:\n"
    "        int: Twice x.\n"
    '    """\n'
    "    return x * 2\n"
    "\n"
    "\n"
    "def word_count(text):\n"
    "    counts = {}\n"
    "    for word in text.split():\n"
    "        counts[word] = counts.get(word, 0) + 1\n"
    "    return counts\n"
    "\n"
    "\n"
    "class Accumulator:\n"
    '    """Running total."""\n'
    "\n"
    "    def add(self, value):\n"
    "        self.total += value\n"
    "        return self.total\n"
)

GOOD = "Summary line.\n\nArgs:\n    thing: A thing.\n\nReturns:\n    int: A number."

runner = CliRunner()


class StubGenerator:
    """Stands in for the real model: returns canned text, records its calls."""

    def __init__(self, text=GOOD):
        self.text = text
        self.calls = []

    def generate_batch(self, codes):
        self.calls.extend(codes)
        return [self.text] * len(codes)


@pytest.fixture
def stub(monkeypatch):
    """Patch load_generator so no model is ever loaded."""
    from docgen import generator

    engine = StubGenerator()
    monkeypatch.setattr(generator, "load_generator", lambda model_path=None: engine)
    return engine


@pytest.fixture
def module(tmp_path):
    path = tmp_path / "m.py"
    write_source(path, SOURCE)
    return path


def test_scan_lists_gaps(module):
    result = runner.invoke(app, ["scan", str(module)])
    assert result.exit_code == 0
    assert "word_count" in result.output
    assert "Accumulator.add" in result.output
    assert "2 of 3 functions missing docstrings" in result.output


def test_scan_check_fails_on_gaps(module):
    plain = runner.invoke(app, ["scan", str(module)])
    checked = runner.invoke(app, ["scan", str(module), "--check"])

    assert (plain.exit_code, checked.exit_code) == (0, 1)
    assert "2 of 3 functions missing docstrings" in checked.output
    assert checked.stdout_bytes == plain.stdout_bytes


DOCUMENTED = 'def f():\n    """Done."""\n    return 1\n'


def test_scan_check_passes_when_everything_is_documented(tmp_path):
    write_source(tmp_path / "done.py", DOCUMENTED)
    result = runner.invoke(app, ["scan", str(tmp_path), "--check"])
    assert result.exit_code == 0
    assert "0 of 1 functions missing docstrings" in result.output


@pytest.mark.parametrize("broken, message", [
    (["b.py"], b"1 path could not be checked"),
    (["b.py", "c.py"], b"2 paths could not be checked"),
])
def test_scan_check_fails_on_a_file_it_cannot_scan(tmp_path, broken, message):
    """Real pipes: older click versions mix stderr into CliRunner's stdout."""
    write_source(tmp_path / "a.py", DOCUMENTED)
    for name in broken:
        write_source(tmp_path / name, "def f(:\n")

    plain, checked = (
        subprocess.run(
            [sys.executable, "-c", "from docgen.cli import app; app()", "scan", str(tmp_path), *flags],
            capture_output=True,
            cwd=REPO_ROOT,
        )
        for flags in ([], ["--check"])
    )

    assert (plain.returncode, checked.returncode) == (0, 1)
    assert b"0 of 1 functions missing docstrings" in checked.stdout
    assert checked.stdout == plain.stdout
    assert (plain.stderr, checked.stderr.strip()) == (b"", message)


def test_scan_check_fails_on_a_folder_it_cannot_list(tmp_path, monkeypatch):
    write_source(tmp_path / "a.py", DOCUMENTED)
    locked = tmp_path / "locked"
    locked.mkdir()
    write_source(locked / "b.py", SOURCE)
    scandir = os.scandir

    def deny(path):
        if Path(path) == locked:
            raise PermissionError(13, "Permission denied", str(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", deny)
    plain = runner.invoke(app, ["scan", str(tmp_path)])
    checked = runner.invoke(app, ["scan", str(tmp_path), "--check"])

    assert (plain.exit_code, checked.exit_code) == (0, 1)
    assert f"skip {locked}: could not list the folder" in checked.output


def test_scan_does_not_import_torch(module):
    """`scan` must stay instant -- a model import would cost seconds.

    Runs in a subprocess: other tests in this session import torch, so
    checking sys.modules in-process would prove nothing.
    """
    program = textwrap.dedent(
        f"""
        import sys
        from typer.testing import CliRunner
        from docgen.cli import app
        result = CliRunner().invoke(app, ["scan", {str(module)!r}])
        assert result.exit_code == 0, result.output
        print("TORCH" if "torch" in sys.modules else "CLEAN")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN" in proc.stdout


def test_fill_dry_run_prints_diff_and_changes_nothing(module, stub):
    before = module.read_bytes()
    result = runner.invoke(app, ["fill", str(module)])

    assert result.exit_code == 0
    assert "+++" in result.output and '+    """Summary line.' in result.output
    assert "dry run" in result.output
    assert module.read_bytes() == before


@pytest.mark.parametrize("body", [
    '        text = "first"\n#        print(text)\n        return text\n',
    '        return """first\nsecond\n    third\n"""\n',
    '        text = "first"\n        return f"""{text}\nsecond\n    third\n"""\n',
    '        text = "first"\n        return f"""\n{text\n        = }"""\n',
    # Over MAX_CODE_CHARS only if the spaces on the blank lines are counted.
    '        text = "first"\n' + (" " * 200 + "\n") * 10 + "        return text\n",
])
def test_fill_writes_method_with_outdented_lines(tmp_path, stub, body):
    path = tmp_path / "cart.py"
    before = "class Cart:\n    def label(self):\n" + body
    write_source(path, before)
    stub.text = "Return the label.\n\nReturns:\n    str: The label."

    result = runner.invoke(app, ["fill", str(path), "--write"])

    assert result.exit_code == 0, result.output
    assert len(stub.calls) == 1, result.output
    prompt = ast.parse(stub.calls[0]).body[0]
    original = ast.parse(before).body[0].body[0]
    assert ast.dump(prompt) == ast.dump(original)
    updated = read_source(path)
    assert updated.endswith(body)
    assert ast.get_docstring(ast.parse(updated).body[0].body[0]).startswith(
        "Return the label."
    )


@pytest.mark.parametrize("head, rest", [
    pytest.param("", "    x = 1\n", id="plain"),
    pytest.param("", "    x = 1\r\n", id="crlf-line"),
    pytest.param("", "    x = 1\n\f\ny = 2\n", id="form-feed"),
    pytest.param("", "    x = '\u2028'\ny = 2\n", id="line-separator"),
    pytest.param("", "    x = 1  # a\r    z = 2\ny = 2\n", id="bare-cr"),
    pytest.param("", "    x = '\x1b[31m'\n", id="color-code"),
    pytest.param("", "    x = 1", id="no-final-newline"),
    pytest.param("# coding: latin-1\n", "    x = 'é'\n", id="latin-1"),
    pytest.param("\ufeff", "    x = 1\n", id="bom"),
])
@pytest.mark.parametrize("charset", ["cp1252", "utf-8"])
def test_git_can_apply_the_preview(tmp_path, monkeypatch, stub, charset, head, rest):
    monkeypatch.chdir(tmp_path)
    encoding = "latin-1" if "latin-1" in head else "utf-8"
    path = Path("pkg", "ф.py")
    path.parent.mkdir()
    path.write_bytes(f"{head}def f():\n{rest}".encode(encoding))
    stub.text = "Café."

    result = CliRunner(charset=charset).invoke(app, ["fill", "."])
    proc = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "-p0"],
        input=result.stdout_bytes,
        capture_output=True,
    )

    assert proc.returncode == 0, proc.stderr
    assert path.read_bytes() == f'{head}def f():\n    """Café."""\n{rest}'.encode(encoding)


@pytest.mark.parametrize("cwd, typed, apply_in", [
    pytest.param(".", "{root}/pkg/f.py", ".", id="absolute"),
    pytest.param(".", "pkg/../pkg/f.py", ".", id="dotdot-inside"),
    pytest.param("sub", "../pkg/f.py", "pkg", id="parent"),
    pytest.param("sub", "../pkg", "pkg", id="parent-folder"),
    pytest.param("sub", "{root}/pkg/f.py", "pkg", id="absolute-outside"),
])
def test_git_can_apply_the_preview_of_any_path_form(
    tmp_path, monkeypatch, stub, cwd, typed, apply_in
):
    path = tmp_path / "pkg" / "f.py"
    path.parent.mkdir()
    path.write_bytes(b"def f():\n    x = 1\n")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / cwd)
    stub.text = "Summary line."

    result = runner.invoke(app, ["fill", typed.format(root=tmp_path)])
    proc = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "apply", "-p0"],
        input=result.stdout_bytes,
        capture_output=True,
        cwd=tmp_path / apply_in,
    )

    assert proc.returncode == 0, proc.stderr
    assert b"Summary line." in path.read_bytes()
    # git refuses paths outside its folder, so the user must be told to move.
    told_to_move = f"run `git apply -p0` in {(tmp_path / apply_in).resolve()}\n"
    assert (told_to_move in result.output) == (apply_in != cwd)


def test_preview_on_a_terminal_is_readable(tmp_path, monkeypatch, stub):
    """A terminal shows one encoding, which may not be the file's."""

    class Terminal(io.TextIOWrapper):
        def isatty(self):
            return True

    path = tmp_path / "m.py"
    path.write_bytes("# coding: latin-1\ndef f():\n    x = 'é'\n".encode("latin-1"))
    stub.text = "Café."
    stdout = Terminal(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", stdout)

    app(["fill", str(path)], standalone_mode=False)

    stdout.flush()
    shown = stdout.buffer.getvalue().decode("utf-8")
    assert '+    """Café."""' in shown
    assert " x = 'é'" in shown


@pytest.mark.parametrize("command", ["scan", "fill"])
@pytest.mark.parametrize("charset, shown", [("cp1252", r"\u0444"), ("utf-8", "ф")])
def test_non_ascii_output(tmp_path, stub, command, charset, shown):
    path = tmp_path / "café_ф.py"
    source = "def ф(thing):\n    return thing + 1\n".encode("utf-8")
    path.write_bytes(source)

    result = CliRunner(charset=charset).invoke(app, [command, str(path)])

    assert result.exit_code == 0, result.exception
    if command == "fill":  # a diff holds the file's own bytes, like git's
        assert "+++ café_ф.py\n".encode("utf-8") in result.stdout_bytes
        assert "def ф(thing):\n".encode("utf-8") in result.stdout_bytes
        assert "dry run" in result.output
    else:
        assert f"café_{shown}.py:1  {shown}" in result.output
    assert path.read_bytes() == source


@pytest.mark.parametrize("charset, name", [("euc_kr", "\u3164é"), ("iso2022_jp", "日本é")])
def test_escapes_only_what_stdout_cannot_encode(tmp_path, monkeypatch, charset, name):
    """Python cannot decode its own euc_kr U+3164, and iso2022_jp is stateful."""
    monkeypatch.chdir(tmp_path)
    Path(f"{name}.py").write_text("def f():\n    x = 1\n", encoding="utf-8")

    result = CliRunner(charset=charset).invoke(app, ["scan", f"{name}.py"])

    assert result.exit_code == 0, result.exception
    assert result.stdout_bytes.startswith(f"{name}.py:1  f".encode(charset, "backslashreplace"))


def test_default_pipe_encoding(tmp_path):
    """A real pipe: on Windows its error handler is not the one CliRunner uses."""
    path = tmp_path / "ф.py"
    path.write_text("def ф():\n    x = 1\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}

    proc = subprocess.run(
        [sys.executable, "-c", "from docgen.cli import app; app()", "scan", str(path)],
        capture_output=True,
        cwd=REPO_ROOT,
        env=env,
    )

    assert proc.returncode == 0, proc.stderr
    assert b"1 of 1 functions" in proc.stdout


def test_model_download_message_on_limited_stdout(tmp_path, monkeypatch):
    from docgen import generator

    def download(url, tmp):
        tmp.write_bytes(b"")
        return generator.MODEL_SHA256

    monkeypatch.setattr(generator, "CACHE_DIR", tmp_path / "ф")
    monkeypatch.setattr(generator, "_download", download)
    llama = types.SimpleNamespace(Llama=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "llama_cpp", llama)
    path = tmp_path / "m.py"
    path.write_text("def f(): return 1\n")  # one-line body, so nothing is generated

    result = CliRunner(charset="cp1252").invoke(app, ["fill", str(path)])

    assert result.exit_code == 0, result.exception
    assert r"\u0444" in result.output


def test_fill_write_applies_and_output_parses(module, stub):
    result = runner.invoke(app, ["fill", str(module), "--write"])
    assert result.exit_code == 0

    new = read_source(module)
    docs = {
        n.name: ast.get_docstring(n, clean=True)
        for n in ast.walk(ast.parse(new))
        if isinstance(n, ast.FunctionDef)
    }
    assert docs["word_count"] == GOOD
    assert docs["add"] == GOOD
    # The already-documented function was left exactly as it was.
    assert docs["double"].startswith("Double a number.")
    assert "wrote 2 docstring(s)" in result.output


def test_fill_write_then_scan_reports_no_gaps(module, stub):
    runner.invoke(app, ["fill", str(module), "--write"])
    result = runner.invoke(app, ["scan", str(module)])
    assert "0 of 3 functions missing docstrings" in result.output


def test_limit_stops_after_n_generations(module, stub):
    result = runner.invoke(app, ["fill", str(module), "--write", "--limit", "1"])
    assert result.exit_code == 0
    assert len(stub.calls) == 1
    assert "wrote 1 docstring(s)" in result.output


def test_prompt_is_built_from_dedented_source(module, stub):
    runner.invoke(app, ["fill", str(module)])
    method_call = next(c for c in stub.calls if "def add" in c)
    assert method_call.startswith("def add(self, value):")


def test_unusable_generation_is_skipped_not_inserted(module, monkeypatch):
    """A docstring contradicting the signature must never reach the file."""
    from docgen import generator

    # word_count takes an arg and returns a value; a bare summary fails the gate.
    engine = StubGenerator("Just a summary with no sections.")
    monkeypatch.setattr(generator, "load_generator", lambda model_path=None: engine)

    before = module.read_bytes()
    result = runner.invoke(app, ["fill", str(module), "--write"])

    assert result.exit_code == 0
    assert "failed validation" in result.output
    assert module.read_bytes() == before


def test_nothing_to_do_on_a_fully_documented_file(tmp_path, stub):
    path = tmp_path / "done.py"
    write_source(path, 'def f():\n    """Done."""\n    return 1\n')
    result = runner.invoke(app, ["fill", str(path)])
    assert "nothing to do" in result.output
    assert stub.calls == []


def test_each_file_is_finished_before_the_next_is_generated(tmp_path, monkeypatch, stub):
    """A slow model must not hold back results that are ready."""
    for name in ("a", "b", "c"):
        write_source(
            tmp_path / f"{name}.py",
            f"def {name}_one(x):\n    return x\n\n\ndef {name}_two(x):\n    return x\n",
        )
    generate = stub.generate_batch
    written_before_call = []

    def record_then_generate(codes):
        written_before_call.append(
            [p.name for p in sorted(tmp_path.iterdir()) if GOOD.split("\n")[0] in read_source(p)]
        )
        return generate(codes)

    monkeypatch.setattr(stub, "generate_batch", record_then_generate)
    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])

    assert result.exit_code == 0
    assert written_before_call == [[], ["a.py"], ["a.py", "b.py"]]
    assert "wrote 6 docstring(s)" in result.output


def test_crlf_answer_is_written_with_plain_crlf(module, stub):
    write_source(module, SOURCE.replace("\n", "\r\n"))
    stub.text = GOOD.replace("\n", "\r\n")

    result = runner.invoke(app, ["fill", str(module), "--write"])
    assert result.exit_code == 0
    assert "wrote 2 docstring(s)" in result.output
    data = module.read_bytes()
    assert b"\r\r\n" not in data
    assert data.count(b"\r\n") == data.count(b"\n")


def test_nul_in_an_answer_is_a_skip_not_a_crash(module, stub):
    stub.text = GOOD.replace("Summary", "Sum\0mary")
    result = runner.invoke(app, ["fill", str(module), "--write"])
    assert result.exit_code == 0
    assert "failed validation" in result.output
    assert read_source(module) == SOURCE


@pytest.mark.parametrize("edit", ["changed", "undecodable", "deleted"])
def test_file_changed_while_filling_is_skipped(tmp_path, monkeypatch, stub, edit):
    changed, untouched = tmp_path / "a.py", tmp_path / "b.py"
    write_source(changed, SOURCE)
    write_source(untouched, SOURCE)
    after = {"changed": SOURCE.encode() + b"\nEDIT = 1\n", "undecodable": b"\xff", "deleted": None}[edit]
    generate = stub.generate_batch

    def edit_then_generate(codes):
        changed.unlink(missing_ok=True) if after is None else changed.write_bytes(after)
        return generate(codes)

    monkeypatch.setattr(stub, "generate_batch", edit_then_generate)
    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])

    assert result.exit_code == 0
    assert "a.py: file changed while fill was running" in result.output
    assert (changed.read_bytes() if changed.exists() else None) == after
    assert "wrote 2 docstring(s)" in result.output
    assert read_source(untouched) != SOURCE


CRLF_METHOD = "class A:\r\n    def m(self, x):\r\n        y = x\r\n\r\n        return y\r\n"


@pytest.mark.parametrize("source", [
    pytest.param("X = 1\n\fdef f(x):\n    return x\n", id="form-feed-before-def"),
    pytest.param(CRLF_METHOD + "try:\r\n    pass\r\nexcept OSError :\r\n    pass\r\n", id="space-before-colon"),
    pytest.param("class A:\n\f    y = 1\n\n    def m(self, x):\n        return x\n", id="form-feed-before-indent"),
    pytest.param(CRLF_METHOD + "(z): int = 1\r\n", id="syntax-libcst-rejects"),
])
def test_file_that_cannot_be_rewritten_exactly_is_skipped(tmp_path, stub, source):
    ast.parse(source)  # valid Python, so the skip is about libcst and not the file
    awkward, ordinary = tmp_path / "a.py", tmp_path / "b.py"
    write_source(awkward, source)
    write_source(ordinary, SOURCE)

    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])

    assert result.exit_code == 0
    assert "skip" in result.output and "a.py: " in result.output
    assert read_source(awkward) == source
    assert "wrote 2 docstring(s)" in result.output
    assert read_source(ordinary) != SOURCE


NO_ARGS = "def f():\n    x = 1\n"


@pytest.mark.parametrize("before", [
    pytest.param(f"# coding: latin-1\n{NO_ARGS}".encode("latin-1"), id="ascii-content"),
    pytest.param(f"# coding: latin-1\nNAME = 'é'\n{NO_ARGS}".encode("latin-1"), id="latin-1-content"),
    # These bytes are also valid UTF-8, where they would mean one character.
    pytest.param(f"# coding: latin-1\nNAME = 'Ã©'\n{NO_ARGS}".encode("latin-1"), id="looks-like-utf-8"),
])
def test_docstring_is_written_in_the_encoding_the_file_declares(tmp_path, stub, before):
    path = tmp_path / "m.py"
    path.write_bytes(before)
    stub.text = "Café."

    result = runner.invoke(app, ["fill", str(path), "--write"])

    assert result.exit_code == 0
    assert "wrote 1 docstring(s)" in result.output
    after = path.read_bytes()
    assert after == before.replace(b"def f():\n", b'def f():\n    """Caf\xe9."""\n')
    assert ast.get_docstring(ast.parse(after).body[-1]) == "Café."


@pytest.mark.parametrize("head", ["", "# coding: utf-8\n"], ids=["def-on-line-1", "coding-line"])
def test_file_with_a_byte_order_mark_is_filled_and_keeps_it(tmp_path, stub, head):
    path = tmp_path / "m.py"
    path.write_bytes(codecs.BOM_UTF8 + f"{head}{NO_ARGS}".encode())
    stub.text = "Café."

    scanned = runner.invoke(app, ["scan", str(path)])
    filled = runner.invoke(app, ["fill", str(path), "--write"])

    assert "1 of 1 functions missing docstrings" in scanned.output
    assert "wrote 1 docstring(s)" in filled.output
    assert stub.calls == [NO_ARGS]
    expected = f'{head}def f():\n    """Café."""\n    x = 1\n'
    assert path.read_bytes() == codecs.BOM_UTF8 + expected.encode()


@pytest.mark.parametrize("encoding, text", [
    ("ascii", "Café."),
    ("shift_jis", "Costs ¥5."),  # Python encodes the yen sign as a backslash here
])
@pytest.mark.parametrize("flags", [["--write"], []], ids=["write", "dry-run"])
def test_docstring_the_file_encoding_cannot_hold_is_skipped(
    tmp_path, monkeypatch, stub, encoding, text, flags
):
    path = tmp_path / "m.py"
    path.write_bytes(f"# coding: {encoding}\n{NO_ARGS}\n\ndef g():\n    y = 2\n".encode())
    monkeypatch.setattr(stub, "generate_batch", lambda codes: [text, "Plain."])

    result = runner.invoke(app, ["fill", str(path), *flags])

    assert result.exit_code == 0
    assert f"m.py:2 f: generated docstring cannot be written in {encoding}" in result.output
    assert '"""Plain."""' in (path.read_text(encoding) if flags else result.output)
    assert text not in result.output
    docs = [ast.get_docstring(fn) for fn in ast.parse(path.read_bytes()).body]
    assert docs == [None, "Plain." if flags else None]


@pytest.mark.parametrize("before", [
    pytest.param(b"# coding: nope\ndef f():\n    x = 1\n", id="unknown"),
    pytest.param(b"# coding: hex\ndef f():\n    x = 1\n", id="not-a-text-encoding"),
    pytest.param(b"# coding: ascii\nN = '\xc3\xa9'\ndef f():\n    x = 1\n", id="wrong-coding-line"),
    # cp932 has two byte pairs for this character and writes back the other one.
    pytest.param(b"# coding: cp932\nN = '\x87\x90'\ndef f():\n    x = 1\n", id="not-reversible"),
])
def test_file_whose_encoding_cannot_be_kept_is_left_alone(tmp_path, stub, before):
    odd, ordinary = tmp_path / "a.py", tmp_path / "b.py"
    odd.write_bytes(before)
    write_source(ordinary, SOURCE)

    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])

    assert result.exit_code == 0
    assert odd.read_bytes() == before
    assert "wrote 2 docstring(s)" in result.output


def _is_filled(path):
    return '"""Summary line.' in read_source(path)


UNSCANNABLE = [
    pytest.param(b"x = 1\0\n" + NO_ARGS.encode(), "could not parse", id="nul"),
    pytest.param(b"def f(:\n", "could not parse", id="syntax-error"),
    pytest.param(b"NAME = '\xff'\n" + NO_ARGS.encode(), "could not read", id="undecodable"),
    pytest.param(f"{NO_ARGS}Y = {'+'.join('1' * 3000)}\n".encode(), "code is nested too deeply", id="long-sum"),
    pytest.param(f"{NO_ARGS}Y = {'+'.join('1' * 100_000)}\n".encode(), "code is nested too deeply", id="sum-overflows-python-parser"),
    # Python's parser raises MemoryError here, not RecursionError.
    pytest.param(f"{NO_ARGS}Y = {'-' * 20000}1\n".encode(), "code is nested too deeply", id="parser-stack"),
]


@pytest.mark.parametrize("before, reason", UNSCANNABLE)
@pytest.mark.parametrize("command", [["scan"], ["fill", "--write"]], ids=["scan", "fill"])
def test_file_that_cannot_be_scanned_does_not_stop_the_run(tmp_path, stub, command, before, reason):
    first, bad, last = (tmp_path / name for name in ("a.py", "b.py", "c.py"))
    write_source(first, SOURCE)
    bad.write_bytes(before)
    write_source(last, SOURCE)

    result = runner.invoke(app, [*command, str(tmp_path)])

    assert result.exit_code == 0, result.exception
    assert f"skip {bad}: {reason}" in result.output
    assert bad.read_bytes() == before
    if command == ["scan"]:
        assert "4 of 6 functions missing docstrings" in result.output
    else:
        assert _is_filled(first) and _is_filled(last)


@pytest.mark.parametrize("extra", [
    pytest.param(f"def g(x):\n    y = {' + '.join('1' * 400)}\n    return x\n", id="long-sum"),
    # These are flat for ast and nested for libcst.
    pytest.param(f"Y = {' and '.join('1' * 400)}\n", id="and-chain"),
    pytest.param("Y = (" + "'a'\n" * 1000 + ")\n", id="joined-strings"),
    pytest.param(f"Y = {' and '.join('1' * 20_000)}\n", id="and-chain-overflows-libcst"),
    pytest.param("Y = (" + "'a'\n" * 2500 + ")\n", id="joined-strings-overflow-libcst"),
])
def test_file_too_deep_to_rewrite_does_not_stop_the_run(tmp_path, stub, extra):
    first, bad, last = (tmp_path / name for name in ("a.py", "b.py", "c.py"))
    for path in (first, last):
        write_source(path, SOURCE)
    write_source(bad, SOURCE + extra)

    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])

    assert result.exit_code == 0, result.exception
    assert f"skip {bad}: " in result.output
    assert read_source(bad) == SOURCE + extra
    assert _is_filled(first) and _is_filled(last)


def test_read_only_file_does_not_stop_the_run(tmp_path, stub):
    paths = [tmp_path / name for name in ("a.py", "b.py", "c.py")]
    for path in paths:
        write_source(path, SOURCE)
    paths[1].chmod(0o444)

    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])
    paths[1].chmod(0o644)

    assert result.exit_code == 0, result.exception
    assert f"skip {paths[1]}: could not write the file" in result.output
    assert [_is_filled(path) for path in paths] == [True, False, True]
    assert "\nwrote 4 docstring(s)" in result.output


def test_function_with_too_many_tokens_does_not_stop_the_run(tmp_path, monkeypatch):
    from docgen import generator

    def llm(prompt, **kwargs):
        if "MANY_TOKENS" in prompt:  # what llama-cpp-python does for a prompt over n_ctx
            raise ValueError("Requested tokens (2513) exceed context window of 2048")
        return {"choices": [{"text": GOOD, "finish_reason": "stop"}]}

    monkeypatch.setattr(generator, "load_generator", lambda model_path=None: generator.Generator(llm))
    first, bad, last = (tmp_path / name for name in ("a.py", "b.py", "c.py"))
    write_source(first, SOURCE)
    before = "def big(x):\n    y = 'MANY_TOKENS'\n    return y\n"
    write_source(bad, before)
    write_source(last, SOURCE)

    result = runner.invoke(app, ["fill", str(tmp_path), "--write"])

    assert result.exit_code == 0, result.exception
    assert f"skip {bad}:1 big: function has too many tokens for the model" in result.output
    assert read_source(bad) == before
    assert _is_filled(first) and _is_filled(last)
