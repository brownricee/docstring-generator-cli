#!/usr/bin/env python3
"""Drive the real docgen CLI on disposable files and keep the evidence.

    drive.py doctor                      is this install worth driving?
    drive.py start RUN                   make fresh fixtures for RUN
    drive.py exec RUN LABEL -- ARGS...   run `docgen ARGS` in the fixtures, record it
    drive.py cleanup RUN                 delete the fixtures, keep the evidence

Run it with the Python of the environment docgen is installed in.
"""
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = REPO / "build" / "verify-docgen"
FIXTURES = pathlib.Path(tempfile.gettempdir()) / "verify-docgen"
DOCGEN = pathlib.Path(sys.executable).parent / ("docgen.exe" if os.name == "nt" else "docgen")

# A bare newline means: a copy of examples/sample.py with that line ending.
FILES = {
    # LF on every platform, unlike the checkout, which autocrlf may rewrite.
    "sample.py": "\n",
    "crlf.py": "\r\n",
    "documented.py": '"""Nothing to do here."""\n\n\ndef f():\n    """Return one."""\n    return 1\n',
    "oneline.py": "def one(): return 1\n",
    "broken.py": "def nope(:\n",
    # Bytes are written as they are.
    "latin1.py": b'# coding: latin-1\n"""Caf\xe9 helpers."""\n\n\ndef double(x):\n    return x * 2\n',
    # A UTF-8 byte order mark, as some Windows editors write.
    "bom.py": b"\xef\xbb\xbfdef add(a, b):\n    return a + b\n",
    # libcst drops the form feed, so fill must leave this file alone.
    "formfeed.py": b"X = 1\n\x0cdef double(x):\n    return x * 2\n",
    # A Cyrillic name, which a cp1252 pipe cannot print.
    "names.py": "def \u0444(): return 1\n",
    # Lines left of the method's indent, and a function inside the method.
    "outdented.py": '''class Report:
    def render(self, name):
# outdented note
        banner = """
Report for
"""
        def tag(value): return value
        return banner + tag(name)
''',
    "pkg/mod.py": "def double(x):\n    return x * 2\n",
    "pkg/.venv/vendored.py": "def vendored(x):\n    return x\n",
}


def run_dir(root, run):
    if not run.replace("-", "").replace("_", "").isalnum():
        sys.exit("RUN may hold only letters, digits, - and _")
    return root / run


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            for p in sorted(root.rglob("*")) if p.is_file()}


def doctor():
    ok = True

    def report(good, what):
        nonlocal ok
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'}  {what}")

    report(DOCGEN.exists(), f"docgen command: {DOCGEN}")
    probe = subprocess.run([sys.executable, "-c", "import docgen; print(docgen.__path__[0])"],
                           capture_output=True, text=True, cwd=tempfile.gettempdir())
    where = pathlib.Path(probe.stdout.strip() or ".").resolve()
    report(where == REPO / "docgen", f"docgen imports from this checkout: {where}")
    backend = subprocess.run(
        [sys.executable, "-c",
         "import llama_cpp; llama_cpp.llama_backend_init(); print(llama_cpp.__version__)"],
        capture_output=True, text=True)
    detail = backend.stdout.strip() or (backend.stderr.strip().splitlines() or ["no output"])[-1]
    report(backend.returncode == 0, f"llama-cpp-python starts on this CPU: {detail}")
    if where == REPO / "docgen":
        model = subprocess.run(
            [sys.executable, "-c",
             "from docgen import generator as g; print(g.CACHE_DIR / g.MODEL_URL.rsplit('/', 1)[1])"],
            capture_output=True, text=True).stdout.strip()
        cached = pathlib.Path(model).is_file()
        print(f"{'ok  ' if cached else 'note'}  model {'cached' if cached else 'NOT cached, fill will download 420 MB'}: {model}")
    return 0 if ok else 1


def start(run):
    work = run_dir(FIXTURES, run)
    if work.exists():
        sys.exit(f"{work} exists: run cleanup first, or pick another RUN")
    for name, text in FILES.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = text if isinstance(text, bytes) else text.encode()
        if text in ("\n", "\r\n"):
            sample = (REPO / "examples" / "sample.py").read_bytes()
            data = sample.replace(b"\r\n", b"\n").replace(b"\n", text.encode())
        path.write_bytes(data)
    run_dir(EVIDENCE, run).mkdir(parents=True, exist_ok=True)
    print(f"fixtures: {work}\nevidence: {run_dir(EVIDENCE, run)}")
    return 0


def execute(run, label, args):
    work, out = run_dir(FIXTURES, run), run_dir(EVIDENCE, run)
    if not work.is_dir():
        sys.exit(f"no fixtures for {run}: run start first")
    before = hashes(work)
    began = datetime.datetime.now()
    # UTF-8 so evidence reads the same whatever the console code page is.
    env = {**os.environ, "PYTHONUTF8": "1", "NO_COLOR": "1", "COLUMNS": "200"}
    done = subprocess.run([str(DOCGEN), *args], cwd=work, env=env, capture_output=True)
    after = hashes(work)
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    (out / f"{label}.stdout.txt").write_bytes(done.stdout)
    (out / f"{label}.stderr.txt").write_bytes(done.stderr)
    for name in changed:
        if name in after:
            copy = out / f"{label}.files" / name
            if os.name == "nt" and len(str(copy)) > 259:  # Windows cannot open it
                copy = copy.with_name(after[name] + copy.suffix)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / name, copy)
    record = {"command": ["docgen", *args], "exit": done.returncode, "changed_files": changed,
              "seconds": round((datetime.datetime.now() - began).total_seconds(), 1),
              "before": before, "after": after}
    (out / f"{label}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    sys.stdout.buffer.write(done.stdout + done.stderr)
    print(f"\n[{label}] exit {done.returncode}, {record['seconds']}s, changed files: {', '.join(changed) or 'none'}")
    return done.returncode


def cleanup(run):
    work = run_dir(FIXTURES, run)
    if work.exists():
        shutil.rmtree(work)
    print(f"removed {work}\nkept    {run_dir(EVIDENCE, run)}")
    return 0


def main(argv):
    match argv:
        case ["doctor"]:
            return doctor()
        case ["start", run]:
            return start(run)
        case ["exec", run, label, "--", *args]:
            return execute(run, label, args)
        case ["cleanup", run]:
            return cleanup(run)
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
