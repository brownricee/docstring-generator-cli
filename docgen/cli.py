import ast
import difflib
import importlib.metadata
import io
import os
import pathlib
import sys
from typing import Optional

import typer

from docgen.astutils import BOM
from docgen.inserter import insert_docstrings
from docgen.scanner import (
    Unsupported,
    can_encode,
    iter_py_files,
    prepare,
    read_source,
    scan_file,
    source_encoding,
    write_source,
)

app = typer.Typer(
    help="Find Python functions missing docstrings and fill them in.",
    add_completion=False,
)


def _version_callback(value: bool):
    if value:
        typer.echo(importlib.metadata.version("docstring-generator-cli"))
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True,
        help="Show the version and exit.",
    ),
):
    # A pipe or file on Windows often uses cp1252, which cannot hold every name.
    # Python's default there is "surrogateescape", or "strict" if PYTHONIOENCODING
    # is set. Any other value is the user's choice.
    if sys.stdout is not None and sys.stdout.errors in ("strict", "surrogateescape"):
        sys.stdout.reconfigure(errors="backslashreplace")


PathArg = typer.Argument(..., exists=True, help="File or directory to process.")


def _unchanged(file: pathlib.Path, source: str) -> bool:
    """True if file still holds the source that was scanned."""
    try:
        return read_source(file) == source
    except (UnicodeError, OSError):
        return False


def _scan_files(path: pathlib.Path):
    """Yield (file, source, missing, count) for each file.

    A file that cannot be read or parsed, or a folder that cannot be listed,
    is reported, then yielded as (path, None, [], 0).
    """
    errors = []
    files = iter_py_files(path, onerror=errors.append)
    for exc in errors:
        typer.echo(f"  skip {exc.filename}: could not list the folder ({exc.strerror})")
        yield pathlib.Path(exc.filename), None, [], 0
    for file in files:
        try:
            source, missing, count = scan_file(file)
        except Unsupported as exc:
            typer.echo(f"  skip {file}: {exc}")
            source, missing, count = None, [], 0
        yield file, source, missing, count


def _echo_diff(name: pathlib.Path, source: str, new_source: str, encoding: str) -> None:
    """Print a diff of the file's bytes that `git apply -p0` accepts.

    name is the file's path relative to the folder where git will run.
    """
    header = os.fsencode(name.as_posix())
    lines = difflib.diff_bytes(
        difflib.unified_diff,
        # BytesIO ends a line only at \n, as git does. splitlines() does not.
        list(io.BytesIO(source.encode(encoding))),
        list(io.BytesIO(new_source.encode(encoding))),
        fromfile=header,
        tofile=header,
    )
    diff = b"".join(
        line if line.endswith(b"\n") else line + b"\n\\ No newline at end of file\n"
        for line in lines
    )
    # As text, a pipe or file would get stdout's encoding, and \r\n on Windows.
    if hasattr(sys.stdout, "buffer") and not sys.stdout.isatty():
        typer.echo(diff)
    else:
        typer.echo(diff.decode(encoding, "replace"))


@app.command()
def scan(
    path: pathlib.Path = PathArg,
    check: bool = typer.Option(
        False, "--check",
        help="Exit 1 if a function has no docstring or a path cannot be checked.",
    ),
):
    """List functions that have no docstring. Loads no model."""
    total = 0
    gaps = 0
    skipped = 0
    for file, source, missing, count in _scan_files(path):
        if source is None:
            skipped += 1
        total += count
        for record in missing:
            gaps += 1
            typer.echo(f"{file}:{record['lineno']}  {record['qualname']}")

    typer.echo(f"\n{gaps} of {total} functions missing docstrings")

    if check:
        if skipped:
            paths = "path" if skipped == 1 else "paths"
            typer.echo(f"{skipped} {paths} could not be checked", err=True)
        if gaps or skipped:
            raise typer.Exit(1)


@app.command()
def fill(
    path: pathlib.Path = PathArg,
    write: bool = typer.Option(False, "--write", help="Apply changes in place."),
    limit: Optional[int] = typer.Option(
        None, "--limit", help="Stop after generating this many docstrings."
    ),
    model: Optional[pathlib.Path] = typer.Option(
        None, "--model", help="Path to a .gguf model (default: cached download)."
    ),
):
    """Generate docstrings for undocumented functions and insert them.

    Prints a diff by default; pass --write to modify files.
    """
    targets = []
    for file, source, missing, _ in _scan_files(path):
        if missing:
            targets.append((file, source, missing))

    if not targets:
        typer.echo("nothing to do: no undocumented functions found")
        return

    # Imported here, not at module scope, so `scan` never pays for the model.
    from docgen import generator as gen

    engine = gen.load_generator(model)

    # git apply refuses paths outside the folder it runs in.
    root = path.resolve()
    cwd = pathlib.Path.cwd().resolve()
    if root.is_relative_to(cwd):
        apply_in = cwd
    else:
        apply_in = root if root.is_dir() else root.parent

    previewed = False
    written = 0
    generated = 0
    # One file at a time: the model runs one function at a time anyway, so this
    # shows each file's result as soon as it is ready.
    for file, source, missing in targets:
        prepared = []
        for record in missing:
            if limit is not None and generated + len(prepared) >= limit:
                break
            where = f"{file}:{record['lineno']} {record['qualname']}"
            try:
                code, fn = prepare(source, record)
            except Unsupported as exc:
                typer.echo(f"  skip {where}: {exc}")
                continue
            prepared.append((record, where, code, fn))

        if not prepared:
            continue

        generated += len(prepared)
        raw_outputs = engine.generate_batch([code for _, _, code, _ in prepared])
        encoding = source_encoding(source)

        docstrings = {}
        for (record, where, _, fn), raw in zip(prepared, raw_outputs):
            if raw is None:
                typer.echo(f"  skip {where}: function has too many tokens for the model")
                continue
            text = gen.postprocess(raw)
            if not gen.is_usable(text, fn):
                typer.echo(f"  skip {where}: generated docstring failed validation")
                continue
            if not can_encode(text, encoding):
                typer.echo(f"  skip {where}: generated docstring cannot be written in {encoding}")
                continue
            docstrings[record["lineno"]] = text

        if not docstrings:
            continue

        try:
            new_source, inserted = insert_docstrings(source, docstrings)
        except Unsupported as exc:
            typer.echo(f"  skip {file}: {exc}")
            continue
        if not inserted:
            continue

        # The one check that catches any quoting bug the inserter did not
        # anticipate. Never hand back a file that stopped being valid Python.
        try:
            ast.parse(new_source.removeprefix(BOM))
        except SyntaxError as exc:
            typer.echo(f"  skip {file}: insertion produced invalid Python ({exc})")
            continue

        if write:
            # Generation can take minutes. Writing over a file edited in the
            # meantime would silently undo that edit.
            if not _unchanged(file, source):
                typer.echo(f"  skip {file}: file changed while fill was running")
                continue
            try:
                write_source(file, new_source)
            except OSError as exc:
                typer.echo(f"  skip {file}: could not write the file ({exc.strerror})")
                continue
            written += len(inserted)
            typer.echo(f"  wrote {len(inserted)} docstring(s) to {file}")
        else:
            name = (root / file.relative_to(path)).relative_to(apply_in)
            _echo_diff(name, source, new_source, encoding)
            previewed = True

    if write:
        typer.echo(f"\nwrote {written} docstring(s)")
    else:
        typer.echo("\ndry run -- pass --write to apply")
        if previewed and apply_in != cwd:
            # On stderr, so it still shows when the diff is saved to a file.
            typer.echo(f"to apply this diff, run `git apply -p0` in {apply_in}", err=True)
