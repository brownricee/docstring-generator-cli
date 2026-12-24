#!/usr/bin/env python3
"""Exhaustive bounded check that inserting docstrings changes nothing else.

Runs the real docgen code (no model of it) on every case in a stated bound.
See SKILL.md beside this file for the rules, the bounds and how to read results.

    python check.py             the check
    python check.py --mutants   prove the check can fail, on broken variants
"""
import argparse
import ast
import concurrent.futures as cf
import contextlib
import inspect
import io
import itertools
import logging
import os
import pathlib
import re
import sys
import tempfile
import textwrap
import time

from docgen import cli, generator, inserter, scanner

logging.disable(logging.CRITICAL)

RULES = {
    "valid": "the written file is still valid Python, with type comments on",
    "only-docstrings-added": "deleting the inserted lines gives back the original file, byte for byte",
    "says-what-was-generated": "the docstring Python reads back is the text that passed is_usable",
    "right-function": "each docstring was generated from the function it was inserted into",
    "layout": "inserted lines use the function's own newline and the block's own indent",
    "placement": "a comment right above a docstring is the function's type comment, so other comments stay below",
    "not-dropped": "no function that fill can handle is skipped or lost",
    "no-crash": "fill finishes",
}

# Breaks in the current code, reported and not yet fixed. A violation counts as
# known only if its rule AND its cause match. Delete an entry when it is fixed.
KNOWN = {}

_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")


def lines_of(source):
    """Split where Python's tokenizer does, unlike str.splitlines()."""
    return _LINE.findall(source)


def functions(tree):
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def fillable(source):
    """Names of the functions fill promises to handle: those under the length limit."""
    lines = lines_of(source)
    names = set()
    for fn in functions(ast.parse(source.removeprefix("\ufeff"))):
        code = textwrap.dedent("".join(lines[fn.lineno - 1 : fn.end_lineno]))
        if len(code) < scanner.MAX_CODE_CHARS:
            names.add(fn.name)
    return names


def same_text(value, text):
    def norm(s):
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        return [ln if ln.strip() else "" for ln in s.split("\n")]
    return norm(inspect.cleandoc(value)) == norm(text)


def compare(source, new, tree, expected, optional=frozenset()):
    """Yield (rule, function name) for each rule the rewritten file breaks.

    expected maps each function to its text. One in optional may also be left alone.
    """
    new_lines = lines_of(new)
    drop = set()
    for fn in functions(tree):
        if fn.name not in expected:
            continue
        first = fn.body[0]
        if ast.get_docstring(fn, clean=False) is None:
            if fn.name not in optional:
                yield "not-dropped", fn.name
            continue
        span = range(first.lineno - 1, first.end_lineno)
        drop.update(span)
        if not same_text(first.value.value, expected[fn.name]):
            named = re.match(r"Doc (\w+)", first.value.value)
            wrong = named and named.group(1) != fn.name
            yield ("right-function" if wrong else "says-what-was-generated"), fn.name
        after = new_lines[first.end_lineno]
        indent = re.match(r"[ \t]*", after).group(0)
        newline = re.search(r"[\r\n]*$", new_lines[first.lineno - 2]).group(0)
        block = [new_lines[i] for i in span]
        if any(not ln.endswith(newline) or ln.endswith("\r" + newline) for ln in block) or any(
            ln.strip() and not ln.startswith(indent) for ln in block
        ):
            yield "layout", fn.name
        # A type comment left below the docstring breaks "valid" instead.
        above = new_lines[first.lineno - 2].strip()
        if not above or above.startswith("#"):
            if fn.type_comment is None or not above.endswith(fn.type_comment):
                yield "placement", fn.name
    if "".join(ln for i, ln in enumerate(new_lines) if i not in drop) != source:
        yield "only-docstrings-added", "<file>"


# --- Part 1: every short generated text ---------------------------------------

ALPHABET = "\"'\\\n \ta\r"
VOID = ast.parse("def f():\n    pass\n").body[0]


def usable_texts(max_len, sweep=True):
    raws = ("".join(c) for n in range(1, max_len + 1) for c in itertools.product(ALPHABET, repeat=n))
    # Every BMP character once, so no single odd character is missed.
    chars = (f"a{chr(c)}b" for c in range(0x10000) if sweep and not 0xD800 <= c <= 0xDFFF)
    seen = set()
    for raw in itertools.chain(raws, chars):
        text = generator.postprocess(raw)
        if text not in seen and generator.is_usable(text, VOID):
            seen.add(text)
    return sorted(seen)


def check_texts(job):
    texts, newline = job
    source = "".join(f"def f{i}():{newline}    pass{newline}" for i in range(len(texts)))
    new, _ = inserter.insert_docstrings(source, {2 * i + 1: t for i, t in enumerate(texts)})
    try:
        tree = ast.parse(new)
    except (SyntaxError, ValueError):
        if len(texts) == 1:
            return [("valid", {"text": texts[0], "newline": newline})]
        return [v for t in texts for v in check_texts(([t], newline))]
    expected = {f"f{i}": t for i, t in enumerate(texts)}
    found = list(compare(source, new, tree, expected))
    if len(texts) > 1 and any(name == "<file>" for _, name in found):
        return [v for t in texts for v in check_texts(([t], newline))]
    return [(rule, {"text": expected.get(name, texts[0]), "newline": newline}) for rule, name in found]


# --- Part 2: every function shape, through the real `fill --write` ------------

TEXTS = {
    "plain": "Doc {}.",
    "multi": "Doc {}.\n\nMore:\n    indented",
    "quote": 'Doc {} says "hi"',
    "slash": "Doc {} matches \\d+\nand caf\u00e9.",
}
SHAPES = {
    "newline": ["\n", "\r\n", "mixed"],
    "indent": ["    ", "  ", "\t"],
    "wrapper": ["module", "class", "function", "if"],
    "decorator": ["none", "one", "multiline"],
    "kind": ["def", "async def"],
    "signature": ["oneline", "multiline", "comment"],
}
BODIES = ("nested-def", "decorated-class", "comment", "type-comment", "tight-type-comment", "blank", "statement")
# Opening files is the slow part, so all seven bodies share one file.
PLACEMENTS = [
    {"pre": pre, "last_newline": last, "bodies": BODIES}
    for pre in ("none", "formfeed-1", "formfeed-2", "formfeed-3", "u2028", "bom", "cookie-ascii", "cookie-latin-1")
    for last in (True, False)
]


def encoding_of(shape):
    return shape["pre"][7:] if shape["pre"].startswith("cookie") else "utf-8"


def build(shape):
    """Return a file with one function per body and entry in TEXTS.

    With mixed newlines, every body and every text gets both CRLF and LF functions.
    """
    ind = shape["indent"]
    newlines = ["\r\n", "\n"] if shape["newline"] == "mixed" else [shape["newline"]]
    out = []
    count = int(shape["pre"][-1]) if shape["pre"].startswith("formfeed") else 0
    if shape["pre"].startswith("cookie"):
        out.append(f"# -*- coding: {encoding_of(shape)} -*-")
    if shape["pre"] == "cookie-latin-1":
        out.append("NAME = 'caf\u00e9'")
    if shape["pre"] == "u2028":
        out.append("SEP = 'a\u2028b'")
    out += ["\f"] * count
    base = {"module": "", "class": ind, "function": ind, "if": ind}[shape["wrapper"]]
    out += {"module": [], "class": ["class C:"], "function": ["def outer():"], "if": ["if True:"]}[shape["wrapper"]]
    out = [ln + newlines[-1] for ln in out]
    for (b, body_kind), (t, key) in itertools.product(enumerate(shape["bodies"]), enumerate(TEXTS)):
        tag = f"{key}_{BODIES.index(body_kind)}"
        name = f"f_{tag}"
        block = {"none": [], "one": ["@staticmethod"], "multiline": ["@deco(", f"{ind}1,", ")"]}[shape["decorator"]]
        block = block + {
            "oneline": [f"{shape['kind']} {name}():"],
            "multiline": [f"{shape['kind']} {name}(", ") -> None:"],
            "comment": [f"{shape['kind']} {name}():  # why"],
        }[shape["signature"]]
        body = {
            "statement": ["x = 1"],
            "comment": ["# first", "x = 1"],
            "type-comment": ["# first", "# type: () -> None", "# type: ignore", "x = 1"],
            "tight-type-comment": ["#type:() -> None", "# last", "x = 1"],
            "blank": ["", "x = 1"],
            "nested-def": [f"def in_{tag}():", f"{ind}pass"],
            "decorated-class": ["@deco", "class K:", f"{ind}pass"],
        }[body_kind]
        block += [ind + ln if ln else "" for ln in body]
        out += [(base + ln if ln else "") + newlines[(b + t) % len(newlines)] for ln in block]
    if not shape["last_newline"]:
        out[-1] = out[-1].rstrip("\r\n")
    return ("\ufeff" if shape["pre"] == "bom" else "") + "".join(out)


def text_for(name):
    return TEXTS[name.split("_")[1] if name.startswith("f_") else "plain"].format(name)


class NamesItsFunction:
    """Stands in for the model: documents whichever function it was shown."""

    def generate_batch(self, codes):
        return [text_for(re.search(r"def (\w+)", code).group(1)) for code in codes]


def fill(path):
    """Run the real `docgen fill --write`. Return the exception it died with, if any."""
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            cli.fill(path, write=True, limit=None, model=None)
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"


def check_shapes(shapes):
    generator.load_generator = lambda model=None: NamesItsFunction()
    found = []
    with tempfile.TemporaryDirectory(prefix="docgen-check-") as tmp:
        root = pathlib.Path(tmp)
        files = [(root / f"m{i:05}.py", build(shape), shape) for i, shape in enumerate(shapes)]
        for path, source, shape in files:
            path.write_bytes(source.encode(encoding_of(shape)))
        crashed = {}
        if fill(root):
            # A crash ends the whole run, so find which files cause it.
            for path, source, shape in files:
                path.write_bytes(source.encode(encoding_of(shape)))
            crashed = {path: error for path, _, _ in files if (error := fill(path))}
        for path, source, shape in files:
            case = {**shape, "text": ""}
            if path in crashed:
                found.append(("no-crash", {**case, "error": crashed[path]}))
                continue
            data = path.read_bytes()
            try:
                tree = ast.parse(data, type_comments=True)
            except (SyntaxError, ValueError):
                found.append(("valid", case))
                continue
            expected = {fn.name: text_for(fn.name) for fn in functions(ast.parse(source.removeprefix("\ufeff")))}
            optional = expected.keys() - fillable(source)
            if encoding_of(shape) == "ascii":
                optional |= {name for name, text in expected.items() if not text.isascii()}
            for rule, name in compare(source, data.decode(encoding_of(shape)), tree, expected, optional):
                body = BODIES[int(name[-1])] if name.startswith("f_") else ""
                found.append((rule, {**case, "function": name, "body": body, "text": expected.get(name, "")}))
    return found


# --- Broken variants ------------------------------------------------------------

# name: (module, [(code in docgen, broken replacement)], rules that may catch it)
MUTANTS = {
    "raw prefix removed": (inserter, [('prefix = "r" if "\\\\" in text else ""', 'prefix = ""')]),
    "quote style never switched": (inserter, [("""quote = "'''" if text.endswith('"') else '\"\"\"'""", """quote = '\"\"\"'""")]),
    "file newline ignored": (inserter, [("split_lines(source), module.default_newline", 'split_lines(source), "\\n"')]),
    "function newline ignored": (inserter, [("original_node.body.header.newline.value or self.newline", "self.newline")]),
    "function newline ignored inside the docstring": (inserter, [("_literal(text, indent, newline)", '_literal(text, indent, "\\n" if self.newline == "\\n" else newline)')]),
    "continuation lines not indented": (inserter, [("indent + line if", "line if")]),
    "nested insertions discarded": (inserter, [("first, *rest = updated_node.body.body", "first, *rest = original_node.body.body")]),
    "docstring appended, not prepended": (inserter, [("[node, first, *rest]", "[first, *rest, node]")]),
    "docstring above the type comment": (inserter, [("above = i\n", "above = 0\n")]),
    "docstring below every comment": (inserter, [("above = 0\n", "above = len(first.leading_lines)\n")]),
    "docstring below comments after the type comment": (inserter, [("above = i\n", "above = len(first.leading_lines)\n")]),
    "type: ignore taken for a type comment": (inserter, [(r"(?![ \t]*ignore(?![A-Za-z0-9\x80-\U0010ffff]))", "")]),
    "type comment without spaces missed": (inserter, [(r"#[ \t]*type:", r"#[ \t]+type:")]),
    "newlines translated on read": (scanner, [("    return source\n\n\ndef write_source", '    return source.replace("\\r\\n", "\\n")\n\n\ndef write_source')]),
    "coding line ignored on write": (scanner, [("data = source.encode(source_encoding(source))", 'data = source.encode("utf-8")')]),
    "coding line ignored on read": (scanner, [("data.decode(_detect_encoding(data))", 'data.decode("utf-8")')]),
    "byte order mark dropped on write": (inserter, [("return bom + new_module.code", "return new_module.code")]),
    "byte order mark kept in the prompt": (scanner, [("split_lines(source.removeprefix(BOM))", "split_lines(source)")]),
    "unencodable docstring let through": (cli, [("if not can_encode(text, encoding):", "if False:")]),
    "line numbers used with str.splitlines()": (scanner, [("lines = split_lines(source.removeprefix(BOM))", "lines = source.removeprefix(BOM).splitlines(keepends=True)")]),
    "CRLF kept in the prompt": (scanner, [('code.replace("\\r\\n", "\\n").replace("\\r", "\\n")', "code")]),
    "carriage returns kept in the answer": (generator, [('raw = raw.replace("\\r\\n", "\\n").replace("\\r", "\\n")', "raw = raw")]),
    "NUL let through": (generator, [('if "\\0" in text:', "if False:")]),
    "function slice starts one line early": (scanner, [('lines[record["lineno"] - 1 :', 'lines[max(record["lineno"] - 2, 0) :')]),
    "triple quotes and trailing backslash let through": (None, [
        (generator, "if any(quote in text for quote in _QUOTES) or text.endswith(\"\\\\\"):", "if False:"),
        (inserter, "if '\"\"\"' in text or \"'''\" in text or text.endswith(\"\\\\\"):", "if False:"),
    ]),
}


def apply_mutant(name):
    module, edits = MUTANTS[name]
    for edit in edits:
        mod, old, new = edit if module is None else (module, *edit)
        source = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
        if source.count(old) != 1:
            raise SystemExit(f"mutant {name!r}: its target code is gone from {mod.__name__}; update MUTANTS")
        # Same namespace, so functions other modules already imported see it too.
        before = dict(mod.__dict__)
        exec(compile(source.replace(old, new), mod.__file__, "exec"), mod.__dict__)
        # Names that other modules imported still point at the old objects.
        for user in (cli, generator, inserter, scanner):
            for key, value in list(vars(user).items()):
                if user is not mod and not key.startswith("__") and value is before.get(key):
                    setattr(user, key, mod.__dict__[key])


def run_mutant(name):
    apply_mutant(name)
    found = []
    texts = usable_texts(4, sweep=False) + [t for t in ["a\0b"] if generator.is_usable(t, VOID)]
    try:
        for nl in ("\n", "\r\n"):
            for chunk in chunks(texts, 200):
                found += check_texts((chunk, nl))
        for chunk in chunks(all_shapes()[::23], 48):
            found += check_shapes(chunk)
    except Exception as exc:  # a crash is also a catch, but say so
        return name, [f"crash: {type(exc).__name__}"]
    return name, sorted({rule for rule, case in found if known_as(rule, case) is None})


# --- Runner ---------------------------------------------------------------------

def known_as(rule, case):
    return next((key for key, (_, match) in KNOWN.items() if match(rule, case)), None)


def all_shapes():
    return [{**dict(zip(SHAPES, values)), **place}
            for place in PLACEMENTS for values in itertools.product(*SHAPES.values())]


def chunks(items, size):
    return [items[i : i + size] for i in range(0, len(items), size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-len", type=int, default=6, help="longest generated text to enumerate")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--mutants", action="store_true", help="check that broken variants are caught")
    args = parser.parse_args()
    start = time.time()
    print(f"checking {pathlib.Path(cli.__file__).parent} on Python {sys.version.split()[0]}")

    if args.mutants:
        # One process per mutant: a mutant rewrites the loaded module.
        with cf.ProcessPoolExecutor(args.jobs, max_tasks_per_child=1) if sys.version_info >= (3, 11) \
                else contextlib.nullcontext() as pool:
            results = pool.map(run_mutant, MUTANTS) if pool else run_isolated(args.jobs)
            missed = 0
            for name, rules in results:
                missed += not rules
                print(f"  {'caught' if rules else 'MISSED'}  {name}: {', '.join(rules) or 'no new violation'}")
        print(f"{len(MUTANTS) - missed} of {len(MUTANTS)} broken variants caught, {time.time() - start:.0f}s")
        return 1 if missed else 0

    texts, shapes = usable_texts(args.max_len), all_shapes()
    violations = []
    with cf.ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(check_texts, (c, nl)) for nl in ("\n", "\r\n") for c in chunks(texts, 200)]
        jobs += [pool.submit(check_shapes, c) for c in chunks(shapes, 48)]
        for job in cf.as_completed(jobs):
            violations += job.result()

    print(f"  {len(texts)} generated texts x 2 newline styles, {len(shapes)} files through fill --write")
    groups = {}
    for rule, case in violations:
        groups.setdefault((known_as(rule, case), rule), []).append(case)
    new = 0
    for (known, rule), cases in sorted(groups.items(), key=lambda g: (g[0][0] or "", g[0][1])):
        smallest = min(cases, key=lambda c: (len(c["text"]), repr(sorted(c.items(), key=str))))
        new += known is None
        print(f"\n{'KNOWN ' + known if known else 'NEW BREAK'}: {rule} ({len(cases)} cases)")
        print(f"  rule: {RULES[rule]}")
        if known:
            print(f"  cause: {KNOWN[known][0]}")
        print(f"  smallest case: {smallest}")
    seen = {known for known, _ in groups}
    for key in KNOWN:
        if key not in seen:
            print(f"\nNO LONGER SEEN: {key}. If it was fixed, delete it from KNOWN and SKILL.md.")
    verdict = "NEW BREAKS" if new else "only known findings" if groups else "every rule holds"
    print(f"\n{verdict}, {time.time() - start:.0f}s")
    return 1 if new else 2 if groups else 0


def run_isolated(jobs):
    """max_tasks_per_child for Python 3.10: one single-use pool per mutant."""
    with cf.ThreadPoolExecutor(jobs) as threads:
        yield from threads.map(_in_own_process, MUTANTS)


def _in_own_process(name):
    with cf.ProcessPoolExecutor(1) as pool:
        return pool.submit(run_mutant, name).result()


if __name__ == "__main__":
    sys.exit(main())
