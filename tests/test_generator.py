import ast
import functools
import hashlib
import http.server
import importlib.metadata
import pathlib
import re
import ssl
import sys
import threading

import pytest
from packaging.requirements import Requirement

from docgen.generator import Generator, is_usable, load_generator, postprocess

ARGS_RETURNS = "Sum two numbers.\n\nArgs:\n    a: First.\n\nReturns:\n    int: Sum."


def parse(source: str):
    return ast.parse(source).body[0]


def test_plain_output_is_unchanged():
    assert postprocess(ARGS_RETURNS) == ARGS_RETURNS


def test_run_on_into_new_code_is_truncated():
    raw = ARGS_RETURNS + "\n\n\ndef something_else(x):\n    return x\n"
    assert postprocess(raw) == ARGS_RETURNS


def test_run_on_into_a_decorator_or_class_is_truncated():
    assert postprocess("Summary.\n\n@property\ndef v(self): ...") == "Summary."
    assert postprocess("Summary.\n\nclass Other:\n    pass") == "Summary."
    assert postprocess("Summary.\n\nif __name__ == '__main__':\n    main()") == "Summary."


def test_repeated_prompt_is_cut():
    raw = "Summary.\n\nWrite a Google-style docstring for the following Python function."
    assert postprocess(raw) == "Summary."


def test_leading_code_fence_is_stripped_not_truncated():
    raw = "```python\n" + ARGS_RETURNS + "\n```"
    assert postprocess(raw) == ARGS_RETURNS


def test_wrapping_triple_quotes_are_removed():
    assert postprocess('"""' + ARGS_RETURNS + '"""') == ARGS_RETURNS
    assert postprocess("'''Summary.'''") == "Summary."


def test_trailing_quotes_without_an_opener_are_removed():
    assert postprocess('Summary.\n"""') == "Summary."


def test_indented_section_content_survives():
    """The stop patterns must not fire on indented lines inside a section."""
    raw = "Summary.\n\nExample:\n    def inner():\n        pass\n\nReturns:\n    int: A."
    assert "def inner():" in postprocess(raw)


def test_common_indent_is_normalized():
    raw = "Summary.\n\n    Args:\n        a: First."
    assert postprocess(raw) == "Summary.\n\nArgs:\n    a: First."


def test_whitespace_only_output_is_empty():
    assert postprocess("   \n\n  ") == ""


def test_is_usable_accepts_a_no_arg_void_summary():
    """sections_match, not is_google_style -- this is the whole point."""
    assert is_usable("Reset the counter.", parse("def reset():\n    global x\n    x = 0"))


def test_is_usable_rejects_contradictory_sections():
    fn = parse("def f(a):\n    return a")
    assert is_usable(ARGS_RETURNS, fn)
    assert not is_usable("Summary.\n\nReturns:\n    int: A.", fn)  # missing Args
    assert not is_usable("Summary.\n\nArgs:\n    a: A.", fn)  # missing Returns


def test_is_usable_rejects_a_generator_without_yields():
    fn = parse("def f(a):\n    yield a")
    assert not is_usable("Summary.\n\nArgs:\n    a: A.", fn)
    assert is_usable("Summary.\n\nArgs:\n    a: A.\n\nYields:\n    int: A.", fn)


@pytest.mark.parametrize("text", ["", 'Has """ inside', "Has ''' inside", "Trails \\"])
def test_is_usable_rejects_unquotable_text(text):
    assert not is_usable(text, parse("def f():\n    pass"))


def test_is_usable_rejects_an_invented_raises_section():
    """The real failure this caught: a hallucinated Raises: on an __init__."""
    fn = parse("class A:\n    def __init__(self):\n        self.total = 0").body[0]
    invented = "Constructor.\n\nRaises:\n    ValueError: if the total is negative."
    assert not is_usable(invented, fn)
    assert is_usable("Constructor.", fn)


def test_is_usable_allows_raises_when_the_function_raises():
    fn = parse("def f(a):\n    if a < 0:\n        raise ValueError(a)\n    return a")
    assert is_usable(
        "Check a.\n\nArgs:\n    a: A.\n\nReturns:\n    int: A.\n\nRaises:\n    ValueError: bad.",
        fn,
    )


def test_is_usable_allows_omitting_raises():
    """One-directional: documenting Raises is optional, inventing it is not."""
    fn = parse("def f(a):\n    if a < 0:\n        raise ValueError(a)\n    return a")
    assert is_usable("Check a.\n\nArgs:\n    a: A.\n\nReturns:\n    int: A.", fn)


class FakeLlama:
    """Stands in for llama_cpp.Llama: echoes the prompt back as the completion
    and records the sampling kwargs of every call.
    """

    def __init__(self, finish_reason="stop"):
        self.finish_reason = finish_reason
        self.kwargs = []

    def __call__(self, prompt, **kwargs):
        self.kwargs.append(kwargs)
        return {"choices": [{"text": prompt, "finish_reason": self.finish_reason}]}


def test_generate_batch_preserves_input_order():
    codes = ["def a():\n    pass", "def bb():\n    return 1", "def c(x):\n    return x"]
    results = Generator(FakeLlama()).generate_batch(codes)

    assert len(results) == len(codes)
    for code, result in zip(codes, results):
        assert code in result


def test_generate_batch_decodes_greedily():
    """repeat_penalty=1.0 matters: llama-cpp's default 1.1 is not greedy."""
    llm = FakeLlama()
    Generator(llm).generate_batch(["def a():\n    pass"])
    assert llm.kwargs[0]["temperature"] == 0.0
    assert llm.kwargs[0]["repeat_penalty"] == 1.0


@pytest.mark.parametrize("code, stop", [
    ("def a():\n    pass", ["Args", "Returns", "Yields", "Raises"]),
    ("def a(x):\n    return x", ["Yields", "Raises"]),
    ("def a(x):\n    yield x", ["Returns", "Raises"]),
    ("def a(x):\n    raise ValueError(x)", ["Returns", "Yields"]),
])
def test_generation_stops_at_a_section_the_function_cannot_have(code, stop):
    llm = FakeLlama()
    Generator(llm).generate_batch([code])
    assert llm.kwargs[0]["stop"] == [f"\n{name}:\n" for name in stop]


def test_generation_that_hits_the_token_cap_is_refused():
    results = Generator(FakeLlama(finish_reason="length")).generate_batch(["def a():\n    pass"])
    assert results == [""]

def test_generation_that_repeats_itself_is_stopped_and_refused():
    phrase = list(range(10))
    made = []

    def llm(prompt, stopping_criteria, **kwargs):
        for token in [90, 91, *phrase * 20]:
            made.append(token)
            if stopping_criteria(made, None):
                break
        return {"choices": [{"text": "Looks fine.", "finish_reason": "stop"}]}

    assert Generator(llm).generate_batch(["def a():\n    pass"]) == [""]
    assert made == [90, 91, *phrase * 3]


class FakeResponse:
    def __init__(self, data: bytes):
        self.data = data
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n=-1):
        chunk, self.data = self.data[:n], self.data[n:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def download(monkeypatch, tmp_path):
    from docgen import generator

    monkeypatch.setattr(generator, "CACHE_DIR", tmp_path / "cache")

    def serve(data: bytes):
        monkeypatch.setattr(generator.urllib.request, "urlopen", lambda *_, **k: FakeResponse(data))

    return generator, serve


def test_download_with_matching_checksum_is_cached(download, monkeypatch):
    generator, serve = download
    data = b"fake gguf"
    monkeypatch.setattr(generator, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    serve(data)

    path = generator.resolve_model()
    assert path.read_bytes() == data
    assert not path.with_suffix(".part").exists()


def test_download_with_bad_checksum_is_discarded(download):
    generator, serve = download
    serve(b"truncated")

    with pytest.raises(SystemExit):
        generator.resolve_model()
    assert not list((generator.CACHE_DIR).glob("*.gguf"))
    assert not list((generator.CACHE_DIR).glob("*.part"))


def test_download_network_error_is_reported(download, monkeypatch):
    import urllib.error

    generator, _ = download

    def boom(url, **_):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(generator.urllib.request, "urlopen", boom)
    with pytest.raises(SystemExit, match="--model"):
        generator.resolve_model()


def test_download_trusts_an_intermediate_whose_root_is_missing(download, monkeypatch, tmp_path):
    # The Windows store holds such a certificate for github.com's issuer.
    generator, _ = download
    data = b"fake gguf"
    (tmp_path / "model.gguf").write_bytes(data)

    tls = pathlib.Path(__file__).parent / "tls"
    monkeypatch.setenv("SSL_CERT_FILE", str(tls / "intermediate.pem"))
    monkeypatch.setenv("NO_PROXY", "localhost")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tls / "localhost.pem")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=tmp_path)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setattr(
            generator, "MODEL_URL", f"https://localhost:{server.server_port}/model.gguf"
        )
        monkeypatch.setattr(generator, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
        try:
            path = generator.resolve_model()
        finally:
            server.shutdown()

    assert path.read_bytes() == data


@pytest.mark.parametrize("newline", ["\r\n", "\r"])
def test_carriage_returns_are_normalized(newline):
    assert postprocess(ARGS_RETURNS.replace("\n", newline)) == ARGS_RETURNS


def test_nul_is_not_usable():
    assert not is_usable("Do a\0thing.", parse("def f():\n    pass\n"))


def _install_requirement():
    requirements = map(Requirement, importlib.metadata.requires("docstring-generator-cli"))
    return next(r for r in requirements if r.name == "llama-cpp-python")


def _hint_requirement(monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_cpp", None)  # makes the import fail
    with pytest.raises(SystemExit) as error:
        load_generator()
    return Requirement(re.search(r'pip install "?(llama-cpp-python[^" ]*)', str(error.value))[1])


@pytest.mark.parametrize("source", ["install", "hint"])
def test_llama_cpp_versions_that_crash_without_avx512_are_not_allowed(source, monkeypatch):
    """The Windows wheels of these versions crashed on a Ryzen 5 5600X."""
    requirement = _install_requirement() if source == "install" else _hint_requirement(monkeypatch)
    versions = ["0.3.30", "0.3.32", "0.3.33", "0.3.34", "0.3.35", "0.3.36", "0.3.38"]

    assert list(requirement.specifier.filter(versions)) == ["0.3.34", "0.3.35", "0.3.36"]
