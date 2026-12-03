"""
Tests for ahocora: both backends against a brute-force oracle.

Set AHOCORA_REQUIRE_NATIVE=1 to fail (instead of skip) when the C extension
is missing, e.g. when testing built wheels in CI.
"""

import copy
import doctest
import mmap
import os
import pathlib
import pickle
import random
import sys

import pytest

import ahocora
from ahocora import AC

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


@pytest.fixture(params=["native", "python"])
def backend(request, monkeypatch):
    if request.param == "native":
        if ahocora._NativeAC is None:
            pytest.skip("native extension not built")
    else:
        monkeypatch.setattr(ahocora, "_NativeAC", None)
    return request.param


def test_native_extension_loaded():
    if os.environ.get("AHOCORA_REQUIRE_NATIVE") == "1":
        assert ahocora._NativeAC is not None, "C extension failed to build or import"
    elif ahocora._NativeAC is None:
        pytest.skip("native extension not built")


@pytest.mark.skipif(not README.exists(), reason="README.md not available")
def test_readme_doctests(backend):
    failures, attempted = doctest.testfile(str(README), module_relative=False)
    assert attempted > 0 and failures == 0


def brute(words, text):
    out = set()
    for w in set(words):
        i = text.find(w)
        while i != -1:
            out.add((w, i))
            i = text.find(w, i + 1)
    return out


ALPHABETS = [b"ab", b"abcd", b"abcdefgh", bytes(range(256)), b"\x00\xff\x7f\x80ab",
             b"0123456789abcdefghijklmnopqrstuvwxyz"]


def random_case(rnd):
    """Words shaped to hit each native prefilter (pair, byte1-3, teddy, fat teddy,
    Wu-Manber) plus a planted-match text biased toward its start and end."""
    alpha = rnd.choice(ALPHABETS)

    def word(lo, hi):
        return bytes(rnd.choice(alpha) for _ in range(rnd.randint(lo, hi)))

    shape = rnd.choice(["pair", "byte", "teddy", "fat", "wm", "random"])
    if shape == "pair":
        words = [word(2, 40)]
    elif shape == "byte":
        k = rnd.randint(1, 3)
        firsts = rnd.sample(range(256), k)
        words = [bytes([firsts[i % k]]) + word(0, 8) for i in range(rnd.randint(k, 30))]
    elif shape == "teddy":
        d = rnd.randint(1, 3)
        words = [word(d, d + 10) for _ in range(rnd.randint(2, 16))]
    elif shape == "fat":
        d = rnd.randint(3, 4)
        words = [word(d, d + 8) for _ in range(rnd.randint(17, 40))]
    elif shape == "wm":
        d = rnd.randint(3, 5)
        words = [word(d, d + 10) for _ in range(rnd.randint(41, 300))]
    else:
        words = [word(1, 12) for _ in range(rnd.choice([1, 2, 5, 20, 100]))]

    n = rnd.choice([rnd.randint(0, 200), rnd.randint(200, 5000)])
    text = bytearray(rnd.choice(alpha) for _ in range(n))
    for _ in range(rnd.randint(0, 6)):
        w = rnd.choice(words)
        if len(w) <= len(text):
            r = rnd.random()
            pos = 0 if r < 0.2 else (len(text) - len(w) if r < 0.5 else rnd.randint(0, len(text) - len(w)))
            text[pos:pos + len(w)] = w
    return words, bytes(text)


def check(ac, words, text, view=None):
    exp = brute(words, text)
    x = text if view is None else view
    got = ac.search_all(x)
    assert set(got) == exp and len(got) == len(exp)
    assert set(ac.search(x)) == exp
    assert ac.count(x) == len(exp)
    assert ac.contains(x) == bool(exp)
    ref = ahocora._PyAC()
    ref.add_all(words)
    ref.build()
    assert ac.find_first(x) == ref.find_first(text)
    assert ac.search_non_overlapping(x) == ref.search_non_overlapping(text)


@pytest.mark.parametrize("seed", range(4))
def test_differential_bytes(backend, seed):
    rnd = random.Random(seed)
    for _ in range(150):
        words, text = random_case(rnd)
        ac = AC()
        ac.add_all(words)
        ac.build(deterministic=rnd.random() < 0.5)
        check(ac, words, text)


@pytest.mark.parametrize("seed", range(2))
def test_differential_str(backend, seed):
    rnd = random.Random(1000 + seed)
    for _ in range(150):
        words, text = random_case(rnd)
        words = [w.decode("latin1") for w in words]
        text = text.decode("latin1")
        if rnd.random() < 0.5:  # non-Latin-1 content switches the native backend to UTF-8 mode
            words.append("€" + words[0][:2])
            text += "€" + words[0][:2]
        ac = AC()
        ac.add_all(words)
        ac.build(deterministic=rnd.random() < 0.5)
        check(ac, words, text)


@pytest.mark.skipif(sys.platform == "win32", reason="needs mprotect")
def test_no_read_outside_buffer(backend):
    """Texts placed flush against PROT_NONE pages: any SIMD over-read past
    either end of the buffer crashes the test process."""
    import ctypes

    page = mmap.PAGESIZE
    ndata = 2
    region = mmap.mmap(-1, (ndata + 2) * page)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(region))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for pg in (0, ndata + 1):
        assert libc.mprotect(addr + pg * page, page, 0) == 0
    mv = memoryview(region)
    rnd = random.Random(7)
    for _ in range(200):
        words, text = random_case(rnd)
        text = text[: ndata * page]
        ac = AC()
        ac.add_all(words)
        ac.build()
        for at_end in (True, False):
            off = page + ndata * page - len(text) if at_end else page
            mv[off:off + len(text)] = text
            check(ac, words, text, view=mv[off:off + len(text)])


def test_tokens_and_types(backend):
    ac = AC()
    ac.add(("new", "york"))
    ac.add(("york",))
    ac.build()
    assert sorted(ac.search("i love new york".split())) == [(("new", "york"), 2), (("york",), 3)]

    ac = AC()
    ac.add("ab")
    ac.build()
    assert ac.search_all("x\udcffab") == [("ab", 2)]  # lone surrogate
    assert ac.search_all(b"ab") == []                  # other kind of text
    assert ac.replace("xaby", {"ab": "Z"}) == "xZy"

    ac = AC()
    ac.add(b"ab")
    ac.build()
    assert ac.search_all(bytearray(b"xab")) == [(b"ab", 1)]
    assert ac.search_all(memoryview(b"x0a0b0")[::2]) == [(b"ab", 1)]
    assert ac.replace(bytearray(b"xab"), {b"ab": b"Z"}) == bytearray(b"xZ")


def test_usage_errors(backend):
    ac = AC()
    with pytest.raises(AssertionError):
        ac.add("")
    with pytest.raises(AssertionError):
        ac.search_all("x")
    ac.add("a")
    ac.build()
    with pytest.raises(AssertionError):
        ac.add("b")
    with pytest.raises(AssertionError):
        ac.build()


def test_len_deduplicates(backend):
    ac = AC()
    for _ in range(3):
        ac.add("ab")
    assert len(ac) == 1
    ac.build()
    assert len(ac) == 1


class _Sub(AC):
    __slots__ = ("label",)


def test_pickle_and_copy(backend):
    ac = _Sub()
    ac.label = "x"
    ac.add_all(["he", "she", "hers"])
    ac.build(deterministic=True)
    expected = sorted(ac.search("ushers"))
    for clone in (pickle.loads(pickle.dumps(ac)), copy.copy(ac), copy.deepcopy(ac)):
        assert clone.label == "x"
        assert sorted(clone.search("ushers")) == expected


def test_stats(backend):
    ac = AC()
    ac.add("abc")
    ac.build()
    st = ac.stats()
    assert st["backend"] == backend
    assert st["num_words"] == 1
