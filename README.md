# ahocora

[![CI](https://github.com/yoch/ahocora/actions/workflows/wheels.yml/badge.svg)](https://github.com/yoch/ahocora/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/ahocora.svg)](https://pypi.org/project/ahocora/)

A fast **Aho-Corasick** implementation for multi-pattern string matching in
Python, with an optional native C/SIMD backend (`_ahocora.c`) and an optimized
pure-Python fallback (`ahocora.py`).

- Works out of the box as a single pure-Python file (`ahocora.py`, standard
  library only), or with a compiled C extension (`_ahocora`) that picks the
  fastest code path for the CPU at runtime: AVX-512 (VBMI/BW) or AVX2 SIMD
  prefilters, Wu-Manber skip tables, and a flat cache-friendly DFA.
- Reports all matches, including overlapping ones, as `(word, start_index)` pairs.
- Works on `str`, `bytes`/`bytearray`/`memoryview`, or any sequence of hashable
  symbols (for example lists of tokens).
- Two build modes: compact failure-link / L1-compressed mode (default) or
  explicitly deterministic (`deterministic=True`).

## Install

```bash
pip install ahocora
```

Pre-built wheels with the native extension are published for CPython 3.9+ on
Linux (x86-64, ARM64; glibc and musl), macOS (Intel, Apple Silicon) and
Windows (x86-64, ARM64). On other platforms pip builds from source, and if no
C compiler is available the install still succeeds with the pure-Python
backend only.

You can also copy `ahocora.py` into your project (Python 3.9+, no
dependencies) to use the pure-Python backend alone.

## Usage

```python
>>> from ahocora import AC
>>> ac = AC()
>>> for word in ['he', 'she', 'his', 'hers']:
...     ac.add(word)
>>> ac.build()
>>> sorted(ac.search('ushers'))
[('he', 2), ('hers', 2), ('she', 1)]

```

`search()` is a generator. It yields each match when its last character is
read, so matches come in order of their end position. Matches that end at
the same position come in no particular order.

Words and texts can be sequences of tokens instead of characters. Words
must be hashable, so use tuples:

```python
>>> ac = AC()
>>> ac.add(('new', 'york'))
>>> ac.add(('york',))
>>> ac.build()
>>> sorted(ac.search('i love new york city'.split()))
[(('new', 'york'), 2), (('york',), 3)]

```

### API

- `AC()` creates an empty automaton.
- `add(word)` adds a non-empty, hashable word. All words must be added before `build()`.
- `add_all(words)` adds all words from an iterable before `build()`.
- `build(deterministic=False)` finishes the automaton. Call it once, before
  searching. With `deterministic=True`, transitions are materialized for all
  states (raises `MemoryError` if the native DFA exceeds 512 MiB).
- `search(text)` is a generator yielding `(word, index)` pairs, where `index`
  is the position of the word's first character in `text`.
- `search_all(text)` returns a `list` of all `(word, index)` matches.
- `search_non_overlapping(text)` returns a `list` of non-overlapping
  leftmost-longest `(word, index)` matches.
- `count(text)` returns the total number of matches (including overlaps)
  without allocating match tuples.
- `contains(text)` returns `True` if any word occurs in `text` (short-circuits
  on the first match).
- `find_first(text)` returns the first `(word, index)` match, or `None`.
- `replace(text, repl)` performs single-pass leftmost-longest non-overlapping
  replacement using a mapping `{word: replacement}` or a callable `fn(word)`.
- `len(ac)` returns the number of unique words added.
- `stats()` returns a dictionary describing the active backend, engine,
  prefilter, word count, state count, and alphabet class count.

### Backends

`AC` uses the native backend when the `_ahocora` extension is available and
the words are all `str` or all `bytes`; the text can then be a `str`, `bytes`,
`bytearray` or a 1-D contiguous byte `memoryview`. Everything else (token
sequences, mixed word types, strings with lone surrogates, strided or typed
memoryviews) goes through the pure-Python engine, with identical results.
`stats()` tells you which one is used:

```python
>>> ac = AC()
>>> ac.add_all(['he', 'she', 'his', 'hers'])
>>> ac.build()
>>> ac.stats()['backend'] in ('native', 'python')
True

```

The SIMD level is detected once, when the module is imported: AVX-512 VBMI,
then AVX-512BW, then AVX2 on x86-64; other CPUs use the scalar engine with
`memchr` and Wu-Manber prefilters.

Wrong usage (adding a word after `build()`, adding an empty word, double
`build()`, searching before `build()`) raises `AssertionError` consistently,
including under `python -O`.

**Contract**: words should be `str`, `bytes`, or tuples of hashable tokens.
Side effects or non-standard behavior in `__hash__`, `__eq__`, or `__iter__`
(such as mutating the automaton during `add()`, non-deterministic equality, or
single-use iterators as words) are not supported. A `memoryview` with format
`'b'` or `'c'` is normalized to unsigned bytes only when all words in the
automaton are `bytes`; otherwise its raw typed elements are matched.

## Complexity

- **Build**: In pure-Python default mode (`deterministic=False`), building runs
  in time and memory linear in the total length of the words, $O(\sum |w|)$
  (using output suffix links instead of quadratic output-set unions). In the
  native backend, a temporary trie buffer sized to $O(\sum |w|)$ is allocated
  during `build()` (which can transiently exceed the final DFA size when many
  patterns share prefixes, e.g. $O(k \cdot 2^k)$ for all binary strings of
  length $k$), followed by either a flat DFA in
  $O(\text{states} \times \text{alphabet\_classes})$ (used automatically up to
  32 MiB when `deterministic=False`, or up to 512 MiB when `deterministic=True`)
  or a compact CSR NFA.
- **Search**: Linear in the length of the text plus the number of matches, with
  SIMD (AVX-512 VBMI/BW, AVX2) and Wu-Manber skip-ahead prefilters accelerating
  sparse searches in the native backend.

## Related

[pyahocorasick](https://github.com/WojciechMula/pyahocorasick) is an
Aho-Corasick library for Python built mainly as a C extension. `ahocora`
combines a short, readable pure-Python implementation with an optional
high-throughput C/SIMD backend.

The original implementation was inspired by
[this article](https://medium.com/100-days-of-algorithms/day-34-aho-corasick-4b9f439d4712)
from the *100 days of algorithms* series.

## Development

```bash
pip install -e . pytest        # builds the extension in place
python -m pytest               # both backends, against a brute-force oracle
python -m doctest README.md    # the examples above
```

The test suite runs every check on the native and the pure-Python backend,
including texts placed against inaccessible memory pages to catch SIMD reads
past the end of a buffer. Set `AHOCORA_REQUIRE_NATIVE=1` to make it fail when
the extension did not build.

### Releasing

CI builds and tests the wheels and the sdist on every push and pull request
(`.github/workflows/wheels.yml`). To publish, bump `version` in
`pyproject.toml`, then push a matching tag:

```bash
git tag v0.2.0 && git push origin v0.2.0
```

The tagged build is uploaded to PyPI through Trusted Publishing.

## License

[GPL-3.0](LICENSE).
