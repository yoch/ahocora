# ahocora

[![CI](https://github.com/yoch/ahocora/actions/workflows/wheels.yml/badge.svg)](https://github.com/yoch/ahocora/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/ahocora.svg)](https://pypi.org/project/ahocora/)

Find many words in a text in a single pass. `ahocora` is an
[Aho-Corasick](https://en.wikipedia.org/wiki/Aho%E2%80%93Corasick_algorithm)
automaton for Python: add your words once, then search any number of texts in
time linear in their length, however many words you have.

- **Fast**: a C extension with SIMD acceleration (AVX2, AVX-512) does the work
  when it is available.
- **Portable**: everything also works in pure Python, with identical results.
  The pure-Python engine is a single file with no dependencies.
- **Complete**: every match is reported, overlapping ones included, along with
  its position.
- **Flexible**: searches `str`, `bytes`, or sequences of tokens such as lists of
  words.

## Install

```bash
pip install ahocora
```

Wheels with the C extension are available for CPython 3.9 and later on Linux,
macOS and Windows (x86-64 and ARM64). Elsewhere, pip builds the extension from
source; without a C compiler, the install still succeeds and uses pure Python.

## Quick start

```python
>>> from ahocora import AC
>>> ac = AC()
>>> ac.add_all(['he', 'she', 'his', 'hers'])
>>> ac.build()
>>> sorted(ac.search('ushers'))
[('he', 2), ('hers', 2), ('she', 1)]

```

Each match is a `(word, index)` pair, where `index` is the position of the
word's first character in the text. Words must all be added before `build()`;
after that, the automaton can search as many texts as you like.

## Searching

```python
>>> text = 'ushers and his sheep'

```

Get every match, or stop at the first one:

```python
>>> sorted(ac.search_all(text))
[('he', 2), ('he', 16), ('hers', 2), ('his', 11), ('she', 1), ('she', 15)]
>>> ac.find_first(text)
('she', 1)

```

Count matches, or just check whether there is one, without building a list:

```python
>>> ac.count(text)
6
>>> ac.contains(text), ac.contains('no match')
(True, False)

```

Keep only non-overlapping matches, preferring the leftmost and then the
longest:

```python
>>> ac.search_non_overlapping(text)
[('she', 1), ('his', 11), ('she', 15)]

```

Replace those matches, with a mapping or a function:

```python
>>> ac.replace(text, {'she': 'SHE', 'he': 'HE', 'his': 'HIS', 'hers': 'HERS'})
'uSHErs and HIS SHEep'
>>> ac.replace(text, str.upper)
'uSHErs and HIS SHEep'

```

`search()` is a generator, handy for large texts. It yields each match as soon
as its last character is read, so matches come in order of their end
position; matches that end at the same position come in no particular order.

## Bytes and tokens

Words and texts can be `bytes`:

```python
>>> ac = AC()
>>> ac.add_all([b'GET ', b'POST '])
>>> ac.build()
>>> ac.search_all(b'POST /a HTTP/1.1\r\nGET /b')
[(b'POST ', 0), (b'GET ', 18)]

```

They can also be sequences of tokens. Words must be hashable, so use tuples:

```python
>>> ac = AC()
>>> ac.add(('new', 'york'))
>>> ac.add(('york',))
>>> ac.build()
>>> sorted(ac.search('i love new york city'.split()))
[(('new', 'york'), 2), (('york',), 3)]

```

## API

| Method | Returns |
|---|---|
| `AC()` | An empty automaton. |
| `add(word)` | Adds a non-empty word. Adding the same word twice has no effect. |
| `add_all(words)` | Adds every word of an iterable. |
| `build(deterministic=False)` | Finishes the automaton. Call it once, after adding the words. |
| `search(text)` | A generator of `(word, index)` matches, overlaps included. |
| `search_all(text)` | The same matches, as a list. |
| `find_first(text)` | The match that ends first, or `None`. |
| `count(text)` | The number of matches. |
| `contains(text)` | `True` if any word occurs in `text`. |
| `search_non_overlapping(text)` | A list of non-overlapping matches, leftmost then longest. |
| `replace(text, repl)` | `text` with those matches replaced, using a mapping `{word: replacement}` or a function `repl(word)`. |
| `len(ac)` | The number of distinct words. |
| `stats()` | A dict describing the automaton: backend, engine, prefilter, sizes. |

`AC` objects can be pickled and copied.

Misuse raises `AssertionError`, even under `python -O`: adding a word after
`build()`, adding an empty word, calling `build()` twice, or searching before
`build()`.

**`deterministic=True`** precomputes every transition. In pure Python this
makes searches faster at the cost of memory. The C extension already uses a
precomputed table when it fits in 32 MiB; with this option it allows up to
512 MiB, and raises `MemoryError` beyond that.

## How it works

The C extension handles the common case: all words are `str`, or all are
`bytes`, and the text is a `str`, `bytes`, `bytearray` or contiguous byte
`memoryview`. Anything else goes through the pure-Python engine, with the same
results: token sequences, mixed word types, strings with unpaired surrogates,
strided or typed memoryviews. `stats()['backend']` says which engine an
automaton uses.

```python
>>> ac.stats()['backend']
'python'

```

On x86-64, the extension picks the best SIMD instructions available when it is
imported (AVX-512 VBMI, AVX-512BW or AVX2). It uses them to skip quickly over
parts of the text where no word can start. On other CPUs it uses `memchr` and
Wu-Manber skip tables instead.

**Complexity.** A search takes time linear in the length of the text plus the
number of matches. Building takes time and memory linear in the total length
of the words, except with `deterministic=True` or the C extension's
precomputed table, whose size is the number of states times the number of
distinct characters used by the words.

## Limitations

- Words should be `str`, `bytes`, or tuples of hashable tokens. Objects whose
  `__hash__`, `__eq__` or `__iter__` have side effects are not supported: for
  example, words that modify the automaton while being added, or iterators
  that can only be read once.
- A `memoryview` of format `'b'` or `'c'` is read as unsigned bytes only if all
  the words are `bytes`. Otherwise its elements are matched as they are.

## Development

```bash
pip install -e . pytest        # builds the C extension in place
python -m pytest               # tests both engines against a brute-force search
python -m doctest README.md    # checks the examples in this file
```

The tests run on both engines. They also place texts right next to
inaccessible memory pages, so that any SIMD read past the end of a buffer
crashes the test. Set `AHOCORA_REQUIRE_NATIVE=1` to make the tests fail if the
C extension is missing.

**Releasing.** CI builds and tests the wheels and the source distribution on
every push. To publish a version, update `version` in `pyproject.toml`, then
push a matching tag; CI uploads it to PyPI.

```bash
git tag vX.Y.Z && git push origin vX.Y.Z
```

## See also

[pyahocorasick](https://github.com/WojciechMula/pyahocorasick) is another
Aho-Corasick library for Python, written mainly in C.

The first version of `ahocora` was inspired by
[this article](https://medium.com/100-days-of-algorithms/day-34-aho-corasick-4b9f439d4712)
from the *100 days of algorithms* series.

## License

[GPL-3.0](LICENSE)
