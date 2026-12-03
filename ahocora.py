# -*- coding: utf-8 -*-


"""
Author: J. Melka

Aho-Corasick Efficient String Matching Automata

This implementation automatically uses the native C/SIMD backend (_ahocora)
for str and bytes inputs when compiled, and falls back to an optimized O(N)
pure-Python implementation for arbitrary sequences of hashable tokens,
surrogate-containing strings, non-contiguous/typed memoryviews, or when the
native extension is not built.
"""


from collections import deque

try:
    from _ahocora import NativeAC as _NativeAC
except ImportError:
    _NativeAC = None

_INTERNAL_ATTRS = frozenset({
    "_native", "_py", "_words", "_native_kind", "_all_bytes", "_built", "_deter",
})
_HEAD_INTERNAL_ATTRS = frozenset({"G", "O", "F", "_W", "_built", "_deter"})


class _PyAC:
    """
    Optimized pure-Python Aho-Corasick automaton.

    Uses list[dict] transitions, O(sum |w|) output suffix links (no quadratic
    set unions), and single-step dict union in deterministic mode.
    """

    def __init__(self):
        self.G = [{}]       # state -> {symbol: next_state}
        self.O = {}         # state -> list of words ending at state
        self.D = {}         # output suffix link: state -> next output state
        self.F = None       # failure links (non-deterministic mode)
        self._num_words = 0
        self._built = False
        self._deter = False

    def __len__(self):
        return self._num_words

    def add(self, word):
        if self._built:
            raise AssertionError("adding new words after building is not allowed")

        hash(word)

        G = self.G
        state = 0
        for c in word:
            d = G[state]
            nxt = d.get(c)
            if nxt is None:
                nxt = len(G)
                d[c] = nxt
                G.append({})
            state = nxt

        if state == 0:
            raise AssertionError("unable to add empty words")

        out = self.O.get(state)
        if out is None:
            self.O[state] = [word]
            self._num_words += 1
        elif word not in out:
            out.append(word)
            self._num_words += 1

    def add_all(self, words):
        for w in words:
            self.add(w)

    def build(self, deterministic=False):
        if self._built:
            raise AssertionError("already built")

        deterministic = bool(deterministic)

        G = self.G
        O = self.O
        D = {}
        F = [0] * len(G)
        out_G = list(G) if deterministic else G
        queue = deque()

        for s in G[0].values():
            queue.append(s)

        while queue:
            r = queue.popleft()
            fr = F[r]

            for a, s in G[r].items():
                queue.append(s)
                state = fr
                while state != 0 and a not in G[state]:
                    state = F[state]
                fs = G[state].get(a, 0)
                F[s] = fs
                if fs in O:
                    D[s] = fs
                elif fs in D:
                    D[s] = D[fs]

            if deterministic:
                out_G[r] = out_G[fr] | G[r]

        if deterministic:
            self.G = out_G
        else:
            self.F = F
        self.D = D
        self._built = True
        self._deter = deterministic

    def search(self, text):
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        G = self.G
        O = self.O
        D = self.D
        getD = D.get
        state = 0

        if self._deter:
            for i, c in enumerate(text, 1):
                state = G[state].get(c, 0)
                if state in O:
                    for w in O[state]:
                        yield w, i - len(w)
                d = getD(state)
                while d is not None:
                    for w in O[d]:
                        yield w, i - len(w)
                    d = getD(d)
        else:
            F = self.F
            for i, c in enumerate(text, 1):
                while state != 0 and c not in G[state]:
                    state = F[state]
                state = G[state].get(c, 0)
                if state in O:
                    for w in O[state]:
                        yield w, i - len(w)
                d = getD(state)
                while d is not None:
                    for w in O[d]:
                        yield w, i - len(w)
                    d = getD(d)

    def search_all(self, text):
        return list(self.search(text))

    def count(self, text):
        return sum(1 for _ in self.search(text))

    def contains(self, text):
        for _ in self.search(text):
            return True
        return False

    def find_first(self, text):
        for m in self.search(text):
            return m
        return None

    def search_non_overlapping(self, text):
        matches = list(self.search(text))
        matches.sort(key=lambda m: (m[1], -len(m[0])))
        out = []
        last_end = 0
        for w, start in matches:
            if start >= last_end:
                out.append((w, start))
                last_end = start + len(w)
        return out


class AC:
    """
    Aho-Corasick Efficient String Matching Automata.
    """

    def __init__(self):
        """
        Init the automata.
        """
        self._init_state()

    def _init_state(self):
        self._native = _NativeAC() if _NativeAC is not None else None
        self._py = None if self._native is not None else _PyAC()
        self._words = []
        self._native_kind = None
        self._all_bytes = True
        self._built = False
        self._deter = False

    def __len__(self):
        if self._native is not None:
            return len(self._native)
        return len(self._py)

    def __getstate__(self):
        extra = {k: v for k, v in self.__dict__.items() if k not in _INTERNAL_ATTRS}
        slot_state = {}
        for cls in type(self).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for name in slots:
                if name in ("__dict__", "__weakref__"):
                    continue
                if name.startswith("__") and not name.endswith("__"):
                    name = f"_{cls.__name__.lstrip('_')}{name}"
                if hasattr(self, name):
                    slot_state[name] = getattr(self, name)
        return {
            "__ahocora_v2__": (list(self._words), self._built, self._deter),
            "extra": extra,
            "slots": slot_state,
        }

    def __setstate__(self, state):
        self._init_state()
        slot_state = None
        if isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], (dict, type(None))):
            # Legacy HEAD pickle with subclass __slots__: (dict_state, slot_state)
            state, slot_state = state

        if isinstance(state, dict) and "__ahocora_v2__" in state:
            words, built, deter = state["__ahocora_v2__"]
            extra = state.get("extra")
            if extra:
                self.__dict__.update(extra)
            slots = state.get("slots")
            if slots:
                for k, v in slots.items():
                    setattr(self, k, v)
            for w in words:
                AC.add(self, w)
            if built:
                AC.build(self, deterministic=deter)
            return

        if isinstance(state, dict) or slot_state is not None:
            if isinstance(state, dict):
                extra = {k: v for k, v in state.items() if k not in _HEAD_INTERNAL_ATTRS}
                if extra:
                    self.__dict__.update(extra)
                seen = set()
                outputs = state.get("O", {})
                if isinstance(outputs, dict):
                    for out_set in outputs.values():
                        for w in out_set:
                            if w not in seen:
                                seen.add(w)
                                AC.add(self, w)
                if state.get("_built"):
                    AC.build(self, deterministic=bool(state.get("_deter")))
            if isinstance(slot_state, dict):
                for k, v in slot_state.items():
                    setattr(self, k, v)
            return

        raise TypeError("unsupported state format for AC")

    def _ensure_py_built(self):
        if self._py is None:
            py = _PyAC()
            for w in self._words:
                py.add(w)
            py.build(deterministic=self._deter)
            self._py = py
        return self._py

    @staticmethod
    def _is_plain_str(obj):
        return type(obj) is str or (isinstance(obj, str) and type(obj).__iter__ is str.__iter__)

    @staticmethod
    def _is_plain_bytes(obj):
        return type(obj) is bytes or (isinstance(obj, bytes) and type(obj).__iter__ is bytes.__iter__)

    @staticmethod
    def _is_native_bytes_view(text):
        if type(text) is bytes or (isinstance(text, bytes) and type(text).__iter__ is bytes.__iter__):
            return True
        if type(text) is bytearray or (isinstance(text, bytearray) and type(text).__iter__ is bytearray.__iter__):
            return True
        if isinstance(text, memoryview):
            return text.ndim == 1 and text.c_contiguous and text.format in ("B", "b", "c")
        return False

    def _is_disjoint_text_type(self, text):
        # Exact built-in types only: str automaton vs bytes/bytearray/memoryview (or vice versa)
        if self._native is None or self._native_kind is None:
            return False
        t = type(text)
        if self._native_kind is str and t in (bytes, bytearray, memoryview):
            return True
        if self._native_kind is bytes and t is str:
            return True
        return False

    def _normalize_text_for_py(self, text):
        if (isinstance(text, memoryview) and self._all_bytes and self._words
                and text.ndim == 1 and text.format in ("b", "c")):
            return text.cast("B") if text.c_contiguous else text.tobytes()
        return text

    def _can_use_native_text(self, text):
        if self._native is None:
            return False
        if self._native_kind is None:
            return self._is_plain_str(text) or self._is_native_bytes_view(text)
        if self._native_kind is str:
            return self._is_plain_str(text)
        return self._is_native_bytes_view(text)

    def add(self, word):
        """
        Adding a new word to the automata.

        This must be done before building the automata.
        """
        if self._built:
            raise AssertionError("adding new words after building is not allowed")

        hash(word)
        if isinstance(word, (str, bytes)):
            if len(word) == 0:
                raise AssertionError("unable to add empty words")
        elif hasattr(word, "__len__") and len(word) == 0:
            raise AssertionError("unable to add empty words")

        if self._native is not None:
            if self._is_plain_str(word):
                kind = str
            elif self._is_plain_bytes(word):
                kind = bytes
            else:
                kind = None

            if kind is not None and (self._native_kind is None or kind is self._native_kind):
                try:
                    prev_len = len(self._native)
                    self._native.add(word)
                    self._native_kind = kind
                    if kind is not bytes:
                        self._all_bytes = False
                    if len(self._native) > prev_len:
                        self._words.append(word)
                    return
                except UnicodeEncodeError:
                    pass

            py = _PyAC()
            for w in self._words:
                py.add(w)
            prev_len = len(py)
            py.add(word)
            self._native = None
            self._py = py
            if not isinstance(word, bytes):
                self._all_bytes = False
            if len(py) > prev_len:
                self._words.append(word)
            return

        prev_len = len(self._py)
        self._py.add(word)
        if not isinstance(word, bytes):
            self._all_bytes = False
        if len(self._py) > prev_len:
            self._words.append(word)

    def add_all(self, words):
        """
        Add all words from an iterable before building.
        """
        if self._built:
            raise AssertionError("adding new words after building is not allowed")
        for w in words:
            self.add(w)

    def build(self, deterministic=False):
        """
        Finish the automata building.

        This method must be called once before searching.

        The deterministic argument controls if failures states
        will be used in later searching (uses less memory)
        or transitions will be added to make the automata
        deterministic (may be more efficient, but can greatly
        increase the memory usage).
        Default value (False) is safe for normal usage.
        """
        if self._built:
            raise AssertionError("already built")

        deterministic = bool(deterministic)

        if self._native is not None:
            self._native.build(deterministic=deterministic)
        else:
            self._py.build(deterministic=deterministic)

        self._built = True
        self._deter = deterministic

    def search(self, text):
        """
        Search for words into the text or iterable.

        This generator yields (word, index) pairs.
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        if self._is_disjoint_text_type(text):
            return

        if self._can_use_native_text(text):
            try:
                it = self._native.search(text)
            except UnicodeEncodeError:
                pass
            else:
                yield from it
                return
        yield from self._ensure_py_built().search(self._normalize_text_for_py(text))

    def search_all(self, text):
        """
        Return a list of all (word, index) matches (including overlaps).
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        if self._is_disjoint_text_type(text):
            return []

        if self._can_use_native_text(text):
            try:
                return self._native.search_all(text)
            except UnicodeEncodeError:
                pass
        return self._ensure_py_built().search_all(self._normalize_text_for_py(text))

    def search_non_overlapping(self, text):
        """
        Return a list of non-overlapping leftmost-longest (word, index) matches.
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        if self._is_disjoint_text_type(text):
            return []

        if self._can_use_native_text(text):
            try:
                return self._native.search_non_overlapping(text)
            except UnicodeEncodeError:
                pass
        return self._ensure_py_built().search_non_overlapping(self._normalize_text_for_py(text))

    def count(self, text):
        """
        Count total matches (including overlaps) without allocating match tuples.
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        if self._is_disjoint_text_type(text):
            return 0

        if self._can_use_native_text(text):
            try:
                return self._native.count(text)
            except UnicodeEncodeError:
                pass
        return self._ensure_py_built().count(self._normalize_text_for_py(text))

    def contains(self, text):
        """
        Return True if any added word occurs in text (short-circuits on first match).
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        if self._is_disjoint_text_type(text):
            return False

        if self._can_use_native_text(text):
            try:
                return self._native.contains(text)
            except UnicodeEncodeError:
                pass
        return self._ensure_py_built().contains(self._normalize_text_for_py(text))

    def find_first(self, text):
        """
        Return the first (word, index) match, or None if no word occurs in text.
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        if self._is_disjoint_text_type(text):
            return None

        if self._can_use_native_text(text):
            try:
                return self._native.find_first(text)
            except UnicodeEncodeError:
                pass
        return self._ensure_py_built().find_first(self._normalize_text_for_py(text))

    def replace(self, text, repl):
        """
        Single-pass multi-pattern replacement (leftmost-longest non-overlapping).

        `repl` may be a mapping `{word: replacement}` or a callable `fn(word)`.
        Supports `str`, `bytes`, `bytearray`, `memoryview`, `list`, `tuple`,
        and arbitrary single-use iterables. For token sequences, a `list` or
        `tuple` replacement expands into multiple tokens while any other value
        (including `str`) is inserted as a single token.
        """
        if not self._built:
            raise AssertionError("you need to build the automata before searching")

        is_callable = callable(repl)

        if isinstance(text, str):
            matches = self.search_non_overlapping(text)
            if not matches:
                return text
            parts = []
            pos = 0
            for word, start in matches:
                if start > pos:
                    parts.append(text[pos:start])
                parts.append(repl(word) if is_callable else repl[word])
                pos = start + len(word)
            if pos < len(text):
                parts.append(text[pos:])
            return "".join(parts)

        is_byte_view = (
            isinstance(text, (bytes, bytearray))
            or (isinstance(text, memoryview) and text.ndim == 1 and text.format in ("B", "b", "c"))
        )
        if is_byte_view:
            matches = self.search_non_overlapping(text)
            raw = text.tobytes() if isinstance(text, memoryview) else text
            if not matches:
                return bytearray(raw) if isinstance(text, bytearray) else bytes(raw)
            parts = []
            pos = 0
            for word, start in matches:
                if start > pos:
                    parts.append(raw[pos:start])
                parts.append(repl(word) if is_callable else repl[word])
                pos = start + len(word)
            if pos < len(raw):
                parts.append(raw[pos:])
            joined = b"".join(parts)
            return bytearray(joined) if isinstance(text, bytearray) else joined

        # Sequence, typed memoryview (e.g. array('i')), or single-use iterator of tokens
        is_tuple = isinstance(text, tuple)
        seq = list(text)
        matches = self.search_non_overlapping(seq)
        if not matches:
            return tuple(seq) if is_tuple else seq
        out = []
        pos = 0
        for word, start in matches:
            if start > pos:
                out.extend(seq[pos:start])
            val = repl(word) if is_callable else repl[word]
            if isinstance(val, (list, tuple)):
                out.extend(val)
            else:
                out.append(val)
            pos = start + len(word)
        if pos < len(seq):
            out.extend(seq[pos:])
        return tuple(out) if is_tuple else out

    def stats(self):
        """
        Return diagnostic statistics about the compiled automaton.
        """
        if not self._built:
            raise AssertionError("you need to build the automata before inspecting stats")

        if self._native is not None:
            eng, pf, nwords, nstates, ncls = self._native._info()
            return {
                "backend": "native",
                "engine": eng,
                "prefilter": pf,
                "num_words": nwords,
                "num_states": nstates,
                "num_classes": ncls,
                "deterministic": self._deter,
            }
        return {
            "backend": "python",
            "engine": "py_dfa" if self._deter else "py_nfa",
            "prefilter": "none",
            "num_words": len(self._py),
            "num_states": len(self._py.G),
            "num_classes": None,
            "deterministic": self._deter,
        }
