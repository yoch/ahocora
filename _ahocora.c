/*
 * _ahocora.c — Maximum-performance native C11/SIMD engine for ahocora.
 *
 * Techniques inspired by Hyperscan (Teddy, Fat Teddy, Harry/VPERMB),
 * BurntSushi aho-corasick, and cache-aware Wu-Manber:
 *  - Zero-copy input: PEP 393 PyUnicode_1BYTE_DATA (ASCII/Latin-1),
 *    cached UTF-8 + SWAR popcnt char-offset conversion, and contiguous
 *    1D byte buffer protocol.
 *  - Alphabet compression (byte equivalence classes) + state reordering
 *    (matching states grouped at the end -> single comparison `state >= thresh`).
 *  - Pre-multiplied state offsets in uint16_t (L1-resident) or uint32_t Flat DFA,
 *    with automatic compact CSR NFA fallback for huge non-deterministic automata.
 *  - O(sum |w|) build time & memory via output suffix links + BFS memcpy DFA fill.
 *  - Precomputed `out_count[state_id]` + dedicated zero-exit `count()` fast loops.
 *  - Multi-tier automatic skip-ahead prefilters (portable runtime CPU dispatch):
 *      1. AVX-512 / AVX2 first+last byte SIMD (1 pattern, >= 2B)
 *      2. AVX-512 / AVX2 1..3-byte SIMD (<= 3 distinct start bytes)
 *      3. AVX-512 VBMI `VPERMB` ("Harry" 64-entry LUT) Slim & Fat Teddy (64 B/iter)
 *      4. AVX-512BW / AVX2 `VPSHUFB` Slim & Fat Teddy fallback
 *      5. 8-way ILP 4-byte Wu-Manber (32 KB..1 MB) + Bloom-first 16 KB L1 filter
 *      6. 3-byte Wu-Manber (64 KB, min_len == 3)
 *      7. 4x-unrolled L1-resident Flat DFA
 *  - Full cyclic GC support (Py_TPFLAGS_HAVE_GC), immediate Py_buffer release on
 *    iterator exhaustion, overflow-checked allocations, and MSVC/ARM64 portability.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AHOCORA_X86_SIMD 1
#else
#define AHOCORA_X86_SIMD 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LIKELY(x)   __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define LIKELY(x)   (x)
#define UNLIKELY(x) (x)
#endif

/* ---- Portable popcount64 ---- */
static inline int popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

/* ---- Safe overflow-checked size arithmetic ---- */
static inline int safe_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

/* ---- Runtime SIMD capability flags ---- */
static int g_has_avx2 = 0;
static int g_has_avx512bw = 0;
static int g_has_avx512vbmi = 0;

static void detect_cpu_features(void) {
#if AHOCORA_X86_SIMD
    __builtin_cpu_init();
    g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#if (defined(__GNUC__) && (__GNUC__ >= 7)) || defined(__clang__)
    g_has_avx512bw = (__builtin_cpu_supports("avx512bw") &&
                      __builtin_cpu_supports("avx512vl")) ? 1 : 0;
#endif
#if (defined(__GNUC__) && (__GNUC__ >= 8)) || defined(__clang__)
    g_has_avx512vbmi = (g_has_avx512bw &&
                        __builtin_cpu_supports("avx512vbmi")) ? 1 : 0;
#endif
#endif
}

/* ---- Input modes ---- */
enum {
    MODE_UNSET     = 0,
    MODE_STR_ASCII = 1,
    MODE_STR_UTF8  = 2,
    MODE_BYTES     = 3
};

/* ---- Prefilter types ---- */
enum {
    PF_NONE      = 0,
    PF_PAIR      = 1,
    PF_BYTE1     = 2,
    PF_BYTE2     = 3,
    PF_BYTE3     = 4,
    PF_TEDDY1    = 5,
    PF_TEDDY2    = 6,
    PF_TEDDY3    = 7,
    PF_FATTEDDY3 = 8,
    PF_FATTEDDY4 = 9,
    PF_WUMANBER3 = 10,
    PF_WUMANBER4 = 11
};

/* ---- Automaton engine types ---- */
enum {
    ENG_DFA16 = 0,
    ENG_DFA32 = 1,
    ENG_NFA   = 2
};

/* Wu-Manber 3-byte table */
#define WM3_BITS  16u
#define WM3_SIZE  (1u << WM3_BITS)
#define WM3_MASK  (WM3_SIZE - 1u)

/* L1-resident 16 KB prefix bloom filter (131,072 bits) */
#define BLOOM_BITS  17u
#define BLOOM_WORDS (1u << (BLOOM_BITS - 6u)) /* 2048 uint64_t = 16 KB */

/* Maximum trie states/edges (fits strictly below UINT32_MAX sentinel) */
#define MAX_TRIE_NODES ((uint64_t)UINT32_MAX - 2ULL)

/* Compact NFA edge */
typedef struct {
    uint8_t  cls;
    uint32_t next;
} NFAEdge;

typedef struct {
    PyObject_HEAD
    /* Registered patterns */
    PyObject   **words;
    uint32_t    *word_byte_lens;
    Py_ssize_t  *word_char_lens;
    uint32_t     num_words;
    uint32_t     unique_words;
    uint32_t     words_cap;
    PyObject    *seen_set;          /* dedup set during add(), cleared at build() */
    int          mode;
    int          built;
    int          busy;
    int          deterministic;
    uint32_t     min_byte_len;

    /* Alphabet compression */
    uint8_t      byte_class[256];
    uint32_t     num_classes;

    /* States & output suffix links */
    uint32_t     num_states;
    uint32_t     match_start;
    uint32_t     match_thresh;
    int32_t     *out_pat;
    uint32_t    *out_link;
    uint32_t    *out_count;

    /* Engine data */
    int          engine;
    uint16_t    *dfa16;
    uint32_t    *dfa32;

    /* Compact NFA fallback */
    uint32_t    *nfa_fail;
    uint32_t    *nfa_edge_off;
    NFAEdge     *nfa_edges;

    /* Prefilter data */
    int          pf_type;
    uint8_t      pf_bytes[3];
    uint32_t     pf_pair_off;

    /* Slim Teddy (8 buckets, 16B/depth for VPSHUFB) */
    uint8_t      teddy_lo[3][16];
    uint8_t      teddy_hi[3][16];

    /* Fat Teddy (16 buckets for VPSHUFB) */
    uint8_t      fteddy_lo512[4][64];
    uint8_t      fteddy_hi512[4][64];
    uint8_t      fteddy_lo256[4][32];
    uint8_t      fteddy_hi256[4][32];

    /* Harry / VPERMB 64-byte direct LUTs (when byte span <= 64) */
    int          has_vpermb_lut;
    uint8_t      vpermb_min[4];
    uint8_t      vpermb_lut0[4][64];
    uint8_t      vpermb_lut1[4][64];

    /* Wu-Manber shift table + 16 KB L1 prefix bloom */
    uint8_t     *wm_shift;
    uint32_t     wm_m;
    uint32_t     wm_rshift;
    uint64_t    *wm_bloom;
} NativeACObject;

typedef struct {
    PyObject_HEAD
    NativeACObject *ac;
    PyObject       *text_obj;
    Py_buffer       view;
    int             has_view;
    const uint8_t  *buf;
    size_t          len;
    int             is_utf8;
    int             exhausted;
    size_t          pos;
    uint32_t        state;
    uint32_t        pending_out;
    size_t          last_byte_pos;
    Py_ssize_t      last_char_pos;
} SearchIterObject;

static PyTypeObject SearchIterType;

/* ---- Fast SWAR UTF-8 character counter ---- */
static inline Py_ssize_t count_utf8_chars(const uint8_t *p, size_t n) {
    Py_ssize_t count = 0;
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        uint64_t cont = (w & 0x8080808080808080ULL) & (~w << 1);
        count += 8 - popcount64(cont);
        i += 8;
    }
    while (i < n) {
        count += ((p[i] & 0xC0) != 0x80);
        i++;
    }
    return count;
}

/* ---- Wu-Manber hash functions ---- */
static inline uint32_t wm_hash3(const uint8_t *p) {
    return ((uint32_t)p[0] ^ ((uint32_t)p[1] << 5) ^ ((uint32_t)p[2] << 10)) & WM3_MASK;
}

static inline uint32_t wm_hash4(const uint8_t *p, uint32_t rshift) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 0x9E3779B1u) >> rshift;
}

static inline uint32_t bloom_hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 0x85EBCA6Bu) >> (32u - BLOOM_BITS);
}

static inline int bloom_test4(const uint64_t *bloom, const uint8_t *p) {
    uint32_t h = bloom_hash4(p);
    return (int)((bloom[h >> 6] >> (h & 63u)) & 1ULL);
}

/* =========================================================================
 * SIMD Prefilters (AVX-512 VBMI VPERMB, AVX-512BW, AVX2, 8-way ILP WM4)
 * ========================================================================= */

#if AHOCORA_X86_SIMD

__attribute__((target("avx512bw,avx512vl,avx512vbmi")))
static size_t pf_teddy3_vpermb(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i lut0 = _mm512_loadu_si512((const void *)ac->vpermb_lut0[0]);
    __m512i lut1 = _mm512_loadu_si512((const void *)ac->vpermb_lut0[1]);
    __m512i lut2 = _mm512_loadu_si512((const void *)ac->vpermb_lut0[2]);
    __m512i min0 = _mm512_set1_epi8((char)ac->vpermb_min[0]);
    __m512i min1 = _mm512_set1_epi8((char)ac->vpermb_min[1]);
    __m512i min2 = _mm512_set1_epi8((char)ac->vpermb_min[2]);
    __m512i c64  = _mm512_set1_epi8(64);
    while (pos + 66 <= len) {
        __m512i o0 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos)),     min0);
        __m512i o1 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 1)), min1);
        __m512i o2 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 2)), min2);
        __mmask64 in = _mm512_cmplt_epu8_mask(o0, c64) &
                       _mm512_cmplt_epu8_mask(o1, c64) &
                       _mm512_cmplt_epu8_mask(o2, c64);
        if (LIKELY(in != 0)) {
            __m512i r0 = _mm512_permutexvar_epi8(o0, lut0);
            __m512i r1 = _mm512_permutexvar_epi8(o1, lut1);
            __m512i r2 = _mm512_permutexvar_epi8(o2, lut2);
            __m512i cand = _mm512_and_si512(_mm512_and_si512(r0, r1), r2);
            uint64_t m = _mm512_mask_test_epi8_mask(in, cand, cand);
            if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        }
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl,avx512vbmi")))
static size_t pf_fatteddy3_vpermb(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i l0a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[0]);
    __m512i l1a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[1]);
    __m512i l2a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[2]);
    __m512i l0b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[0]);
    __m512i l1b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[1]);
    __m512i l2b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[2]);
    __m512i min0 = _mm512_set1_epi8((char)ac->vpermb_min[0]);
    __m512i min1 = _mm512_set1_epi8((char)ac->vpermb_min[1]);
    __m512i min2 = _mm512_set1_epi8((char)ac->vpermb_min[2]);
    __m512i c64  = _mm512_set1_epi8(64);
    while (pos + 66 <= len) {
        __m512i o0 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos)),     min0);
        __m512i o1 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 1)), min1);
        __m512i o2 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 2)), min2);
        __mmask64 in = _mm512_cmplt_epu8_mask(o0, c64) &
                       _mm512_cmplt_epu8_mask(o1, c64) &
                       _mm512_cmplt_epu8_mask(o2, c64);
        if (LIKELY(in != 0)) {
            __m512i ca = _mm512_and_si512(
                _mm512_and_si512(_mm512_permutexvar_epi8(o0, l0a), _mm512_permutexvar_epi8(o1, l1a)),
                _mm512_permutexvar_epi8(o2, l2a)
            );
            __m512i cb = _mm512_and_si512(
                _mm512_and_si512(_mm512_permutexvar_epi8(o0, l0b), _mm512_permutexvar_epi8(o1, l1b)),
                _mm512_permutexvar_epi8(o2, l2b)
            );
            __m512i cand = _mm512_or_si512(ca, cb);
            uint64_t m = _mm512_mask_test_epi8_mask(in, cand, cand);
            if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        }
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl,avx512vbmi")))
static size_t pf_fatteddy4_vpermb(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i l0a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[0]);
    __m512i l1a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[1]);
    __m512i l2a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[2]);
    __m512i l3a = _mm512_loadu_si512((const void *)ac->vpermb_lut0[3]);
    __m512i l0b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[0]);
    __m512i l1b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[1]);
    __m512i l2b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[2]);
    __m512i l3b = _mm512_loadu_si512((const void *)ac->vpermb_lut1[3]);
    __m512i min0 = _mm512_set1_epi8((char)ac->vpermb_min[0]);
    __m512i min1 = _mm512_set1_epi8((char)ac->vpermb_min[1]);
    __m512i min2 = _mm512_set1_epi8((char)ac->vpermb_min[2]);
    __m512i min3 = _mm512_set1_epi8((char)ac->vpermb_min[3]);
    __m512i c64  = _mm512_set1_epi8(64);
    while (pos + 67 <= len) {
        __m512i o0 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos)),     min0);
        __m512i o1 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 1)), min1);
        __m512i o2 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 2)), min2);
        __m512i o3 = _mm512_sub_epi8(_mm512_loadu_si512((const void *)(buf + pos + 3)), min3);
        __mmask64 in = _mm512_cmplt_epu8_mask(o0, c64) &
                       _mm512_cmplt_epu8_mask(o1, c64) &
                       _mm512_cmplt_epu8_mask(o2, c64) &
                       _mm512_cmplt_epu8_mask(o3, c64);
        if (LIKELY(in != 0)) {
            __m512i ca = _mm512_and_si512(
                _mm512_and_si512(_mm512_permutexvar_epi8(o0, l0a), _mm512_permutexvar_epi8(o1, l1a)),
                _mm512_and_si512(_mm512_permutexvar_epi8(o2, l2a), _mm512_permutexvar_epi8(o3, l3a))
            );
            __m512i cb = _mm512_and_si512(
                _mm512_and_si512(_mm512_permutexvar_epi8(o0, l0b), _mm512_permutexvar_epi8(o1, l1b)),
                _mm512_and_si512(_mm512_permutexvar_epi8(o2, l2b), _mm512_permutexvar_epi8(o3, l3b))
            );
            __m512i cand = _mm512_or_si512(ca, cb);
            uint64_t m = _mm512_mask_test_epi8_mask(in, cand, cand);
            if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        }
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_pair_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i b0 = _mm512_set1_epi8((char)ac->pf_bytes[0]);
    __m512i b1 = _mm512_set1_epi8((char)ac->pf_bytes[1]);
    size_t off = ac->pf_pair_off;
    while (pos + off + 64 <= len) {
        __m512i v0 = _mm512_loadu_si512((const void *)(buf + pos));
        __m512i v1 = _mm512_loadu_si512((const void *)(buf + pos + off));
        uint64_t m = _mm512_cmpeq_epi8_mask(v0, b0) & _mm512_cmpeq_epi8_mask(v1, b1);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_byte1_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i b0 = _mm512_set1_epi8((char)ac->pf_bytes[0]);
    while (pos + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + pos));
        uint64_t m = _mm512_cmpeq_epi8_mask(v, b0);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    if (pos < len) {
        const uint8_t *hit = (const uint8_t *)memchr(buf + pos, ac->pf_bytes[0], len - pos);
        return hit ? (size_t)(hit - buf) : len;
    }
    return len;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_byte2_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i b0 = _mm512_set1_epi8((char)ac->pf_bytes[0]);
    __m512i b1 = _mm512_set1_epi8((char)ac->pf_bytes[1]);
    while (pos + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + pos));
        uint64_t m = _mm512_cmpeq_epi8_mask(v, b0) | _mm512_cmpeq_epi8_mask(v, b1);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_byte3_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i b0 = _mm512_set1_epi8((char)ac->pf_bytes[0]);
    __m512i b1 = _mm512_set1_epi8((char)ac->pf_bytes[1]);
    __m512i b2 = _mm512_set1_epi8((char)ac->pf_bytes[2]);
    while (pos + 64 <= len) {
        __m512i v = _mm512_loadu_si512((const void *)(buf + pos));
        uint64_t m = _mm512_cmpeq_epi8_mask(v, b0) |
                     _mm512_cmpeq_epi8_mask(v, b1) |
                     _mm512_cmpeq_epi8_mask(v, b2);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_teddy1_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i lo0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_lo[0]));
    __m512i hi0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_hi[0]));
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    while (pos + 64 <= len) {
        __m512i v0 = _mm512_loadu_si512((const void *)(buf + pos));
        __m512i r0 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo0, _mm512_and_si512(v0, mask0f)),
            _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask0f))
        );
        uint64_t m = _mm512_test_epi8_mask(r0, r0);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_teddy2_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i lo0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_lo[0]));
    __m512i hi0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_hi[0]));
    __m512i lo1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_lo[1]));
    __m512i hi1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_hi[1]));
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    while (pos + 65 <= len) {
        __m512i v0 = _mm512_loadu_si512((const void *)(buf + pos));
        __m512i v1 = _mm512_loadu_si512((const void *)(buf + pos + 1));
        __m512i r0 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo0, _mm512_and_si512(v0, mask0f)),
            _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask0f))
        );
        __m512i r1 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo1, _mm512_and_si512(v1, mask0f)),
            _mm512_shuffle_epi8(hi1, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask0f))
        );
        __m512i cand = _mm512_and_si512(r0, r1);
        uint64_t m = _mm512_test_epi8_mask(cand, cand);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_teddy3_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i lo0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_lo[0]));
    __m512i hi0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_hi[0]));
    __m512i lo1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_lo[1]));
    __m512i hi1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_hi[1]));
    __m512i lo2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_lo[2]));
    __m512i hi2 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)ac->teddy_hi[2]));
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    while (pos + 66 <= len) {
        __m512i v0 = _mm512_loadu_si512((const void *)(buf + pos));
        __m512i v1 = _mm512_loadu_si512((const void *)(buf + pos + 1));
        __m512i v2 = _mm512_loadu_si512((const void *)(buf + pos + 2));
        __m512i r0 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo0, _mm512_and_si512(v0, mask0f)),
            _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask0f))
        );
        __m512i r1 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo1, _mm512_and_si512(v1, mask0f)),
            _mm512_shuffle_epi8(hi1, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask0f))
        );
        __m512i r2 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo2, _mm512_and_si512(v2, mask0f)),
            _mm512_shuffle_epi8(hi2, _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask0f))
        );
        __m512i cand = _mm512_and_si512(_mm512_and_si512(r0, r1), r2);
        uint64_t m = _mm512_test_epi8_mask(cand, cand);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctzll(m);
        pos += 64;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_fatteddy3_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i lo0 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[0]);
    __m512i hi0 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[0]);
    __m512i lo1 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[1]);
    __m512i hi1 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[1]);
    __m512i lo2 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[2]);
    __m512i hi2 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[2]);
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    while (pos + 34 <= len) {
        __m512i v0 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos)));
        __m512i v1 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos + 1)));
        __m512i v2 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos + 2)));
        __m512i r0 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo0, _mm512_and_si512(v0, mask0f)),
            _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask0f))
        );
        __m512i r1 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo1, _mm512_and_si512(v1, mask0f)),
            _mm512_shuffle_epi8(hi1, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask0f))
        );
        __m512i r2 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo2, _mm512_and_si512(v2, mask0f)),
            _mm512_shuffle_epi8(hi2, _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask0f))
        );
        __m512i cand = _mm512_and_si512(_mm512_and_si512(r0, r1), r2);
        uint64_t m = _mm512_test_epi8_mask(cand, cand);
        if (UNLIKELY(m != 0)) {
            uint32_t m32 = (uint32_t)m | (uint32_t)(m >> 32);
            return pos + (size_t)__builtin_ctz(m32);
        }
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx512bw,avx512vl")))
static size_t pf_fatteddy4_avx512(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m512i lo0 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[0]);
    __m512i hi0 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[0]);
    __m512i lo1 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[1]);
    __m512i hi1 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[1]);
    __m512i lo2 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[2]);
    __m512i hi2 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[2]);
    __m512i lo3 = _mm512_loadu_si512((const void *)ac->fteddy_lo512[3]);
    __m512i hi3 = _mm512_loadu_si512((const void *)ac->fteddy_hi512[3]);
    __m512i mask0f = _mm512_set1_epi8(0x0F);
    while (pos + 35 <= len) {
        __m512i v0 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos)));
        __m512i v1 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos + 1)));
        __m512i v2 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos + 2)));
        __m512i v3 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(buf + pos + 3)));
        __m512i r0 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo0, _mm512_and_si512(v0, mask0f)),
            _mm512_shuffle_epi8(hi0, _mm512_and_si512(_mm512_srli_epi16(v0, 4), mask0f))
        );
        __m512i r1 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo1, _mm512_and_si512(v1, mask0f)),
            _mm512_shuffle_epi8(hi1, _mm512_and_si512(_mm512_srli_epi16(v1, 4), mask0f))
        );
        __m512i r2 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo2, _mm512_and_si512(v2, mask0f)),
            _mm512_shuffle_epi8(hi2, _mm512_and_si512(_mm512_srli_epi16(v2, 4), mask0f))
        );
        __m512i r3 = _mm512_and_si512(
            _mm512_shuffle_epi8(lo3, _mm512_and_si512(v3, mask0f)),
            _mm512_shuffle_epi8(hi3, _mm512_and_si512(_mm512_srli_epi16(v3, 4), mask0f))
        );
        __m512i cand = _mm512_and_si512(_mm512_and_si512(r0, r1), _mm512_and_si512(r2, r3));
        uint64_t m = _mm512_test_epi8_mask(cand, cand);
        if (UNLIKELY(m != 0)) {
            uint32_t m32 = (uint32_t)m | (uint32_t)(m >> 32);
            return pos + (size_t)__builtin_ctz(m32);
        }
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_pair_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i b0 = _mm256_set1_epi8((char)ac->pf_bytes[0]);
    __m256i b1 = _mm256_set1_epi8((char)ac->pf_bytes[1]);
    size_t off = ac->pf_pair_off;
    while (pos + off + 32 <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + pos));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf + pos + off));
        __m256i eq = _mm256_and_si256(_mm256_cmpeq_epi8(v0, b0), _mm256_cmpeq_epi8(v1, b1));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_byte1_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i b0 = _mm256_set1_epi8((char)ac->pf_bytes[0]);
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + pos));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, b0));
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    if (pos < len) {
        const uint8_t *hit = (const uint8_t *)memchr(buf + pos, ac->pf_bytes[0], len - pos);
        return hit ? (size_t)(hit - buf) : len;
    }
    return len;
}

__attribute__((target("avx2")))
static size_t pf_byte2_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i b0 = _mm256_set1_epi8((char)ac->pf_bytes[0]);
    __m256i b1 = _mm256_set1_epi8((char)ac->pf_bytes[1]);
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + pos));
        __m256i eq = _mm256_or_si256(_mm256_cmpeq_epi8(v, b0), _mm256_cmpeq_epi8(v, b1));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_byte3_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i b0 = _mm256_set1_epi8((char)ac->pf_bytes[0]);
    __m256i b1 = _mm256_set1_epi8((char)ac->pf_bytes[1]);
    __m256i b2 = _mm256_set1_epi8((char)ac->pf_bytes[2]);
    while (pos + 32 <= len) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(buf + pos));
        __m256i eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, b0), _mm256_cmpeq_epi8(v, b1)),
            _mm256_cmpeq_epi8(v, b2)
        );
        uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_teddy1_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_lo[0]));
    __m256i hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_hi[0]));
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i zero = _mm256_setzero_si256();
    while (pos + 32 <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + pos));
        __m256i r0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo0, _mm256_and_si256(v0, mask0f)),
            _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask0f))
        );
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(r0, zero));
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_teddy2_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_lo[0]));
    __m256i hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_hi[0]));
    __m256i lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_lo[1]));
    __m256i hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_hi[1]));
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i zero = _mm256_setzero_si256();
    while (pos + 33 <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + pos));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf + pos + 1));
        __m256i r0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo0, _mm256_and_si256(v0, mask0f)),
            _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask0f))
        );
        __m256i r1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo1, _mm256_and_si256(v1, mask0f)),
            _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask0f))
        );
        __m256i cand = _mm256_and_si256(r0, r1);
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand, zero));
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_teddy3_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_lo[0]));
    __m256i hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_hi[0]));
    __m256i lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_lo[1]));
    __m256i hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_hi[1]));
    __m256i lo2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_lo[2]));
    __m256i hi2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)ac->teddy_hi[2]));
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i zero = _mm256_setzero_si256();
    while (pos + 34 <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + pos));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf + pos + 1));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(buf + pos + 2));
        __m256i r0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo0, _mm256_and_si256(v0, mask0f)),
            _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask0f))
        );
        __m256i r1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo1, _mm256_and_si256(v1, mask0f)),
            _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask0f))
        );
        __m256i r2 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo2, _mm256_and_si256(v2, mask0f)),
            _mm256_shuffle_epi8(hi2, _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask0f))
        );
        __m256i cand = _mm256_and_si256(_mm256_and_si256(r0, r1), r2);
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand, zero));
        if (UNLIKELY(m != 0)) return pos + (size_t)__builtin_ctz(m);
        pos += 32;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_fatteddy3_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i lo0 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[0]);
    __m256i hi0 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[0]);
    __m256i lo1 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[1]);
    __m256i hi1 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[1]);
    __m256i lo2 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[2]);
    __m256i hi2 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[2]);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i zero = _mm256_setzero_si256();
    while (pos + 18 <= len) {
        __m256i v0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos)));
        __m256i v1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos + 1)));
        __m256i v2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos + 2)));
        __m256i r0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo0, _mm256_and_si256(v0, mask0f)),
            _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask0f))
        );
        __m256i r1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo1, _mm256_and_si256(v1, mask0f)),
            _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask0f))
        );
        __m256i r2 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo2, _mm256_and_si256(v2, mask0f)),
            _mm256_shuffle_epi8(hi2, _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask0f))
        );
        __m256i cand = _mm256_and_si256(_mm256_and_si256(r0, r1), r2);
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand, zero));
        if (UNLIKELY(m != 0)) {
            uint32_t m16 = (m & 0xFFFFu) | (m >> 16);
            return pos + (size_t)__builtin_ctz(m16);
        }
        pos += 16;
    }
    return pos;
}

__attribute__((target("avx2")))
static size_t pf_fatteddy4_avx2(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    __m256i lo0 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[0]);
    __m256i hi0 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[0]);
    __m256i lo1 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[1]);
    __m256i hi1 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[1]);
    __m256i lo2 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[2]);
    __m256i hi2 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[2]);
    __m256i lo3 = _mm256_loadu_si256((const __m256i *)ac->fteddy_lo256[3]);
    __m256i hi3 = _mm256_loadu_si256((const __m256i *)ac->fteddy_hi256[3]);
    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i zero = _mm256_setzero_si256();
    while (pos + 19 <= len) {
        __m256i v0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos)));
        __m256i v1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos + 1)));
        __m256i v2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos + 2)));
        __m256i v3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(buf + pos + 3)));
        __m256i r0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo0, _mm256_and_si256(v0, mask0f)),
            _mm256_shuffle_epi8(hi0, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask0f))
        );
        __m256i r1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo1, _mm256_and_si256(v1, mask0f)),
            _mm256_shuffle_epi8(hi1, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask0f))
        );
        __m256i r2 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo2, _mm256_and_si256(v2, mask0f)),
            _mm256_shuffle_epi8(hi2, _mm256_and_si256(_mm256_srli_epi16(v2, 4), mask0f))
        );
        __m256i r3 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo3, _mm256_and_si256(v3, mask0f)),
            _mm256_shuffle_epi8(hi3, _mm256_and_si256(_mm256_srli_epi16(v3, 4), mask0f))
        );
        __m256i cand = _mm256_and_si256(_mm256_and_si256(r0, r1), _mm256_and_si256(r2, r3));
        uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand, zero));
        if (UNLIKELY(m != 0)) {
            uint32_t m16 = (m & 0xFFFFu) | (m >> 16);
            return pos + (size_t)__builtin_ctz(m16);
        }
        pos += 16;
    }
    return pos;
}

#endif /* AHOCORA_X86_SIMD */

/* --- 8-way ILP 4-byte Wu-Manber + Bloom-first 16 KB L1 filter --- */
static size_t pf_wumanber4_scalar(const uint8_t *shift, const uint64_t *bloom,
                                  size_t m, uint32_t rshift,
                                  const uint8_t *buf, size_t pos, size_t end) {
    const size_t off = m - 4;
    while (pos < end) {
        uint8_t s = shift[wm_hash4(buf + pos + off, rshift)];
        if (UNLIKELY(s == 0)) {
            if (!bloom || bloom_test4(bloom, buf + pos)) return pos;
            pos += 1;
        } else {
            pos += s;
        }
    }
    return end;
}

static size_t pf_wumanber4(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    const uint8_t  *shift = ac->wm_shift;
    const uint64_t *bloom = ac->wm_bloom;
    const size_t m = ac->wm_m;
    const uint32_t rshift = ac->wm_rshift;
    if (pos + m > len) return len;
    const size_t limit = len - m + 1;
    const size_t off = m - 4;

    const size_t STEP = 512;
    while (pos + 8 * STEP <= limit) {
        size_t e[8], p[8];
        for (int k = 0; k < 8; k++) {
            p[k] = pos + (size_t)k * STEP;
            e[k] = p[k] + STEP;
        }

        while (p[0] < e[0] && p[1] < e[1] && p[2] < e[2] && p[3] < e[3] &&
               p[4] < e[4] && p[5] < e[5] && p[6] < e[6] && p[7] < e[7]) {
            uint8_t s0 = shift[wm_hash4(buf + p[0] + off, rshift)];
            uint8_t s1 = shift[wm_hash4(buf + p[1] + off, rshift)];
            uint8_t s2 = shift[wm_hash4(buf + p[2] + off, rshift)];
            uint8_t s3 = shift[wm_hash4(buf + p[3] + off, rshift)];
            uint8_t s4 = shift[wm_hash4(buf + p[4] + off, rshift)];
            uint8_t s5 = shift[wm_hash4(buf + p[5] + off, rshift)];
            uint8_t s6 = shift[wm_hash4(buf + p[6] + off, rshift)];
            uint8_t s7 = shift[wm_hash4(buf + p[7] + off, rshift)];

            if (UNLIKELY(!s0 || !s1 || !s2 || !s3 || !s4 || !s5 || !s6 || !s7)) {
                uint8_t sv[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
                for (int k = 0; k < 8; k++) {
                    if (sv[k] != 0) {
                        p[k] += sv[k];
                    } else if (bloom && !bloom_test4(bloom, buf + p[k])) {
                        p[k] += 1;
                    } else {
                        for (int j = 0; j < k; j++) {
                            if (p[j] < e[j]) {
                                size_t r = pf_wumanber4_scalar(shift, bloom, m, rshift, buf, p[j], e[j]);
                                if (r < e[j]) return r;
                            }
                        }
                        return p[k];
                    }
                }
                continue;
            }
            p[0] += s0; p[1] += s1; p[2] += s2; p[3] += s3;
            p[4] += s4; p[5] += s5; p[6] += s6; p[7] += s7;
        }

        for (int k = 0; k < 8; k++) {
            if (p[k] < e[k]) {
                size_t r = pf_wumanber4_scalar(shift, bloom, m, rshift, buf, p[k], e[k]);
                if (r < e[k]) return r;
            }
        }
        pos = e[7];
    }

    size_t r = pf_wumanber4_scalar(shift, bloom, m, rshift, buf, pos, limit);
    return (r < limit) ? r : len;
}

/* --- 3-byte Wu-Manber (for min_len == 3) --- */
static size_t pf_wumanber3(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    const uint8_t *shift = ac->wm_shift;
    const size_t m = ac->wm_m;
    if (pos + m > len) return len;
    const size_t limit = len - m + 1;
    const size_t off = m - 3;
    while (pos < limit) {
        uint8_t s = shift[wm_hash3(buf + pos + off)];
        if (UNLIKELY(s == 0)) return pos;
        pos += s;
    }
    return len;
}

/* --- Unified prefilter dispatcher --- */
static inline size_t run_prefilter(const NativeACObject *ac, const uint8_t *buf, size_t pos, size_t len) {
    switch (ac->pf_type) {
        case PF_PAIR:
#if AHOCORA_X86_SIMD
            if (g_has_avx512bw) return pf_pair_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_pair_avx2(ac, buf, pos, len);
#endif
            {
                const uint8_t *hit = (const uint8_t *)memchr(buf + pos, ac->pf_bytes[0], len - pos);
                return hit ? (size_t)(hit - buf) : len;
            }
        case PF_BYTE1:
#if AHOCORA_X86_SIMD
            if (g_has_avx512bw) return pf_byte1_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_byte1_avx2(ac, buf, pos, len);
#endif
            {
                const uint8_t *hit = (const uint8_t *)memchr(buf + pos, ac->pf_bytes[0], len - pos);
                return hit ? (size_t)(hit - buf) : len;
            }
        case PF_BYTE2:
#if AHOCORA_X86_SIMD
            if (g_has_avx512bw) return pf_byte2_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_byte2_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_BYTE3:
#if AHOCORA_X86_SIMD
            if (g_has_avx512bw) return pf_byte3_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_byte3_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_TEDDY1:
#if AHOCORA_X86_SIMD
            if (g_has_avx512bw) return pf_teddy1_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_teddy1_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_TEDDY2:
#if AHOCORA_X86_SIMD
            if (g_has_avx512bw) return pf_teddy2_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_teddy2_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_TEDDY3:
#if AHOCORA_X86_SIMD
            if (g_has_avx512vbmi && ac->has_vpermb_lut) return pf_teddy3_vpermb(ac, buf, pos, len);
            if (g_has_avx512bw) return pf_teddy3_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_teddy3_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_FATTEDDY3:
#if AHOCORA_X86_SIMD
            if (g_has_avx512vbmi && ac->has_vpermb_lut) return pf_fatteddy3_vpermb(ac, buf, pos, len);
            if (g_has_avx512bw) return pf_fatteddy3_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_fatteddy3_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_FATTEDDY4:
#if AHOCORA_X86_SIMD
            if (g_has_avx512vbmi && ac->has_vpermb_lut) return pf_fatteddy4_vpermb(ac, buf, pos, len);
            if (g_has_avx512bw) return pf_fatteddy4_avx512(ac, buf, pos, len);
            if (g_has_avx2)     return pf_fatteddy4_avx2(ac, buf, pos, len);
#endif
            return pos;
        case PF_WUMANBER4:
            return pf_wumanber4(ac, buf, pos, len);
        case PF_WUMANBER3:
            return pf_wumanber3(ac, buf, pos, len);
        default:
            return pos;
    }
}

/* =========================================================================
 * Core Automaton Stepping Engines + Dedicated Zero-Exit count() Loops
 * ========================================================================= */

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
    uint32_t       state;
    uint32_t       pending_out;
} ScanCursor;

static int scan_dfa16(const NativeACObject *ac, ScanCursor *cur) {
    const uint16_t *dfa = ac->dfa16;
    const uint8_t  *cls = ac->byte_class;
    const uint32_t  thresh = ac->match_thresh;
    const uint32_t  stride = ac->num_classes;
    const int       has_pf = (ac->pf_type != PF_NONE);
    const uint8_t  *buf = cur->buf;
    const size_t    len = cur->len;
    size_t          pos = cur->pos;
    uint32_t        state = cur->state;

    while (pos < len) {
        if (has_pf && state == 0) {
            size_t next_pos = run_prefilter(ac, buf, pos, len);
            if (next_pos >= len) { cur->pos = len; cur->state = 0; return 0; }
            pos = next_pos;
            state = dfa[cls[buf[pos]]];
            pos++;
            if (UNLIKELY(state >= thresh)) goto hit;
            while (state != 0 && pos < len) {
                state = dfa[state + cls[buf[pos]]];
                pos++;
                if (UNLIKELY(state >= thresh)) goto hit;
            }
            continue;
        }

        while (pos + 4 <= len) {
            const uint8_t *p = buf + pos;
            state = dfa[state + cls[p[0]]];
            if (UNLIKELY(state >= thresh)) { pos += 1; goto hit; }
            state = dfa[state + cls[p[1]]];
            if (UNLIKELY(state >= thresh)) { pos += 2; goto hit; }
            state = dfa[state + cls[p[2]]];
            if (UNLIKELY(state >= thresh)) { pos += 3; goto hit; }
            state = dfa[state + cls[p[3]]];
            if (UNLIKELY(state >= thresh)) { pos += 4; goto hit; }
            pos += 4;
            if (has_pf && state == 0) break;
        }
        if (has_pf && state == 0) continue;

        while (pos < len) {
            state = dfa[state + cls[buf[pos]]];
            pos++;
            if (UNLIKELY(state >= thresh)) goto hit;
            if (has_pf && state == 0) break;
        }
    }

    cur->pos = pos;
    cur->state = state;
    return 0;

hit:
    cur->pos = pos;
    cur->state = state;
    cur->pending_out = state / stride;
    return 1;
}

static int scan_dfa32(const NativeACObject *ac, ScanCursor *cur) {
    const uint32_t *dfa = ac->dfa32;
    const uint8_t  *cls = ac->byte_class;
    const uint32_t  thresh = ac->match_thresh;
    const uint32_t  stride = ac->num_classes;
    const int       has_pf = (ac->pf_type != PF_NONE);
    const uint8_t  *buf = cur->buf;
    const size_t    len = cur->len;
    size_t          pos = cur->pos;
    uint32_t        state = cur->state;

    while (pos < len) {
        if (has_pf && state == 0) {
            size_t next_pos = run_prefilter(ac, buf, pos, len);
            if (next_pos >= len) { cur->pos = len; cur->state = 0; return 0; }
            pos = next_pos;
            state = dfa[cls[buf[pos]]];
            pos++;
            if (UNLIKELY(state >= thresh)) goto hit;
            while (state != 0 && pos < len) {
                state = dfa[state + cls[buf[pos]]];
                pos++;
                if (UNLIKELY(state >= thresh)) goto hit;
            }
            continue;
        }

        while (pos + 4 <= len) {
            const uint8_t *p = buf + pos;
            state = dfa[state + cls[p[0]]];
            if (UNLIKELY(state >= thresh)) { pos += 1; goto hit; }
            state = dfa[state + cls[p[1]]];
            if (UNLIKELY(state >= thresh)) { pos += 2; goto hit; }
            state = dfa[state + cls[p[2]]];
            if (UNLIKELY(state >= thresh)) { pos += 3; goto hit; }
            state = dfa[state + cls[p[3]]];
            if (UNLIKELY(state >= thresh)) { pos += 4; goto hit; }
            pos += 4;
            if (has_pf && state == 0) break;
        }
        if (has_pf && state == 0) continue;

        while (pos < len) {
            state = dfa[state + cls[buf[pos]]];
            pos++;
            if (UNLIKELY(state >= thresh)) goto hit;
            if (has_pf && state == 0) break;
        }
    }

    cur->pos = pos;
    cur->state = state;
    return 0;

hit:
    cur->pos = pos;
    cur->state = state;
    cur->pending_out = state / stride;
    return 1;
}

static uint64_t count_dfa16_inline(const NativeACObject *ac, const uint8_t *buf, size_t len) {
    const uint16_t *dfa = ac->dfa16;
    const uint8_t  *cls = ac->byte_class;
    const uint32_t *ocnt = ac->out_count;
    const uint32_t  thresh = ac->match_thresh;
    const uint32_t  stride = ac->num_classes;
    uint32_t state = 0;
    uint64_t total = 0;
    size_t pos = 0;

    while (pos + 4 <= len) {
        const uint8_t *p = buf + pos;
        state = dfa[state + cls[p[0]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        state = dfa[state + cls[p[1]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        state = dfa[state + cls[p[2]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        state = dfa[state + cls[p[3]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        pos += 4;
    }
    while (pos < len) {
        state = dfa[state + cls[buf[pos++]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
    }
    return total;
}

static uint64_t count_dfa32_inline(const NativeACObject *ac, const uint8_t *buf, size_t len) {
    const uint32_t *dfa = ac->dfa32;
    const uint8_t  *cls = ac->byte_class;
    const uint32_t *ocnt = ac->out_count;
    const uint32_t  thresh = ac->match_thresh;
    const uint32_t  stride = ac->num_classes;
    uint32_t state = 0;
    uint64_t total = 0;
    size_t pos = 0;

    while (pos + 4 <= len) {
        const uint8_t *p = buf + pos;
        state = dfa[state + cls[p[0]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        state = dfa[state + cls[p[1]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        state = dfa[state + cls[p[2]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        state = dfa[state + cls[p[3]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
        pos += 4;
    }
    while (pos < len) {
        state = dfa[state + cls[buf[pos++]]];
        if (UNLIKELY(state >= thresh)) total += ocnt[state / stride];
    }
    return total;
}

/* Returns next state ID, or UINT32_MAX if no edge exists (safe for state IDs up to UINT32_MAX-1) */
static inline uint32_t nfa_find_edge(const NativeACObject *ac, uint32_t state, uint8_t c) {
    uint32_t lo = ac->nfa_edge_off[state];
    uint32_t hi = ac->nfa_edge_off[state + 1];
    const NFAEdge *edges = ac->nfa_edges;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint8_t ec = edges[mid].cls;
        if (ec == c) return edges[mid].next;
        if (ec < c) lo = mid + 1;
        else hi = mid;
    }
    return UINT32_MAX;
}

static int scan_nfa(const NativeACObject *ac, ScanCursor *cur) {
    const uint8_t  *cls = ac->byte_class;
    const uint32_t *fail = ac->nfa_fail;
    const uint32_t  mstart = ac->match_start;
    const uint8_t  *buf = cur->buf;
    const size_t    len = cur->len;
    size_t          pos = cur->pos;
    uint32_t        state = cur->state;

    while (pos < len) {
        uint8_t c = cls[buf[pos++]];
        uint32_t nxt = UINT32_MAX;
        if (c != 0 || ac->num_classes == 256) {
            while (1) {
                nxt = nfa_find_edge(ac, state, c);
                if (nxt != UINT32_MAX || state == 0) break;
                state = fail[state];
            }
        }
        state = (nxt != UINT32_MAX) ? nxt : 0;
        if (UNLIKELY(state >= mstart)) {
            cur->pos = pos;
            cur->state = state;
            cur->pending_out = state;
            return 1;
        }
    }

    cur->pos = pos;
    cur->state = state;
    return 0;
}

static inline int scan_next(const NativeACObject *ac, ScanCursor *cur) {
    if (ac->engine == ENG_DFA16)      return scan_dfa16(ac, cur);
    else if (ac->engine == ENG_DFA32) return scan_dfa32(ac, cur);
    else                              return scan_nfa(ac, cur);
}

/* ---- Input extraction helper ---- */
typedef struct {
    const uint8_t *buf;
    size_t         len;
    int            is_utf8;
    int            is_mutable;
    int            has_view;
    Py_buffer     *view_ptr;
} TextView;

static int acquire_text_view(const NativeACObject *ac, PyObject *text, TextView *tv, Py_buffer *view_storage) {
    tv->buf = NULL;
    tv->len = 0;
    tv->is_utf8 = 0;
    tv->is_mutable = 0;
    tv->has_view = 0;
    tv->view_ptr = view_storage;

    if (PyUnicode_Check(text)) {
        if (ac->mode == MODE_BYTES) {
            PyErr_SetString(PyExc_TypeError, "cannot search str with bytes automaton");
            return -1;
        }
        if (PyUnicode_READY(text) < 0) return -1;
        int kind = PyUnicode_KIND(text);
        if (ac->mode == MODE_STR_ASCII || ac->mode == MODE_UNSET) {
            if (kind == PyUnicode_1BYTE_KIND) {
                tv->buf = (const uint8_t *)PyUnicode_1BYTE_DATA(text);
                tv->len = (size_t)PyUnicode_GET_LENGTH(text);
                tv->is_utf8 = 0;
            } else {
                Py_ssize_t blen = 0;
                tv->buf = (const uint8_t *)PyUnicode_AsUTF8AndSize(text, &blen);
                if (!tv->buf) return -1;
                tv->len = (size_t)blen;
                tv->is_utf8 = 1;
            }
        } else {
            if (PyUnicode_IS_ASCII(text)) {
                tv->buf = (const uint8_t *)PyUnicode_1BYTE_DATA(text);
                tv->len = (size_t)PyUnicode_GET_LENGTH(text);
                tv->is_utf8 = 0;
            } else {
                Py_ssize_t blen = 0;
                tv->buf = (const uint8_t *)PyUnicode_AsUTF8AndSize(text, &blen);
                if (!tv->buf) return -1;
                tv->len = (size_t)blen;
                tv->is_utf8 = 1;
            }
        }
        return 0;
    }

    if (PyObject_CheckBuffer(text)) {
        if (ac->mode == MODE_STR_ASCII || ac->mode == MODE_STR_UTF8) {
            PyErr_SetString(PyExc_TypeError, "cannot search bytes with str automaton");
            return -1;
        }
        if (PyObject_GetBuffer(text, view_storage, PyBUF_ND | PyBUF_STRIDES | PyBUF_FORMAT) < 0) {
            return -1;
        }
        if (view_storage->ndim != 1 || view_storage->itemsize != 1 ||
            !PyBuffer_IsContiguous(view_storage, 'C') ||
            (view_storage->format != NULL &&
             strcmp(view_storage->format, "B") != 0 &&
             strcmp(view_storage->format, "b") != 0 &&
             strcmp(view_storage->format, "c") != 0)) {
            PyBuffer_Release(view_storage);
            PyErr_SetString(PyExc_BufferError,
                            "native search requires a 1D C-contiguous byte buffer (B, b, or c)");
            return -1;
        }
        tv->buf = (const uint8_t *)view_storage->buf;
        tv->len = (size_t)view_storage->len;
        tv->has_view = 1;
        tv->is_utf8 = 0;
        /* Only release GIL when underlying storage is guaranteed immutable (exact bytes) */
        int is_immutable = PyBytes_CheckExact(text);
        if (!is_immutable && PyMemoryView_Check(text)) {
            PyObject *base = PyMemoryView_GET_BASE(text);
            if (base != NULL && PyBytes_CheckExact(base)) {
                is_immutable = 1;
            }
        }
        tv->is_mutable = is_immutable ? 0 : 1;
        return 0;
    }

    PyErr_SetString(PyExc_TypeError, "native search requires str or bytes-like object");
    return -1;
}

static inline void release_text_view(TextView *tv) {
    if (tv->has_view) {
        tv->has_view = 0;
        PyBuffer_Release(tv->view_ptr);
    }
}

/* =========================================================================
 * SearchIterObject (with cyclic GC + immediate buffer release on exhaustion)
 * ========================================================================= */

static void SearchIter_release_resources(SearchIterObject *it) {
    it->exhausted = 1;
    it->buf = NULL;
    it->len = 0;
    PyObject *tmp_text = it->text_obj;
    it->text_obj = NULL;
    if (it->has_view) {
        it->has_view = 0;
        PyBuffer_Release(&it->view);
    }
    Py_XDECREF(tmp_text);
}

static int SearchIter_traverse(SearchIterObject *it, visitproc visit, void *arg) {
    Py_VISIT(it->ac);
    Py_VISIT(it->text_obj);
    if (it->has_view) {
        Py_VISIT(it->view.obj);
    }
    return 0;
}

static int SearchIter_clear(SearchIterObject *it) {
    SearchIter_release_resources(it);
    Py_CLEAR(it->ac);
    return 0;
}

static void SearchIter_dealloc(SearchIterObject *it) {
    PyObject_GC_UnTrack(it);
    SearchIter_clear(it);
    PyObject_GC_Del(it);
}

static PyObject *SearchIter_iternext(SearchIterObject *it) {
    if (it->exhausted) return NULL;
    NativeACObject *ac = it->ac;

    while (1) {
        while (it->pending_out != 0) {
            uint32_t s = it->pending_out;
            it->pending_out = ac->out_link[s];
            int32_t pid = ac->out_pat[s];
            if (pid >= 0) {
                Py_ssize_t start_idx;
                if (UNLIKELY(it->is_utf8)) {
                    if (it->pos > it->last_byte_pos) {
                        it->last_char_pos += count_utf8_chars(
                            it->buf + it->last_byte_pos,
                            it->pos - it->last_byte_pos
                        );
                        it->last_byte_pos = it->pos;
                    }
                    start_idx = it->last_char_pos - ac->word_char_lens[pid];
                } else {
                    start_idx = (Py_ssize_t)it->pos - ac->word_char_lens[pid];
                }
                PyObject *word = ac->words[pid];
                PyObject *idx_obj = PyLong_FromSsize_t(start_idx);
                if (UNLIKELY(!idx_obj)) return NULL;
                PyObject *tup = PyTuple_New(2);
                if (UNLIKELY(!tup)) {
                    Py_DECREF(idx_obj);
                    return NULL;
                }
                Py_INCREF(word);
                PyTuple_SET_ITEM(tup, 0, word);
                PyTuple_SET_ITEM(tup, 1, idx_obj);
                return tup;
            }
        }

        if (it->pos >= it->len) {
            SearchIter_release_resources(it);
            return NULL;
        }

        ScanCursor cur = {it->buf, it->len, it->pos, it->state, 0};
        int found = scan_next(ac, &cur);
        it->pos = cur.pos;
        it->state = cur.state;
        it->pending_out = cur.pending_out;
        if (!found) {
            SearchIter_release_resources(it);
            return NULL;
        }
    }
}

static PyTypeObject SearchIterType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name      = "_ahocora.SearchIter",
    .tp_basicsize = sizeof(SearchIterObject),
    .tp_dealloc   = (destructor)SearchIter_dealloc,
    .tp_flags     = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse  = (traverseproc)SearchIter_traverse,
    .tp_clear     = (inquiry)SearchIter_clear,
    .tp_iter      = PyObject_SelfIter,
    .tp_iternext  = (iternextfunc)SearchIter_iternext,
};

/* =========================================================================
 * NativeACObject lifecycle (with cyclic GC) & methods
 * ========================================================================= */

static void free_automaton_data(NativeACObject *ac) {
    free(ac->out_pat);      ac->out_pat = NULL;
    free(ac->out_link);     ac->out_link = NULL;
    free(ac->out_count);    ac->out_count = NULL;
    free(ac->dfa16);        ac->dfa16 = NULL;
    free(ac->dfa32);        ac->dfa32 = NULL;
    free(ac->nfa_fail);     ac->nfa_fail = NULL;
    free(ac->nfa_edge_off); ac->nfa_edge_off = NULL;
    free(ac->nfa_edges);    ac->nfa_edges = NULL;
    free(ac->wm_shift);     ac->wm_shift = NULL;
    free(ac->wm_bloom);     ac->wm_bloom = NULL;
}

static int NativeAC_traverse(NativeACObject *ac, visitproc visit, void *arg) {
    Py_VISIT(ac->seen_set);
    if (ac->words) {
        for (uint32_t i = 0; i < ac->num_words; i++) {
            Py_VISIT(ac->words[i]);
        }
    }
    return 0;
}

static int NativeAC_clear(NativeACObject *ac) {
    free_automaton_data(ac);
    Py_CLEAR(ac->seen_set);
    if (ac->words) {
        for (uint32_t i = 0; i < ac->num_words; i++) {
            Py_CLEAR(ac->words[i]);
        }
        free(ac->words);
        ac->words = NULL;
    }
    free(ac->word_byte_lens); ac->word_byte_lens = NULL;
    free(ac->word_char_lens); ac->word_char_lens = NULL;
    ac->num_words = 0;
    ac->unique_words = 0;
    ac->words_cap = 0;
    ac->built = 0;
    return 0;
}

static void NativeAC_dealloc(NativeACObject *ac) {
    PyObject_GC_UnTrack(ac);
    NativeAC_clear(ac);
    Py_TYPE(ac)->tp_free((PyObject *)ac);
}

static PyObject *NativeAC_new(PyTypeObject *type, PyObject *args, PyObject *kwds) {
    NativeACObject *ac = (NativeACObject *)type->tp_alloc(type, 0);
    if (!ac) return NULL;
    ac->mode = MODE_UNSET;
    ac->min_byte_len = UINT32_MAX;
    return (PyObject *)ac;
}

static int add_one_word_inner(NativeACObject *ac, PyObject *word) {
    if (ac->built) {
        PyErr_SetString(PyExc_AssertionError, "adding new words after building is not allowed");
        return -1;
    }
    if (ac->num_words >= (uint32_t)INT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "too many words in automaton");
        return -1;
    }

    Py_ssize_t char_len = 0;
    Py_ssize_t byte_len = 0;
    int new_mode = ac->mode;

    if (PyUnicode_Check(word)) {
        if (ac->mode == MODE_BYTES) {
            PyErr_SetString(PyExc_TypeError, "cannot mix str and bytes words");
            return -1;
        }
        if (PyUnicode_READY(word) < 0) return -1;
        char_len = PyUnicode_GET_LENGTH(word);
        if (char_len == 0) {
            PyErr_SetString(PyExc_AssertionError, "unable to add empty words");
            return -1;
        }
        if (PyUnicode_IS_ASCII(word)) {
            byte_len = char_len;
            if (new_mode == MODE_UNSET) new_mode = MODE_STR_ASCII;
        } else {
            if (!PyUnicode_AsUTF8AndSize(word, &byte_len)) return -1;
            new_mode = MODE_STR_UTF8;
        }
    } else if (PyBytes_Check(word)) {
        if (ac->mode == MODE_STR_ASCII || ac->mode == MODE_STR_UTF8) {
            PyErr_SetString(PyExc_TypeError, "cannot mix str and bytes words");
            return -1;
        }
        byte_len = PyBytes_GET_SIZE(word);
        if (byte_len == 0) {
            PyErr_SetString(PyExc_AssertionError, "unable to add empty words");
            return -1;
        }
        char_len = byte_len;
        new_mode = MODE_BYTES;
    } else {
        PyErr_SetString(PyExc_TypeError, "native AC supports str or bytes words");
        return -1;
    }

    if ((uint64_t)byte_len > (uint64_t)UINT32_MAX) {
        PyErr_SetString(PyExc_OverflowError, "word exceeds 4 GiB limit");
        return -1;
    }

    if (!ac->seen_set) {
        ac->seen_set = PySet_New(NULL);
        if (!ac->seen_set) return -1;
    }
    int already = PySet_Contains(ac->seen_set, word);
    if (already < 0) return -1;
    if (already == 1) return 0; /* duplicate: O(1) skip */

    if (ac->num_words == ac->words_cap) {
        uint32_t new_cap;
        if (ac->words_cap == 0) new_cap = 64;
        else if (ac->words_cap > (uint32_t)INT32_MAX / 2u) new_cap = (uint32_t)INT32_MAX;
        else new_cap = ac->words_cap * 2u;

        size_t sz_w, sz_bl, sz_cl;
        if (!safe_mul_size(new_cap, sizeof(PyObject *), &sz_w) ||
            !safe_mul_size(new_cap, sizeof(uint32_t), &sz_bl) ||
            !safe_mul_size(new_cap, sizeof(Py_ssize_t), &sz_cl)) {
            PyErr_NoMemory();
            return -1;
        }
        PyObject **nw = (PyObject **)realloc(ac->words, sz_w);
        uint32_t *nbl = (uint32_t *)realloc(ac->word_byte_lens, sz_bl);
        Py_ssize_t *ncl = (Py_ssize_t *)realloc(ac->word_char_lens, sz_cl);
        if (!nw || !nbl || !ncl) {
            if (nw) ac->words = nw;
            if (nbl) ac->word_byte_lens = nbl;
            if (ncl) ac->word_char_lens = ncl;
            PyErr_NoMemory();
            return -1;
        }
        ac->words = nw;
        ac->word_byte_lens = nbl;
        ac->word_char_lens = ncl;
        ac->words_cap = new_cap;
    }

    if (PySet_Add(ac->seen_set, word) < 0) return -1;
    Py_INCREF(word);
    ac->words[ac->num_words] = word;
    ac->word_byte_lens[ac->num_words] = (uint32_t)byte_len;
    ac->word_char_lens[ac->num_words] = char_len;
    ac->num_words++;
    ac->unique_words++;
    ac->mode = new_mode;
    if ((uint32_t)byte_len < ac->min_byte_len) {
        ac->min_byte_len = (uint32_t)byte_len;
    }
    return 0;
}

static int add_one_word(NativeACObject *ac, PyObject *word) {
    if (ac->busy) {
        PyErr_SetString(PyExc_RuntimeError, "reentrant call to automaton is not allowed");
        return -1;
    }
    ac->busy = 1;
    int rc = add_one_word_inner(ac, word);
    ac->busy = 0;
    return rc;
}

static PyObject *NativeAC_add(NativeACObject *ac, PyObject *word) {
    if (add_one_word(ac, word) < 0) return NULL;
    Py_RETURN_NONE;
}

static PyObject *NativeAC_add_all(NativeACObject *ac, PyObject *iterable) {
    PyObject *it = PyObject_GetIter(iterable);
    if (!it) return NULL;
    PyObject *item;
    while ((item = PyIter_Next(it)) != NULL) {
        int rc = add_one_word(ac, item);
        Py_DECREF(item);
        if (rc < 0) { Py_DECREF(it); return NULL; }
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

static inline const uint8_t *get_word_bytes(const NativeACObject *ac, uint32_t idx, Py_ssize_t *out_len) {
    PyObject *w = ac->words[idx];
    if (ac->mode == MODE_BYTES) {
        *out_len = PyBytes_GET_SIZE(w);
        return (const uint8_t *)PyBytes_AS_STRING(w);
    }
    if (ac->mode == MODE_STR_ASCII) {
        *out_len = PyUnicode_GET_LENGTH(w);
        return (const uint8_t *)PyUnicode_1BYTE_DATA(w);
    }
    return (const uint8_t *)PyUnicode_AsUTF8AndSize(w, out_len);
}

static int try_build_vpermb_luts(NativeACObject *ac, const uint32_t *unique_ids, uint32_t unique_words, int depth, int is_fat) {
    uint8_t bmin[4] = {255, 255, 255, 255};
    uint8_t bmax[4] = {0, 0, 0, 0};
    for (uint32_t u = 0; u < unique_words; u++) {
        Py_ssize_t blen = 0;
        const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
        for (int d = 0; d < depth; d++) {
            if (b[d] < bmin[d]) bmin[d] = b[d];
            if (b[d] > bmax[d]) bmax[d] = b[d];
        }
    }
    for (int d = 0; d < depth; d++) {
        if ((unsigned)bmax[d] - (unsigned)bmin[d] >= 64u) return 0;
    }

    memset(ac->vpermb_lut0, 0, sizeof(ac->vpermb_lut0));
    memset(ac->vpermb_lut1, 0, sizeof(ac->vpermb_lut1));
    for (int d = 0; d < depth; d++) ac->vpermb_min[d] = bmin[d];

    for (uint32_t u = 0; u < unique_words; u++) {
        Py_ssize_t blen = 0;
        const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
        if (!is_fat) {
            uint8_t bit = (uint8_t)(1u << (u & 7u));
            for (int d = 0; d < depth; d++) {
                ac->vpermb_lut0[d][b[d] - bmin[d]] |= bit;
            }
        } else {
            uint32_t bucket = u & 15u;
            uint8_t bit = (uint8_t)(1u << (bucket & 7u));
            for (int d = 0; d < depth; d++) {
                if (bucket < 8) ac->vpermb_lut0[d][b[d] - bmin[d]] |= bit;
                else            ac->vpermb_lut1[d][b[d] - bmin[d]] |= bit;
            }
        }
    }
    return 1;
}

typedef struct {
    uint8_t  cls;
    uint32_t to;
    uint32_t next_edge;
} BuildEdge;

static int cmp_nfa_edge(const void *a, const void *b) {
    return (int)((const NFAEdge *)a)->cls - (int)((const NFAEdge *)b)->cls;
}

static PyObject *NativeAC_build(NativeACObject *ac, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"deterministic", NULL};
    int deterministic = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|p", kwlist, &deterministic)) {
        return NULL;
    }
    if (ac->busy) {
        PyErr_SetString(PyExc_RuntimeError, "reentrant call to automaton is not allowed");
        return NULL;
    }
    if (ac->built) {
        PyErr_SetString(PyExc_AssertionError, "already built");
        return NULL;
    }

    ac->deterministic = deterministic;

    if (ac->num_words == 0) {
        memset(ac->byte_class, 0, 256);
        ac->num_classes = 1;
        ac->num_states = 1;
        ac->match_start = 1;
        ac->match_thresh = 1;
        ac->unique_words = 0;
        ac->out_pat = (int32_t *)malloc(sizeof(int32_t));
        ac->out_link = (uint32_t *)calloc(1, sizeof(uint32_t));
        ac->out_count = (uint32_t *)calloc(1, sizeof(uint32_t));
        ac->dfa16 = (uint16_t *)calloc(1, sizeof(uint16_t));
        if (!ac->out_pat || !ac->out_link || !ac->out_count || !ac->dfa16) {
            free_automaton_data(ac);
            return PyErr_NoMemory();
        }
        ac->out_pat[0] = -1;
        ac->engine = ENG_DFA16;
        ac->pf_type = PF_NONE;
        Py_CLEAR(ac->seen_set);
        ac->built = 1;
        Py_RETURN_NONE;
    }

    /* 1. Compute alphabet equivalence classes & overflow-checked total byte length */
    uint8_t used[256];
    memset(used, 0, 256);
    uint64_t total_bytes_u64 = 0;
    for (uint32_t i = 0; i < ac->num_words; i++) {
        Py_ssize_t blen = 0;
        const uint8_t *b = get_word_bytes(ac, i, &blen);
        if (!b) return NULL;
        if ((uint64_t)blen > MAX_TRIE_NODES - total_bytes_u64) {
            PyErr_SetString(PyExc_OverflowError, "total pattern bytes exceed 32-bit state limit");
            return NULL;
        }
        total_bytes_u64 += (uint64_t)blen;
        for (Py_ssize_t j = 0; j < blen; j++) used[b[j]] = 1;
    }

    if (total_bytes_u64 + 1ULL > (uint64_t)SIZE_MAX) {
        return PyErr_NoMemory();
    }
    size_t max_states = (size_t)(total_bytes_u64 + 1ULL);

    size_t sz_head, sz_out_pat, sz_edges, sz_uids;
    if (!safe_mul_size(max_states, sizeof(uint32_t), &sz_head) ||
        !safe_mul_size(max_states, sizeof(int32_t), &sz_out_pat) ||
        !safe_mul_size(max_states, sizeof(BuildEdge), &sz_edges) ||
        !safe_mul_size(ac->num_words, sizeof(uint32_t), &sz_uids)) {
        return PyErr_NoMemory();
    }

    uint32_t used_count = 0;
    for (int c = 0; c < 256; c++) used_count += used[c];
    uint32_t ncls;
    if (used_count == 256) {
        for (int c = 0; c < 256; c++) ac->byte_class[c] = (uint8_t)c;
        ncls = 256;
    } else {
        ncls = 1;
        for (int c = 0; c < 256; c++) {
            ac->byte_class[c] = used[c] ? (uint8_t)(ncls++) : 0;
        }
    }
    ac->num_classes = ncls;

    /* 2. Build compact linked-list trie in O(total_bytes) */
    uint32_t *head = (uint32_t *)calloc(max_states, sizeof(uint32_t));
    int32_t  *t_out_pat = (int32_t *)malloc(sz_out_pat);
    BuildEdge *edges = (BuildEdge *)malloc(sz_edges);
    uint32_t *unique_ids = (uint32_t *)malloc(sz_uids);
    if (!head || !t_out_pat || !edges || !unique_ids) {
        free(head); free(t_out_pat); free(edges); free(unique_ids);
        return PyErr_NoMemory();
    }
    for (size_t i = 0; i < max_states; i++) t_out_pat[i] = -1;

    uint32_t num_states = 1;
    uint32_t num_edges = 0;
    uint32_t unique_words = 0;

    for (uint32_t i = 0; i < ac->num_words; i++) {
        Py_ssize_t blen = 0;
        const uint8_t *b = get_word_bytes(ac, i, &blen);
        uint32_t s = 0;
        for (Py_ssize_t j = 0; j < blen; j++) {
            uint8_t c = ac->byte_class[b[j]];
            uint32_t e = head[s];
            uint32_t found = 0;
            while (e != 0) {
                if (edges[e].cls == c) { found = edges[e].to; break; }
                e = edges[e].next_edge;
            }
            if (found != 0) {
                s = found;
            } else {
                uint32_t ns = num_states++;
                num_edges++;
                edges[num_edges].cls = c;
                edges[num_edges].to = ns;
                edges[num_edges].next_edge = head[s];
                head[s] = num_edges;
                s = ns;
            }
        }
        if (t_out_pat[s] < 0) {
            t_out_pat[s] = (int32_t)i;
            unique_ids[unique_words++] = i;
        }
    }
    ac->unique_words = unique_words;

    /* 3. BFS: failure links, output suffix links & output counts */
    size_t sz_states_u32;
    if (!safe_mul_size(num_states, sizeof(uint32_t), &sz_states_u32)) {
        free(head); free(t_out_pat); free(edges); free(unique_ids);
        return PyErr_NoMemory();
    }
    uint32_t *queue = (uint32_t *)malloc(sz_states_u32);
    uint32_t *fail  = (uint32_t *)calloc(num_states, sizeof(uint32_t));
    uint32_t *t_out_link  = (uint32_t *)calloc(num_states, sizeof(uint32_t));
    uint32_t *t_out_count = (uint32_t *)calloc(num_states, sizeof(uint32_t));
    if (!queue || !fail || !t_out_link || !t_out_count) {
        free(head); free(t_out_pat); free(edges); free(unique_ids);
        free(queue); free(fail); free(t_out_link); free(t_out_count);
        return PyErr_NoMemory();
    }

    uint32_t qhead = 0, qtail = 0;
    queue[qtail++] = 0;
    for (uint32_t e = head[0]; e != 0; e = edges[e].next_edge) {
        uint32_t s = edges[e].to;
        fail[s] = 0;
        t_out_count[s] = (t_out_pat[s] >= 0) ? 1u : 0u;
        queue[qtail++] = s;
    }
    qhead = 1;

    while (qhead < qtail) {
        uint32_t r = queue[qhead++];
        for (uint32_t e = head[r]; e != 0; e = edges[e].next_edge) {
            uint8_t a = edges[e].cls;
            uint32_t s = edges[e].to;
            queue[qtail++] = s;

            uint32_t st = fail[r];
            uint32_t fs = 0;
            while (1) {
                uint32_t fe = head[st];
                while (fe != 0) {
                    if (edges[fe].cls == a) { fs = edges[fe].to; break; }
                    fe = edges[fe].next_edge;
                }
                if (fs != 0 || st == 0) break;
                st = fail[st];
            }
            fail[s] = fs;
            t_out_link[s] = (t_out_pat[fs] >= 0) ? fs : t_out_link[fs];
            t_out_count[s] = ((t_out_pat[s] >= 0) ? 1u : 0u) + t_out_count[fs];
        }
    }

    /* 4. Reorder states: non-matching first, matching at the end */
    uint32_t *remap = (uint32_t *)malloc(sz_states_u32);
    if (!remap) {
        free(head); free(t_out_pat); free(edges); free(unique_ids);
        free(queue); free(fail); free(t_out_link); free(t_out_count);
        return PyErr_NoMemory();
    }

    uint32_t non_match_idx = 1;
    uint32_t match_count = 0;
    for (uint32_t s = 1; s < num_states; s++) {
        if (t_out_count[s] > 0) match_count++;
    }
    uint32_t match_start = num_states - match_count;
    uint32_t match_idx = match_start;

    remap[0] = 0;
    for (uint32_t s = 1; s < num_states; s++) {
        if (t_out_count[s] > 0) remap[s] = match_idx++;
        else                    remap[s] = non_match_idx++;
    }

    ac->num_states = num_states;
    ac->match_start = match_start;
    ac->out_pat = (int32_t *)malloc(sz_states_u32);
    ac->out_link = (uint32_t *)calloc(num_states, sizeof(uint32_t));
    ac->out_count = (uint32_t *)calloc(num_states, sizeof(uint32_t));
    if (!ac->out_pat || !ac->out_link || !ac->out_count) {
        free(head); free(t_out_pat); free(edges); free(unique_ids);
        free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
        free_automaton_data(ac);
        return PyErr_NoMemory();
    }

    for (uint32_t s = 0; s < num_states; s++) {
        uint32_t rs = remap[s];
        ac->out_pat[rs] = t_out_pat[s];
        ac->out_link[rs] = t_out_link[s] ? remap[t_out_link[s]] : 0;
        ac->out_count[rs] = t_out_count[s];
    }

    /* 5. Materialize Flat DFA16, Flat DFA32, or Compact NFA */
    uint64_t table_entries = (uint64_t)num_states * (uint64_t)ncls;
    if (deterministic && table_entries > 134217728ULL) {
        free(head); free(t_out_pat); free(edges); free(unique_ids);
        free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
        free_automaton_data(ac);
        PyErr_SetString(PyExc_MemoryError,
                        "deterministic DFA exceeds 512 MiB limit; call build(deterministic=False)");
        return NULL;
    }

    if (table_entries <= 65535ULL) {
        ac->engine = ENG_DFA16;
        ac->match_thresh = match_start * ncls;
        ac->dfa16 = (uint16_t *)calloc((size_t)table_entries, sizeof(uint16_t));
        if (!ac->dfa16) {
            free(head); free(t_out_pat); free(edges); free(unique_ids);
            free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
            free_automaton_data(ac);
            return PyErr_NoMemory();
        }
        for (uint32_t e = head[0]; e != 0; e = edges[e].next_edge) {
            ac->dfa16[edges[e].cls] = (uint16_t)(remap[edges[e].to] * ncls);
        }
        for (uint32_t q = 1; q < qtail; q++) {
            uint32_t orig_s = queue[q];
            uint32_t rs = remap[orig_s];
            uint32_t rfs = remap[fail[orig_s]];
            uint16_t *dst = ac->dfa16 + (size_t)rs * ncls;
            const uint16_t *src = ac->dfa16 + (size_t)rfs * ncls;
            memcpy(dst, src, (size_t)ncls * sizeof(uint16_t));
            for (uint32_t e = head[orig_s]; e != 0; e = edges[e].next_edge) {
                dst[edges[e].cls] = (uint16_t)(remap[edges[e].to] * ncls);
            }
        }
    } else if (table_entries <= 8388608ULL || deterministic) {
        size_t sz_dfa32;
        if (table_entries > (uint64_t)SIZE_MAX ||
            !safe_mul_size((size_t)table_entries, sizeof(uint32_t), &sz_dfa32)) {
            free(head); free(t_out_pat); free(edges); free(unique_ids);
            free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
            free_automaton_data(ac);
            return PyErr_NoMemory();
        }
        ac->engine = ENG_DFA32;
        ac->match_thresh = match_start * ncls;
        ac->dfa32 = (uint32_t *)calloc((size_t)table_entries, sizeof(uint32_t));
        if (!ac->dfa32) {
            free(head); free(t_out_pat); free(edges); free(unique_ids);
            free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
            free_automaton_data(ac);
            return PyErr_NoMemory();
        }
        for (uint32_t e = head[0]; e != 0; e = edges[e].next_edge) {
            ac->dfa32[edges[e].cls] = remap[edges[e].to] * ncls;
        }
        for (uint32_t q = 1; q < qtail; q++) {
            uint32_t orig_s = queue[q];
            uint32_t rs = remap[orig_s];
            uint32_t rfs = remap[fail[orig_s]];
            uint32_t *dst = ac->dfa32 + (size_t)rs * ncls;
            const uint32_t *src = ac->dfa32 + (size_t)rfs * ncls;
            memcpy(dst, src, (size_t)ncls * sizeof(uint32_t));
            for (uint32_t e = head[orig_s]; e != 0; e = edges[e].next_edge) {
                dst[edges[e].cls] = remap[edges[e].to] * ncls;
            }
        }
    } else {
        size_t sz_nfa_edges;
        if (!safe_mul_size(num_edges ? num_edges : 1u, sizeof(NFAEdge), &sz_nfa_edges)) {
            free(head); free(t_out_pat); free(edges); free(unique_ids);
            free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
            free_automaton_data(ac);
            return PyErr_NoMemory();
        }
        ac->engine = ENG_NFA;
        ac->match_thresh = match_start;
        ac->nfa_fail = (uint32_t *)malloc(sz_states_u32);
        ac->nfa_edge_off = (uint32_t *)calloc((size_t)num_states + 1u, sizeof(uint32_t));
        ac->nfa_edges = (NFAEdge *)malloc(sz_nfa_edges);
        if (!ac->nfa_fail || !ac->nfa_edge_off || !ac->nfa_edges) {
            free(head); free(t_out_pat); free(edges); free(unique_ids);
            free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);
            free_automaton_data(ac);
            return PyErr_NoMemory();
        }
        for (uint32_t s = 0; s < num_states; s++) {
            uint32_t rs = remap[s];
            ac->nfa_fail[rs] = remap[fail[s]];
            uint32_t cnt = 0;
            for (uint32_t e = head[s]; e != 0; e = edges[e].next_edge) cnt++;
            ac->nfa_edge_off[rs + 1] = cnt;
        }
        for (uint32_t rs = 0; rs < num_states; rs++) {
            ac->nfa_edge_off[rs + 1] += ac->nfa_edge_off[rs];
        }
        for (uint32_t s = 0; s < num_states; s++) {
            uint32_t rs = remap[s];
            uint32_t off = ac->nfa_edge_off[rs];
            uint32_t k = 0;
            for (uint32_t e = head[s]; e != 0; e = edges[e].next_edge) {
                ac->nfa_edges[off + k].cls = edges[e].cls;
                ac->nfa_edges[off + k].next = remap[edges[e].to];
                k++;
            }
            if (k > 1) qsort(ac->nfa_edges + off, k, sizeof(NFAEdge), cmp_nfa_edge);
        }
    }

    free(head); free(t_out_pat); free(edges);
    free(queue); free(fail); free(t_out_link); free(t_out_count); free(remap);

    /* 6. Build automatic multi-tier prefilter */
    ac->pf_type = PF_NONE;
    ac->has_vpermb_lut = 0;
    if (ac->engine != ENG_NFA) {
        uint8_t first_seen[256];
        memset(first_seen, 0, 256);
        uint32_t n_first = 0;
        uint8_t first_list[4];
        for (uint32_t u = 0; u < unique_words; u++) {
            Py_ssize_t blen = 0;
            const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
            if (!first_seen[b[0]]) {
                first_seen[b[0]] = 1;
                if (n_first < 4) first_list[n_first] = b[0];
                n_first++;
            }
        }

        if (unique_words == 1 && ac->min_byte_len >= 2 && (g_has_avx512bw || g_has_avx2)) {
            Py_ssize_t blen = 0;
            const uint8_t *b = get_word_bytes(ac, unique_ids[0], &blen);
            ac->pf_type = PF_PAIR;
            ac->pf_bytes[0] = b[0];
            ac->pf_bytes[1] = b[blen - 1];
            ac->pf_pair_off = (uint32_t)(blen - 1);
        } else if (n_first == 1) {
            ac->pf_type = PF_BYTE1;
            ac->pf_bytes[0] = first_list[0];
        } else if (n_first == 2 && (g_has_avx512bw || g_has_avx2)) {
            ac->pf_type = PF_BYTE2;
            ac->pf_bytes[0] = first_list[0];
            ac->pf_bytes[1] = first_list[1];
        } else if (n_first == 3 && (g_has_avx512bw || g_has_avx2)) {
            ac->pf_type = PF_BYTE3;
            ac->pf_bytes[0] = first_list[0];
            ac->pf_bytes[1] = first_list[1];
            ac->pf_bytes[2] = first_list[2];
        } else if ((g_has_avx512bw || g_has_avx2) && unique_words <= 16 &&
                   (ac->min_byte_len >= 2 || n_first <= 16)) {
            memset(ac->teddy_lo, 0, sizeof(ac->teddy_lo));
            memset(ac->teddy_hi, 0, sizeof(ac->teddy_hi));
            int depth = (ac->min_byte_len >= 3) ? 3 : (ac->min_byte_len == 2 ? 2 : 1);
            for (uint32_t u = 0; u < unique_words; u++) {
                Py_ssize_t blen = 0;
                const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
                uint8_t bit = (uint8_t)(1u << (u & 7u));
                for (int d = 0; d < depth; d++) {
                    ac->teddy_lo[d][b[d] & 0x0Fu] |= bit;
                    ac->teddy_hi[d][(b[d] >> 4) & 0x0Fu] |= bit;
                }
            }
            if (depth == 3 && g_has_avx512vbmi) {
                ac->has_vpermb_lut = try_build_vpermb_luts(ac, unique_ids, unique_words, 3, 0);
            }
            ac->pf_type = (depth == 3) ? PF_TEDDY3 : (depth == 2 ? PF_TEDDY2 : PF_TEDDY1);
        } else if ((g_has_avx512bw || g_has_avx2) &&
                   ((ac->min_byte_len >= 4 && unique_words <= 40) ||
                    (ac->min_byte_len == 3 && unique_words <= 40))) {
            uint8_t lo16[4][32];
            uint8_t hi16[4][32];
            memset(lo16, 0, sizeof(lo16));
            memset(hi16, 0, sizeof(hi16));
            int depth = (ac->min_byte_len >= 4 && unique_words > 24) ? 4 : 3;
            for (uint32_t u = 0; u < unique_words; u++) {
                Py_ssize_t blen = 0;
                const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
                uint32_t bucket = u & 15u;
                uint32_t half = (bucket >> 3) * 16u;
                uint8_t bit = (uint8_t)(1u << (bucket & 7u));
                for (int d = 0; d < depth; d++) {
                    lo16[d][half + (b[d] & 0x0Fu)] |= bit;
                    hi16[d][half + ((b[d] >> 4) & 0x0Fu)] |= bit;
                }
            }
            for (int d = 0; d < depth; d++) {
                memcpy(ac->fteddy_lo256[d], lo16[d], 32);
                memcpy(ac->fteddy_hi256[d], hi16[d], 32);
                memcpy(ac->fteddy_lo512[d] + 0,  lo16[d] + 0,  16);
                memcpy(ac->fteddy_lo512[d] + 16, lo16[d] + 0,  16);
                memcpy(ac->fteddy_lo512[d] + 32, lo16[d] + 16, 16);
                memcpy(ac->fteddy_lo512[d] + 48, lo16[d] + 16, 16);
                memcpy(ac->fteddy_hi512[d] + 0,  hi16[d] + 0,  16);
                memcpy(ac->fteddy_hi512[d] + 16, hi16[d] + 0,  16);
                memcpy(ac->fteddy_hi512[d] + 32, hi16[d] + 16, 16);
                memcpy(ac->fteddy_hi512[d] + 48, hi16[d] + 16, 16);
            }
            if (g_has_avx512vbmi) {
                ac->has_vpermb_lut = try_build_vpermb_luts(ac, unique_ids, unique_words, depth, 1);
            }
            ac->pf_type = (depth == 4) ? PF_FATTEDDY4 : PF_FATTEDDY3;
        } else if (ac->min_byte_len >= 4) {
            uint32_t m = ac->min_byte_len;
            uint32_t wm_bits;
            if (unique_words <= 150)       wm_bits = 15u;
            else if (unique_words <= 600)  wm_bits = 16u;
            else if (unique_words <= 3000) wm_bits = 18u;
            else                           wm_bits = 20u;
            uint32_t wm_size = 1u << wm_bits;
            uint32_t wm_rshift = 32u - wm_bits;
            uint8_t max_shift = (m - 3u > 255u) ? 255u : (uint8_t)(m - 3u);
            uint8_t *sh = (uint8_t *)malloc(wm_size);
            uint64_t *bl = (uint64_t *)calloc(BLOOM_WORDS, sizeof(uint64_t));
            if (sh && bl) {
                memset(sh, max_shift, wm_size);
                uint32_t zero_slots = 0;
                for (uint32_t u = 0; u < unique_words; u++) {
                    Py_ssize_t blen = 0;
                    const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
                    uint32_t bh = bloom_hash4(b);
                    bl[bh >> 6] |= (1ULL << (bh & 63u));
                    for (uint32_t j = 0; j + 4 <= m; j++) {
                        uint32_t h = wm_hash4(b + j, wm_rshift);
                        uint32_t dist = (m - 4u) - j;
                        uint8_t s = (dist > 255u) ? 255u : (uint8_t)dist;
                        if (s < sh[h]) {
                            if (s == 0 && sh[h] != 0) zero_slots++;
                            sh[h] = s;
                        }
                    }
                }
                if (zero_slots < (wm_size / 4u)) {
                    ac->wm_shift = sh;
                    ac->wm_bloom = bl;
                    ac->wm_m = m;
                    ac->wm_rshift = wm_rshift;
                    ac->pf_type = PF_WUMANBER4;
                } else {
                    free(sh);
                    free(bl);
                }
            } else {
                free(sh);
                free(bl);
            }
        } else if (ac->min_byte_len == 3 && unique_words <= 1500) {
            uint32_t m = ac->min_byte_len;
            uint8_t *sh = (uint8_t *)malloc(WM3_SIZE);
            if (sh) {
                memset(sh, 1, WM3_SIZE);
                uint32_t zero_slots = 0;
                for (uint32_t u = 0; u < unique_words; u++) {
                    Py_ssize_t blen = 0;
                    const uint8_t *b = get_word_bytes(ac, unique_ids[u], &blen);
                    uint32_t h = wm_hash3(b);
                    if (sh[h] != 0) { sh[h] = 0; zero_slots++; }
                }
                if (zero_slots < (WM3_SIZE / 4u)) {
                    ac->wm_shift = sh;
                    ac->wm_m = m;
                    ac->pf_type = PF_WUMANBER3;
                } else {
                    free(sh);
                }
            }
        }
    }

    free(unique_ids);
    Py_CLEAR(ac->seen_set);
    ac->built = 1;
    Py_RETURN_NONE;
}

static PyObject *NativeAC_search(NativeACObject *ac, PyObject *text) {
    if (!ac->built) {
        PyErr_SetString(PyExc_AssertionError, "you need to build the automata before searching");
        return NULL;
    }

    SearchIterObject *it = PyObject_GC_New(SearchIterObject, &SearchIterType);
    if (!it) return NULL;
    it->ac = NULL;
    it->text_obj = NULL;
    it->has_view = 0;
    it->buf = NULL;
    it->len = 0;
    it->is_utf8 = 0;
    it->exhausted = 0;
    it->pos = 0;
    it->state = 0;
    it->pending_out = 0;
    it->last_byte_pos = 0;
    it->last_char_pos = 0;

    TextView tv;
    if (acquire_text_view(ac, text, &tv, &it->view) < 0) {
        PyObject_GC_Del(it);
        return NULL;
    }

    Py_INCREF(ac);
    Py_INCREF(text);
    it->ac = ac;
    it->text_obj = text;
    it->has_view = tv.has_view;
    it->buf = tv.buf;
    it->len = tv.len;
    it->is_utf8 = tv.is_utf8;
    PyObject_GC_Track(it);
    return (PyObject *)it;
}

static PyObject *NativeAC_search_all(NativeACObject *ac, PyObject *text) {
    if (!ac->built) {
        PyErr_SetString(PyExc_AssertionError, "you need to build the automata before searching");
        return NULL;
    }

    Py_buffer view_storage;
    TextView tv;
    if (acquire_text_view(ac, text, &tv, &view_storage) < 0) return NULL;

    PyObject *result = PyList_New(0);
    if (!result) { release_text_view(&tv); return NULL; }

    ScanCursor cur = {tv.buf, tv.len, 0, 0, 0};
    size_t last_byte_pos = 0;
    Py_ssize_t last_char_pos = 0;

    while (scan_next(ac, &cur)) {
        uint32_t s = cur.pending_out;
        while (s != 0) {
            int32_t pid = ac->out_pat[s];
            s = ac->out_link[s];
            if (pid >= 0) {
                Py_ssize_t start_idx;
                if (UNLIKELY(tv.is_utf8)) {
                    if (cur.pos > last_byte_pos) {
                        last_char_pos += count_utf8_chars(tv.buf + last_byte_pos, cur.pos - last_byte_pos);
                        last_byte_pos = cur.pos;
                    }
                    start_idx = last_char_pos - ac->word_char_lens[pid];
                } else {
                    start_idx = (Py_ssize_t)cur.pos - ac->word_char_lens[pid];
                }
                PyObject *idx_obj = PyLong_FromSsize_t(start_idx);
                PyObject *tup = idx_obj ? PyTuple_New(2) : NULL;
                if (UNLIKELY(!tup)) {
                    Py_XDECREF(idx_obj);
                    Py_DECREF(result);
                    release_text_view(&tv);
                    return NULL;
                }
                PyObject *word = ac->words[pid];
                Py_INCREF(word);
                PyTuple_SET_ITEM(tup, 0, word);
                PyTuple_SET_ITEM(tup, 1, idx_obj);
                if (UNLIKELY(PyList_Append(result, tup) < 0)) {
                    Py_DECREF(tup);
                    Py_DECREF(result);
                    release_text_view(&tv);
                    return NULL;
                }
                Py_DECREF(tup);
            }
        }
    }

    release_text_view(&tv);
    return result;
}

static uint64_t run_count_loop(const NativeACObject *ac, const uint8_t *buf, size_t len) {
    if (ac->engine == ENG_DFA16 && ac->pf_type == PF_NONE) {
        return count_dfa16_inline(ac, buf, len);
    }
    if (ac->engine == ENG_DFA32 && ac->pf_type == PF_NONE) {
        return count_dfa32_inline(ac, buf, len);
    }
    uint64_t total = 0;
    ScanCursor cur = {buf, len, 0, 0, 0};
    while (scan_next(ac, &cur)) {
        total += ac->out_count[cur.pending_out];
    }
    return total;
}

static PyObject *NativeAC_count(NativeACObject *ac, PyObject *text) {
    if (!ac->built) {
        PyErr_SetString(PyExc_AssertionError, "you need to build the automata before searching");
        return NULL;
    }

    Py_buffer view_storage;
    TextView tv;
    if (acquire_text_view(ac, text, &tv, &view_storage) < 0) return NULL;

    uint64_t total = 0;
    if (!tv.is_mutable) {
        Py_BEGIN_ALLOW_THREADS
        total = run_count_loop(ac, tv.buf, tv.len);
        Py_END_ALLOW_THREADS
    } else {
        /* Hold GIL for mutable buffers (e.g. bytearray) to prevent concurrent mutation */
        total = run_count_loop(ac, tv.buf, tv.len);
    }

    release_text_view(&tv);
    return PyLong_FromUnsignedLongLong(total);
}

static PyObject *NativeAC_contains(NativeACObject *ac, PyObject *text) {
    if (!ac->built) {
        PyErr_SetString(PyExc_AssertionError, "you need to build the automata before searching");
        return NULL;
    }

    Py_buffer view_storage;
    TextView tv;
    if (acquire_text_view(ac, text, &tv, &view_storage) < 0) return NULL;

    int found = 0;
    ScanCursor cur = {tv.buf, tv.len, 0, 0, 0};
    if (!tv.is_mutable) {
        Py_BEGIN_ALLOW_THREADS
        found = scan_next(ac, &cur);
        Py_END_ALLOW_THREADS
    } else {
        found = scan_next(ac, &cur);
    }

    release_text_view(&tv);
    return PyBool_FromLong(found);
}

static PyObject *NativeAC_find_first(NativeACObject *ac, PyObject *text) {
    if (!ac->built) {
        PyErr_SetString(PyExc_AssertionError, "you need to build the automata before searching");
        return NULL;
    }

    Py_buffer view_storage;
    TextView tv;
    if (acquire_text_view(ac, text, &tv, &view_storage) < 0) return NULL;

    ScanCursor cur = {tv.buf, tv.len, 0, 0, 0};
    int found = 0;
    if (!tv.is_mutable) {
        Py_BEGIN_ALLOW_THREADS
        found = scan_next(ac, &cur);
        Py_END_ALLOW_THREADS
    } else {
        found = scan_next(ac, &cur);
    }

    if (!found) {
        release_text_view(&tv);
        Py_RETURN_NONE;
    }

    uint32_t s = cur.pending_out;
    int32_t pid = -1;
    while (s != 0) {
        if (ac->out_pat[s] >= 0) { pid = ac->out_pat[s]; break; }
        s = ac->out_link[s];
    }

    Py_ssize_t start_idx;
    if (tv.is_utf8) {
        start_idx = count_utf8_chars(tv.buf, cur.pos) - ac->word_char_lens[pid];
    } else {
        start_idx = (Py_ssize_t)cur.pos - ac->word_char_lens[pid];
    }

    release_text_view(&tv);
    PyObject *idx_obj = PyLong_FromSsize_t(start_idx);
    if (!idx_obj) return NULL;
    PyObject *tup = PyTuple_New(2);
    if (!tup) { Py_DECREF(idx_obj); return NULL; }
    PyObject *word = ac->words[pid];
    Py_INCREF(word);
    PyTuple_SET_ITEM(tup, 0, word);
    PyTuple_SET_ITEM(tup, 1, idx_obj);
    return tup;
}

typedef struct {
    size_t   start;
    size_t   end;
    int32_t  pid;
} SpanMatch;

static int cmp_span_match(const void *a, const void *b) {
    const SpanMatch *x = (const SpanMatch *)a;
    const SpanMatch *y = (const SpanMatch *)b;
    if (x->start != y->start) return (x->start < y->start) ? -1 : 1;
    if (x->end != y->end) return (x->end > y->end) ? -1 : 1;
    return 0;
}

static int collect_sorted_spans(const NativeACObject *ac, const uint8_t *buf, size_t len,
                                SpanMatch **out_spans, size_t *out_n) {
    SpanMatch *spans = NULL;
    size_t n_spans = 0, cap = 0;
    ScanCursor cur = {buf, len, 0, 0, 0};
    while (scan_next(ac, &cur)) {
        uint32_t s = cur.pending_out;
        while (s != 0) {
            int32_t pid = ac->out_pat[s];
            s = ac->out_link[s];
            if (pid >= 0) {
                if (n_spans == cap) {
                    size_t ncap = cap ? cap * 2 : 64;
                    size_t sz;
                    if (ncap < cap || !safe_mul_size(ncap, sizeof(SpanMatch), &sz)) {
                        free(spans);
                        return -1;
                    }
                    SpanMatch *ns = (SpanMatch *)realloc(spans, sz);
                    if (!ns) { free(spans); return -1; }
                    spans = ns;
                    cap = ncap;
                }
                spans[n_spans].start = cur.pos - ac->word_byte_lens[pid];
                spans[n_spans].end   = cur.pos;
                spans[n_spans].pid   = pid;
                n_spans++;
            }
        }
    }
    if (n_spans > 1) {
        qsort(spans, n_spans, sizeof(SpanMatch), cmp_span_match);
    }
    *out_spans = spans;
    *out_n = n_spans;
    return 0;
}

static PyObject *NativeAC_search_non_overlapping(NativeACObject *ac, PyObject *text) {
    if (!ac->built) {
        PyErr_SetString(PyExc_AssertionError, "you need to build the automata before searching");
        return NULL;
    }

    Py_buffer view_storage;
    TextView tv;
    if (acquire_text_view(ac, text, &tv, &view_storage) < 0) return NULL;

    SpanMatch *spans = NULL;
    size_t n_spans = 0;
    int rc = 0;

    if (!tv.is_mutable) {
        Py_BEGIN_ALLOW_THREADS
        rc = collect_sorted_spans(ac, tv.buf, tv.len, &spans, &n_spans);
        Py_END_ALLOW_THREADS
    } else {
        rc = collect_sorted_spans(ac, tv.buf, tv.len, &spans, &n_spans);
    }

    if (rc < 0) {
        release_text_view(&tv);
        return PyErr_NoMemory();
    }

    PyObject *result = PyList_New(0);
    if (!result) { free(spans); release_text_view(&tv); return NULL; }

    size_t last_end = 0;
    size_t last_byte_pos = 0;
    Py_ssize_t last_char_pos = 0;

    for (size_t i = 0; i < n_spans; i++) {
        if (spans[i].start < last_end) continue;
        last_end = spans[i].end;
        int32_t pid = spans[i].pid;

        Py_ssize_t start_idx;
        if (UNLIKELY(tv.is_utf8)) {
            if (spans[i].start > last_byte_pos) {
                last_char_pos += count_utf8_chars(tv.buf + last_byte_pos, spans[i].start - last_byte_pos);
                last_byte_pos = spans[i].start;
            }
            start_idx = last_char_pos;
        } else {
            start_idx = (Py_ssize_t)spans[i].start;
        }

        PyObject *idx_obj = PyLong_FromSsize_t(start_idx);
        PyObject *tup = idx_obj ? PyTuple_New(2) : NULL;
        if (UNLIKELY(!tup)) {
            Py_XDECREF(idx_obj);
            free(spans);
            Py_DECREF(result);
            release_text_view(&tv);
            return NULL;
        }
        PyObject *word = ac->words[pid];
        Py_INCREF(word);
        PyTuple_SET_ITEM(tup, 0, word);
        PyTuple_SET_ITEM(tup, 1, idx_obj);
        if (UNLIKELY(PyList_Append(result, tup) < 0)) {
            Py_DECREF(tup);
            free(spans);
            Py_DECREF(result);
            release_text_view(&tv);
            return NULL;
        }
        Py_DECREF(tup);
    }

    free(spans);
    release_text_view(&tv);
    return result;
}

static Py_ssize_t NativeAC_length(NativeACObject *ac) {
    return (Py_ssize_t)ac->unique_words;
}

static PyObject *NativeAC_info(NativeACObject *ac, PyObject *Py_UNUSED(ignored)) {
    const char *eng = ac->engine == ENG_DFA16 ? "dfa16" :
                      (ac->engine == ENG_DFA32 ? "dfa32" : "nfa");
    const char *pf = "none";
    switch (ac->pf_type) {
        case PF_PAIR:      pf = g_has_avx512bw ? "avx512_pair" : (g_has_avx2 ? "avx2_pair" : "memchr"); break;
        case PF_BYTE1:     pf = g_has_avx512bw ? "avx512_byte1" : (g_has_avx2 ? "avx2_byte1" : "memchr"); break;
        case PF_BYTE2:     pf = g_has_avx512bw ? "avx512_byte2" : (g_has_avx2 ? "avx2_byte2" : "none"); break;
        case PF_BYTE3:     pf = g_has_avx512bw ? "avx512_byte3" : (g_has_avx2 ? "avx2_byte3" : "none"); break;
        case PF_TEDDY1:    pf = g_has_avx512bw ? "avx512_teddy1" : (g_has_avx2 ? "avx2_teddy1" : "none"); break;
        case PF_TEDDY2:    pf = g_has_avx512bw ? "avx512_teddy2" : (g_has_avx2 ? "avx2_teddy2" : "none"); break;
        case PF_TEDDY3:
            if (g_has_avx512vbmi && ac->has_vpermb_lut) pf = "vpermb_teddy3";
            else pf = g_has_avx512bw ? "avx512_teddy3" : (g_has_avx2 ? "avx2_teddy3" : "none");
            break;
        case PF_FATTEDDY3:
            if (g_has_avx512vbmi && ac->has_vpermb_lut) pf = "vpermb_fatteddy3";
            else pf = g_has_avx512bw ? "avx512_fatteddy3" : (g_has_avx2 ? "avx2_fatteddy3" : "none");
            break;
        case PF_FATTEDDY4:
            if (g_has_avx512vbmi && ac->has_vpermb_lut) pf = "vpermb_fatteddy4";
            else pf = g_has_avx512bw ? "avx512_fatteddy4" : (g_has_avx2 ? "avx2_fatteddy4" : "none");
            break;
        case PF_WUMANBER3: pf = "wumanber3"; break;
        case PF_WUMANBER4: pf = "wumanber4_ilp8"; break;
    }
    return Py_BuildValue("(ssIII)", eng, pf, ac->unique_words, ac->num_states, ac->num_classes);
}

static PySequenceMethods NativeAC_as_sequence = {
    .sq_length = (lenfunc)NativeAC_length,
};

static PyMethodDef NativeAC_methods[] = {
    {"add",                    (PyCFunction)NativeAC_add,                    METH_O,
     "Add a str or bytes word to the automaton."},
    {"add_all",                (PyCFunction)NativeAC_add_all,                METH_O,
     "Add all words from an iterable."},
    {"build",                  (PyCFunction)(void (*)(void))NativeAC_build,  METH_VARARGS | METH_KEYWORDS,
     "Build the automaton."},
    {"search",                 (PyCFunction)NativeAC_search,                 METH_O,
     "Return an iterator yielding (word, start_index) pairs."},
    {"search_all",             (PyCFunction)NativeAC_search_all,             METH_O,
     "Return a list of all (word, start_index) matches."},
    {"search_non_overlapping", (PyCFunction)NativeAC_search_non_overlapping, METH_O,
     "Return a list of non-overlapping leftmost-longest (word, start_index) matches."},
    {"count",                  (PyCFunction)NativeAC_count,                  METH_O,
     "Count total matches (including overlaps) with zero Python allocations."},
    {"contains",               (PyCFunction)NativeAC_contains,               METH_O,
     "Return True if any pattern occurs in text, short-circuiting on first match."},
    {"find_first",             (PyCFunction)NativeAC_find_first,             METH_O,
     "Return the first (word, start_index) match, or None."},
    {"_info",                  (PyCFunction)NativeAC_info,                   METH_NOARGS,
     "Return (engine, prefilter, unique_words, num_states, num_classes)."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject NativeACType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name        = "_ahocora.NativeAC",
    .tp_basicsize   = sizeof(NativeACObject),
    .tp_dealloc     = (destructor)NativeAC_dealloc,
    .tp_as_sequence = &NativeAC_as_sequence,
    .tp_flags       = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse    = (traverseproc)NativeAC_traverse,
    .tp_clear       = (inquiry)NativeAC_clear,
    .tp_methods     = NativeAC_methods,
    .tp_new         = NativeAC_new,
};

static struct PyModuleDef ahocora_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_ahocora",
    .m_doc  = "High-performance native C/SIMD backend for ahocora.",
    .m_size = -1,
};

PyMODINIT_FUNC PyInit__ahocora(void) {
    detect_cpu_features();
    if (PyType_Ready(&NativeACType) < 0) return NULL;
    if (PyType_Ready(&SearchIterType) < 0) return NULL;

    PyObject *m = PyModule_Create(&ahocora_module);
    if (!m) return NULL;

    Py_INCREF(&NativeACType);
    if (PyModule_AddObject(m, "NativeAC", (PyObject *)&NativeACType) < 0) {
        Py_DECREF(&NativeACType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
