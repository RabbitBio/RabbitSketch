/**
 * FastKMV – K Minimum Values sketch with 2-bit rolling encoding + fmix.
 *
 * A reserved max-heap maintains the smallest k distinct keys. A robin-hood set
 * deduplicates candidates that pass the threshold. Replacing the root needs
 * one downward sift; successful updates do not sort or shift an entire array.
 * Ordered reads sort in place once and cache the result. If construction then
 * resumes, the next accepted key restores heap order once with make_heap.
 * finalize() sorts if necessary and frees the build-only set.
 *
 * Canonical encoding: min(forward 2-bit code, reverse-complement 2-bit code).
 * Finalizer: murmur3 fmix (default 1 round; compile with -DFASTKMV_DOUBLE_FMUX
 * for 2 rounds), 8-wide AVX-512 when available.
 *
 * Ablation: -DFASTKMV_NO_FMUX skips the finalizer and uses (canonical_code >> 11)
 * as the sketch key (testing only; expect different Jaccard accuracy).
 *
 * Jaccard estimator (standard KMV):
 *   merge two sorted sketches, take k smallest distinct values, count
 *   how many appear in both:  J ≈ common / distinct.
 */

#include "fastkmv.h"
#include "estimators/SimilarityThreshold.h"
#include "rank/CanonicalKmer.h"
#include <cmath>

// Default: single fmix (faster). Define FASTKMV_DOUBLE_FMUX for two rounds (legacy).
// Define FASTKMV_NO_FMUX to disable fmix entirely (raw canonical keys; ablation).
#ifdef FASTKMV_DOUBLE_FMUX
#define FASTKMV_FMUX_ROUNDS 2
#else
#define FASTKMV_FMUX_ROUNDS 1
#endif

#include <immintrin.h>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <cassert>
#include <climits>
#include <limits>
#include <memory>
#include <stdexcept>

using namespace Sketch;

// ═══════════════════════════════════════════════════════════════════════════
// ═══════════════════════════════════════════════════════════════════════════
// 2-bit lex encoding  (A/a→0, C/c→1, G/g→2, T/t→3; all else → 255)
// Shared with HLL and SetSketch for a unified canonical k-mer definition:
//   canonical = min(fwd_enc, rev_enc)  on the packed 2-bit integer.
// ═══════════════════════════════════════════════════════════════════════════

#define FKMV_ENC(c)   (Rank::encodeBase((uint8_t)(c)))
#define FKMV_COMP(e)  (Rank::complementBase((e)))
#define FKMV_VALID(e) (Rank::validBase((e)))

#ifdef __AVX2__
static inline __m256i avx2_mullo_epi64(__m256i a, __m256i b) {
    __m256i a_hi  = _mm256_srli_epi64(a, 32);
    __m256i b_hi  = _mm256_srli_epi64(b, 32);
    __m256i lo_lo = _mm256_mul_epu32(a, b);
    __m256i cross = _mm256_add_epi64(_mm256_mul_epu32(a_hi, b),
                                      _mm256_mul_epu32(a, b_hi));
    return _mm256_add_epi64(lo_lo, _mm256_slli_epi64(cross, 32));
}
#endif

// ═══════════════════════════════════════════════════════════════════════════
// FastKMV  –  constructor / copy / assign
// ═══════════════════════════════════════════════════════════════════════════

FastKMV::FastKMV(uint32_t k, int kmer_size, uint64_t seed)
    : k_(k), kmer_size_(kmer_size), seed_(seed),
      size_(0),
      threshold_(UINT64_MAX),
      sorted_(false),
      sealed_(false)
{
    if (k <= 1) {
        throw std::invalid_argument("FastKMV K must be greater than 1");
    }
    if (kmer_size < 1 || kmer_size > 32) {
        throw std::invalid_argument("FastKMV k-mer size must be in [1, 32]");
    }
    vals_.reset(new uint64_t[k_]);
    // Root replacement briefly holds K+1 keys before erasing the old maximum.
    keys_.reserve(static_cast<size_t>(k_) + 1);
}

FastKMV FastKMV::fromRegisters(
    uint32_t k,
    int kmer_size,
    uint64_t seed,
    const std::vector<uint64_t>& registers) {
    FastKMV result(k, kmer_size, seed);
    if (registers.size() > k)
        throw std::invalid_argument(
            "FastKMV::fromRegisters state exceeds configured K");
    for (size_t index = 0; index < registers.size(); ++index) {
        if (registers[index] > KEY_MAX)
            throw std::invalid_argument(
                "FastKMV::fromRegisters found a key wider than 53 bits");
        if (index != 0 && registers[index - 1] >= registers[index])
            throw std::invalid_argument(
                "FastKMV::fromRegisters requires sorted distinct keys");
    }
    result.size_ = static_cast<uint32_t>(registers.size());
    std::copy(registers.begin(), registers.end(), result.vals_.get());
    for (uint64_t key : registers) result.keys_.insert(key);
    if (result.size_ < k)
        std::fill(result.vals_.get() + result.size_,
                  result.vals_.get() + k, UINT64_MAX);
    result.threshold_ = result.size_ == k
        ? result.vals_[k - 1] : UINT64_MAX;
    result.sorted_ = true;
    return result;
}

Rank::HashProfile FastKMV::runtimeHashProfile() noexcept {
#ifdef FASTKMV_NO_FMUX
    return Rank::HashProfile::CanonicalBits;
#elif defined(FASTKMV_DOUBLE_FMUX)
    return Rank::HashProfile::Murmur3Fmix64Twice;
#else
    return Rank::HashProfile::Murmur3Fmix64V1;
#endif
}

FastKMV::FastKMV(const FastKMV& o)
    : k_(o.k_), kmer_size_(o.kmer_size_), seed_(o.seed_),
      vals_(new uint64_t[o.k_]),
      keys_(o.keys_),
      size_(o.size_),
      threshold_(o.threshold_),
      sorted_(o.sorted_),
      sealed_(o.sealed_)
{
    std::copy(o.vals_.get(), o.vals_.get() + size_, vals_.get());
    if (sorted_ && size_ < k_)
        std::fill(vals_.get() + size_, vals_.get() + k_, UINT64_MAX);
}

FastKMV& FastKMV::operator=(FastKMV other) {
    std::swap(k_,         other.k_);
    std::swap(kmer_size_, other.kmer_size_);
    std::swap(seed_,      other.seed_);
    std::swap(vals_,      other.vals_);
    keys_.swap(other.keys_);
    std::swap(size_,      other.size_);
    std::swap(threshold_, other.threshold_);
    std::swap(sorted_,    other.sorted_);
    std::swap(sealed_,    other.sealed_);
    return *this;
}

// ═══════════════════════════════════════════════════════════════════════════
// insertKey
//
// Threshold rejection precedes deduplication. Accepted new keys update a
// max-heap; no full sorting is needed during an uninterrupted build.
// ═══════════════════════════════════════════════════════════════════════════

void FastKMV::insertKey(uint64_t key) {
    if (key >= threshold_) return;
    if (!keys_.insert(key).second) return;
    uint64_t* v = vals_.get();
    if (sorted_) {
        // An earlier ordered read materialized the cached view in this same
        // buffer. Rebuild only when a genuinely new key will change the sketch.
        std::make_heap(v, v + size_);
        sorted_ = false;
    }

    if (size_ < k_) {
        v[size_++] = key;
        std::push_heap(v, v + size_);
    } else {
        keys_.erase(v[0]);
        // Replace the maximum with one sift-down, instead of push_heap followed
        // by pop_heap. Only the path from the root to its new position moves.
        size_t parent = 0;
        for (size_t child = 1; child < size_; child = 2 * parent + 1) {
            if (child + 1 < size_ && v[child] < v[child + 1]) ++child;
            if (v[child] <= key) break;
            v[parent] = v[child];
            parent = child;
        }
        v[parent] = key;
    }
    threshold_ = size_ == k_ ? v[0] : UINT64_MAX;
}

void FastKMV::ensureSorted() const {
    if (!sorted_) {
        uint64_t* v = vals_.get();
        std::sort(v, v + size_);
        std::fill(v + size_, v + k_, UINT64_MAX);
        sorted_ = true;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// addHash  –  hash → 53-bit integer key → insert into bottom-k
// ═══════════════════════════════════════════════════════════════════════════

void FastKMV::addHash(uint64_t h) {
#ifdef FASTKMV_NO_FMUX
    insertKey(h >> 11);
#else
    uint64_t h1 = Rank::RankStream::fmix64(h, seed_);
    insertKey(h1 >> 11);
#endif
}

// ═══════════════════════════════════════════════════════════════════════════
// update  –  2-bit lex rolling + SIMD fmix finalizer + threshold filter
// ═══════════════════════════════════════════════════════════════════════════

void FastKMV::finalize() {
    if (sealed_) return;
    ensureSorted();
    decltype(keys_)().swap(keys_);
    sealed_ = true;
}

void FastKMV::update(const char* seq, uint64_t length) {
    if (sealed_) {
        throw std::logic_error("FastKMV::update called after finalize");
    }
    if (seq == nullptr && length != 0) {
        throw std::invalid_argument("FastKMV::update sequence must not be null");
    }
    const int K = kmer_size_;
    if (length < static_cast<uint64_t>(K)) return;

    const uint64_t loc_seed = seed_;

    // ── 2-bit lex rolling init ────────────────────────────────────────────
    // canonical = min(fwd_h, rc_h) on packed 2-bit integers.
    const uint64_t kmer_mask = (K >= 32) ? UINT64_MAX
                                          : ((1ULL << (2 * K)) - 1);
    uint64_t fwd_h = 0, rc_h = 0;
    int inv = 0;
    for (int k = 0; k < K; ++k) {
        uint8_t ef = FKMV_ENC(seq[k]);
        if (!FKMV_VALID(ef)) ++inv;
        fwd_h = ((fwd_h << 2) | (FKMV_VALID(ef) ? (ef & 3u) : 0u)) & kmer_mask;
        uint8_t er = FKMV_VALID(ef) ? (FKMV_COMP(ef) & 3u) : 0u;
        rc_h  = (rc_h >> 2) | (static_cast<uint64_t>(er) << (2 * (K - 1)));
    }

    const int      lanes   = 8;
    const uint64_t N_body  = length - static_cast<uint64_t>(K);
    const uint64_t N_batch = (N_body >= 1) ? (N_body / lanes) * lanes : 0;

#if defined(__AVX512F__) && defined(__AVX512DQ__) && !defined(FASTKMV_NO_FMUX)
    const __m512i vs  = _mm512_set1_epi64((int64_t)loc_seed);
    const __m512i vc1 = _mm512_set1_epi64(0xff51afd7ed558ccdLL);
    const __m512i vc2 = _mm512_set1_epi64(0xc4ceb9fe1a85ec53LL);
#endif
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512i vthresh = _mm512_set1_epi64((int64_t)threshold_);
#elif defined(__AVX2__)
#ifndef FASTKMV_NO_FMUX
    const __m256i vs  = _mm256_set1_epi64x((long long)loc_seed);
    const __m256i vc1 = _mm256_set1_epi64x(0xff51afd7ed558ccdLL);
    const __m256i vc2 = _mm256_set1_epi64x(0xc4ceb9fe1a85ec53LL);
#endif
    const __m256i vsign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i vthresh = _mm256_set1_epi64x((long long)threshold_);
#endif

    for (uint64_t i = 0; i < N_batch; i += lanes) {
        uint64_t resv[8];
        bool     lane_valid[8];

        for (int j = 0; j < lanes; ++j) {
            const uint64_t pos = i + j;

            lane_valid[j] = (inv == 0);
            resv[j] = lane_valid[j] ? (fwd_h < rc_h ? fwd_h : rc_h) : 0;

            uint8_t ef_out = FKMV_ENC(seq[pos]);
            uint8_t ef_in  = FKMV_ENC(seq[pos + K]);
            if (!FKMV_VALID(ef_out)) --inv;
            if (!FKMV_VALID(ef_in))  ++inv;
            fwd_h = ((fwd_h << 2) | (FKMV_VALID(ef_in) ? (ef_in & 3u) : 0u)) & kmer_mask;
            uint8_t er_in = FKMV_VALID(ef_in) ? (FKMV_COMP(ef_in) & 3u) : 0u;
            rc_h  = (rc_h >> 2) | (static_cast<uint64_t>(er_in) << (2 * (K - 1)));
        }

#if defined(__AVX512F__) && defined(__AVX512DQ__)
        __mmask8 valid_mask = 0;
        for (int j = 0; j < lanes; ++j)
            if (lane_valid[j]) valid_mask |= (1u << j);
        if (!valid_mask) continue;

#ifdef FASTKMV_NO_FMUX
        __m512i vkeys = _mm512_srli_epi64(_mm512_loadu_si512((const void*)resv), 11);
#else
        __m512i vb = _mm512_loadu_si512((const void*)resv);
        __m512i va = _mm512_xor_epi64(vb, vs);
        __m512i vt = _mm512_srli_epi64(va, 33);
        vb = _mm512_xor_epi64(va, vt);
        va = _mm512_mullo_epi64(vb, vc1);
        vt = _mm512_srli_epi64(va, 33);
        vb = _mm512_xor_epi64(va, vt);
        va = _mm512_mullo_epi64(vb, vc2);
        vt = _mm512_srli_epi64(va, 33);
        vb = _mm512_xor_epi64(va, vt);

#if FASTKMV_FMUX_ROUNDS >= 2
        va = _mm512_xor_epi64(vb, vs);
        vt = _mm512_srli_epi64(va, 33);
        vb = _mm512_xor_epi64(va, vt);
        va = _mm512_mullo_epi64(vb, vc1);
        vt = _mm512_srli_epi64(va, 33);
        vb = _mm512_xor_epi64(va, vt);
        va = _mm512_mullo_epi64(vb, vc2);
        vt = _mm512_srli_epi64(va, 33);
        vb = _mm512_xor_epi64(va, vt);
#endif

        __m512i vkeys = _mm512_srli_epi64(vb, 11);
#endif
        __mmask8 pass_mask = _mm512_mask_cmp_epu64_mask(
            valid_mask, vkeys, vthresh, _MM_CMPINT_LT);

        if (pass_mask) {
            uint64_t keyv[8];
            _mm512_storeu_si512(keyv, vkeys);
            while (pass_mask) {
                int j = __builtin_ctz(pass_mask);
                pass_mask &= pass_mask - 1;
                insertKey(keyv[j]);
            }
            vthresh = _mm512_set1_epi64((int64_t)threshold_);
        }
#elif defined(__AVX2__)
        for (int half = 0; half < 2; ++half) {
            const int base = half * 4;
            if (!(lane_valid[base]|lane_valid[base+1]|lane_valid[base+2]|lane_valid[base+3]))
                continue;

#ifdef FASTKMV_NO_FMUX
            __m256i vkeys = _mm256_srli_epi64(
                _mm256_loadu_si256((const __m256i*)(resv + base)), 11);
#else
            __m256i vb = _mm256_loadu_si256((const __m256i*)(resv + base));
            __m256i va = _mm256_xor_si256(vb, vs);
            __m256i vt = _mm256_srli_epi64(va, 33);
            vb = _mm256_xor_si256(va, vt);
            va = avx2_mullo_epi64(vb, vc1);
            vt = _mm256_srli_epi64(va, 33);
            vb = _mm256_xor_si256(va, vt);
            va = avx2_mullo_epi64(vb, vc2);
            vt = _mm256_srli_epi64(va, 33);
            vb = _mm256_xor_si256(va, vt);

#if FASTKMV_FMUX_ROUNDS >= 2
            va = _mm256_xor_si256(vb, vs);
            vt = _mm256_srli_epi64(va, 33);
            vb = _mm256_xor_si256(va, vt);
            va = avx2_mullo_epi64(vb, vc1);
            vt = _mm256_srli_epi64(va, 33);
            vb = _mm256_xor_si256(va, vt);
            va = avx2_mullo_epi64(vb, vc2);
            vt = _mm256_srli_epi64(va, 33);
            vb = _mm256_xor_si256(va, vt);
#endif

            __m256i vkeys = _mm256_srli_epi64(vb, 11);
#endif
            __m256i cmp = _mm256_cmpgt_epi64(
                _mm256_xor_si256(vthresh, vsign),
                _mm256_xor_si256(vkeys,   vsign));
            int pass_bits = _mm256_movemask_pd(_mm256_castsi256_pd(cmp));

            if (pass_bits) {
                uint64_t keyv[4];
                _mm256_storeu_si256((__m256i*)keyv, vkeys);
                for (int j = 0; j < 4; ++j) {
                    if ((pass_bits & (1 << j)) && lane_valid[base + j])
                        insertKey(keyv[j]);
                }
                vthresh = _mm256_set1_epi64x((long long)threshold_);
            }
        }
#else
        if (!(lane_valid[0]|lane_valid[1]|lane_valid[2]|lane_valid[3]|
              lane_valid[4]|lane_valid[5]|lane_valid[6]|lane_valid[7])) continue;

        for (int j = 0; j < lanes; ++j) {
            if (!lane_valid[j]) continue;
#ifdef FASTKMV_NO_FMUX
            uint64_t key = resv[j] >> 11;
#else
            uint64_t h0 = Rank::RankStream::fmix64(resv[j], loc_seed);
#if FASTKMV_FMUX_ROUNDS >= 2
            uint64_t h1 = Rank::RankStream::fmix64(h0, loc_seed);
#else
            uint64_t h1 = h0;
#endif
            uint64_t key = h1 >> 11;
#endif
            if (key >= threshold_) continue;
            insertKey(key);
        }
#endif
    }

    // ── Remainder loop ──────────────────────────────────────────────────
    for (uint64_t i = N_batch; i <= N_body; ++i) {
        if (inv == 0) {
            uint64_t canon = (fwd_h < rc_h) ? fwd_h : rc_h;
#ifdef FASTKMV_NO_FMUX
            uint64_t key = canon >> 11;
#else
            uint64_t h0 = Rank::RankStream::fmix64(canon, loc_seed);
#if FASTKMV_FMUX_ROUNDS >= 2
            uint64_t h1 = Rank::RankStream::fmix64(h0, loc_seed);
#else
            uint64_t h1 = h0;
#endif
            uint64_t key = h1 >> 11;
#endif
            if (key < threshold_)
                insertKey(key);
        }
        if (i < N_body) {
            uint8_t ef_out = FKMV_ENC(seq[i]);
            uint8_t ef_in  = FKMV_ENC(seq[i + K]);
            if (!FKMV_VALID(ef_out)) --inv;
            if (!FKMV_VALID(ef_in))  ++inv;
            fwd_h = ((fwd_h << 2) | (FKMV_VALID(ef_in) ? (ef_in & 3u) : 0u)) & kmer_mask;
            uint8_t er_in = FKMV_VALID(ef_in) ? (FKMV_COMP(ef_in) & 3u) : 0u;
            rc_h  = (rc_h >> 2) | (static_cast<uint64_t>(er_in) << (2 * (K - 1)));
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// jaccard  –  SIMD-accelerated KMV bottom-k intersection estimator
//
// Sorted-set intersection via rotational comparison:
//   AVX-512: 8-wide (8×8 all-pairs per iteration)
//   AVX2:    4-wide (4×4 all-pairs per iteration)
//   Scalar fallback for remainder / small sketches.
// ═══════════════════════════════════════════════════════════════════════════

namespace {
// Shared with the ordinary API: retain the native union-bottom-K estimator,
// SIMD prefix handling, early-rejection bounds and floating-point operation order.
double fastkmvJaccardNative(const uint64_t* __restrict__ a,
                            const uint64_t* __restrict__ b,
                            uint64_t k, uint64_t sa, uint64_t sb,
                            double min_jaccard) {
    if (sa == 0 || sb == 0) return 0.0;

    // Jaccard-threshold prefilter (active iff min_jaccard > 0):
    // A full sketch guarantees a final KMV denominator of k. If both sketches
    // are partial, they contain their exact sets and the denominator is at
    // least max(sa,sb). This lower bound yields a necessary (never merely
    // sufficient) match count and therefore preserves threshold recall.
    const uint64_t denominator_lower_bound = (sa == k || sb == k)
        ? k : std::max(sa, sb);
    const uint64_t need = detail::minimumMatchesFixedDenominator(
        min_jaccard, denominator_lower_bound);
    if (need > 0 && std::min(sa, sb) < need) return 0.0;

    uint64_t ia = 0, ib = 0;
    uint64_t common = 0;

#if defined(__AVX512F__)
    {
        const uint64_t st_a = (sa / 8) * 8;
        const uint64_t st_b = (sb / 8) * 8;

        if (k > 8 && st_a > 0 && st_b > 0) {
            const uint64_t stop = k - 8;

            __m512i sv0 = _mm512_set_epi64(0,7,6,5,4,3,2,1);
            __m512i sv1 = _mm512_set_epi64(1,0,7,6,5,4,3,2);
            __m512i sv2 = _mm512_set_epi64(2,1,0,7,6,5,4,3);
            __m512i sv3 = _mm512_set_epi64(3,2,1,0,7,6,5,4);
            __m512i sv4 = _mm512_set_epi64(4,3,2,1,0,7,6,5);
            __m512i sv5 = _mm512_set_epi64(5,4,3,2,1,0,7,6);
            __m512i sv6 = _mm512_set_epi64(6,5,4,3,2,1,0,7);

            while (ia < st_a && ib < st_b) {
                __m512i va = _mm512_loadu_si512(&a[ia]);
                __m512i vb = _mm512_loadu_si512(&b[ib]);

                uint64_t a_max = a[ia + 7];
                uint64_t b_max = b[ib + 7];

                ia += (a_max <= b_max) * 8;
                ib += (a_max >= b_max) * 8;

                __mmask8 cmp0 = _mm512_cmpeq_epu64_mask(va, vb);
                __mmask8 cmp1 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv0, vb));
                __mmask8 cmp2 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv1, vb));
                __mmask8 cmp3 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv2, vb));
                __mmask8 cmpA = cmp0 | cmp1 | cmp2 | cmp3;

                __mmask8 cmp4 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv3, vb));
                __mmask8 cmp5 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv4, vb));
                __mmask8 cmp6 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv5, vb));
                __mmask8 cmp7 = _mm512_cmpeq_epu64_mask(va, _mm512_permutexvar_epi64(sv6, vb));
                __mmask8 cmpB = cmp4 | cmp5 | cmp6 | cmp7;

                __mmask8 hits = cmpA | cmpB;
                common += _mm_popcnt_u64(hits);

                if (need > 0 &&
                    common + std::min(sa - ia, sb - ib) < need) {
                    return 0.0;
                }

                if (ia + ib - common >= stop) {
                    common -= _mm_popcnt_u64(hits);
                    ia -= (a_max <= b_max) * 8;
                    ib -= (a_max >= b_max) * 8;
                    break;
                }
            }
        }
    }
#elif defined(__AVX2__)
    {
        const uint64_t st_a = (sa / 4) * 4;
        const uint64_t st_b = (sb / 4) * 4;

        if (k > 8 && st_a > 0 && st_b > 0) {
            const uint64_t stop = k - 8;

            while (ia < st_a && ib < st_b) {
                __m256i va = _mm256_loadu_si256((const __m256i*)&a[ia]);
                __m256i vb = _mm256_loadu_si256((const __m256i*)&b[ib]);

                uint64_t a_max = a[ia + 3];
                uint64_t b_max = b[ib + 3];

                ia += (a_max <= b_max) * 4;
                ib += (a_max >= b_max) * 4;

                __m256i cmp1 = _mm256_cmpeq_epi64(va, vb);
                __m256i rot1 = _mm256_permute4x64_epi64(vb, 0x39);
                __m256i cmp2 = _mm256_cmpeq_epi64(va, rot1);
                __m256i rot2 = _mm256_permute4x64_epi64(vb, 0x4E);
                __m256i cmp3 = _mm256_cmpeq_epi64(va, rot2);
                __m256i rot3 = _mm256_permute4x64_epi64(vb, 0x93);
                __m256i cmp4 = _mm256_cmpeq_epi64(va, rot3);

                __m256i combined = _mm256_or_si256(
                    _mm256_or_si256(cmp1, cmp2),
                    _mm256_or_si256(cmp3, cmp4));
                int mask = _mm256_movemask_pd(_mm256_castsi256_pd(combined));
                common += _mm_popcnt_u64(static_cast<unsigned>(mask));

                if (need > 0 &&
                    common + std::min(sa - ia, sb - ib) < need) {
                    return 0.0;
                }

                if (ia + ib - common >= stop) break;
            }
        }
    }
#endif

    // scalar remainder
    uint64_t remaining = k - (ia + ib - common);
    while (ia < sa && ib < sb && remaining > 0) {
        if (a[ia] < b[ib]) ++ia;
        else if (a[ia] > b[ib]) ++ib;
        else { ++common; ++ia; ++ib; }
        --remaining;
        // Also prune portable builds and tails, amortizing the bound check.
        if (need > 0 && (remaining & 31) == 0 &&
            common + std::min(remaining, std::min(sa - ia, sb - ib)) < need)
            return 0.0;
    }

    if (need > 0 && common < need) return 0.0;

    uint64_t distinct = ia + ib - common;
    while (distinct < k && ia < sa) { ++distinct; ++ia; }
    while (distinct < k && ib < sb) { ++distinct; ++ib; }
    if (distinct > k) distinct = k;

    return (distinct > 0) ? static_cast<double>(common) / static_cast<double>(distinct)
                          : 0.0;
}
} // namespace

double FastKMV::jaccard(const FastKMV& other, double min_jaccard) const {
    detail::validateJaccardThreshold(min_jaccard);
    metadata().requireSameFamily(other.metadata(), "FastKMV::jaccard",
                                 /*allow_resolution_change=*/true);
    ensureSorted();
    other.ensureSorted();
    const uint64_t k = std::min<uint32_t>(k_, other.k_);
    return fastkmvJaccardNative(vals_.get(), other.vals_.get(), k,
        std::min<uint64_t>(size_, k), std::min<uint64_t>(other.size_, k),
        min_jaccard);
}

PreparedFastKMVPairs::PreparedFastKMVPairs(
    const std::vector<FastKMV*>& sketches, double max_distance) {
    detail::validateDistanceThreshold(max_distance);
    views_.reserve(sketches.size());
    Rank::RankMetadata family;
    for (const FastKMV* sketch : sketches) {
        if (sketch == nullptr)
            throw std::invalid_argument("PreparedFastKMVPairs received null");
        if (!sketch->isSealed())
            throw std::invalid_argument("PreparedFastKMVPairs requires finalized sketches");
        const auto meta = sketch->metadata();
        if (views_.empty()) {
            family = meta;
            k_ = sketch->getK();
            kmer_size_ = sketch->getKmerSize();
            min_jaccard_ = detail::minimumJaccardForMashDistance(max_distance, kmer_size_);
        } else {
            family.requireSameFamily(meta, "PreparedFastKMVPairs");
        }
        views_.push_back({sketch->getRegisters(), sketch->size()});
    }
}

double PreparedFastKMVPairs::jaccard(size_t left, size_t right) const {
    const View& a = views_.at(left);
    const View& b = views_.at(right);
    return fastkmvJaccardNative(a.data, b.data, k_,
        std::min<uint64_t>(a.size, k_), std::min<uint64_t>(b.size, k_), min_jaccard_);
}

double PreparedFastKMVPairs::distance(size_t left, size_t right) const {
    const double j = jaccard(left, right);
    if (j <= 0.0) return std::numeric_limits<double>::infinity();
    if (j >= 1.0) return 0.0;
    const double ratio = 2.0 * j / (1.0 + j);
    return -std::log(ratio) / static_cast<double>(kmer_size_);
}

// ═══════════════════════════════════════════════════════════════════════════
// cardinality  –  KMV estimator: (valid_k - 1) * KEY_MAX / tau_k
// ═══════════════════════════════════════════════════════════════════════════

double FastKMV::cardinality() const {
    if (size_ == 0) return 0.0;
    if (size_ == 1) return 1.0;
    // For a partial sketch (size_ < k_) we know the exact count.
    if (size_ < k_) return static_cast<double>(size_);
    const uint64_t tau = threshold_;
    if (tau == 0) return static_cast<double>(k_);
    return static_cast<double>(k_ - 1) * static_cast<double>(KEY_MAX)
           / static_cast<double>(tau);
}

// ═══════════════════════════════════════════════════════════════════════════
// containment  –  C(this ⊆ other) = |A∩B| / |A|
//   Uses cardinality-based formula:
//     C = J * (cardA + cardB) / (cardA * (1 + J))
// ═══════════════════════════════════════════════════════════════════════════

double FastKMV::containment(const FastKMV& other) const {
    const double card_a = cardinality();
    if (card_a <= 0.0) return 0.0;
    const double j = jaccard(other);
    if (j <= 0.0) return 0.0;
    const double card_b = other.cardinality();
    // |AUB| = (cardA + cardB) / (1 + J)  =>  |A∩B| = J * |AUB|
    return j * (card_a + card_b) / (card_a * (1.0 + j));
}

// ═══════════════════════════════════════════════════════════════════════════
// distance  –  Mash distance from Jaccard
//   D = -ln(2J/(1+J)) / k   (Ondov et al. 2016)
// ═══════════════════════════════════════════════════════════════════════════

double FastKMV::distance(const FastKMV& other, double max_distance) const {
    // Derive the minimum Jaccard that still meets max_distance via the
    // inverse Mash formula: D = -ln(2J/(1+J))/k  ⟹  J = 1/(2·exp(k·D) - 1).
    // When max_distance = +∞ (default) we get min_jaccard = 0 ⟹ no pruning.
    const double min_jaccard = detail::minimumJaccardForMashDistance(
        max_distance, kmer_size_);

    const double j = jaccard(other, min_jaccard);
    if (j <= 0.0) return std::numeric_limits<double>::infinity();
    if (j >= 1.0) return 0.0;
    const double ratio = 2.0 * j / (1.0 + j);
    return -std::log(ratio) / static_cast<double>(kmer_size_);
}

// ═══════════════════════════════════════════════════════════════════════════
// ani  –  Average Nucleotide Identity from Jaccard
//   ANI = (2J / (1+J))^(1/k)   (Ondov et al. 2016 / Mash)
// ═══════════════════════════════════════════════════════════════════════════

double FastKMV::ani(const FastKMV& other) const {
    const double j = jaccard(other);
    if (j <= 0.0) return 0.0;
    if (j >= 1.0) return 1.0;
    return std::pow(2.0 * j / (1.0 + j),
                    1.0 / static_cast<double>(kmer_size_));
}

// ═══════════════════════════════════════════════════════════════════════════
// merge  –  sorted merge of two bottom-k lists, take k smallest distinct
// ═══════════════════════════════════════════════════════════════════════════

FastKMV FastKMV::project(uint32_t target_k) const {
    if (target_k <= 1 || target_k > k_) {
        throw std::invalid_argument(
            "FastKMV::project target K must be in [2, source K]");
    }
    ensureSorted();

    FastKMV ret(target_k, kmer_size_, seed_);
    ret.size_ = std::min(size_, target_k);
    std::copy(vals_.get(), vals_.get() + ret.size_, ret.vals_.get());
    for (uint32_t i = 0; i < ret.size_; ++i) ret.keys_.insert(ret.vals_[i]);
    if (ret.size_ < target_k) {
        std::fill(ret.vals_.get() + ret.size_,
                  ret.vals_.get() + target_k, UINT64_MAX);
    }
    ret.threshold_ = (ret.size_ == target_k)
        ? ret.vals_[target_k - 1] : UINT64_MAX;
    ret.sorted_ = true;
    return ret;
}

FastKMV FastKMV::merge(const FastKMV& other) const {
    metadata().requireSameFamily(other.metadata(), "FastKMV::merge",
                                 /*allow_resolution_change=*/true);
    ensureSorted();
    other.ensureSorted();

    const uint32_t common_k = std::min(k_, other.k_);
    FastKMV ret(common_k, kmer_size_, seed_);

    const uint64_t* a = vals_.get();
    const uint64_t* b = other.vals_.get();
    uint32_t ia = 0, ib = 0;

    while (ret.size_ < common_k && ia < size_ && ib < other.size_) {
        if (a[ia] == UINT64_MAX && b[ib] == UINT64_MAX) break;
        uint64_t next;
        if (a[ia] == b[ib]) {
            next = a[ia];
            ++ia;
            ++ib;
        } else if (a[ia] < b[ib]) {
            next = a[ia++];
        } else {
            next = b[ib++];
        }
        ret.vals_[ret.size_++] = next;
    }
    while (ret.size_ < common_k && ia < size_ && a[ia] != UINT64_MAX) {
        ret.vals_[ret.size_++] = a[ia++];
    }
    while (ret.size_ < common_k && ib < other.size_ && b[ib] != UINT64_MAX) {
        ret.vals_[ret.size_++] = b[ib++];
    }

    ret.threshold_ = (ret.size_ >= common_k)
        ? ret.vals_[common_k - 1] : UINT64_MAX;
    for (uint32_t i = 0; i < ret.size_; ++i) ret.keys_.insert(ret.vals_[i]);
    std::fill(ret.vals_.get() + ret.size_, ret.vals_.get() + common_k, UINT64_MAX);
    ret.sorted_ = true;
    return ret;
}

Rank::RankMetadata FastKMV::metadata() const {
    Rank::RankMetadata meta;
    meta.backend = Rank::Backend::FastKMV;
    meta.weight_semantics = Rank::WeightSemantics::UnweightedSet;
    meta.resolution_kind = Rank::ResolutionKind::BottomK;
    meta.fingerprint_bits = 53;
    meta.kmer_size = static_cast<uint16_t>(kmer_size_);
    meta.resolution = k_;
    meta.seed = seed_;
    meta.hash_profile = runtimeHashProfile();
    return meta;
}

// ═══════════════════════════════════════════════════════════════════════════
// printSketch
// ═══════════════════════════════════════════════════════════════════════════

void FastKMV::printSketch() const {
    ensureSorted();
    std::fprintf(stdout,
                 "FastKMV k=%u kmer=%d fill=%u/%u vals[0..19]: ",
                 k_, kmer_size_, size_, k_);
    for (uint32_t i = 0; i < k_ && i < 20; ++i)
        std::fprintf(stdout, "%016lx ", (unsigned long)vals_[i]);
    if (k_ > 20) std::fprintf(stdout, "...");
    std::fprintf(stdout, "\n");
}

#undef FKMV_VALID
