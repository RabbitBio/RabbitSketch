/**
 * BinDash – b-bit One Permutation Hashing implementation.
 *
 * Algorithm:
 *   1. update(): canonical k-mer sliding window → batched two-round fmix →
 *      partition using the first hash, keep the minimum second hash per bin.
 *   2. densify(): fill empty bins using optimal densification
 *      (Shrivastava, ICML 2017).
 *   3. packBits(): retain only the lowest bbits of each bin minimum,
 *      bit-pack into sketchsize64 * bbits uint64_t words.
 *   4. jaccard(): XNOR + AND across bbits layers, popcount matching bits.
 */

#include "BinDash.h"
#include "api/RuntimeInfo.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

using namespace Sketch;

// ═══════════════════════════════════════════════════════════════════════════
// DNA encoding (same LUT as ProbMinHash / FastKMV)
// ═══════════════════════════════════════════════════════════════════════════

static const uint8_t BD_ENC_LUT[256] = {
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,  0,255,  1,255,255,255,  2,255,255,255,255,255,255,255,255,
    255,255,255,255,  3,255,255,255,255,255,255,255,255,255,255,255,
    255,  0,255,  1,255,255,255,  2,255,255,255,255,255,255,255,255,
    255,255,255,255,  3,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
};

#define BD_ENC(c)    (BD_ENC_LUT[(uint8_t)(c)])
#define BD_COMP(e)   ((uint8_t)((e) <= 3 ? 3 - (e) : 255))
#define BD_VALID(e)  ((e) <= 3)

// ═══════════════════════════════════════════════════════════════════════════
// Constructor
// ═══════════════════════════════════════════════════════════════════════════

BinDash::BinDash(uint32_t sketchsize64, int kmer_size,
                 uint32_t bbits, uint64_t seed, bool retain_operations)
    : sketchsize64_(sketchsize64),
      kmer_size_(kmer_size),
      bbits_(bbits),
      seed_(seed),
      nbins_(sketchsize64 * 64),
      signs_(sketchsize64 * 64, UINT64_MAX),
      usigs_(),
      retain_operations_(retain_operations),
      finalized_(false),
      raw_nonempty_(0)
{
    if (sketchsize64 == 0)
        throw std::invalid_argument("BinDash sketchsize64 must be positive");
    if (kmer_size < 1 || kmer_size > 32)
        throw std::invalid_argument("BinDash k-mer size must be in [1, 32]");
    if (bbits < 1 || bbits > 64)
        throw std::invalid_argument("BinDash b-bit width must be in [1, 64]");
}

BinDash BinDash::fromPacked(uint32_t sketchsize64,
                            int kmer_size,
                            uint32_t bbits,
                            uint64_t seed,
                            uint32_t raw_nonempty,
                            const std::vector<uint64_t>& signatures) {
    BinDash result(sketchsize64, kmer_size, bbits, seed, false);
    const size_t expected = static_cast<size_t>(sketchsize64) * bbits;
    if (signatures.size() != expected)
        throw std::invalid_argument(
            "BinDash packed signature word count is inconsistent");
    if (raw_nonempty > result.nbins_)
        throw std::invalid_argument(
            "BinDash raw nonempty count exceeds the number of bins");
    result.usigs_ = signatures;
    result.raw_nonempty_ = raw_nonempty;
    std::vector<uint64_t>().swap(result.signs_);
    result.finalized_ = true;
    return result;
}

Rank::RankMetadata BinDash::metadata() const {
    Rank::RankMetadata meta;
    meta.backend = Rank::Backend::BinDash;
    meta.hash_profile = Rank::HashProfile::BinDashDoubleFmixV1;
    meta.weight_semantics = Rank::WeightSemantics::UnweightedSet;
    meta.resolution_kind = Rank::ResolutionKind::RegisterCount;
    meta.fingerprint_bits = static_cast<uint8_t>(bbits_);
    meta.kmer_size = static_cast<uint16_t>(kmer_size_);
    meta.resolution = nbins_;
    meta.seed = seed_;
    meta.parameter_fingerprint = Rank::RankStream::fmix64(
        bbits_, UINT64_C(0x62696e646173682d));
    return meta;
}

// ═══════════════════════════════════════════════════════════════════════════
// update – canonical k-mer sliding window + bin-minimum tracking
// ═══════════════════════════════════════════════════════════════════════════

void BinDash::update(const char* seq) {
    update(seq, static_cast<uint64_t>(std::strlen(seq)));
}

void BinDash::update(const char* seq, uint64_t length) {
    if (finalized_)
        throw std::logic_error("BinDash::update called after finalize");
    if (seq == nullptr && length != 0)
        throw std::invalid_argument("BinDash::update sequence must not be null");

    const int K = kmer_size_;
    if (length < static_cast<uint64_t>(K)) return;

    const uint64_t kmer_mask = (K == 32) ? ~0ULL : ((1ULL << (2 * K)) - 1);
    const uint64_t loc_seed  = seed_;
    const uint32_t loc_nbins = nbins_;

    uint64_t fwd = 0, rev = 0;
    int inv = 0;

    for (int k = 0; k < K; ++k) {
        uint8_t ef = BD_ENC(seq[k]);
        if (!BD_VALID(ef)) inv++;
        fwd = (fwd << 2) | (BD_VALID(ef) ? (ef & 3u) : 0u);
        uint8_t er = BD_VALID(ef) ? BD_COMP(ef) : 0u;
        rev = (rev >> 2) | (static_cast<uint64_t>(er & 3u) << (2 * (K - 1)));
    }

    const uint64_t windows = length - static_cast<uint64_t>(K) + 1;
    uint64_t canonical[8] = {};
    uint64_t fingerprints[8];
    uint64_t values[8];

    for (uint64_t position = 0; position < windows; ) {
        const unsigned count = static_cast<unsigned>(
            std::min<uint64_t>(8, windows - position));
        uint8_t valid_mask = 0;
        for (unsigned lane = 0; lane < count; ++lane, ++position) {
            if (inv == 0) {
                canonical[lane] = (fwd <= rev) ? fwd : rev;
                valid_mask |= static_cast<uint8_t>(UINT8_C(1) << lane);
            }

            if (position + 1 < windows) {
                const uint8_t ef_out = BD_ENC(seq[position]);
                const uint8_t ef_in = BD_ENC(seq[position + K]);
                if (!BD_VALID(ef_out)) --inv;
                if (!BD_VALID(ef_in)) ++inv;
                fwd = ((fwd << 2) |
                       (BD_VALID(ef_in) ? (ef_in & 3u) : 0u)) & kmer_mask;
                const uint8_t er_in = BD_VALID(ef_in) ? (BD_COMP(ef_in) & 3u) : 0u;
                rev = (rev >> 2) |
                      (static_cast<uint64_t>(er_in) << (2 * (K - 1)));
            }
        }
        if (valid_mask == 0) continue;

        Runtime::doubleFmix64x8(canonical, valid_mask, loc_seed,
                               fingerprints, values);
        // Update sequentially: lanes may share a bin, and each first update
        // of an empty bin must increment raw_nonempty_ exactly once.
        for (unsigned lane = 0; lane < count; ++lane) {
            if ((valid_mask & (UINT8_C(1) << lane)) == 0) continue;
            const uint32_t binidx = static_cast<uint32_t>(
                (fingerprints[lane] >> 32) % loc_nbins);
            const uint64_t value = values[lane];
            if (value < signs_[binidx]) {
                if (signs_[binidx] == UINT64_MAX) ++raw_nonempty_;
                signs_[binidx] = value;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// densify – optimal densification (Shrivastava, ICML 2017)
// ═══════════════════════════════════════════════════════════════════════════

static inline uint64_t univhash2(uint64_t s, uint64_t t) {
    uint64_t x = 1009ULL * s + 1000003ULL * t;
    return (48271ULL * x + 11ULL) % ((1ULL << 31) - 1);
}

void BinDash::densify() {
    uint64_t minval = UINT64_MAX;
    uint64_t maxval = 0;
    for (auto sign : signs_) {
        if (sign < minval) minval = sign;
        if (sign > maxval) maxval = sign;
    }
    if (maxval != UINT64_MAX) return;
    if (minval == UINT64_MAX) return;

    const uint64_t n = signs_.size();
    for (uint64_t i = 0; i < n; i++) {
        uint64_t j = i;
        uint64_t nattempts = 0;
        while (signs_[j] == UINT64_MAX) {
            j = univhash2(i, nattempts) % n;
            nattempts++;
        }
        signs_[i] = signs_[j];
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// packBits – b-bit truncation + column-major bit packing
// ═══════════════════════════════════════════════════════════════════════════

void BinDash::packBits() {
    if (usigs_.size() != static_cast<size_t>(sketchsize64_) * bbits_)
        usigs_.assign(static_cast<size_t>(sketchsize64_) * bbits_, 0ULL);
    else
        std::fill(usigs_.begin(), usigs_.end(), 0ULL);
    const uint32_t bb = bbits_;
    for (uint32_t signidx = 0; signidx < nbins_; signidx++) {
        uint64_t sign = signs_[signidx];
        uint32_t leftshift = signidx % 64;
        for (uint32_t b = 0; b < bb; b++) {
            uint64_t bit = (sign >> b) & 1ULL;
            usigs_[static_cast<size_t>(signidx / 64) * bb + b] |= (bit << leftshift);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// ensureFinalized – lazy densify + pack + free temporary signs_
// ═══════════════════════════════════════════════════════════════════════════

void BinDash::finalize() {
    if (finalized_) return;
    if (retain_operations_) raw_signs_ = signs_;
    densify();
    packBits();
    { std::vector<uint64_t>().swap(signs_); }
    finalized_ = true;
}

const std::vector<uint64_t>& BinDash::operationMinima() const {
    if (!finalized_) return signs_;
    if (raw_signs_.size() != nbins_)
        throw std::logic_error(
            "BinDash merge/project requires retained undensified minima; "
            "packed signatures alone cannot reconstruct them");
    return raw_signs_;
}

BinDash BinDash::merge(const BinDash& other) const {
    metadata().requireSameFamily(other.metadata(), "BinDash::merge");
    const auto& left = operationMinima();
    const auto& right = other.operationMinima();
    BinDash result(sketchsize64_, kmer_size_, bbits_, seed_);
    for (uint32_t i = 0; i < nbins_; ++i) {
        result.signs_[i] = std::min(left[i], right[i]);
        result.raw_nonempty_ += result.signs_[i] != UINT64_MAX;
    }
    result.finalize();
    return result;
}

BinDash BinDash::project(uint32_t target_bins) const {
    if (target_bins == 0 || target_bins % 64 != 0 ||
        target_bins > nbins_ || nbins_ % target_bins != 0)
        throw std::invalid_argument(
            "BinDash::project target bins must be a multiple of 64 dividing source bins");
    if (target_bins == nbins_) {
        BinDash result(*this);
        result.finalize();
        return result;
    }
    const auto& source = operationMinima();
    BinDash result(target_bins / 64, kmer_size_, bbits_, seed_);
    for (uint32_t i = 0; i < nbins_; ++i)
        result.signs_[i % target_bins] =
            std::min(result.signs_[i % target_bins], source[i]);
    for (const uint64_t value : result.signs_)
        result.raw_nonempty_ += value != UINT64_MAX;
    result.finalize();
    return result;
}

void BinDash::ensureFinalized() const {
    if (finalized_) return;
    const_cast<BinDash*>(this)->finalize();
}

static uint64_t bd_count_same_packed(const uint64_t* a, const uint64_t* b,
                                     uint32_t sketchsize64, uint32_t bbits) {
    uint64_t same = 0;
    for (uint32_t g = 0; g < sketchsize64; ++g) {
        uint64_t eqmask = ~0ULL;
        // The raw-pointer API can address more than UINT32_MAX packed words.
        const size_t base = static_cast<size_t>(g) * bbits;
        uint32_t bit = 0;

#if defined(__AVX512F__)
        const __m512i all1_512 = _mm512_set1_epi64(-1LL);
        __m512i eqv512 = all1_512;
        for (; bit + 8 <= bbits; bit += 8) {
            const __m512i va = _mm512_loadu_si512((const void*)(a + base + bit));
            const __m512i vb = _mm512_loadu_si512((const void*)(b + base + bit));
            const __m512i x  = _mm512_xor_si512(va, vb);
            const __m512i xn = _mm512_andnot_si512(x, all1_512); // XNOR
            eqv512 = _mm512_and_si512(eqv512, xn);
        }
        alignas(64) uint64_t lanes512[8];
        _mm512_store_si512((void*)lanes512, eqv512);
        eqmask &= lanes512[0] & lanes512[1] & lanes512[2] & lanes512[3]
               & lanes512[4] & lanes512[5] & lanes512[6] & lanes512[7];
#elif defined(__AVX2__)
        const __m256i all1_256 = _mm256_set1_epi64x(-1LL);
        __m256i eqv256 = all1_256;
        for (; bit + 4 <= bbits; bit += 4) {
            const __m256i va = _mm256_loadu_si256((const __m256i*)(a + base + bit));
            const __m256i vb = _mm256_loadu_si256((const __m256i*)(b + base + bit));
            const __m256i x  = _mm256_xor_si256(va, vb);
            const __m256i xn = _mm256_andnot_si256(x, all1_256); // XNOR
            eqv256 = _mm256_and_si256(eqv256, xn);
        }
        alignas(32) uint64_t lanes256[4];
        _mm256_store_si256((__m256i*)lanes256, eqv256);
        eqmask &= lanes256[0] & lanes256[1] & lanes256[2] & lanes256[3];
#endif

        for (; bit < bbits; ++bit)
            eqmask &= ~(a[base + bit] ^ b[base + bit]); // XNOR
        same += static_cast<uint64_t>(__builtin_popcountll(eqmask));
    }
    return same;
}

// ═══════════════════════════════════════════════════════════════════════════
// Public static wrapper — enables flat-array distance computation without
// constructing BinDash objects.
// ═══════════════════════════════════════════════════════════════════════════

uint64_t BinDash::countSameBits(const uint64_t* a, const uint64_t* b,
                                uint32_t sk64, uint32_t bb) {
    return bd_count_same_packed(a, b, sk64, bb);
}

// The first eight packed planes encode the low eight bits of every bin.
// Full b-bit equality implies equality of this prefix. Thus its popcount is
// an upper bound even for deliberately colliding prefixes, not a heuristic.
static uint64_t bd_same_low8(const uint64_t* a, const uint64_t* b) {
#if defined(__AVX512F__)
    const __m512i difference = _mm512_xor_si512(
        _mm512_loadu_si512(static_cast<const void*>(a)),
        _mm512_loadu_si512(static_cast<const void*>(b)));
    alignas(64) uint64_t lanes[8];
    _mm512_store_si512(static_cast<void*>(lanes), difference);
    return ~(lanes[0] | lanes[1] | lanes[2] | lanes[3]
           | lanes[4] | lanes[5] | lanes[6] | lanes[7]);
#elif defined(__AVX2__)
    const __m256i lower = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
    const __m256i upper = _mm256_xor_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4)));
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), _mm256_or_si256(lower, upper));
    return ~(lanes[0] | lanes[1] | lanes[2] | lanes[3]);
#else
    uint64_t different = 0;
    for (unsigned bit = 0; bit < 8; ++bit) different |= a[bit] ^ b[bit];
    return ~different;
#endif
}

bool BinDash::countSameBitsAtLeast(const uint64_t* a, const uint64_t* b,
                                  uint32_t sk64, uint32_t bb,
                                  uint64_t minimum, uint64_t& same,
                                  MatchCountMode mode) {
    same = 0;
    if (bb < 1 || bb > 64)
        throw std::invalid_argument("BinDash matching bit width must be in [1, 64]");
    if (mode != MatchCountMode::Full && mode != MatchCountMode::BlockBound &&
        mode != MatchCountMode::Prefix8)
        throw std::invalid_argument("Unknown BinDash packed match-count mode");
    const uint64_t bins = static_cast<uint64_t>(sk64) * 64;
    if (minimum > bins) return false;
    if (sk64 == 0) return true; // minimum is necessarily zero here.
    if (!a || !b) throw std::invalid_argument("Null BinDash packed signature");

    if (mode == MatchCountMode::Full || minimum == 0) {
        const uint64_t count = bd_count_same_packed(a, b, sk64, bb);
        if (count < minimum) return false;
        same = count;
        return true;
    }

    constexpr uint32_t GROUPS_PER_BLOCK = 8;
    if (mode == MatchCountMode::Prefix8 && bb > 8) {
        uint64_t upper = 0;
        for (uint32_t group = 0; group < sk64; ++group) {
            const size_t offset = static_cast<size_t>(group) * bb;
            upper += static_cast<uint64_t>(__builtin_popcountll(bd_same_low8(a + offset, b + offset)));
            const uint64_t processed = static_cast<uint64_t>(group) + 1;
            if (processed % GROUPS_PER_BLOCK == 0 || processed == sk64) {
                const uint64_t unread = (static_cast<uint64_t>(sk64) - processed) * 64;
                if (upper + unread < minimum) return false;
            }
        }
        // Prefix survivors include collisions. Obtain their exact full count
        // from the unchanged native kernel before deciding or reporting same.
        const uint64_t count = bd_count_same_packed(a, b, sk64, bb);
        if (count < minimum) return false;
        same = count;
        return true;
    }

    uint64_t count = 0;
    for (uint32_t group = 0; group < sk64;) {
        const uint32_t block = std::min(GROUPS_PER_BLOCK, sk64 - group);
        const size_t offset = static_cast<size_t>(group) * bb;
        count += bd_count_same_packed(a + offset, b + offset, block, bb);
        group += block;
        const uint64_t unread = (static_cast<uint64_t>(sk64) - group) * 64;
        if (count + unread < minimum) return false;
    }
    same = count;
    return true;
}

// ═══════════════════════════════════════════════════════════════════════════
// jaccard – XNOR + AND across bbits layers, popcount
// ═══════════════════════════════════════════════════════════════════════════

double BinDash::jaccardPacked(const BinDash& other) const {
    metadata().requireSameFamily(other.metadata(), "BinDash::jaccard");

    ensureFinalized();
    other.ensureFinalized();

    const uint64_t samebits = bd_count_same_packed(usigs_.data(), other.usigs_.data(),
                                                   sketchsize64_, bbits_);
    const double maxnbits = static_cast<double>(nbins_);
    const double p_match  = static_cast<double>(samebits) / maxnbits;
    const double p_random = std::ldexp(1.0, -static_cast<int>(bbits_));
    double j = (p_match - p_random) / (1.0 - p_random);
    if (j < 0.0) j = 0.0;
    if (j > 1.0) j = 1.0;
    return j;
}

double BinDash::jaccard(const BinDash& other) const {
    return jaccardPacked(other);
}

double BinDash::cardinalityEstimate() const {
    const double m = static_cast<double>(nbins_);
    const double occupied = std::min(static_cast<double>(raw_nonempty_), m);
    if (occupied <= 0.0) return 0.0;
    if (occupied >= m) return std::numeric_limits<double>::infinity();
    return -m * std::log1p(-occupied / m);
}

double BinDash::containment(const BinDash& other) const {
    const double card_a = cardinalityEstimate();
    if (card_a <= 0.0 || !std::isfinite(card_a)) return 0.0;
    const double j = jaccard(other);
    if (j <= 0.0) return 0.0;
    const double card_b = other.cardinalityEstimate();
    if (card_b <= 0.0) return 0.0;
    return j * (card_a + card_b) / (card_a * (1.0 + j));
}

double BinDash::ani(const BinDash& other) const {
    const double j = jaccard(other);
    if (j <= 0.0) return 0.0;
    if (j >= 1.0) return 1.0;
    return std::pow(2.0 * j / (1.0 + j),
                    1.0 / static_cast<double>(kmer_size_));
}

double BinDash::distance(const BinDash& other) const {
    const double j = jaccard(other);
    if (j <= 0.0) return std::numeric_limits<double>::infinity();
    if (j >= 1.0) return 0.0;
    const double ratio = 2.0 * j / (1.0 + j);
    return -std::log(ratio) / static_cast<double>(kmer_size_);
}

#undef BD_ENC
#undef BD_COMP
#undef BD_VALID
