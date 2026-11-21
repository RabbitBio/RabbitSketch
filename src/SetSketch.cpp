#include "estimators/PartitionedSetSketch.h"
/**
 * SetSketch extreme-optimized implementation.
 *
 * add hot path: 1 integer compare with cached global_thresh_ → skip 95%+ hashes.
 * update():     SIMD hash + inline add with global + per-register early exit.
 * cardinality:  SIMD gather from precomputed base_inv_pow_ table.
 * union_size:   inline max + SIMD gather, zero allocation.
 */
#include "SetSketch.h"
#include "Sketch.h"
#include "api/RuntimeInfo.h"
#include "rank/RankStream.h"
#include "rank/CanonicalKmer.h"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdio>
#include <limits>
#include <stdexcept>

using namespace Sketch;

// ── AVX2 64-bit lane multiply helper (no AVX-512DQ needed) ───────────────────
#ifdef __AVX2__
static inline __m256i ss_avx2_mullo_epi64(__m256i a, __m256i b) {
    __m256i hi_a = _mm256_srli_epi64(a, 32);
    __m256i hi_b = _mm256_srli_epi64(b, 32);
    __m256i lo   = _mm256_mul_epu32(a, b);
    __m256i mid  = _mm256_add_epi64(_mm256_mul_epu32(hi_a, b),
                                     _mm256_mul_epu32(a, hi_b));
    return _mm256_add_epi64(lo, _mm256_slli_epi64(mid, 32));
}
#endif

// ── SIMD equal-register counter ───────────────────────────────────────────────
namespace {
static int setsketch_count_equal_regs(const uint8_t* __restrict__ a,
                                       const uint8_t* __restrict__ b,
                                       int n) {
  return static_cast<int>(Runtime::countEqualBytes(
      a, b, static_cast<size_t>(n)));
}

// Count registers where c1[i] > c2[i] and c1[i] < c2[i] in one pass.
// Returns (n_greater, n_less). n_equal = m - n_greater - n_less.
static inline void setsketch_count_greater_less(const uint8_t* __restrict__ a,
                                                 const uint8_t* __restrict__ b,
                                                 int n,
                                                 int& n_greater,
                                                 int& n_less) {
  const Runtime::ByteRelations relation = Runtime::countByteRelations(
      a, b, static_cast<size_t>(n));
  n_greater = static_cast<int>(relation.greater);
  n_less = static_cast<int>(relation.less);
}

static inline double setsketch_sum_max_registers(const uint8_t* __restrict__ c1,
                                                 const uint8_t* __restrict__ c2,
                                                 int m,
                                                 const double* __restrict__ baseInvPow) {
  double sum = 0.0;
  int i = 0;
#if defined(__AVX512BW__) && defined(__AVX512F__)
  __m512d vsum0 = _mm512_setzero_pd();
  __m512d vsum1 = _mm512_setzero_pd();
  for (; i + 16 <= m; i += 16) {
    __m128i va = _mm_loadu_si128((const __m128i*)(c1 + i));
    __m128i vb = _mm_loadu_si128((const __m128i*)(c2 + i));
    __m128i vmax = _mm_max_epu8(va, vb);
    __m256i vidx0 = _mm256_cvtepu8_epi32(vmax);
    __m128i vmax_hi = _mm_srli_si128(vmax, 8);
    __m256i vidx1 = _mm256_cvtepu8_epi32(vmax_hi);
    vsum0 = _mm512_add_pd(vsum0, _mm512_i32gather_pd(vidx0, baseInvPow, 8));
    vsum1 = _mm512_add_pd(vsum1, _mm512_i32gather_pd(vidx1, baseInvPow, 8));
  }
  sum += _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
#elif defined(__AVX2__)
  __m256d vacc0 = _mm256_setzero_pd();
  __m256d vacc1 = _mm256_setzero_pd();
  __m256d vacc2 = _mm256_setzero_pd();
  __m256d vacc3 = _mm256_setzero_pd();
  for (; i + 16 <= m; i += 16) {
    __m128i va = _mm_loadu_si128((const __m128i*)(c1 + i));
    __m128i vb = _mm_loadu_si128((const __m128i*)(c2 + i));
    __m128i vmax = _mm_max_epu8(va, vb);

    __m128i idx0_8 = vmax;
    __m128i idx1_8 = _mm_srli_si128(vmax, 8);
    __m256i idx0_32 = _mm256_cvtepu8_epi32(idx0_8);
    __m256i idx1_32 = _mm256_cvtepu8_epi32(idx1_8);
    __m128i idx0_lo = _mm256_castsi256_si128(idx0_32);
    __m128i idx0_hi = _mm256_extracti128_si256(idx0_32, 1);
    __m128i idx1_lo = _mm256_castsi256_si128(idx1_32);
    __m128i idx1_hi = _mm256_extracti128_si256(idx1_32, 1);

    vacc0 = _mm256_add_pd(vacc0, _mm256_i32gather_pd(baseInvPow, idx0_lo, 8));
    vacc1 = _mm256_add_pd(vacc1, _mm256_i32gather_pd(baseInvPow, idx0_hi, 8));
    vacc2 = _mm256_add_pd(vacc2, _mm256_i32gather_pd(baseInvPow, idx1_lo, 8));
    vacc3 = _mm256_add_pd(vacc3, _mm256_i32gather_pd(baseInvPow, idx1_hi, 8));
  }
  __m256d vacc01 = _mm256_add_pd(vacc0, vacc1);
  __m256d vacc23 = _mm256_add_pd(vacc2, vacc3);
  __m256d vacc = _mm256_add_pd(vacc01, vacc23);
  alignas(32) double buf[4];
  _mm256_store_pd(buf, vacc);
  sum += buf[0] + buf[1] + buf[2] + buf[3];
#endif
  for (; i < m; i++) {
    uint8_t r = (c1[i] > c2[i]) ? c1[i] : c2[i];
    sum += baseInvPow[r];
  }
  return sum;
}

static double setsketch_partitioned_cardinality_mle(
    const std::array<size_t, 64>& histogram,
    size_t registers,
    double base,
    double a,
    uint32_t q,
    double harmonic_estimate) {
  if (registers == 0 || histogram[0] == registers) return 0.0;

  // This implementation partitions each item into exactly one register.  If
  // lambda=n/m is the Poissonized load and C_k=1-exp(-a*b^-k), then
  //
  //   P(R<=k) = exp(-lambda*C_k).
  //
  // The old harmonic formula replaces C_k by a*b^-k.  That approximation is
  // excellent at high ranks but causes a large negative bias in the middle
  // range after linear counting runs out of empty registers.  Maximize the
  // exact 64-bin register likelihood instead.  Its log likelihood is concave,
  // so a bracketed score root is deterministic and numerically safe.
  // Registers 0..q are finite quantization intervals.  q+1 is the
  // right-censored saturation state, so C_q is needed for both the final
  // finite interval and the saturated tail.
  std::array<double, 63> exceed_probability{};
  for (uint32_t rank = 0; rank <= q; ++rank) {
    const double scaled = a * std::pow(base, -static_cast<double>(rank));
    exceed_probability[rank] = -std::expm1(-scaled);
  }

  auto score = [&](double lambda) {
    double value = -static_cast<double>(histogram[0]) *
        exceed_probability[0];
    for (uint32_t rank = 1; rank <= q; ++rank) {
      if (histogram[rank] == 0) continue;
      const double current = exceed_probability[rank];
      const double delta = exceed_probability[rank - 1] - current;
      const double contribution = -current +
          delta / std::expm1(delta * lambda);
      value += static_cast<double>(histogram[rank]) * contribution;
    }
    if (histogram[q + 1] != 0) {
      const double tail = exceed_probability[q];
      value += static_cast<double>(histogram[q + 1]) *
          tail / std::expm1(tail * lambda);
    }
    return value;
  };

  const double harmonic_load = harmonic_estimate /
      static_cast<double>(registers);
  double lower = 0.0;
  double upper = std::max(1.0, 2.0 * harmonic_load);
  for (int expansion = 0; expansion < 1024 && score(upper) > 0.0;
       ++expansion) {
    if (upper > std::numeric_limits<double>::max() / 2.0)
      return harmonic_estimate;
    upper *= 2.0;
  }
  if (!(score(upper) <= 0.0)) return harmonic_estimate;

  for (int iteration = 0; iteration < 64; ++iteration) {
    const double middle = lower + (upper - lower) * 0.5;
    if (score(middle) > 0.0)
      lower = middle;
    else
      upper = middle;
  }
  return static_cast<double>(registers) *
      (lower + (upper - lower) * 0.5);
}
} // namespace

// ── Constructor: precompute threshold + base_inv_pow tables ───────────────────
SetSketch::SetSketch(int np, double base, double a, int kmerlen,
                     bool track_witnesses, uint64_t seed)
    : track_witnesses_(track_witnesses), np_(np), q_(62), base_(base), a_(a),
      min_reg_(0), value_(0.0), is_calculated_(0), kmerLen_(kmerlen),
      seed_(seed) {
  if (np < 4 || np > 17)
    throw std::invalid_argument("SetSketch precision must be in [4, 17]");
  if (!(base > 1.0) || !std::isfinite(base))
    throw std::invalid_argument("SetSketch base must be finite and greater than 1");
  if (!(a > 0.0) || !std::isfinite(a))
    throw std::invalid_argument("SetSketch a must be finite and positive");
  if (kmerlen < 1 || kmerlen > 32)
    throw std::invalid_argument("SetSketch k-mer size must be in [1, 32]");

  const uint64_t m = 1ULL << np;
  core_.resize(m, 0);
  if (track_witnesses_) witnesses_.resize(m, 0);
  shift_ = 64 - np;
  mask_u_ = (shift_ >= 64) ? ~0ULL : (1ULL << shift_) - 1;

  const double log_base = std::log(base);
  // This implementation uses stochastic averaging: each element enters one
  // of m prefix-selected registers, so every register sees cardinality n/m.
  // The original single-register estimator therefore needs a second factor m
  // to return total cardinality rather than mean load per register.
  factor_ = static_cast<double>(m) * static_cast<double>(m) *
      (base - 1.0) / (base * log_base * a);

  // base^(-k) table
  for (int k = 0; k < 64; k++)
    base_inv_pow_[k] = std::pow(base, -(double)k);

  // CDF integer thresholds: threshold[k] = exp(-a * base^(-k)) * 2^shift_
  const double scale = (double)(mask_u_ + 1);
  for (int k = 0; k <= (int)q_; k++) {
    double cdf = std::exp(-a * base_inv_pow_[k]);
    uint64_t t = (uint64_t)(cdf * scale);
    thresholds_[k] = (t > mask_u_) ? mask_u_ : t;
  }
  thresholds_[q_ + 1] = mask_u_ + 1; // sentinel

  // Global lower bound
  count_at_min_ = (uint32_t)m;
  global_thresh_ = thresholds_[0];
}

SetSketch SetSketch::fromRegisters(
    uint32_t precision,
    double base,
    double a,
    int kmer_size,
    uint64_t seed,
    const std::vector<uint8_t>& registers) {
  SetSketch result(static_cast<int>(precision), base, a, kmer_size,
                   false, seed);
  if (registers.size() != result.core_.size())
    throw std::invalid_argument(
        "SetSketch::fromRegisters register count does not match precision");
  if (std::any_of(registers.begin(), registers.end(),
                  [&result](uint8_t rank) {
                    return rank > result.q_ + 1;
                  }))
    throw std::invalid_argument(
        "SetSketch::fromRegisters found an invalid register rank");
  result.core_ = registers;
  result.value_ = 0.0;
  result.is_calculated_ = 0;
  result.recompute_min();
  return result;
}

// ── Recompute min_reg_ by scanning all registers ─────────────────────────────
void SetSketch::recompute_min() {
  uint8_t mn = core_[0];
  for (size_t i = 1; i < core_.size(); i++)
    if (core_[i] < mn) mn = core_[i];
  min_reg_ = mn;
  uint32_t cnt = 0;
  for (size_t i = 0; i < core_.size(); i++)
    cnt += (core_[i] == mn);
  count_at_min_ = cnt;
  global_thresh_ = thresholds_[mn];
}

// ── add_slow: fallback used by remainder loop (not hot path) ──────────────────
void SetSketch::add_slow(uint64_t hashval) {
  if (track_witnesses_) {
    auto& maximum = witnesses_[hashval >> shift_];
    maximum = std::max(maximum, hashval);
  }
  const uint64_t rest = hashval & mask_u_;
  if (rest < global_thresh_) return;

  const uint32_t index = (uint32_t)(hashval >> shift_);
  const uint8_t cur = core_[index];
  if (rest < thresholds_[cur]) return;

  uint8_t k = cur + 1;
  while (k <= q_ && rest >= thresholds_[k]) ++k;
  core_[index] = k;
  is_calculated_ = 0;

  if (cur == min_reg_) {
    if (--count_at_min_ == 0)
      recompute_min();
  }
}

// ── Cardinality: SIMD gather from base_inv_pow_ table ─────────────────────────
void SetSketch::ensure_cardinality() const {
  if (is_calculated_) return;
  value_ = calculate_cardinality();
  is_calculated_ = 1;
}

double SetSketch::calculate_cardinality() const {
  const size_t sz = core_.size();
  const double* __restrict__ tbl = base_inv_pow_;
  const uint8_t* __restrict__ c = core_.data();
  double sum = 0.0;

#if defined(__AVX512F__)
  size_t i = 0;
  __m512d vsum0 = _mm512_setzero_pd();
  __m512d vsum1 = _mm512_setzero_pd();
  for (; i + 16 <= sz; i += 16) {
    __m128i vidx8_0 = _mm_loadl_epi64((__m128i*)(c + i));
    __m256i vidx32_0 = _mm256_cvtepu8_epi32(vidx8_0);
    vsum0 = _mm512_add_pd(vsum0, _mm512_i32gather_pd(vidx32_0, tbl, 8));

    __m128i vidx8_1 = _mm_loadl_epi64((__m128i*)(c + i + 8));
    __m256i vidx32_1 = _mm256_cvtepu8_epi32(vidx8_1);
    vsum1 = _mm512_add_pd(vsum1, _mm512_i32gather_pd(vidx32_1, tbl, 8));
  }
  sum = _mm512_reduce_add_pd(_mm512_add_pd(vsum0, vsum1));
  for (; i < sz; i++) sum += tbl[c[i]];
#elif defined(__AVX2__)
  // 8 elements per iteration: zero-extend bytes → int32 indices → gather doubles
  size_t i = 0;
  __m256d vacc0 = _mm256_setzero_pd();
  __m256d vacc1 = _mm256_setzero_pd();
  for (; i + 8 <= sz; i += 8) {
    __m128i vidx8   = _mm_loadl_epi64((const __m128i*)(c + i));
    __m256i vidx32  = _mm256_cvtepu8_epi32(vidx8);
    __m128i vlo     = _mm256_castsi256_si128(vidx32);
    __m128i vhi     = _mm256_extracti128_si256(vidx32, 1);
    vacc0 = _mm256_add_pd(vacc0, _mm256_i32gather_pd(tbl, vlo, 8));
    vacc1 = _mm256_add_pd(vacc1, _mm256_i32gather_pd(tbl, vhi, 8));
  }
  alignas(32) double buf[4];
  _mm256_store_pd(buf, _mm256_add_pd(vacc0, vacc1));
  sum += buf[0] + buf[1] + buf[2] + buf[3];
  for (; i < sz; i++) sum += tbl[c[i]];
#else
  for (size_t i = 0; i < sz; i++) sum += tbl[c[i]];
#endif

  const double harmonic_estimate =
      (sum > 1e-300) ? factor_ / sum : 0.0;
  std::array<size_t, 64> histogram{};
  for (const uint8_t rank : core_) ++histogram[rank];
  return setsketch_partitioned_cardinality_mle(
      histogram, sz, base_, a_, q_, harmonic_estimate);
}

double SetSketch::cardinality() const {
  ensure_cardinality();
  return value_;
}

void SetSketch::finalize() {
  if (sealed_) return;
  ensure_cardinality();
  sealed_ = true;
}

void SetSketch::addFingerprint(uint64_t fingerprint) {
  if (sealed_)
    throw std::logic_error("SetSketch::addFingerprint called after finalize");
  add_slow(fingerprint);
}

// ── union_size: inline max + SIMD gather, no allocation ───────────────────────
double SetSketch::union_size(const SetSketch& other) const {
  metadata().requireSameFamily(other.metadata(), "SetSketch::union_size");
  const int sz = static_cast<int>(core_.size());
  const double* __restrict__ tbl = base_inv_pow_;
  const uint8_t* __restrict__ c1 = core_.data();
  const uint8_t* __restrict__ c2 = other.core_.data();
  const double sum = setsketch_sum_max_registers(c1, c2, sz, tbl);

  const double harmonic_estimate =
      (sum > 1e-300) ? factor_ / sum : 0.0;
  std::array<size_t, 64> histogram{};
  for (int i = 0; i < sz; ++i)
    ++histogram[std::max(c1[i], c2[i])];
  return setsketch_partitioned_cardinality_mle(
      histogram, static_cast<size_t>(sz), base_, a_, q_, harmonic_estimate);
}

double SetSketch::jaccard_index_inclexcl(const SetSketch& other) const {
  metadata().requireSameFamily(other.metadata(),
                               "SetSketch::jaccard_index_inclexcl");
  double us = union_size(other);
  if (us <= 0.0) return 0.0;
  double c1 = cardinality();
  double c2 = other.cardinality();
  double inter = c1 + c2 - us;
  return std::max(0.0, std::min(1.0, std::min(inter, std::min(c1,c2)) / us));
}

// Default = joint-MLE estimator. Definition is below; we just forward to it.
double SetSketch::jaccard_index(const SetSketch& other) const {
  return jaccard_index_mle(other);
}

// Joint likelihood for the native one-register-per-item construction.
// Independent model and boundary checks are in tests/setsketch_test.cpp.
// Ertl's dense rank-order-only formula does not describe this partitioned state.
namespace {

// Brent's 1-D minimizer (no-derivative, golden + parabolic interpolation).
// Searches min of f on [ax, cx]. Returns x* with |x* - true min| < tol*(|x*|+ZEPS).
template <typename F>
static double brent_minimize(F f, double ax, double cx,
                             double tol = 1e-10, int max_iter = 200) {
  const double GOLD = 0.3819660112501051;  // (3 - sqrt(5)) / 2
  const double ZEPS = 1e-12;

  double bx = ax + GOLD * (cx - ax);
  double a = ax, b = cx;
  double x = bx, w = bx, v = bx;
  double fx = f(x), fw = fx, fv = fx;
  double d = 0.0, e = 0.0;

  for (int iter = 0; iter < max_iter; ++iter) {
    double xm = 0.5 * (a + b);
    double tol1 = tol * std::fabs(x) + ZEPS;
    double tol2 = 2.0 * tol1;
    if (std::fabs(x - xm) <= tol2 - 0.5 * (b - a)) {
      return x;
    }

    bool use_golden = true;
    if (std::fabs(e) > tol1) {
      double r = (x - w) * (fx - fv);
      double q = (x - v) * (fx - fw);
      double p = (x - v) * q - (x - w) * r;
      q = 2.0 * (q - r);
      if (q > 0.0) p = -p;
      q = std::fabs(q);
      double etemp = e;
      e = d;
      if (std::fabs(p) < std::fabs(0.5 * q * etemp) &&
          p > q * (a - x) && p < q * (b - x)) {
        d = p / q;
        double u_test = x + d;
        if (u_test - a < tol2 || b - u_test < tol2)
          d = (xm - x >= 0.0 ? tol1 : -tol1);
        use_golden = false;
      }
    }

    if (use_golden) {
      e = (x >= xm) ? (a - x) : (b - x);
      d = GOLD * e;
    }

    double u = (std::fabs(d) >= tol1)
                   ? (x + d)
                   : (x + (d >= 0.0 ? tol1 : -tol1));
    double fu = f(u);

    if (fu <= fx) {
      if (u >= x) a = x; else b = x;
      v = w; fv = fw;
      w = x; fw = fx;
      x = u; fx = fu;
    } else {
      if (u < x) a = u; else b = u;
      if (fu <= fw || w == x) {
        v = w; fv = fw;
        w = u; fw = fu;
      } else if (fu <= fv || v == x || v == w) {
        v = u; fv = fu;
      }
    }
  }
  return x;
}

} // namespace

// Conditional joint likelihood for the actual partitioned native state.
// Marginal cardinalities use the same partitioned model. No sparse-state
// threshold or harmonic union approximation is needed for this estimator.
static double setsketch_mle_kernel(const uint8_t* __restrict__ c1,
                                   const uint8_t* __restrict__ c2,
                                   int m, const double* baseInvPow, double factor,
                                   double card1, double card2,
                                   double base, uint32_t q) {
  (void)baseInvPow;
  if (m <= 0 || card1 <= 0.0 || card2 <= 0.0) return 0.0;
  if (q > 62) throw std::invalid_argument("SetSketch invalid finite rank limit");
  const double a = double(m)*m*(base-1.0)/(factor*base*std::log(base));
  const detail::PartitionedSetSketchModel model(base,a,q);
  std::array<size_t,64> diagonal{}, greater_a{}, greater_b{};
  size_t unequal = 0;
  for (int i=0; i<m; ++i) {
    const uint8_t ra=c1[i], rb=c2[i];
    if (ra>q+1 || rb>q+1) throw std::invalid_argument("SetSketch invalid register rank");
    if (ra==rb) ++diagonal[ra];
    else if (ra>rb) { ++greater_a[ra]; ++unequal; }
    else { ++greater_b[rb]; ++unequal; }
  }
  if (!unequal) return 1.0;
  const double la=card1/m, lb=card2/m, limit=std::min(la,lb);
  auto objective = [&](double fraction) {
    const double shared=limit*fraction;
    double value=0.0;
    for (uint32_t k=0; k<=q+1; ++k) {
      if (diagonal[k]) value -= diagonal[k]*model.logDiagonal(k,la,lb,shared);
      if (greater_a[k]) value -= greater_a[k]*model.logRank(k,la-shared);
      if (greater_b[k]) value -= greater_b[k]*model.logRank(k,lb-shared);
    }
    return value;
  };
  double fraction=brent_minimize(objective,0.0,1.0,1e-9,200);
  double best=objective(fraction);
  // Include exact disjoint and containment boundaries in the optimization.
  for (double endpoint : {0.0,1.0}) {
    const double cost=objective(endpoint);
    if (cost<=best) { best=cost; fraction=endpoint; }
  }
  const double shared=limit*fraction;
  return std::max(0.0,std::min(1.0,shared/(la+lb-shared)));
}

double SetSketch::jaccard_index_mle(const SetSketch& other) const {
  metadata().requireSameFamily(other.metadata(),
                               "SetSketch::jaccard_index_mle");
  const int m = static_cast<int>(core_.size());
  if (m <= 0) return 0.0;

  const double c1 = cardinality();
  const double c2 = other.cardinality();
  return setsketch_mle_kernel(core_.data(), other.core_.data(), m,
                              base_inv_pow_, factor_,
                              c1, c2, base_, q_);
}

SetSketch::PairwiseBatch SetSketch::preparePairwiseBatch(
    const std::vector<const SetSketch*>& sketches) {
  PairwiseBatch batch;
  for (const SetSketch* sketch : sketches) {
    if (sketch == nullptr)
      throw std::invalid_argument(
          "SetSketch::preparePairwiseBatch received a null sketch");
  }
  if (!sketches.empty()) {
    const auto reference = sketches.front()->metadata();
    for (const SetSketch* sketch : sketches)
      reference.requireSameFamily(sketch->metadata(),
                                  "SetSketch::preparePairwiseBatch");
  }
  batch.sketches_ = sketches;
  batch.cardinalities_.reserve(sketches.size());
  for (const SetSketch* sketch : sketches)
    batch.cardinalities_.push_back(sketch->is_calculated_
        ? sketch->value_ : sketch->calculate_cardinality());
  return batch;
}

double SetSketch::PairwiseBatch::jaccard(size_t left, size_t right) const {
  const SetSketch& a = *sketches_.at(left);
  const SetSketch& b = *sketches_.at(right);
  return setsketch_mle_kernel(a.core_.data(), b.core_.data(),
                              static_cast<int>(a.core_.size()),
                              a.base_inv_pow_, a.factor_,
                              cardinalities_[left], cardinalities_[right],
                              a.base_, a.q_);
}

// ── Static MLE entry point for flat-cores all-pairs hot paths ────────────────
double SetSketch::jaccardFromCoresMLE(
    const uint8_t* c1, const uint8_t* c2, int m,
    const double* baseInvPow, double factor,
    double card1, double card2,
    double base, uint32_t q)
{
  return setsketch_mle_kernel(c1, c2, m, baseInvPow, factor,
                              card1, card2, base, q);
}

SetSketch SetSketch::project(uint32_t target_precision) const {
  if (target_precision == np_) return *this;
  if (target_precision < 4 || target_precision > np_) {
    throw std::invalid_argument(
        "SetSketch::project target precision must be in [4, source precision]");
  }
  if (!track_witnesses_)
    throw std::logic_error(
        "SetSketch::project needs retained full partition maxima; "
        "register-only states cannot be folded exactly");
  SetSketch result(target_precision, base_, a_, kmerLen_, true, seed_);
  for (const uint64_t fingerprint : witnesses_)
    if (fingerprint != 0) result.addFingerprint(fingerprint);
  return result;
}

SetSketch SetSketch::merge(const SetSketch& other) const {
  metadata().requireSameFamily(other.metadata(), "SetSketch::merge");
  const bool keep_witnesses = track_witnesses_ && other.track_witnesses_;
  SetSketch ret(np_, base_, a_, kmerLen_, keep_witnesses, seed_);
  for (size_t i = 0; i < core_.size(); ++i) {
    ret.core_[i] = std::max(core_[i], other.core_[i]);
    if (keep_witnesses) {
      if (core_[i] > other.core_[i])
        ret.witnesses_[i] = witnesses_[i];
      else if (core_[i] < other.core_[i])
        ret.witnesses_[i] = other.witnesses_[i];
      else
        ret.witnesses_[i] = std::max(
            witnesses_[i], other.witnesses_[i]);
    }
  }
  ret.is_calculated_ = 0;
  ret.recompute_min();
  return ret;
}

double SetSketch::equalRegisterFraction(const SetSketch& other) const {
  metadata().requireSameFamily(other.metadata(),
                               "SetSketch::equalRegisterFraction");
  const int n = static_cast<int>(core_.size());
  if (n == 0) return 0.0;
  return (double)setsketch_count_equal_regs(core_.data(), other.core_.data(), n) / n;
}

double SetSketch::distanceFiltered(const SetSketch& other,
                                   double min_jaccard,
                                   double prefilter_factor) const {
  if (equalRegisterFraction(other) < min_jaccard * prefilter_factor)
    return -1.0;
  return distance(other);
}

void SetSketch::printSketch() {
  fprintf(stdout, "SetSketch core[%zu]: ", core_.size());
  for (size_t i = 0; i < core_.size() && i < 20; i++)
    fprintf(stdout, "%u ", core_[i]);
  if (core_.size() > 20) fprintf(stdout, "...");
  fprintf(stdout, "\n");
}

// ── update(seq): rolling k-mer + SIMD hash + INLINE add with global filter ───
#define ENC(c)   (Rank::encodeBase((uint8_t)(c)))
#define COMP(e)  (Rank::complementBase((e)))
#define VALID(e) (Rank::validBase((e)))

void SetSketch::update(char* seq) {
  if (sealed_)
    throw std::logic_error("SetSketch::update called after finalize");
  if (seq == nullptr)
    throw std::invalid_argument("SetSketch::update sequence must not be null");
  update(seq, strlen(seq));
}

void SetSketch::update(char* seq, size_t len) {
  if (sealed_)
    throw std::logic_error("SetSketch::update called after finalize");
  if (seq == nullptr && len != 0)
    throw std::invalid_argument("SetSketch::update sequence must not be null");
  const uint64_t LENGTH = static_cast<uint64_t>(len);
  const int KMERLEN = kmerLen_;
  const uint64_t fwd_mask = (KMERLEN >= 32) ? UINT64_MAX : ((1ULL << (2 * KMERLEN)) - 1);
  if (LENGTH < (uint64_t)KMERLEN) return;

  // Cache class members in locals for the hot loop
  const uint32_t shift = shift_;
  const uint64_t mask = mask_u_;
  const uint32_t qmax = q_;
  uint8_t*       core = core_.data();
  uint64_t*      wit  = track_witnesses_ ? witnesses_.data() : nullptr;
  const uint64_t* thresh = thresholds_;
  uint8_t  loc_min_reg     = min_reg_;
  uint32_t loc_count_at_min = count_at_min_;
  uint64_t loc_global_thresh = global_thresh_;
  uint8_t  loc_is_calc = is_calculated_;
  bool     loc_min_dirty = false;

  uint64_t fwd_enc = 0, rev_enc = 0;
  int invalid_count = 0;
  for (int k = 0; k < KMERLEN; k++) {
    uint8_t ef = ENC(seq[k]);
    if (!VALID(ef)) invalid_count++;
    fwd_enc = ((fwd_enc << 2) | (VALID(ef) ? (ef & 3u) : 0u)) & fwd_mask;
    uint8_t er = VALID(ef) ? (COMP(ef) & 3u) : 0u;
    rev_enc = (rev_enc >> 2) | (static_cast<uint64_t>(er) << (2 * (KMERLEN - 1)));
  }

  const int lanes = 8;
  const uint64_t total_kmers = LENGTH - KMERLEN + 1;
  const uint64_t N = (total_kmers / lanes) * lanes;

  for (uint64_t i = 0; i < N; i += lanes) {
    uint64_t resv[8];
    bool lane_valid[8];
    for (int j = 0; j < lanes; j++) {
      lane_valid[j] = (invalid_count == 0);
      resv[j] = lane_valid[j] ? ((fwd_enc <= rev_enc) ? fwd_enc : rev_enc) : 0;

      const uint64_t position = i + static_cast<uint64_t>(j);
      if (position + 1 < total_kmers) {
        uint8_t ef_out = ENC(seq[position]);
        uint8_t ef_in  = ENC(seq[position + KMERLEN]);
        if (!VALID(ef_out)) invalid_count--;
        if (!VALID(ef_in))  invalid_count++;
        fwd_enc = ((fwd_enc << 2) | (VALID(ef_in) ? (ef_in & 3u) : 0u)) & fwd_mask;
        uint8_t er_in = VALID(ef_in) ? (COMP(ef_in) & 3u) : 0u;
        rev_enc = (rev_enc >> 2) | ((uint64_t)er_in << (2 * (KMERLEN - 1)));
      }
    }

    // ── SIMD hash (identical to HLL) ──────────────────────────────────────
    uint64_t hashvalv[8];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    {
      __m512i vb = _mm512_loadu_si512((void*)resv);
      __m512i vseed = _mm512_set1_epi64((int64_t)seed_);
      __m512i va = _mm512_xor_epi64(vb, vseed);
      __m512i vtmp = _mm512_srli_epi64(va, 33);
      vb = _mm512_xor_epi64(va, vtmp);
      va = _mm512_mullo_epi64(vb, _mm512_set1_epi64(0xff51afd7ed558ccdULL));
      vtmp = _mm512_srli_epi64(va, 33);
      vb = _mm512_xor_epi64(va, vtmp);
      va = _mm512_mullo_epi64(vb, _mm512_set1_epi64(0xc4ceb9fe1a85ec53ULL));
      vtmp = _mm512_srli_epi64(va, 33);
      vb = _mm512_xor_epi64(va, vtmp);
      _mm512_storeu_si512(hashvalv, vb);
    }
#elif defined(__AVX2__)
    {
      // murmur3_fmix across 8 lanes using two 256-bit registers (4 lanes each)
      const __m256i C1   = _mm256_set1_epi64x(0xff51afd7ed558ccdLL);
      const __m256i C2   = _mm256_set1_epi64x(0xc4ceb9fe1a85ec53LL);
      const __m256i SEED = _mm256_set1_epi64x((long long)seed_);
      __m256i vb0 = _mm256_loadu_si256((const __m256i*)resv);
      __m256i vb1 = _mm256_loadu_si256((const __m256i*)(resv + 4));
      // lanes 0-3
      __m256i va0 = _mm256_xor_si256(vb0, SEED);
      __m256i vt0 = _mm256_srli_epi64(va0, 33);
      vb0 = _mm256_xor_si256(va0, vt0);
      va0 = ss_avx2_mullo_epi64(vb0, C1);
      vt0 = _mm256_srli_epi64(va0, 33);
      vb0 = _mm256_xor_si256(va0, vt0);
      va0 = ss_avx2_mullo_epi64(vb0, C2);
      vt0 = _mm256_srli_epi64(va0, 33);
      vb0 = _mm256_xor_si256(va0, vt0);
      // lanes 4-7
      __m256i va1 = _mm256_xor_si256(vb1, SEED);
      __m256i vt1 = _mm256_srli_epi64(va1, 33);
      vb1 = _mm256_xor_si256(va1, vt1);
      va1 = ss_avx2_mullo_epi64(vb1, C1);
      vt1 = _mm256_srli_epi64(va1, 33);
      vb1 = _mm256_xor_si256(va1, vt1);
      va1 = ss_avx2_mullo_epi64(vb1, C2);
      vt1 = _mm256_srli_epi64(va1, 33);
      vb1 = _mm256_xor_si256(va1, vt1);
      _mm256_storeu_si256((__m256i*)hashvalv,       vb0);
      _mm256_storeu_si256((__m256i*)(hashvalv + 4), vb1);
    }
#else
    for (int j = 0; j < lanes; j++)
      hashvalv[j] = Rank::RankStream::fmix64(resv[j], seed_);
#endif

    // Retain exact partition maxima before rank/global filtering. Hashes
    // below the current quantized threshold still matter at lower precision.
    if (wit) {
      for (int j = 0; j < lanes; ++j) {
        if (!lane_valid[j]) continue;
        auto& maximum = wit[hashvalv[j] >> shift];
        maximum = std::max(maximum, hashvalv[j]);
      }
    }
    // ── SIMD index/rest extraction + global filter ────────────────────────
#if defined(__AVX512F__)
    {
      __m512i vhash = _mm512_loadu_si512((void*)hashvalv);
      __m512i vmask = _mm512_set1_epi64(mask);
      __m512i vrest = _mm512_and_epi64(vhash, vmask);

      __m512i vgt = _mm512_set1_epi64(loc_global_thresh);
      __mmask8 pass_mask = _mm512_cmpge_epu64_mask(vrest, vgt);

      if (pass_mask != 0) {
        uint64_t restv[8];
        _mm512_storeu_si512(restv, vrest);

        for (int j = 0; j < lanes; j++) {
          if (!lane_valid[j]) continue;
          if (!(pass_mask & (1 << j))) continue;

          uint32_t idx = (uint32_t)(hashvalv[j] >> shift);
          uint64_t rest = restv[j];
          uint8_t cur = core[idx];
          if (rest < thresh[cur]) continue;

          uint8_t k = cur + 1;
          while (k <= qmax && rest >= thresh[k]) ++k;
          core[idx] = k;
          loc_is_calc = 0;

          if (cur == loc_min_reg) {
            if (!loc_min_dirty && loc_count_at_min > 0 && --loc_count_at_min == 0)
              loc_min_dirty = true;
          }
        }
      }
    }
#elif defined(__AVX2__)
    {
      const __m256i vmask2 = _mm256_set1_epi64x((int64_t)mask);
      __m256i vh0 = _mm256_loadu_si256((const __m256i*)hashvalv);
      __m256i vh1 = _mm256_loadu_si256((const __m256i*)(hashvalv + 4));
      __m256i vr0 = _mm256_and_si256(vh0, vmask2);
      __m256i vr1 = _mm256_and_si256(vh1, vmask2);

      // Unsigned >=: rest >= thresh  ⟺  !(thresh > rest)  via sign-flip trick
      const __m256i sign2 = _mm256_set1_epi64x((int64_t)0x8000000000000000ULL);
      __m256i vgt_adj = _mm256_xor_si256(_mm256_set1_epi64x((int64_t)loc_global_thresh), sign2);
      // fail bit i = 1 when thresh > rest[i] (unsigned)
      int f0 = _mm256_movemask_pd(_mm256_castsi256_pd(
                   _mm256_cmpgt_epi64(vgt_adj, _mm256_xor_si256(vr0, sign2))));
      int f1 = _mm256_movemask_pd(_mm256_castsi256_pd(
                   _mm256_cmpgt_epi64(vgt_adj, _mm256_xor_si256(vr1, sign2))));
      uint8_t pass_mask = (uint8_t)~((f1 << 4) | f0);

      if (pass_mask != 0) {
        uint64_t restv[8];
        _mm256_storeu_si256((__m256i*)restv,       vr0);
        _mm256_storeu_si256((__m256i*)(restv + 4), vr1);

        for (int j = 0; j < lanes; j++) {
          if (!lane_valid[j]) continue;
          if (!(pass_mask & (1u << j))) continue;

          uint32_t idx = (uint32_t)(hashvalv[j] >> shift);
          uint64_t rest = restv[j];
          uint8_t cur = core[idx];
          if (rest < thresh[cur]) continue;

          uint8_t k = cur + 1;
          while (k <= qmax && rest >= thresh[k]) ++k;
          core[idx] = k;
          loc_is_calc = 0;

          if (cur == loc_min_reg) {
            if (!loc_min_dirty && loc_count_at_min > 0 && --loc_count_at_min == 0)
              loc_min_dirty = true;
          }
        }
      }
    }
#else
    // Scalar path with global filter
    for (int j = 0; j < lanes; j++) {
      if (!lane_valid[j]) continue;
      const uint64_t rest = hashvalv[j] & mask;
      if (rest < loc_global_thresh) continue;

      uint32_t idx = (uint32_t)(hashvalv[j] >> shift);
      uint8_t cur = core[idx];
      if (rest < thresh[cur]) continue;

      uint8_t k = cur + 1;
      while (k <= qmax && rest >= thresh[k]) ++k;
      core[idx] = k;
      loc_is_calc = 0;

      if (cur == loc_min_reg) {
        if (!loc_min_dirty && loc_count_at_min > 0 && --loc_count_at_min == 0)
          loc_min_dirty = true;
      }
    }
#endif
  }

  // ── Remainder loop ──────────────────────────────────────────────────────
  for (uint64_t i = N; i < total_kmers; ++i) {
    if (invalid_count == 0) {
      uint64_t res = (fwd_enc <= rev_enc) ? fwd_enc : rev_enc;
      uint64_t hashval = Rank::RankStream::fmix64(res, seed_);
      const uint32_t idx = (uint32_t)(hashval >> shift);
      if (wit) wit[idx] = std::max(wit[idx], hashval);
      const uint64_t rest = hashval & mask;
      if (rest >= loc_global_thresh) {
        uint8_t cur = core[idx];
        if (rest >= thresh[cur]) {
          uint8_t k = cur + 1;
          while (k <= qmax && rest >= thresh[k]) ++k;
          core[idx] = k;
          loc_is_calc = 0;
          if (cur == loc_min_reg) {
            if (!loc_min_dirty && loc_count_at_min > 0 && --loc_count_at_min == 0)
              loc_min_dirty = true;
          }
        }
      }
    }
    if (i + 1 < total_kmers) {
      uint8_t ef_out = ENC(seq[i]);
      uint8_t ef_in  = ENC(seq[i + KMERLEN]);
      if (!VALID(ef_out)) invalid_count--;
      if (!VALID(ef_in))  invalid_count++;
      fwd_enc = ((fwd_enc << 2) | (VALID(ef_in) ? (ef_in & 3u) : 0u)) & fwd_mask;
      uint8_t er_in = VALID(ef_in) ? (COMP(ef_in) & 3u) : 0u;
      rev_enc = (rev_enc >> 2) | ((uint64_t)er_in << (2 * (KMERLEN - 1)));
    }
  }

  // Write back locals. If min tracking was exhausted, rebuild once at end.
  if (loc_min_dirty) {
    is_calculated_ = loc_is_calc;
    recompute_min();
  } else {
    min_reg_ = loc_min_reg;
    count_at_min_ = loc_count_at_min;
    global_thresh_ = loc_global_thresh;
    is_calculated_ = loc_is_calc;
  }
}

// ── containment ──────────────────────────────────────────────────────────────
// C(this ⊆ other) = (|A| + |B| - |AUB|) / |A|
double SetSketch::containment(const SetSketch& other) const
{
  metadata().requireSameFamily(other.metadata(), "SetSketch::containment");
  const double card_a = cardinality();
  if (card_a <= 0.0) return 0.0;
  const double card_b = other.cardinality();
  const double us     = union_size(other);
  const double inter  = card_a + card_b - us;
  return (inter > 0.0) ? inter / card_a : 0.0;
}

// ── ani ──────────────────────────────────────────────────────────────────────
// ANI = (2J / (1+J))^(1/kmer_size)   (Mash / Ondov et al. 2016)
double SetSketch::ani(const SetSketch& other, int kmer_size) const
{
  const double j = jaccard_index(other);
  if (j <= 0.0) return 0.0;
  if (j >= 1.0) return 1.0;
  return std::pow(2.0 * j / (1.0 + j), 1.0 / static_cast<double>(kmer_size));
}

Rank::RankMetadata SetSketch::metadata() const {
  Rank::RankMetadata meta;
  meta.backend = Rank::Backend::SetSketch;
  meta.hash_profile = Rank::HashProfile::Murmur3Fmix64V1;
  meta.weight_semantics = Rank::WeightSemantics::UnweightedSet;
  meta.resolution_kind = Rank::ResolutionKind::RegisterPrecisionBits;
  meta.fingerprint_bits = 64;
  meta.kmer_size = static_cast<uint16_t>(kmerLen_);
  meta.resolution = np_;
  meta.seed = seed_;
  meta.parameter_fingerprint =
      Rank::parameterFingerprint(base_, a_, q_);
  return meta;
}

// ── inverted index: block key extraction ─────────────────────────────────────
void SetSketch::getBlockKeys(std::vector<uint32_t>& keys, int blockSize) const {
    const int m = getM();
    const int nBlocks = m / blockSize;
    keys.resize(nBlocks);
    for (int b = 0; b < nBlocks; b++) {
        keys[b] = blockHash(static_cast<uint32_t>(b),
                            core_[b * 3],
                            core_[b * 3 + 1],
                            core_[b * 3 + 2]);
    }
}

// ── inverted index: exact Jaccard from flat core arrays (SIMD) ──────────────
double SetSketch::jaccardFromCores(
    const uint8_t* __restrict__ c1, const uint8_t* __restrict__ c2,
    int m, const double* __restrict__ baseInvPow, double factor,
    double card1, double card2) {
    if (m<=0 || card1<=0.0 || card2<=0.0) return 0.0;
    const double base=1.0/baseInvPow[1];
    const double a=double(m)*m*(base-1.0)/(factor*base*std::log(base));
    std::array<size_t,64> histogram{};
    double sum=0.0;
    for (int i=0; i<m; ++i) {
        const uint8_t rank=std::max(c1[i],c2[i]);
        if (rank>63) throw std::invalid_argument("SetSketch invalid register rank");
        ++histogram[rank]; sum += baseInvPow[rank];
    }
    const double us=setsketch_partitioned_cardinality_mle(histogram,m,base,a,62,factor/sum);
    if (us<=0.0) return 0.0;
    const double intersection=std::max(0.0,std::min(std::min(card1,card2),card1+card2-us));
    return std::min(1.0,intersection/us);
}

double SetSketch::jaccardFromCoresEarlyAbort(
    const uint8_t* c1, const uint8_t* c2, int m,
    const double* baseInvPow, double factor, double card1, double card2,
    double minJaccard) {
    const double j=jaccardFromCores(c1,c2,m,baseInvPow,factor,card1,card2);
    // The old harmonic tail bound is not valid for the corrected union MLE.
    // Evaluate the full estimate until a valid partial-histogram bound exists.
    return minJaccard>0.0 && j<minJaccard ? -1.0 : j;
}

double SetSketch::jaccardFromCoresBatch(
    const uint8_t* c1, const uint8_t* c2, int m,
    const double* baseInvPow, double factor, double card1, double card2,
    double minJaccard, const double* tailSum1, const double* tailSum2, int tailStep) {
    (void)tailSum1; (void)tailSum2; (void)tailStep;
    return jaccardFromCoresEarlyAbort(c1,c2,m,baseInvPow,factor,card1,card2,minJaccard);
}

#undef ENC
#undef COMP
#undef VALID
