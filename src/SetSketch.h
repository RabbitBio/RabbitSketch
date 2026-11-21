/**
 * SetSketch - Extreme-optimized: O(1) integer-only add with global lower-bound filter,
 * SIMD-accelerated update(), and SIMD-gather cardinality/distance.
 *
 * Hot path: 1 comparison against cached global threshold → skip >95% of hashes.
 * Each item updates one register. At Poisson load lambda=n/m, the register
 * distribution is P(R <= k) = exp(-lambda * (1-exp(-a * base^(-k)))).
 */
#ifndef _SETSKETCH_H_
#define _SETSKETCH_H_

#include <cstdint>
#include <vector>
#include <cmath>
#include <cassert>
#include <algorithm>
#include "rank/RankMetadata.h"

namespace Sketch {

class SetSketch {
public:
  SetSketch(int np = 14, double base = 2.0, double a = 5.0, int kmerlen = 32,
            bool track_witnesses = true, uint64_t seed = 42);
  /** Restore a validated native register state without original sequence. */
  static SetSketch fromRegisters(uint32_t precision,
                                 double base,
                                 double a,
                                 int kmer_size,
                                 uint64_t seed,
                                 const std::vector<uint8_t>& registers);
  ~SetSketch() = default;

  void update(char* seq);
  void update(char* seq, size_t len);
  /// Cache cardinality and seal further updates. Idempotent; retain the
  /// registers and refinement values needed by queries and state operations.
  void finalize();
  bool isSealed() const noexcept { return sealed_; }
  /**
   * Add an already coordinated 64-bit RankStream fingerprint.
   * This bypasses sequence canonicalization and hashing; callers are
   * responsible for following the contract reported by metadata().
   */
  void addFingerprint(uint64_t fingerprint);
  /**
   * Exact folding replays the maximum full fingerprint in every source
   * partition, including rank-zero partitions. Compact register-only states
   * cannot reconstruct these refinement values and reject lower precision.
   */
  SetSketch project(uint32_t target_precision) const;
  SetSketch merge(const SetSketch& other) const;
  std::vector<uint64_t> storeHashes() const {
    return std::vector<uint64_t>(core_.begin(), core_.end());
  }
  double cardinality() const;

  /// Conditional joint likelihood for this implementation's partitioned
  /// registers, using separately fitted marginal cardinalities. Includes
  /// empty and censored ranks; it is not the dense SetSketch rank-order model.
  double jaccard_index(const SetSketch& other) const;

  /**
   * Prepared comparisons of an immutable, homogeneous collection.
   * Preparation checks compatibility once and stores marginal estimates
   * without changing the source sketches or their lazy caches. All input
   * sketches must remain alive and unchanged for the batch's lifetime.
   * Concurrent const batch queries are safe under that lifetime contract.
   * Ordered pairs retain the original conditional joint MLE arithmetic.
   */
  class PairwiseBatch {
  public:
    size_t size() const noexcept { return sketches_.size(); }
    double jaccard(size_t left, size_t right) const;
  private:
    friend class SetSketch;
    PairwiseBatch() = default;
    std::vector<const SetSketch*> sketches_;
    std::vector<double> cardinalities_;
  };
  static PairwiseBatch preparePairwiseBatch(
      const std::vector<const SetSketch*>& sketches);

  /// Joint MLE estimator. Identical to `jaccard_index()` — kept for explicit
  /// callers that want to make the estimator choice unambiguous.
  double jaccard_index_mle(const SetSketch& other) const;

  /// Inclusion-exclusion Jaccard using partitioned marginal/union estimates:
  /// J = (|A|+|B|-|A union B|)/|A union B|, with a feasible intersection.
  /// Available for explicit comparisons; the default uses joint likelihood.
  double jaccard_index_inclexcl(const SetSketch& other) const;

  double distance(const SetSketch& other) const { return 1.0 - jaccard_index(other); }

  /// Containment of *this in other: |A ∩ B| / |A|.
  ///   C(A⊆B) = (|A| + |B| - |AUB|) / |A|
  double containment(const SetSketch& other) const;

  /// Average Nucleotide Identity from Jaccard similarity.
  ///   ANI = (2J / (1+J))^(1/kmer_size)
  /// @param kmer_size  k-mer length used during sketching (default 32).
  double ani(const SetSketch& other, int kmer_size = 32) const;
  const std::vector<uint8_t>& getCore() const { return core_; }
  const std::vector<uint64_t>& getWitnesses() const { return witnesses_; }
  bool tracksWitnesses() const { return track_witnesses_; }
  void clearWitnesses() {
    std::vector<uint64_t>().swap(witnesses_);
    track_witnesses_ = false;
  }
  double equalRegisterFraction(const SetSketch& other) const;
  double distanceFiltered(const SetSketch& other,
                          double min_jaccard,
                          double prefilter_factor = 0.3) const;
  void printSketch();

  // Expose internals for inline distance computation in test harness
  double getFactor() const { return factor_; }
  const double* getBaseInvPow() const { return base_inv_pow_; }
  int getM() const { return (int)(1ULL << np_); }
  double getBase() const { return base_; }
  double getA() const { return a_; }
  uint32_t getQ() const { return q_; }
  uint32_t getPrecision() const { return np_; }
  int getKmerSize() const { return kmerLen_; }
  uint64_t getSeed() const { return seed_; }
  Rank::RankMetadata metadata() const;

  // ── Inverted index support (block-of-3 registers) ─────────────────────────
  // Individual 8-bit registers have only 256 values → too low entropy for
  // effective inverted-index filtering.  Grouping 3 adjacent registers into
  // one block key drops random collision from 1/256 to ~(1/256)^3 ≈ 6e-8.
  // Candidates passing the block-match threshold are verified with exact
  // SetSketch Jaccard — zero accuracy loss.

  /** FNV-1a hash of a block of 3 register values. */
  static uint32_t blockHash(uint32_t blockIdx,
                            uint8_t v1, uint8_t v2, uint8_t v3) {
      uint32_t h = 2166136261u;
      h ^= blockIdx; h *= 16777619u;
      h ^= v1;       h *= 16777619u;
      h ^= v2;       h *= 16777619u;
      h ^= v3;       h *= 16777619u;
      return h;
  }

  /** Fill @p keys with one uint32_t key per block of 3 registers. */
  void getBlockKeys(std::vector<uint32_t>& keys, int blockSize = 3) const;

  /** Number of full blocks for a given register count and block size. */
  static int numBlocks(int m, int blockSize = 3) { return m / blockSize; }

  /**
   * Conservative min matching-block threshold for direct-distance filter.
   * P(block match | J) ≈ J^3.  6-sigma safety margin → essentially zero
   * false negatives.
   */
  static int minMatchBlocksForDist(double maxDist, int nBlocks) {
      double minJac  = 1.0 - maxDist;
      double pBlock  = minJac * minJac * minJac;
      double expected = nBlocks * pBlock;
      double sd       = std::sqrt(expected * (1.0 - pBlock));
      return std::max(1, static_cast<int>(std::floor(expected - 6.0 * sd)));
  }

  /// Flat-array inclusion-exclusion estimates use the partitioned union
  /// cardinality model. Threshold variants evaluate the full estimate and
  /// return -1 when it is below the threshold; harmonic tail bounds are not
  /// valid for this model. Filtering on inclusion-exclusion is not a proven
  /// bound on the separate conditional joint estimate.
  static double jaccardFromCores(const uint8_t* c1, const uint8_t* c2, int m,
                                 const double* baseInvPow, double factor,
                                 double card1, double card2);
  static double jaccardFromCoresEarlyAbort(const uint8_t* c1, const uint8_t* c2, int m,
                                           const double* baseInvPow, double factor,
                                           double card1, double card2, double minJaccard);

  /// Same partitioned conditional joint estimator as jaccard_index_mle().
  static double jaccardFromCoresMLE(const uint8_t* c1, const uint8_t* c2, int m,
                                    const double* baseInvPow, double factor,
                                    double card1, double card2,
                                    double base, uint32_t q);

  /// Compatibility signature. Suffix sums and tailStep are currently ignored;
  /// the full corrected inclusion-exclusion estimate is thresholded.
  static double jaccardFromCoresBatch(
      const uint8_t* c1, const uint8_t* c2, int m,
      const double* baseInvPow, double factor,
      double card1, double card2, double minJaccard,
      const double* tailSum1, const double* tailSum2,
      int tailStep);

private:
  void add_slow(uint64_t hashval);
  void recompute_min();
  double union_size(const SetSketch& other) const;
  void ensure_cardinality() const;
  double calculate_cardinality() const;

  std::vector<uint8_t> core_;
  std::vector<uint64_t> witnesses_;  // maximum full hash in each partition
  bool track_witnesses_;
  bool sealed_ = false;
  uint32_t np_;
  uint32_t q_;                         // last finite threshold; q+1 is saturation
  double base_;
  double a_;
  double factor_;

  // Precomputed lookup tables
  uint64_t thresholds_[64];            // CDF thresholds (stack-allocated, always in cache)
  double   base_inv_pow_[64];          // base^(-k) for k=0..63
  uint64_t mask_u_;
  uint32_t shift_;

  // Global lower-bound tracking (like HLL's implicit filter via clz)
  uint8_t  min_reg_;                   // current min register value
  uint32_t count_at_min_;              // registers still at min_reg_
  uint64_t global_thresh_;             // = thresholds_[min_reg_], cached in register

  mutable double value_;
  mutable uint8_t is_calculated_;
  int      kmerLen_;    // k-mer length used in update() (default 32)
  uint64_t seed_;       // coordinated RankStream seed
};

} // namespace Sketch

#endif
