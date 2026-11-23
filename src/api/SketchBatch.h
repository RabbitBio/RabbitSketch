#ifndef RABBITSKETCH_API_SKETCH_BATCH_H
#define RABBITSKETCH_API_SKETCH_BATCH_H

#include "api/SketchBuilder.h"
#include "api/SketchIndex.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace Sketch { namespace API {

struct BatchMatch {
    uint32_t left = 0;
    uint32_t right = 0;
    double similarity = 0.0;
    double distance = 0.0;
};

struct BatchComparisonSummary {
    uint64_t rows = 0;
    /** Number of native pair queries performed; all i<j for the full route,
     * touched unique candidates for the index route. Zero for cutoff zero. */
    uint64_t compared_pairs = 0;
};

/** Owning, deterministic (left,right)-ordered native results. No Python
 * objects are needed while the comparison loop is running. */
class BatchMatches {
public:
    BatchMatches() = default;
    size_t size() const noexcept { return values_.size(); }
    const BatchMatch& at(size_t index) const { return values_.at(index); }
    const std::vector<BatchMatch>& values() const noexcept { return values_; }
    /** Header: left/right/similarity/distance, tab separated. Doubles use
     * 17 significant digits and the classic locale. I/O failures throw. */
    void writeTsv(const std::string& path) const;

private:
    explicit BatchMatches(std::vector<BatchMatch> values) : values_(std::move(values)) {}
    std::vector<BatchMatch> values_;
    friend BatchMatches compareAllPairs(const std::vector<BuiltSketch>&, double, int);
    friend BatchMatches compare_index(const SketchIndex&, double, int, int);
};

/** Enumerate every i<j in a homogeneous immutable collection. Native public
 * Jaccard queries are used (WeightedJaccard for weighted ProbMinHash), followed
 * by one common Mash conversion. Only distance < max_distance is retained.
 * The cutoff must be finite and nonnegative; zero produces no matches.
 * num_threads must be positive. Input sketches must not be modified while
 * this function runs. Empty collections are valid. Legacy MinHash is rejected:
 * its public factory can retain mutable, unsealed query state. Use FastKMV. */
BatchMatches compareAllPairs(const std::vector<BuiltSketch>& sketches,
                             double max_distance = 0.05, int num_threads = 1);

/** Compare existing indexed candidates using the same Mash conversion and
 * strict cutoff as compareAllPairs. kmer_size must equal index.kmerSize()
 * for nonempty indexes. Empty indexes accept any k in [1,32].
 * This preserves index.approximateCandidates(): HLL/SetSketch candidates can
 * omit true matches. No additional approximate filtering is introduced.
 * A zero Jaccard candidate cutoff is used conservatively, avoiding floating
 * inverse-threshold rounding; final filtering always uses Mash distance. */
BatchMatches compare_index(const SketchIndex& index, double max_distance = 0.05,
                           int kmer_size = 21, int num_threads = 1);

/** Build an index over an existing homogeneous sketch collection, then compare
 * its candidates. The common k-mer length is inferred from the sketches;
 * empty collections use k=21. Cutoff/thread validation precedes construction.
 * Input sketches must remain immutable while this function runs. Index
 * construction uses the requested NUMA options and retains the original
 * candidate semantics: HLL/SetSketch witnesses can omit true matches. */
BatchMatches compare_index(const std::vector<BuiltSketch>& sketches,
                           double max_distance = 0.05, int num_threads = 1,
                           NumaIndexOptions numa = {});

/** Bounded-memory alternatives with the same native query and strict distance
 * filter as the collection-returning functions above. Write the same TSV
 * schema/17-digit doubles as BatchMatches::writeTsv, with nondeterministic row
 * order. Each worker flushes its formatting buffer at 1 MiB (plus one row),
 * with a bounded transient string copy for the write; no global result list
 * is retained. Timing these calls includes formatting/output/close. Validation
 * precedes opening/truncating path. Errors throw; partial output is retained.
 * Empty collections or cutoff zero still write a header and validate I/O. */
BatchComparisonSummary compareAllPairsToTsv(
    const std::vector<BuiltSketch>& sketches, const std::string& path,
    double max_distance = 0.05, int num_threads = 1);
BatchComparisonSummary compare_index(
    const SketchIndex& index, const std::string& path,
    double max_distance = 0.05, int kmer_size = 21, int num_threads = 1);
BatchComparisonSummary compare_index(
    const std::vector<BuiltSketch>& sketches, const std::string& path,
    double max_distance = 0.05, int num_threads = 1, NumaIndexOptions numa = {});

/** Source-compatible aliases for the original index comparison entry points. */
inline BatchMatches compareIndexed(const SketchIndex& index, double max_distance = 0.05,
                                   int kmer_size = 21, int num_threads = 1) {
    return compare_index(index, max_distance, kmer_size, num_threads);
}
inline BatchComparisonSummary compareIndexedToTsv(
    const SketchIndex& index, const std::string& path,
    double max_distance = 0.05, int kmer_size = 21, int num_threads = 1) {
    return compare_index(index, path, max_distance, kmer_size, num_threads);
}

}} // namespace Sketch::API
#endif
