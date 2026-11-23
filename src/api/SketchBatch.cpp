#include "api/SketchBatch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace Sketch { namespace API {
namespace {

void validateArguments(double cutoff, int threads) {
    if (!std::isfinite(cutoff) || cutoff < 0.0)
        throw std::invalid_argument("batch maximum distance must be finite and nonnegative");
    if (threads < 1)
        throw std::invalid_argument("batch thread count must be positive");
}

void validateKmer(int kmer_size) {
    if (kmer_size < 1 || kmer_size > 32)
        throw std::invalid_argument("batch k-mer length must be in [1,32]");
}

double mashDistance(double similarity, int kmer_size) {
    if (!std::isfinite(similarity))
        throw std::runtime_error("native batch query returned a non-finite similarity");
    if (similarity <= 0.0) return std::numeric_limits<double>::infinity();
    if (similarity >= 1.0) return 0.0;
    return -std::log(2.0 * similarity / (1.0 + similarity)) / static_cast<double>(kmer_size);
}

double queryValue(const Query::Result& result) {
    if (!result.estimate_available)
        throw std::runtime_error("native batch query unavailable: " + result.plan.reason);
    return result.value;
}

bool pairLess(const BatchMatch& left, const BatchMatch& right) {
    return left.left < right.left || (left.left == right.left && left.right < right.right);
}

struct FullPreparation {
    int kmer_size = 0;
    Query::Request request;
};

FullPreparation prepareFull(const std::vector<BuiltSketch>& sketches,
                            double max_distance, int num_threads) {
    validateArguments(max_distance, num_threads);
    if (sketches.size() > std::numeric_limits<uint32_t>::max())
        throw std::length_error("batch sample count exceeds uint32 sample identifiers");
    FullPreparation prepared;
    if (sketches.empty()) return prepared;
    const auto& reference = sketches.front();
    if (reference.algorithm() == Algorithm::LegacyMinHash)
        throw std::invalid_argument("batch comparison does not support legacy MinHash; use FastKMV");
    prepared.kmer_size = reference.metadata().kmer_size;
    validateKmer(prepared.kmer_size);
    if (reference.algorithm() == Algorithm::ProbMinHash &&
        reference.metadata().weight_semantics != Rank::WeightSemantics::UnweightedSet)
        prepared.request.metric = Query::Metric::WeightedJaccard;
    for (const auto& sketch : sketches) {
        reference.metadata().requireSameFamily(sketch.metadata(), "compareAllPairs");
        const auto plan = Query::planQuery(reference.descriptor(), sketch.descriptor(), prepared.request);
        if (!plan.executable())
            throw std::invalid_argument("batch query configuration unavailable: " + plan.reason);
    }
    return prepared;
}

void prepareIndexed(const SketchIndex& index, double max_distance,
                    int kmer_size, int num_threads) {
    validateArguments(max_distance, num_threads);
    validateKmer(kmer_size);
    if (index.size() > std::numeric_limits<uint32_t>::max())
        throw std::length_error("batch sample count exceeds uint32 sample identifiers");
    if (index.size() != 0 && index.kmerSize() != kmer_size)
        throw std::invalid_argument("batch k-mer length differs from the indexed sketches");
}

int streamWorkers(size_t count, int num_threads) {
#ifdef _OPENMP
    return std::max(1, count < static_cast<size_t>(num_threads)
        ? static_cast<int>(count) : num_threads);
#else
    (void)count;
    (void)num_threads;
    return 1;
#endif
}

int streamWorker() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

class TsvOutput {
public:
    explicit TsvOutput(const std::string& path) {
        output_.exceptions(std::ios::failbit | std::ios::badbit);
        output_.imbue(std::locale::classic());
        output_.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
        output_ << "left\tright\tsimilarity\tdistance\n";
    }
    void flush(std::ostringstream& buffer) {
        const std::string bytes = buffer.str();
        if (bytes.empty()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            output_.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        buffer.str(std::string());
        buffer.clear();
    }
    void close() { output_.close(); }
private:
    std::ofstream output_;
    std::mutex mutex_;
};

struct TsvWorker {
    TsvWorker() {
        buffer.exceptions(std::ios::failbit | std::ios::badbit);
        buffer.imbue(std::locale::classic());
        buffer << std::setprecision(std::numeric_limits<double>::max_digits10);
    }
    void append(TsvOutput& output, const BatchMatch& match) {
        buffer << match.left << '\t' << match.right << '\t'
               << match.similarity << '\t' << match.distance << '\n';
        ++rows;
        if (buffer.tellp() >= std::streampos(std::streamoff(1) << 20)) output.flush(buffer);
    }
    std::ostringstream buffer;
    uint64_t rows = 0;
    uint64_t compared = 0;
};

std::vector<std::unique_ptr<TsvWorker>> makeTsvWorkers(int workers) {
    std::vector<std::unique_ptr<TsvWorker>> result;
    result.reserve(workers);
    for (int i = 0; i < workers; ++i) result.emplace_back(new TsvWorker);
    return result;
}

BatchComparisonSummary finishTsv(TsvOutput& output,
                                std::vector<std::unique_ptr<TsvWorker>>& workers) {
    BatchComparisonSummary summary;
    for (const auto& worker : workers) {
        output.flush(worker->buffer);
        summary.rows += worker->rows;
        summary.compared_pairs += worker->compared;
    }
    output.close(); // Includes deferred write/close errors, even for header-only output.
    return summary;
}

} // namespace

void BatchMatches::writeTsv(const std::string& path) const {
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.imbue(std::locale::classic());
    output.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
    output << "left\tright\tsimilarity\tdistance\n";
    output << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& match : values_)
        output << match.left << '\t' << match.right << '\t'
               << match.similarity << '\t' << match.distance << '\n';
    output.close();
}

BatchMatches compareAllPairs(const std::vector<BuiltSketch>& sketches,
                             double max_distance, int num_threads) {
    const auto prepared = prepareFull(sketches, max_distance, num_threads);
    const size_t count = sketches.size();
    const int kmer_size = prepared.kmer_size;
    const auto& request = prepared.request;
    if (count < 2 || max_distance == 0.0) return {};

    std::vector<std::vector<BatchMatch>> rows(count);
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    const int workers = count < static_cast<size_t>(num_threads) ? static_cast<int>(count) : num_threads;
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
    for (size_t i = 0; i < count; ++i) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
            auto& row = rows[i];
            for (size_t j = i + 1; j < count; ++j) {
                const double similarity = queryValue(sketches[i].query(sketches[j], request));
                const double distance = mashDistance(similarity, kmer_size);
                if (distance < max_distance)
                    row.push_back({static_cast<uint32_t>(i), static_cast<uint32_t>(j),
                                   similarity, distance});
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            #pragma omp critical(rabbitsketch_batch_error)
            { if (!error) error = std::current_exception(); }
        }
    }
    if (error) std::rethrow_exception(error);
    std::vector<BatchMatch> matches;
    size_t total = 0;
    for (const auto& row : rows) {
        if (row.size() > matches.max_size() - total)
            throw std::length_error("batch match collection exceeds vector capacity");
        total += row.size();
    }
    matches.reserve(total);
    for (auto& row : rows) {
        matches.insert(matches.end(), std::make_move_iterator(row.begin()),
                       std::make_move_iterator(row.end()));
        std::vector<BatchMatch>().swap(row);
    }
    return BatchMatches(std::move(matches));
}

BatchMatches compare_index(const SketchIndex& index, double max_distance,
                           int kmer_size, int num_threads) {
    prepareIndexed(index, max_distance, kmer_size, num_threads);
    if (index.size() < 2 || max_distance == 0.0) return {};

    // Existing index verification already evaluates every touched candidate.
    // Zero prevents an inverse exp/log boundary from introducing extra misses.
    const auto indexed = index.pairs(0.0, num_threads);
    std::vector<BatchMatch> matches;
    for (const auto& match : indexed) {
        if (match.left >= match.right || match.right >= index.size())
            throw std::logic_error("native index returned an invalid sample pair");
        const double similarity = queryValue(match.estimate);
        const double distance = mashDistance(similarity, kmer_size);
        if (distance < max_distance)
            matches.push_back({match.left, match.right, similarity, distance});
    }
    std::sort(matches.begin(), matches.end(), pairLess);
    for (size_t i = 1; i < matches.size(); ++i)
        if (!pairLess(matches[i - 1], matches[i]))
            throw std::logic_error("native index returned duplicate sample pairs");
    return BatchMatches(std::move(matches));
}

BatchMatches compare_index(const std::vector<BuiltSketch>& sketches,
                           double max_distance, int num_threads, NumaIndexOptions numa) {
    validateArguments(max_distance, num_threads);
    const int kmer_size = sketches.empty() ? 21 : sketches.front().metadata().kmer_size;
    validateKmer(kmer_size);
    const SketchIndex index(sketches, num_threads, numa);
    return compare_index(index, max_distance, kmer_size, num_threads);
}

BatchComparisonSummary compareAllPairsToTsv(
    const std::vector<BuiltSketch>& sketches, const std::string& path,
    double max_distance, int num_threads) {
    const auto prepared = prepareFull(sketches, max_distance, num_threads);
    const size_t count = sketches.size();
    const int workers = streamWorkers(count, num_threads);
    auto buffers = makeTsvWorkers(workers);
    TsvOutput output(path);
    if (count < 2 || max_distance == 0.0) return finishTsv(output, buffers);
    std::exception_ptr error;
    std::atomic<bool> failed{false};
    #pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
    for (size_t i = 0; i < count; ++i) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
            auto& worker = *buffers[streamWorker()];
            for (size_t j = i + 1; j < count; ++j) {
                if ((j & 255) == 0 && failed.load(std::memory_order_relaxed)) break;
                const double similarity = queryValue(sketches[i].query(sketches[j], prepared.request));
                ++worker.compared;
                const double distance = mashDistance(similarity, prepared.kmer_size);
                if (distance < max_distance)
                    worker.append(output, {static_cast<uint32_t>(i), static_cast<uint32_t>(j),
                                           similarity, distance});
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            #pragma omp critical(rabbitsketch_stream_full_error)
            { if (!error) error = std::current_exception(); }
        }
    }
    if (error) std::rethrow_exception(error);
    return finishTsv(output, buffers);
}

BatchComparisonSummary compare_index(
    const SketchIndex& index, const std::string& path,
    double max_distance, int kmer_size, int num_threads) {
    prepareIndexed(index, max_distance, kmer_size, num_threads);
    auto buffers = makeTsvWorkers(streamWorkers(index.size(), num_threads));
    TsvOutput output(path);
    if (index.size() < 2 || max_distance == 0.0) return finishTsv(output, buffers);
    const uint64_t compared = index.visitPairs([&](const IndexMatch& match) {
        if (match.left >= match.right || match.right >= index.size())
            throw std::logic_error("native index returned an invalid sample pair");
        const double similarity = queryValue(match.estimate);
        const double distance = mashDistance(similarity, kmer_size);
        if (distance < max_distance)
            buffers[streamWorker()]->append(output, {match.left, match.right, similarity, distance});
    }, 0.0, num_threads);
    auto summary = finishTsv(output, buffers);
    summary.compared_pairs = compared;
    return summary;
}

BatchComparisonSummary compare_index(
    const std::vector<BuiltSketch>& sketches, const std::string& path,
    double max_distance, int num_threads, NumaIndexOptions numa) {
    validateArguments(max_distance, num_threads);
    const int kmer_size = sketches.empty() ? 21 : sketches.front().metadata().kmer_size;
    validateKmer(kmer_size);
    const SketchIndex index(sketches, num_threads, numa);
    return compare_index(index, path, max_distance, kmer_size, num_threads);
}

}} // namespace Sketch::API
