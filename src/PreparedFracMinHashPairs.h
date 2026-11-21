#ifndef RABBITSKETCH_PREPARED_FRACMINHASH_PAIRS_H
#define RABBITSKETCH_PREPARED_FRACMINHASH_PAIRS_H

#include "fracminhash.h"
#include "api/RuntimeInfo.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace Sketch {

// A homogeneous, immutable batch. Source sketches must outlive this view and
// must not be modified until all comparisons finish. Preparation finalizes each
// source exactly once, before parallel queries. The original public pairwise
// API remains responsible for mixed-scale comparisons.
class PreparedFracMinHashPairs {
    struct View { const uint64_t* data; size_t size; };
    std::vector<View> views_;
    int kmer_size_ = 21;
public:
    explicit PreparedFracMinHashPairs(const std::vector<FracMinHash*>& sketches) {
        if (sketches.empty()) return;
        if (!sketches.front()) throw std::invalid_argument("Null FracMinHash batch member");
        const auto metadata = sketches.front()->metadata();
        const auto scaled = sketches.front()->getScaled();
        kmer_size_ = sketches.front()->getKmerSize();
        views_.reserve(sketches.size());
        for (auto* sketch : sketches) {
            if (!sketch) throw std::invalid_argument("Null FracMinHash batch member");
            metadata.requireSameFamily(sketch->metadata(), "PreparedFracMinHashPairs", true);
            if (sketch->getScaled() != scaled)
                throw std::invalid_argument("FracMinHash prepared batch needs one scale");
            const auto& hashes = sketch->hashes();
            views_.push_back({hashes.data(), hashes.size()});
        }
    }
    size_t size() const noexcept { return views_.size(); }
    double jaccard(size_t left, size_t right) const {
        const auto& a = views_.at(left);
        const auto& b = views_.at(right);
        const uint64_t common = Runtime::countSortedIntersectionU64(a.data,a.size,b.data,b.size);
        const uint64_t united = static_cast<uint64_t>(a.size) + b.size - common;
        return united == 0 ? 1.0 : static_cast<double>(common) / united;
    }
    double distance(size_t left, size_t right) const {
        const double similarity = jaccard(left,right);
        if (!(similarity > 0.0)) return std::numeric_limits<double>::infinity();
        if (similarity >= 1.0) return 0.0;
        return -std::log(2.0 * similarity / (1.0 + similarity)) / static_cast<double>(kmer_size_);
    }
};

} // namespace Sketch
#endif
