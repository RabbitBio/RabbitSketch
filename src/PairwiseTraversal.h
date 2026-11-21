#ifndef RABBITSKETCH_PAIRWISE_TRAVERSAL_H
#define RABBITSKETCH_PAIRWISE_TRAVERSAL_H

#include <algorithm>
#include <cstddef>

namespace Sketch {
namespace detail {

// Call collectively from an OpenMP team. Each unordered pair is visited once,
// with its original left/right orientation. Blocks change traversal order only;
// no candidate sampling, similarity filtering or floating-point work occurs.
template<class PairFn>
void forEachUpperTrianglePair(std::size_t count, std::size_t tile, PairFn&& pair) {
    tile = std::max<std::size_t>(1, tile);
    #pragma omp for schedule(dynamic, 1)
    for (std::size_t block_i = 0; block_i < count; block_i += tile) {
        const std::size_t end_i = block_i + std::min(tile, count - block_i);
        for (std::size_t block_j = block_i; block_j < count; block_j += tile) {
            const std::size_t end_j = block_j + std::min(tile, count - block_j);
            for (std::size_t i = block_i; i < end_i; ++i)
                for (std::size_t j = std::max(i + 1, block_j); j < end_j; ++j)
                    pair(i, j);
        }
    }
}

inline std::size_t pairwiseTileSize(std::size_t bytes_per_sketch,
                                  std::size_t count, std::size_t workers) {
    const std::size_t target = std::size_t(1) << 20;
    const std::size_t cache_tile = std::max<std::size_t>(8,
        std::min<std::size_t>(64, target / std::max<std::size_t>(1, bytes_per_sketch)));
    // Each work item owns a triangular block row. Keep at least eight rows
    // per worker where possible, so small batches do not leave cores idle.
    const std::size_t parallel_tile = std::max<std::size_t>(1,
        count / std::max<std::size_t>(1, workers) / 8);
    return std::min(cache_tile, parallel_tile);
}

} // namespace detail
} // namespace Sketch
#endif
