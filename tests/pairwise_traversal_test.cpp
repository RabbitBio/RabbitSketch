#include "PairwiseTraversal.h"
#include <atomic>
#include <cstdio>
#include <memory>
#include <vector>

int main() {
    if (Sketch::detail::pairwiseTileSize(8192, 272, 128) != 1 ||
        Sketch::detail::pairwiseTileSize(8192, 4096, 128) != 4 ||
        Sketch::detail::pairwiseTileSize(8192, 8192, 128) != 8 ||
        Sketch::detail::pairwiseTileSize(8192, 195631, 128) != 64 ||
        Sketch::detail::pairwiseTileSize(131072, 195631, 128) != 8) return 1;
    for (std::size_t n : {std::size_t(0), 1ul, 2ul, 7ul, 65ul, 129ul}) {
        for (std::size_t tile : {std::size_t(0), 1ul, 3ul, 8ul, 64ul, 256ul}) {
            std::unique_ptr<std::atomic<unsigned>[]> seen(new std::atomic<unsigned>[n * n]);
            for (std::size_t k = 0; k < n * n; ++k) seen[k].store(0);
            #pragma omp parallel num_threads(4)
            {
                Sketch::detail::forEachUpperTrianglePair(n, tile,
                    [&](std::size_t i, std::size_t j) { seen[i * n + j].fetch_add(1); });
            }
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    if (seen[i * n + j].load() != unsigned(i < j)) {
                        std::fprintf(stderr, "Invalid pair count n=%zu tile=%zu i=%zu j=%zu\n", n,tile,i,j);
                        return 1;
                    }
        }
    }
    std::puts("Every upper-triangle pair visited exactly once with original orientation");
}
