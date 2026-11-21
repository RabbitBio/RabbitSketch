#include "Sketch.h"
#include "fastkmv.h"
#include "Kssd.h"
#include "estimators/SimilarityThreshold.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
bool sameBits(double a, double b) {
    uint64_t x, y;
    static_assert(sizeof(x) == sizeof(a), "double must be 64 bits");
    std::memcpy(&x, &a, sizeof(x));
    std::memcpy(&y, &b, sizeof(y));
    return x == y;
}
template<class Exception = std::invalid_argument, class F>
void rejects(F function) {
    try { function(); } catch (const Exception&) { return; }
    throw std::runtime_error("prepared batch accepted invalid input");
}

// Materialize the union independently from the native SIMD/two-pointer code.
// Empty/empty differs intentionally between legacy MinHash and the other two.
double unionPrefix(const std::vector<uint64_t>& a,
                   const std::vector<uint64_t>& b, size_t capacity,
                   double empty_empty = 0.0) {
    std::vector<uint64_t> joined;
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(joined));
    if (joined.empty()) return empty_empty;
    if (joined.size() > capacity) joined.resize(capacity);
    size_t common = 0;
    for (uint64_t value : joined)
        common += std::binary_search(a.begin(), a.end(), value) &&
                  std::binary_search(b.begin(), b.end(), value);
    return static_cast<double>(common) / joined.size();
}

std::vector<uint64_t> sample(std::mt19937_64& random, size_t count,
                             size_t universe, uint64_t offset) {
    std::vector<uint64_t> values(universe);
    for (size_t i = 0; i < universe; ++i) values[i] = offset + i;
    std::shuffle(values.begin(), values.end(), random);
    values.resize(count);
    std::sort(values.begin(), values.end());
    return values;
}

std::vector<double> cutoffs(double distance) {
    std::vector<double> values = {0.0, -0.0, 0.02, 0.05, 0.2, 1.0, 2.0, infinity};
    if (std::isfinite(distance)) {
        values.push_back(distance);
        values.push_back(std::nextafter(distance, infinity));
        if (distance > 0.0) values.push_back(std::nextafter(distance, 0.0));
    }
    return values;
}

void fastkmvCases() {
    std::mt19937_64 random(2026112101);
    for (uint32_t k : {2u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 65u, 1024u, 4096u, 16384u}) {
        for (unsigned trial = 0; trial < (k > 1024 ? 4u : 24u); ++trial) {
            const size_t universe = k * 5;
            const size_t na = trial == 0 ? 0 : trial % 3 ? k : random() % (k + 1);
            const size_t nb = trial == 0 ? 0 : trial % 4 ? k : random() % (k + 1);
            const uint64_t offset = trial % 2 ? Sketch::FastKMV::KEY_MAX - universe : 0;
            auto a = sample(random, na, universe, offset);
            auto b = sample(random, nb, universe, offset);
            if (trial % 7 == 0) b = a;
            auto left = Sketch::FastKMV::fromRegisters(k, 21, 42, a);
            auto right = Sketch::FastKMV::fromRegisters(k, 21, 42, b);
            left.finalize(); right.finalize();
            std::vector<Sketch::FastKMV*> sketches = {&left, &right};
            Sketch::PreparedFastKMVPairs full(sketches);
            check(full.size() == 2, "FastKMV batch size changed");
            check(sameBits(full.jaccard(0, 1), unionPrefix(a, b, k)), "FastKMV native union changed");
            for (size_t i = 0; i != 2; ++i) {
                for (size_t j = 0; j != 2; ++j) {
                    const double original = sketches[i]->distance(*sketches[j]);
                    check(sameBits(full.jaccard(i, j), sketches[i]->jaccard(*sketches[j])), "FastKMV unfiltered bits changed");
                    for (double cutoff : cutoffs(original)) {
                        Sketch::PreparedFastKMVPairs batch(sketches, cutoff);
                        const double minimum = Sketch::detail::minimumJaccardForMashDistance(cutoff, 21);
                        const double actual = batch.distance(i, j);
                        check(sameBits(batch.jaccard(i, j), sketches[i]->jaccard(*sketches[j], minimum)), "FastKMV thresholded Jaccard bits changed");
                        check(sameBits(actual, sketches[i]->distance(*sketches[j], cutoff)), "FastKMV thresholded distance bits changed");
                        check((actual < cutoff) == (original < cutoff), "FastKMV strict threshold membership changed");
                        if (original <= cutoff) check(sameBits(actual, original), "FastKMV qualifying distance changed");
                    }
                }
            }
        }
    }
}

void kssdCases() {
    std::mt19937_64 random(2026112102);
    for (bool wide : {false, true}) {
        const int half_k = wide ? 16 : 8;
        auto params = Sketch::getKssdParameters(half_k, 3, 0);
        for (size_t count : {0u, 1u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 65u, 1024u}) {
            for (unsigned trial = 0; trial < 12; ++trial) {
                const size_t universe = std::max(size_t(1), count * 4);
                const uint64_t offset = trial % 2 ? (wide ? UINT64_MAX : UINT32_MAX) - universe : 0;
                auto a = sample(random, count, universe, offset);
                auto b = sample(random, trial % 3 ? count : count / 8, universe, offset);
                if (trial % 5 == 0) b = a;
                Sketch::Kssd left(params), right(params);
                if (wide) { left.loadHashes64(a); right.loadHashes64(b); }
                else {
                    left.loadHashes({a.begin(), a.end()});
                    right.loadHashes({b.begin(), b.end()});
                }
                left.finalize(); right.finalize();
                std::vector<Sketch::Kssd*> sketches = {&left, &right};
                Sketch::PreparedKssdPairs full(sketches);
                check(full.size() == 2, "KSSD batch size changed");
                check(sameBits(full.jaccard(0, 1), unionPrefix(a, b, std::numeric_limits<size_t>::max())), "KSSD native intersection changed");
                for (size_t i = 0; i != 2; ++i) {
                    for (size_t j = 0; j != 2; ++j) {
                        const double original = sketches[i]->distance(sketches[j]);
                        check(sameBits(full.jaccard(i, j), sketches[i]->jaccard(sketches[j])), "KSSD unfiltered bits changed");
                        for (double cutoff : cutoffs(original)) {
                            Sketch::PreparedKssdPairs batch(sketches, cutoff);
                            const double minimum = cutoff >= 1.0 ? 0.0 : Sketch::detail::minimumJaccardForMashDistance(cutoff, 2 * half_k);
                            const double actual = batch.distance(i, j);
                            check(sameBits(batch.jaccard(i, j), sketches[i]->jaccard(sketches[j], minimum)), "KSSD thresholded Jaccard bits changed");
                            check(sameBits(actual, sketches[i]->distance(sketches[j], cutoff)), "KSSD thresholded distance bits changed");
                            check((actual < cutoff) == (original < cutoff), "KSSD strict threshold membership changed");
                            if (original <= cutoff) check(sameBits(actual, original), "KSSD qualifying distance changed");
                        }
                    }
                }
            }
        }
    }
}

void legacyMinHashCases() {
    std::mt19937_64 random(2026112103);
    for (uint32_t k : {2u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 65u, 1024u, 4096u, 16384u}) {
        for (unsigned trial = 0; trial < (k > 1024 ? 4u : 24u); ++trial) {
            const size_t universe = k * 5;
            const size_t na = trial == 0 ? 0 : trial % 3 ? k : random() % (k + 1);
            const size_t nb = trial == 0 ? 0 : trial % 4 ? k : random() % (k + 1);
            const uint64_t offset = trial % 2 ? UINT64_MAX - universe : 0;
            auto a = sample(random, na, universe, offset);
            auto b = sample(random, nb, universe, offset);
            if (trial % 7 == 0) b = a;
            auto left = Sketch::MinHash::fromHashes(21, k, 42, true, a, a.size(), 0);
            auto right = Sketch::MinHash::fromHashes(21, k, 42, true, b, b.size(), 0);
            std::vector<Sketch::MinHash*> sketches = {left.get(), right.get()};
            Sketch::PreparedMinHashPairs batch(sketches);
            check(batch.size() == 2, "MinHash batch size changed");
            check(sameBits(batch.jaccard(0, 1), unionPrefix(a, b, k, 1.0)), "MinHash native union changed");
            for (size_t i = 0; i != 2; ++i) {
                for (size_t j = 0; j != 2; ++j) {
                    const double original = sketches[i]->distance(sketches[j]);
                    check(sameBits(batch.jaccard(i, j), sketches[i]->jaccard(sketches[j])), "MinHash Jaccard bits changed");
                    check(sameBits(batch.distance(i, j), original), "MinHash distance bits changed");
                    for (double cutoff : cutoffs(original))
                        check((batch.distance(i, j) < cutoff) == (original < cutoff), "MinHash strict threshold membership changed");
                }
            }
        }
    }
}

void invalidCases() {
    Sketch::FastKMV fast(8), other_fast(8, 21, 43), capacity_fast(9), kmer_fast(8, 20);
    rejects([&] { Sketch::PreparedFastKMVPairs batch({&fast}); });
    fast.finalize(); other_fast.finalize(); capacity_fast.finalize(); kmer_fast.finalize();
    rejects([&] { Sketch::PreparedFastKMVPairs batch({&fast, nullptr}); });
    rejects([&] { Sketch::PreparedFastKMVPairs batch({&fast, &other_fast}); });
    rejects([&] { Sketch::PreparedFastKMVPairs batch({&fast, &capacity_fast}); });
    rejects([&] { Sketch::PreparedFastKMVPairs batch({&fast, &kmer_fast}); });
    Sketch::PreparedFastKMVPairs empty_fast({}), one_fast({&fast});
    check(empty_fast.size() == 0, "empty FastKMV batch changed");
    rejects<std::out_of_range>([&] { empty_fast.jaccard(0, 0); });
    rejects<std::out_of_range>([&] { one_fast.distance(0, 1); });

    auto params = Sketch::getKssdParameters(10, 4, 0);
    Sketch::Kssd kssd(params), other_kssd(params, 43), reduced(Sketch::getKssdParameters(10, 4, 1));
    rejects([&] { Sketch::PreparedKssdPairs batch({&kssd}); });
    kssd.finalize(); other_kssd.finalize(); reduced.finalize();
    rejects([&] { Sketch::PreparedKssdPairs batch({&kssd, nullptr}); });
    rejects([&] { Sketch::PreparedKssdPairs batch({&kssd, &other_kssd}); });
    rejects([&] { Sketch::PreparedKssdPairs batch({&kssd, &reduced}); });
    Sketch::PreparedKssdPairs empty_kssd({}), one_kssd({&kssd});
    check(empty_kssd.size() == 0, "empty KSSD batch changed");
    rejects<std::out_of_range>([&] { empty_kssd.distance(0, 0); });
    rejects<std::out_of_range>([&] { one_kssd.jaccard(1, 0); });

    Sketch::MinHash legacy(21, 8), other_legacy(21, 8, 43), capacity_legacy(21, 9), forward_legacy(21, 8, 42, false);
    rejects([&] { Sketch::PreparedMinHashPairs batch({&legacy}); });
    legacy.finalize(); other_legacy.finalize(); capacity_legacy.finalize(); forward_legacy.finalize();
    rejects([&] { Sketch::PreparedMinHashPairs batch({&legacy, nullptr}); });
    rejects([&] { Sketch::PreparedMinHashPairs batch({&legacy, &other_legacy}); });
    rejects([&] { Sketch::PreparedMinHashPairs batch({&legacy, &capacity_legacy}); });
    rejects([&] { Sketch::PreparedMinHashPairs batch({&legacy, &forward_legacy}); });
    Sketch::PreparedMinHashPairs empty_legacy({}), one_legacy({&legacy});
    check(empty_legacy.size() == 0, "empty MinHash batch changed");
    rejects<std::out_of_range>([&] { empty_legacy.jaccard(0, 0); });
    rejects<std::out_of_range>([&] { one_legacy.distance(1, 0); });

    for (double invalid : {-1.0, -infinity, std::numeric_limits<double>::quiet_NaN()}) {
        rejects([&] { Sketch::PreparedFastKMVPairs batch({&fast}, invalid); });
        rejects([&] { Sketch::PreparedFastKMVPairs batch({}, invalid); });
        rejects([&] { Sketch::PreparedKssdPairs batch({&kssd}, invalid); });
        rejects([&] { Sketch::PreparedKssdPairs batch({}, invalid); });
    }
}
} // namespace

int main() {
    try {
        fastkmvCases();
        kssdCases();
        legacyMinHashCases();
        invalidCases();
        std::cout << "prepared native set-pair parity passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
