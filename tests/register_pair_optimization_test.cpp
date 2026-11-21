#include "Sketch.h"
#include "SetSketch.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

size_t checks = 0;

void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}

void requireSameBits(double actual, double expected, const char* message) {
    require(std::memcmp(&actual, &expected, sizeof(double)) == 0, message);
}

template<class Exception, class Function>
void requireThrows(Function function, const char* message) {
    bool caught = false;
    try { function(); }
    catch (const Exception&) { caught = true; }
    require(caught, message);
}

uint64_t fingerprint(uint64_t value) {
    value += UINT64_C(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

// In addition to registers, preparation promises not to update lazy caches,
// sealing flags or owned-buffer metadata. Reading the object representation
// as bytes lets this test observe that promise without exposing cache fields.
template<class SketchType>
struct Snapshot {
    std::array<unsigned char, sizeof(SketchType)> object;
    std::vector<uint8_t> registers;
    std::vector<uint64_t> witnesses;

    explicit Snapshot(const SketchType& sketch)
        : registers(sketch.getCore()), witnesses(sketch.getWitnesses()) {
        std::memcpy(object.data(), &sketch, sizeof(SketchType));
    }

    void check(const SketchType& sketch) const {
        require(std::memcmp(object.data(), &sketch, sizeof(SketchType)) == 0,
                "Prepared comparison mutated a source object or lazy cache");
        require(registers == sketch.getCore(),
                "Prepared comparison mutated source registers");
        require(witnesses == sketch.getWitnesses(),
                "Prepared comparison mutated source witnesses");
    }
};

template<class SketchType>
std::vector<double> checkBatch(const std::vector<SketchType>& sketches) {
    std::vector<const SketchType*> pointers;
    std::vector<Snapshot<SketchType>> before;
    for (const auto& sketch : sketches) {
        pointers.push_back(&sketch);
        before.emplace_back(sketch);
    }
    const auto batch = SketchType::preparePairwiseBatch(pointers);
    require(batch.size() == sketches.size(), "Prepared batch size changed");
    for (size_t i = 0; i < sketches.size(); ++i) before[i].check(sketches[i]);

    // Ordinary SetSketch queries populate their own lazy cache, so compare
    // against separate copies. The prepared sources remain immutable.
    auto reference = sketches;
    std::vector<double> similarities;
    for (size_t left = 0; left < sketches.size(); ++left) {
        for (size_t right = 0; right < sketches.size(); ++right) {
            const double expected = reference[left].jaccard_index(reference[right]);
            const double actual = batch.jaccard(left, right);
            requireSameBits(actual, expected,
                            "Prepared Jaccard differs bitwise from ordered public query");
            requireSameBits(batch.jaccard(left, right), actual,
                            "Repeated prepared query changed result bits");
            similarities.push_back(actual);
        }
    }
    for (size_t i = 0; i < sketches.size(); ++i) before[i].check(sketches[i]);
    requireThrows<std::out_of_range>([&] { batch.jaccard(sketches.size(), 0); },
                                    "Batch accepted an invalid left index");
    requireThrows<std::out_of_range>([&] { batch.jaccard(0, sketches.size()); },
                                    "Batch accepted an invalid right index");
    return similarities;
}

template<class SketchType>
void checkColdWarmAndSealed(std::vector<SketchType> sketches) {
    const auto cold = checkBatch(sketches);
    for (auto& sketch : sketches) sketch.cardinality();
    const auto warm = checkBatch(sketches);
    require(cold.size() == warm.size(), "Cold and warm result dimensions differ");
    for (size_t i = 0; i < cold.size(); ++i)
        requireSameBits(warm[i], cold[i],
                        "Warming the default marginal cache changed Jaccard bits");
    for (auto& sketch : sketches) sketch.finalize();
    const auto sealed = checkBatch(sketches);
    for (size_t i = 0; i < cold.size(); ++i)
        requireSameBits(sealed[i], cold[i],
                        "Finalization changed prepared Jaccard bits");
}

template<class SketchType>
void populate(std::vector<SketchType>& sketches) {
    // Empty, two partially shared sets of different sizes, an exact duplicate,
    // a strict subset, and a disjoint set. Both pair orientations are tested.
    for (uint64_t i = 0; i < 25000; ++i) {
        const uint64_t hash = fingerprint(i);
        if (i < 16000) sketches[1].addFingerprint(hash);
        if (i >= 7000) sketches[2].addFingerprint(hash);
        if (i < 19) sketches[4].addFingerprint(hash);
        if (i >= 19000) sketches[5].addFingerprint(fingerprint(i + 100000));
    }
    sketches[3] = sketches[1];
}

void checkDefaultFamilies() {
    for (int precision : {4, 8, 13, 15, 17}) {
        std::vector<Sketch::HyperLogLog> hll;
        std::vector<Sketch::SetSketch> setsketch;
        for (size_t i = 0; i < 6; ++i) {
            // Witness policy is not part of query compatibility: include both.
            hll.emplace_back(precision, 21, 42, i == 1);
            setsketch.emplace_back(precision, 2.0, 5.0, 21, i == 1, 42);
        }
        populate(hll);
        populate(setsketch);
        checkColdWarmAndSealed(hll);
        checkColdWarmAndSealed(setsketch);
    }
    // The SetSketch marginal solver also supports different base/scale pairs.
    for (double base : {1.5, 3.0}) {
        std::vector<Sketch::SetSketch> sketches;
        for (size_t i = 0; i < 6; ++i)
            sketches.emplace_back(8, base, 0.7, 21, false, 42);
        populate(sketches);
        checkColdWarmAndSealed(sketches);
    }
}

void checkRestoredRanks() {
    constexpr uint32_t precision = 4;
    std::vector<uint8_t> a(1u << precision), b(a.size());
    std::vector<Sketch::HyperLogLog> hll;
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = pattern == 0 ? 0 : static_cast<uint8_t>(i % (65 - precision));
            b[i] = pattern == 0 ? 0 : static_cast<uint8_t>((i * 7) % (66 - precision));
        }
        if (pattern == 2) {
            a[0] = 65 - precision;
            b[1] = 65 - precision;
        }
        hll.push_back(Sketch::HyperLogLog::fromRegisters(precision, 21, 42, a));
        hll.push_back(Sketch::HyperLogLog::fromRegisters(precision, 21, 42, b));
    }
    checkColdWarmAndSealed(hll);

    const Sketch::SetSketch prototype(precision, 2.0, 5.0, 21, false, 42);
    std::vector<Sketch::SetSketch> setsketch;
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
        for (size_t i = 0; i < a.size(); ++i) {
            a[i] = pattern == 0 ? 0 : static_cast<uint8_t>(i % (prototype.getQ() + 2));
            b[i] = pattern == 0 ? 0 : static_cast<uint8_t>((i * 7) % (prototype.getQ() + 2));
        }
        if (pattern == 2) {
            a[0] = prototype.getQ() + 1;
            b[1] = prototype.getQ() + 1;
        }
        setsketch.push_back(Sketch::SetSketch::fromRegisters(precision, 2.0, 5.0, 21, 42, a));
        setsketch.push_back(Sketch::SetSketch::fromRegisters(precision, 2.0, 5.0, 21, 42, b));
    }
    checkColdWarmAndSealed(setsketch);
}

template<class SketchType>
void checkSmallBatch(const SketchType& sketch) {
    const auto empty = SketchType::preparePairwiseBatch({});
    require(empty.size() == 0, "Empty input did not produce an empty batch");
    requireThrows<std::out_of_range>([&] { empty.jaccard(0, 0); },
                                    "Empty batch accepted a query");
    const Snapshot<SketchType> before(sketch);
    const auto single = SketchType::preparePairwiseBatch({&sketch});
    const auto duplicate = SketchType::preparePairwiseBatch({&sketch, &sketch});
    auto reference = sketch;
    const double expected = reference.jaccard_index(reference);
    requireSameBits(single.jaccard(0, 0), expected, "Single sketch result differs");
    requireSameBits(duplicate.jaccard(0, 1), expected, "Duplicate pointers differ");
    before.check(sketch);
    requireThrows<std::invalid_argument>([&] {
        SketchType::preparePairwiseBatch({nullptr});
    }, "Batch accepted a null first sketch");
    requireThrows<std::invalid_argument>([&] {
        SketchType::preparePairwiseBatch({&sketch, nullptr});
    }, "Batch accepted a null later sketch");
    before.check(sketch);
}

void checkCompatibility() {
    Sketch::HyperLogLog hll(8, 21, 42, false);
    Sketch::HyperLogLog hll_precision(9, 21, 42, false);
    Sketch::HyperLogLog hll_seed(8, 21, 43, false);
    Sketch::HyperLogLog hll_kmer(8, 20, 42, false);
    checkSmallBatch(hll);
    for (const auto* incompatible : {&hll_precision, &hll_seed, &hll_kmer})
        requireThrows<std::invalid_argument>([&] {
            Sketch::HyperLogLog::preparePairwiseBatch({&hll, incompatible});
        }, "HLL batch accepted incompatible sketches");
    // The ordinary public API retains its existing projection capability.
    requireSameBits(hll.jaccard_index(hll_precision), 0.0,
                    "Ordinary HLL mixed-precision behavior changed");
    requireThrows<std::invalid_argument>([&] { hll.jaccard_index(hll_seed); },
                                        "Ordinary HLL stopped checking compatibility");

    Sketch::SetSketch setsketch(8, 2.0, 5.0, 21, false, 42);
    Sketch::SetSketch set_precision(9, 2.0, 5.0, 21, false, 42);
    Sketch::SetSketch set_seed(8, 2.0, 5.0, 21, false, 43);
    Sketch::SetSketch set_kmer(8, 2.0, 5.0, 20, false, 42);
    Sketch::SetSketch set_base(8, 1.5, 5.0, 21, false, 42);
    Sketch::SetSketch set_scale(8, 2.0, 0.7, 21, false, 42);
    checkSmallBatch(setsketch);
    for (const auto* incompatible : {&set_precision, &set_seed, &set_kmer,
                                      &set_base, &set_scale})
        requireThrows<std::invalid_argument>([&] {
            Sketch::SetSketch::preparePairwiseBatch({&setsketch, incompatible});
        }, "SetSketch batch accepted incompatible sketches");
    requireThrows<std::invalid_argument>([&] { setsketch.jaccard_index(set_seed); },
                                        "Ordinary SetSketch stopped checking compatibility");
}

// Existing subclasses can select protected HLL estimator fields. Preserve the
// original distinction: a cold joint query uses Ertl margins, while a warm
// joint query reads the selected cardinality estimator's cached value.
class CustomHLL : public Sketch::HyperLogLog {
public:
    CustomHLL(EstimationMethod marginal, JointEstimationMethod joint)
        : HyperLogLog(8, 21, 42, false) {
        estim_ = marginal;
        jestim_ = joint;
    }
};

void checkCustomHllEstimators() {
    for (EstimationMethod marginal : {ORIGINAL, ERTL_IMPROVED, ERTL_MLE}) {
        for (JointEstimationMethod joint : {ERTL_JOINT_MLE,
                  static_cast<JointEstimationMethod>(ERTL_MLE)}) {
            CustomHLL a(marginal, joint), b(marginal, joint);
            for (uint64_t i = 0; i < 5000; ++i) {
                if (i < 3000) a.addFingerprint(fingerprint(i));
                if (i >= 1500) b.addFingerprint(fingerprint(i));
            }
            // Store as the public base type: configuration is copied with it.
            std::vector<Sketch::HyperLogLog> sketches{a, b};
            checkBatch(sketches);
            sketches[0].cardinality();  // Mixed cold/warm cache state.
            checkBatch(sketches);
            sketches[1].cardinality();
            checkBatch(sketches);
        }
    }
    CustomHLL original(ORIGINAL, ERTL_JOINT_MLE);
    CustomHLL mle(ERTL_MLE, ERTL_JOINT_MLE);
    CustomHLL nonjoint(ERTL_MLE, static_cast<JointEstimationMethod>(ERTL_MLE));
    requireThrows<std::invalid_argument>([&] {
        Sketch::HyperLogLog::preparePairwiseBatch({&original, &mle});
    }, "HLL batch accepted different marginal estimators");
    requireThrows<std::invalid_argument>([&] {
        Sketch::HyperLogLog::preparePairwiseBatch({&mle, &nonjoint});
    }, "HLL batch accepted different joint estimators");
}

} // namespace

int main() {
    try {
        checkDefaultFamilies();
        checkRestoredRanks();
        checkCompatibility();
        checkCustomHllEstimators();
        std::cout << "Register pair optimization: " << checks << " checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << "Register pair optimization failed: " << error.what() << '\n';
        return 1;
    }
}
