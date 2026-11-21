#include "BinDash.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using BinDash = Sketch::BinDash;
using Mode = BinDash::MatchCountMode;

void check(bool okay, const char* message) {
    if (!okay) throw std::runtime_error(message);
}

std::vector<uint64_t> pack(const std::vector<uint64_t>& values, uint32_t bits) {
    check(values.size() % 64 == 0, "Test values must contain whole bin groups");
    std::vector<uint64_t> words((values.size() / 64) * bits, 0);
    for (size_t bin = 0; bin < values.size(); ++bin) {
        for (uint32_t bit = 0; bit < bits; ++bit) {
            if ((values[bin] >> bit) & 1)
                words[(bin / 64) * bits + bit] |= UINT64_C(1) << (bin % 64);
        }
    }
    return words;
}

size_t check_pair(const std::vector<uint64_t>& left, const std::vector<uint64_t>& right,
                  uint32_t bits) {
    check(left.size() == right.size(), "Test pair has different bin counts");
    const auto a = pack(left, bits), b = pack(right, bits);
    const uint32_t groups = static_cast<uint32_t>(left.size() / 64);
    const uint64_t bins = left.size();
    const uint64_t mask = bits == 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
    uint64_t expected = 0;
    for (size_t bin = 0; bin < left.size(); ++bin)
        expected += (left[bin] & mask) == (right[bin] & mask);
    check(BinDash::countSameBits(a.data(), b.data(), groups, bits) == expected,
          "Existing full packed count differs from explicit bin oracle");
    std::vector<uint64_t> cutoffs = {0, 1, bins / 5, bins / 2, bins, bins + 1,
                                     expected, expected + 1, UINT64_MAX};
    if (bins) cutoffs.push_back(bins - 1);
    if (expected) cutoffs.push_back(expected - 1);
    std::sort(cutoffs.begin(), cutoffs.end());
    cutoffs.erase(std::unique(cutoffs.begin(), cutoffs.end()), cutoffs.end());
    size_t checks = 0;
    for (Mode mode : {Mode::Full, Mode::BlockBound, Mode::Prefix8}) {
        for (uint64_t minimum : cutoffs) {
            uint64_t same = UINT64_MAX;
            const bool accepted = BinDash::countSameBitsAtLeast(
                a.data(), b.data(), groups, bits, minimum, same, mode);
            check(accepted == (expected >= minimum), "Packed early rejection lost or added a pair");
            check(same == (accepted ? expected : 0),
                  "Accepted pair lacks exact count or rejected count was not cleared");
            uint64_t reverse = UINT64_MAX;
            const bool reverse_accepted = BinDash::countSameBitsAtLeast(
                b.data(), a.data(), groups, bits, minimum, reverse, mode);
            check(reverse_accepted == accepted && reverse == same,
                  "Threshold comparison is not symmetric");
            ++checks;
        }
    }
    uint64_t default_count = UINT64_MAX;
    check(BinDash::countSameBitsAtLeast(a.data(), b.data(), groups, bits, 0, default_count)
              && default_count == expected, "Default full mode changed its exact count");
    return checks + 1;
}

size_t check_contract() {
    size_t checks = 0;
    const uint64_t zeros[64] = {};
    for (Mode mode : {Mode::Full, Mode::BlockBound, Mode::Prefix8}) {
        uint64_t same = 17;
        check(BinDash::countSameBitsAtLeast(nullptr, nullptr, 0, 16, 0, same, mode)
              && same == 0, "Empty packed sketch mishandled zero threshold");
        check(!BinDash::countSameBitsAtLeast(nullptr, nullptr, 0, 16, 1, same, mode)
              && same == 0, "Empty packed sketch accepted an impossible threshold");
        check(!BinDash::countSameBitsAtLeast(nullptr, nullptr, 1, 16, 65, same, mode)
              && same == 0, "Impossible threshold read or accepted null signatures");
        checks += 3;
        for (bool left_null : {false, true}) {
            bool rejected = false;
            try {
                BinDash::countSameBitsAtLeast(left_null ? nullptr : zeros,
                                              left_null ? zeros : nullptr,
                                              1, 16, 1, same, mode);
            } catch (const std::invalid_argument&) { rejected = true; }
            check(rejected, "Nonempty null signature was not rejected");
            ++checks;
        }
        for (uint32_t bits : {0u, 65u}) {
            bool rejected = false;
            try { BinDash::countSameBitsAtLeast(zeros, zeros, 1, bits, 0, same, mode); }
            catch (const std::invalid_argument&) { rejected = true; }
            check(rejected, "Invalid bit width was not rejected");
            ++checks;
        }
    }
    uint64_t same = 0;
    bool rejected = false;
    try { BinDash::countSameBitsAtLeast(zeros, zeros, 1, 16, 0, same, static_cast<Mode>(99)); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Unknown packed-count mode was not rejected");
    return checks + 1;
}
} // namespace

int main() {
    try {
        const size_t contract_checks = check_contract();
        size_t pair_checks = 0;
        std::mt19937_64 random(20261121);
        // At 64 retained bits, 16/64/256 groups are exactly 8/32/128 KiB.
        // At the default 16 bits, those budgets use 64/256/1024 groups.
        for (uint32_t groups : {0u, 1u, 2u, 7u, 8u, 9u, 16u, 17u, 64u, 256u, 1024u}) {
            for (uint32_t bits : {1u, 7u, 8u, 9u, 16u, 31u, 32u, 63u, 64u}) {
                const size_t bins = static_cast<size_t>(groups) * 64;
                const uint64_t mask = bits == 64 ? UINT64_MAX : (UINT64_C(1) << bits) - 1;
                for (unsigned pattern = 0; pattern < 8; ++pattern) {
                    std::vector<uint64_t> left(bins), right(bins);
                    for (size_t bin = 0; bin < bins; ++bin) {
                        left[bin] = random() & mask;
                        switch (pattern) {
                        case 0: right[bin] = left[bin]; break;
                        case 1: right[bin] = left[bin] ^ 1; break;
                        case 2: right[bin] = bin % 5 ? (random() & mask) : left[bin]; break;
                        case 3:
                            // Every eight-bit prefix collides, while every
                            // complete value differs when more bits exist.
                            right[bin] = left[bin] ^ (UINT64_C(1) << (bits > 8 ? 8 : 0));
                            break;
                        case 4: right[bin] = bin + 70 >= bins ? left[bin] : left[bin] ^ 1; break;
                        case 5: right[bin] = bin < 70 ? left[bin] : left[bin] ^ 1; break;
                        case 6:
                            // Equality in every earlier plane must not hide a
                            // difference in the final plane, including bit 63.
                            right[bin] = left[bin] ^ (UINT64_C(1) << (bits - 1));
                            break;
                        default: right[bin] = (bin / 64) % 2 ? left[bin] : left[bin] ^ 1; break;
                        }
                    }
                    pair_checks += check_pair(left, right, bits);
                }
            }
        }
        // Additional seeds exercise threshold boundaries against independently
        // generated full counts rather than a fixed target overlap.
        for (uint64_t seed : {0ULL, 42ULL, ~0ULL}) {
            random.seed(seed);
            for (uint32_t groups : {1u, 9u, 65u}) {
                std::vector<uint64_t> a(groups * 64), b(a.size());
                for (size_t i = 0; i < a.size(); ++i) {
                    a[i] = random() & 65535;
                    b[i] = random() % 3 ? a[i] : random() & 65535;
                }
                pair_checks += check_pair(a, b, 16);
            }
        }
        std::cout << "{\"passed\":true,\"pair_threshold_checks\":" << pair_checks
                  << ",\"contract_checks\":" << contract_checks << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bindash_filter_test: " << error.what() << '\n';
        return 1;
    }
}
