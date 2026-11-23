#include "api/SketchBatch.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

using namespace Sketch;
using namespace Sketch::API;

namespace {
void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Exception, class Function>
void rejects(Function function, const std::string& message) {
    try { function(); } catch (const Exception&) { return; }
    throw std::runtime_error(message);
}
template<class Exception, class Function>
void rejectsWithoutTruncating(const std::string& path, Function function,
                             const std::string& message) {
    const std::string sentinel = "existing output\nkeep all bytes\n";
    { std::ofstream output(path, std::ios::binary); output << sentinel; }
    rejects<Exception>(function, message);
    std::ifstream input(path, std::ios::binary);
    std::ostringstream contents;
    contents << input.rdbuf();
    check(contents.str() == sentinel, message + " (truncated existing output)");
}
bool sameDouble(double left, double right) {
    return std::memcmp(&left, &right, sizeof(double)) == 0;
}
bool sameMatch(const BatchMatch& left, const BatchMatch& right) {
    return left.left == right.left && left.right == right.right &&
           sameDouble(left.similarity, right.similarity) && sameDouble(left.distance, right.distance);
}
void sameResults(const BatchMatches& left, const BatchMatches& right, const std::string& message) {
    check(left.size() == right.size(), message + " (count)");
    for (size_t i = 0; i < left.size(); ++i) check(sameMatch(left.at(i), right.at(i)), message);
}
double mash(double similarity, int kmer_size) {
    if (similarity <= 0.0) return std::numeric_limits<double>::infinity();
    if (similarity >= 1.0) return 0.0;
    return -std::log(2.0 * similarity / (1.0 + similarity)) / static_cast<double>(kmer_size);
}
std::string dna(size_t count, uint64_t seed) {
    std::mt19937_64 random(seed);
    std::string value(count, 'A');
    for (auto& base : value) base = "ACGT"[random() % 4];
    return value;
}

struct Files {
    std::string directory;
    std::vector<std::string> files;
    Files() {
        char name[] = "/tmp/rabbitsketch_batch_test_XXXXXX";
        char* path = mkdtemp(name);
        if (!path) throw std::runtime_error("Cannot create temporary FASTA directory");
        directory = path;
    }
    ~Files() {
        for (const auto& path : files) std::remove(path.c_str());
        rmdir(directory.c_str());
    }
    std::string path(const std::string& name) {
        files.push_back(directory + '/' + name);
        return files.back();
    }
    std::string fasta(const std::string& name, const std::string& sequence) {
        const auto target = path(name);
        std::ofstream output(target);
        output << ">first\n" << sequence.substr(0, sequence.size()/2)
               << "\n>second\n" << sequence.substr(sequence.size()/2) << '\n';
        check(bool(output), "Cannot write temporary FASTA");
        return target;
    }
};

SketchConfig configFor(Algorithm algorithm) {
    SketchConfig config;
    config.algorithm = algorithm;
    config.kmer_size = 15;
    config.resolution = 128;
    switch (algorithm) {
        case Algorithm::HyperLogLog:
        case Algorithm::SetSketch:
            config.sampling = SamplingMode::RegisterPrecision;
            config.resolution = 8;
            break;
        case Algorithm::BinDash:
            config.sampling = SamplingMode::AlgorithmNative;
            config.resolution = 256;
            break;
        case Algorithm::ProbMinHash:
            config.sampling = SamplingMode::AlgorithmNative;
            config.track_abundance = true;
            config.weight_semantics = Rank::WeightSemantics::Frequency;
            break;
        case Algorithm::KSSD:
            config.sampling = SamplingMode::KssdReduction;
            config.kmer_size = 20;
            config.kssd_half_subk = 5;
            config.resolution = 1;
            break;
        default: break;
    }
    return config;
}

std::vector<BuiltSketch> build(const std::vector<std::string>& paths, const SketchConfig& config) {
    std::vector<BuiltSketch> sketches;
    for (auto& result : buildFastxFiles(paths, {config})) sketches.push_back(std::move(result.sketch));
    return sketches;
}

void compareReference(const std::vector<BuiltSketch>& sketches, const BatchMatches& actual,
                      double cutoff, const std::string& name) {
    Query::Request request;
    if (sketches.front().algorithm() == Algorithm::ProbMinHash &&
        sketches.front().metadata().weight_semantics != Rank::WeightSemantics::UnweightedSet)
        request.metric = Query::Metric::WeightedJaccard;
    size_t position = 0;
    for (size_t i = 0; i < sketches.size(); ++i) {
        for (size_t j = i + 1; j < sketches.size(); ++j) {
            const auto native = sketches[i].query(sketches[j], request);
            check(native.estimate_available, name + " native query unavailable");
            const double distance = mash(native.value, sketches[i].metadata().kmer_size);
            if (!(distance < cutoff)) continue;
            const BatchMatch expected{static_cast<uint32_t>(i), static_cast<uint32_t>(j),
                                      native.value, distance};
            check(position < actual.size() && sameMatch(actual.at(position), expected),
                  name + " batch differs from direct public native query");
            ++position;
        }
    }
    check(position == actual.size(), name + " unexpected extra pair");
}

void checkTsv(const BatchMatches& matches, const std::string& path) {
    matches.writeTsv(path);
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    std::string header, line;
    std::getline(input, header);
    check(header == "left\tright\tsimilarity\tdistance", "TSV header differs");
    size_t count = 0;
    while (std::getline(input, line)) {
        std::istringstream parser(line);
        parser.imbue(std::locale::classic());
        BatchMatch parsed;
        check(bool(parser >> parsed.left >> parsed.right >> parsed.similarity >> parsed.distance),
              "TSV row did not parse");
        std::string extra;
        check(!(parser >> extra), "TSV row has extra columns");
        check(count < matches.size() && sameMatch(parsed, matches.at(count)),
              "17-digit TSV did not round trip");
        ++count;
    }
    check(count == matches.size(), "TSV row count differs");
}

void checkStreamTsv(const BatchMatches& expected, const std::string& path,
                    const BatchComparisonSummary& summary, uint64_t compared) {
    std::ifstream input(path);
    input.imbue(std::locale::classic());
    std::string header, line;
    std::getline(input, header);
    check(header == "left\tright\tsimilarity\tdistance", "Stream TSV header differs");
    std::vector<BatchMatch> rows;
    while (std::getline(input, line)) {
        std::istringstream parser(line);
        parser.imbue(std::locale::classic());
        BatchMatch row;
        check(bool(parser >> row.left >> row.right >> row.similarity >> row.distance),
              "Stream TSV row did not parse");
        std::string extra;
        check(!(parser >> extra), "Stream TSV row has extra columns");
        rows.push_back(row);
    }
    std::sort(rows.begin(), rows.end(), [](const BatchMatch& a, const BatchMatch& b) {
        return std::make_pair(a.left, a.right) < std::make_pair(b.left, b.right);
    });
    check(rows.size() == expected.size() && summary.rows == expected.size(),
          "Stream TSV/summary count differs");
    check(summary.compared_pairs == compared, "Stream verified-pair counter differs");
    for (size_t i = 0; i < rows.size(); ++i)
        check(sameMatch(rows[i], expected.at(i)), "Stream TSV is not bit-exact with collected results");
}

void checkStreams(const std::vector<BuiltSketch>& sketches, const SketchIndex& index,
                  double cutoff, const BatchMatches& full, const BatchMatches& indexed,
                  Files& files, const std::string& name) {
    const auto full_count = cutoff == 0.0 ? 0 : sketches.size() * (sketches.size() - 1) / 2;
    const auto index_count = cutoff == 0.0 ? 0 : index.pairs(0.0, 1).size();
    for (int threads : {1, 4}) {
        const auto full_path = files.path(name + "_full_" + std::to_string(threads) + ".tsv");
        checkStreamTsv(full, full_path,
            compareAllPairsToTsv(sketches, full_path, cutoff, threads), full_count);
        const auto index_path = files.path(name + "_index_" + std::to_string(threads) + ".tsv");
        checkStreamTsv(indexed, index_path,
            compareIndexedToTsv(index, index_path, cutoff, sketches.front().metadata().kmer_size, threads),
            index_count);
        const auto canonical_path = files.path(name + "_canonical_" + std::to_string(threads) + ".tsv");
        checkStreamTsv(indexed, canonical_path,
            compare_index(index, canonical_path, cutoff, sketches.front().metadata().kmer_size, threads),
            index_count);
        const auto collection_path = files.path(name + "_collection_" + std::to_string(threads) + ".tsv");
        checkStreamTsv(indexed, collection_path,
            compare_index(sketches, collection_path, cutoff, threads), index_count);
    }
}

void sixBackends() {
    Files files;
    const auto original = dna(6000, 230);
    const auto a = files.fasta("a.fa", original);
    const auto b = files.fasta("b.fa", original.substr(0, 4500) + dna(1500, 231));
    const auto c = files.fasta("c.fa", dna(6000, 232));
    const auto empty = files.fasta("empty.fa", "NNNN");
    const std::vector<std::string> paths{a, b, c, a, empty, empty};
    for (const auto algorithm : {Algorithm::FastKMV, Algorithm::HyperLogLog, Algorithm::SetSketch,
                                 Algorithm::BinDash, Algorithm::ProbMinHash, Algorithm::KSSD}) {
        const auto config = configFor(algorithm);
        const auto sketches = build(paths, config);
        const std::string name = algorithmName(algorithm);
        const auto index = indexDict(sketches, 4);
        check(index.kmerSize() == config.kmer_size, name + " index k-mer metadata differs");
        const bool approximate = algorithm == Algorithm::HyperLogLog || algorithm == Algorithm::SetSketch;
        check(index.approximateCandidates() == approximate, name + " index recall flag changed");
        for (const double cutoff : {0.0, 0.05, 2.0}) {
            const auto serial = compareAllPairs(sketches, cutoff, 1);
            const auto parallel = compareAllPairs(sketches, cutoff, 4);
            sameResults(serial, parallel, name + " thread count changed full results");
            compareReference(sketches, serial, cutoff, name);
            const auto indexed = compareIndexed(index, cutoff, config.kmer_size, 1);
            sameResults(indexed, compareIndexed(index, cutoff, config.kmer_size, 4),
                        name + " thread count changed indexed results");
            for (int threads : {1, 4}) {
                sameResults(indexed, compare_index(index, cutoff, config.kmer_size, threads),
                            name + " canonical existing-index results differ");
                // Omit k: in particular KSSD must use its actual k=20, not 21.
                sameResults(indexed, compare_index(sketches, cutoff, threads),
                            name + " automatic-k collection results differ");
            }
            checkStreams(sketches, index, cutoff, serial, indexed, files, name);
            for (const auto& match : indexed.values()) {
                const auto found = std::find_if(serial.values().begin(), serial.values().end(),
                    [&](const BatchMatch& value) { return value.left == match.left && value.right == match.right; });
                check(found != serial.values().end() && sameMatch(*found, match),
                      name + " indexed result is not an exact full-result subset");
            }
            if (!approximate) sameResults(serial, indexed, name + " exact index missed a qualifying pair");
            if (cutoff == 0.05) {
                check(serial.size() > 0, name + " identical input fixture did not match");
                checkTsv(serial, files.path(name + ".tsv"));
                std::cout << name << " approximate_candidates=" << approximate
                          << " full_matches=" << serial.size() << " indexed_matches=" << indexed.size() << '\n';
            }
        }
        // Any positive observed distance used as the threshold itself must be
        // excluded on BOTH paths; no inverse-log threshold rounding is allowed.
        const auto all = compareAllPairs(sketches, 2.0, 1);
        for (const auto& match : all.values()) {
            if (!(match.distance > 0.0)) continue;
            const auto strict = compareAllPairs(sketches, match.distance, 4);
            compareReference(sketches, strict, match.distance, name);
            const auto strict_indexed = compareIndexed(index, match.distance, config.kmer_size, 4);
            for (const auto& boundary : strict_indexed.values())
                check(boundary.distance < match.distance, "Indexed strict threshold admitted boundary pair");
            for (const double cutoff : {std::nextafter(match.distance, 0.0), match.distance,
                                         std::nextafter(match.distance, std::numeric_limits<double>::infinity())})
                checkStreams(sketches, index, cutoff, compareAllPairs(sketches, cutoff, 1),
                    compareIndexed(index, cutoff, config.kmer_size, 1), files, name + "_boundary");
            break;
        }
        std::atomic<uint64_t> visited{0};
        const auto visited_candidates = index.visitPairs([&](const IndexMatch& match) {
            check(match.left < match.right && match.estimate.estimate_available,
                  "Visitor received invalid pair");
            visited.fetch_add(1, std::memory_order_relaxed);
        }, 0.5, 4);
        check(visited_candidates == index.pairs(0.0, 1).size() &&
              visited.load() == index.pairs(0.5, 1).size(), "Visitor filter/counter differs");
        rejects<std::runtime_error>([&] {
            index.visitPairs([](const IndexMatch&) { throw std::runtime_error("callback failure"); }, 0.0, 4);
        }, "Visitor exception was ignored");
        rejects<std::invalid_argument>([&] { compareIndexed(index, 0.05, config.kmer_size + 1, 1); },
                                       "Mismatched indexed k-mer length accepted");
    }
}

void invalidAndEmpty() {
    const std::vector<BuiltSketch> empty;
    const auto index = indexDict(empty);
    check(index.kmerSize() == 0, "Empty index k-mer length must be zero");
    const auto result = compareAllPairs(empty, 0.05, 4);
    Files output_files;
    const auto empty_full = output_files.path("empty_full.tsv");
    const auto empty_index = output_files.path("empty_index.tsv");
    checkStreamTsv(result, empty_full, compareAllPairsToTsv(empty, empty_full, 0.05, 4), 0);
    checkStreamTsv(result, empty_index, compareIndexedToTsv(index, empty_index, 0.05, 21, 4), 0);
    check(result.size() == 0 && compareIndexed(index, 0.05, 21, 4).size() == 0,
          "Empty collection produced pairs");
    for (int threads : {1, 4}) {
        sameResults(result, compare_index(empty, 0.05, threads), "Canonical empty collection differs");
        sameResults(result, compare_index(index, 0.05, 21, threads), "Canonical empty index differs");
        checkStreamTsv(result, empty_index, compare_index(empty, empty_index, 0.05, threads), 0);
        checkStreamTsv(result, empty_index, compare_index(index, empty_index, 0.05, 21, threads), 0);
    }
    rejects<std::out_of_range>([&] { result.at(0); }, "Empty result indexing accepted");
    for (const double cutoff : {-0.01, std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::quiet_NaN()}) {
        rejects<std::invalid_argument>([&] { compareAllPairs(empty, cutoff, 1); }, "Invalid full cutoff accepted");
        rejects<std::invalid_argument>([&] { compareIndexed(index, cutoff, 21, 1); }, "Invalid index cutoff accepted");
        rejects<std::invalid_argument>([&] { compareAllPairsToTsv(empty, empty_full, cutoff, 1); }, "Invalid streaming full cutoff accepted");
        rejects<std::invalid_argument>([&] { compareIndexedToTsv(index, empty_index, cutoff, 21, 1); }, "Invalid streaming index cutoff accepted");
        rejects<std::invalid_argument>([&] { compare_index(empty, cutoff, 1); }, "Invalid canonical collection cutoff accepted");
        rejectsWithoutTruncating<std::invalid_argument>(empty_index,
            [&] { compare_index(empty, empty_index, cutoff, 1); }, "Invalid canonical collection cutoff accepted");
        rejectsWithoutTruncating<std::invalid_argument>(empty_index,
            [&] { compare_index(index, empty_index, cutoff, 21, 1); }, "Invalid canonical index cutoff accepted");
    }
    for (int threads : {0, -1}) {
        rejects<std::invalid_argument>([&] { compareAllPairs(empty, 0.0, threads); }, "Invalid full threads accepted");
        rejects<std::invalid_argument>([&] { compareIndexed(index, 0.0, 21, threads); }, "Invalid index threads accepted");
        rejects<std::invalid_argument>([&] { compareAllPairsToTsv(empty, empty_full, 0.0, threads); }, "Invalid streaming full threads accepted");
        rejects<std::invalid_argument>([&] { compareIndexedToTsv(index, empty_index, 0.0, 21, threads); }, "Invalid streaming index threads accepted");
        rejects<std::invalid_argument>([&] { compare_index(empty, 0.0, threads); }, "Invalid canonical collection threads accepted");
        rejectsWithoutTruncating<std::invalid_argument>(empty_index,
            [&] { compare_index(empty, empty_index, 0.0, threads); }, "Invalid canonical collection threads accepted");
        rejectsWithoutTruncating<std::invalid_argument>(empty_index,
            [&] { compare_index(index, empty_index, 0.0, 21, threads); }, "Invalid canonical index threads accepted");
    }
    for (int kmer : {0, 33})
        rejects<std::invalid_argument>([&] { compareIndexed(index, 0.0, kmer, 1); }, "Invalid index k accepted");
    rejects<std::ios_base::failure>([&] { result.writeTsv("/"); }, "Output-open failure was ignored");
    rejects<std::ios_base::failure>([&] { compareAllPairsToTsv(empty, "/"); }, "Streaming full open failure was ignored");
    rejects<std::ios_base::failure>([&] { compareIndexedToTsv(index, "/"); }, "Streaming index open failure was ignored");
    if (access("/dev/full", F_OK) == 0) {
        rejects<std::ios_base::failure>([&] { compareAllPairsToTsv(empty, "/dev/full"); }, "Streaming full deferred write failure was ignored");
        rejects<std::ios_base::failure>([&] { compareIndexedToTsv(index, "/dev/full"); }, "Streaming index deferred write failure was ignored");
    }
    rejects<std::invalid_argument>([&] { index.visitPairs({}); }, "Empty visitor accepted");

    Files files;
    const auto path = files.fasta("input.fa", dna(2000, 240));
    auto config = configFor(Algorithm::FastKMV);
    const auto first = build({path}, config).front();
    check(compareAllPairs({first}, 0.05, 4).size() == 0, "Single sample produced a self pair");
    check(compare_index(std::vector<BuiltSketch>{first}, 0.05, 4).size() == 0,
          "Canonical single sample produced a self pair");
    ++config.seed;
    const auto other_seed = build({path}, config).front();
    rejects<std::invalid_argument>([&] { compareAllPairs({first, other_seed}, 0.0, 4); },
                                   "Zero cutoff concealed incompatible metadata");
    // Invalid input must be rejected before truncating an existing output.
    { std::ofstream keep(empty_full); keep << "keep"; }
    rejects<std::invalid_argument>([&] { compareAllPairsToTsv({first, other_seed}, empty_full, 0.0, 4); },
                                   "Streaming zero cutoff concealed incompatible metadata");
    { std::ifstream keep(empty_full); std::string text; keep >> text;
      check(text == "keep", "Invalid stream request truncated output"); }
    config = configFor(Algorithm::FastKMV);
    ++config.kmer_size;
    const auto other_k = build({path}, config).front();
    rejects<std::invalid_argument>([&] { compareAllPairs({first, other_k}, 0.05, 4); },
                                   "Incompatible k-mer lengths accepted");
    const auto hll = build({path}, configFor(Algorithm::HyperLogLog)).front();
    rejects<std::invalid_argument>([&] { compareAllPairs({first, hll}, 0.05, 4); },
                                   "Mixed algorithms accepted");
    for (const auto& incompatible : {other_seed, other_k, hll}) {
        const std::vector<BuiltSketch> samples{first, incompatible};
        for (double cutoff : {0.0, 0.05}) {
            rejects<std::invalid_argument>([&] { compare_index(samples, cutoff, 4); },
                                           "Canonical collection accepted incompatible metadata");
            rejectsWithoutTruncating<std::invalid_argument>(empty_index,
                [&] { compare_index(samples, empty_index, cutoff, 4); },
                "Canonical collection accepted incompatible metadata");
        }
    }
    const auto first_index = indexDict({first});
    rejectsWithoutTruncating<std::invalid_argument>(empty_index,
        [&] { compare_index(first_index, empty_index, 0.0, first.metadata().kmer_size + 1, 4); },
        "Canonical existing index accepted mismatched k");
    for (const auto algorithm : {Algorithm::HyperLogLog, Algorithm::SetSketch}) {
        auto without_witnesses = configFor(algorithm);
        without_witnesses.retain_operation_state = false;
        const auto samples = build({path, path}, without_witnesses);
        for (double cutoff : {0.0, 0.05}) {
            rejects<std::logic_error>([&] { compare_index(samples, cutoff, 4); },
                                      "Canonical collection accepted absent witnesses");
            rejectsWithoutTruncating<std::logic_error>(empty_index,
                [&] { compare_index(samples, empty_index, cutoff, 4); },
                "Canonical collection accepted absent witnesses");
        }
    }
    const auto legacy = build({path}, configFor(Algorithm::LegacyMinHash)).front();
    rejects<std::invalid_argument>([&] { compareAllPairs({legacy, legacy}, 0.05, 4); },
                                   "Legacy MinHash accepted by the parallel batch API");
    rejects<std::invalid_argument>([&] { compareAllPairs({legacy}, 0.0, 1); },
                                   "Zero cutoff concealed unsupported legacy MinHash");

    auto unweighted_config = configFor(Algorithm::ProbMinHash);
    unweighted_config.track_abundance = false;
    unweighted_config.weight_semantics = Rank::WeightSemantics::UnweightedSet;
    const auto unweighted = build({path, path}, unweighted_config);
    const auto unweighted_result = compareAllPairs(unweighted, 0.05, 4);
    compareReference(unweighted, unweighted_result, 0.05, "Unweighted ProbMinHash");
    sameResults(unweighted_result,
                compareIndexed(indexDict(unweighted), 0.05, unweighted_config.kmer_size, 4),
                "Unweighted ProbMinHash index differs from full query");
}
} // namespace

int main() {
    try {
        sixBackends();
        invalidAndEmpty();
        std::cout << "sketch_batch_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "sketch_batch_test: " << error.what() << '\n';
        return 1;
    }
}
