#include "api/SketchBuilder.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <unistd.h>
#include <zlib.h>

namespace {
using namespace Sketch::API;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct TemporaryInputs {
    std::string directory;
    std::vector<std::string> names;
    TemporaryInputs() {
        char pattern[] = "/tmp/rabbitsketch-fastx-parallel.XXXXXX";
        const char* path = ::mkdtemp(pattern);
        if (!path) throw std::runtime_error("mkdtemp failed");
        directory = path;
    }
    ~TemporaryInputs() {
        for (const auto& name : names) ::unlink(name.c_str());
        ::rmdir(directory.c_str());
    }
    std::string write(const std::string& name, const std::string& text, bool gzip = false) {
        const std::string path = directory + '/' + name;
        names.push_back(path);
        if (gzip) {
            gzFile output = gzopen(path.c_str(), "wb");
            check(output != nullptr, "Cannot create gzip test input");
            const int written = gzwrite(output, text.data(), static_cast<unsigned>(text.size()));
            const int closed = gzclose(output);
            check(written == static_cast<int>(text.size()) && closed == Z_OK,
                  "Cannot write gzip test input");
        } else {
            std::ofstream output(path, std::ios::binary);
            output << text;
            check(bool(output), "Cannot write test input");
        }
        return path;
    }
};

auto statsTuple(const BuildStats& stats) {
    return std::make_tuple(stats.records, stats.input_bases, stats.candidate_kmers,
        stats.accepted_kmers, stats.skipped_ambiguous_kmers,
        stats.skipped_low_quality_kmers, stats.distinct_kmers,
        stats.accepted_distinct_kmers, stats.skipped_abundance_kmers, stats.sealed);
}

void sameSketch(const BuildResult& expected, const BuildResult& actual) {
    check(expected.config.fingerprint() == actual.config.fingerprint(), "Config changed");
    check(expected.sketch.algorithm() == actual.sketch.algorithm(), "Algorithm changed");
    check(expected.sketch.metadata().toBytes() == actual.sketch.metadata().toBytes(),
          "Metadata bytes differ between serial and parallel construction");
    check(expected.sketch.storeHashes() == actual.sketch.storeHashes(),
          "Native sketch payload differs between serial and parallel construction");
    check(expected.sketch.indexKeys() == actual.sketch.indexKeys(),
          "Native index keys differ between serial and parallel construction");
    check(statsTuple(expected.stats) == statsTuple(actual.stats), "Build statistics differ");
}

void sameResults(const std::vector<BuildResult>& expected,
                 const std::vector<BuildResult>& actual) {
    check(expected.size() == actual.size(), "Parallel build changed result count");
    for (size_t index = 0; index < expected.size(); ++index) {
        sameSketch(expected[index], actual[index]);
        check(expected[index].label == actual[index].label &&
              expected[index].source == actual[index].source &&
              expected[index].record_name == actual[index].record_name,
              "Parallel build changed provenance or input/config/record ordering");
    }
}

std::vector<SketchConfig> sixConfigs() {
    SketchConfig fast;
    fast.kmer_size = 21;
    fast.resolution = 64;
    std::vector<SketchConfig> result{fast};
    SketchConfig hll = fast;
    hll.algorithm = Algorithm::HyperLogLog;
    hll.sampling = SamplingMode::RegisterPrecision;
    hll.resolution = 6;
    result.push_back(hll);
    SketchConfig set = hll;
    set.algorithm = Algorithm::SetSketch;
    result.push_back(set);
    SketchConfig bins = fast;
    bins.algorithm = Algorithm::BinDash;
    bins.sampling = SamplingMode::AlgorithmNative;
    bins.resolution = 128;
    result.push_back(bins);
    SketchConfig probability = fast;
    probability.algorithm = Algorithm::ProbMinHash;
    probability.sampling = SamplingMode::AlgorithmNative;
    probability.weight_semantics = Sketch::Rank::WeightSemantics::Frequency;
    probability.track_abundance = true;
    result.push_back(probability);
    SketchConfig kssd = fast;
    kssd.algorithm = Algorithm::KSSD;
    kssd.sampling = SamplingMode::KssdReduction;
    kssd.kmer_size = 20;
    kssd.kssd_half_subk = 3; // Small deterministic table; all tuples admitted.
    kssd.resolution = 0;
    result.push_back(kssd);
    return result;
}

template<class Exception, class Function>
std::string throwsMessage(Function call) {
    try {
        call();
    } catch (const Exception& error) {
        return error.what();
    }
    throw std::runtime_error("Expected build exception was not propagated");
}

void exercise() {
    TemporaryInputs files;
    std::mt19937_64 random(42);
    std::string dna;
    for (size_t index = 0; index < 320; ++index) dna += "ACGT"[random() & 3];
    std::string lower = dna;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char base) { return static_cast<char>(std::tolower(base)); });
    const std::string raw_text = ">alpha multiline\n" + lower.substr(0, 160) + '\n' +
        lower.substr(160) + "\n>beta\n" + lower.substr(0, 80) + "nry" + lower.substr(80) + '\n';
    const std::string normalized_text = ">alpha multiline\n" + dna + "\n>beta\n" +
        dna.substr(0, 80) + "NNN" + dna.substr(80) + '\n';
    const std::string raw = files.write("raw.fa", raw_text);
    const std::string normalized = files.write("normalized.fa", normalized_text);
    const std::string gzip = files.write("raw.fa.gz", raw_text, true);
    const std::string boundary = files.write("boundary.fa",
        ">one\n" + dna.substr(0, 19) + "\n>two\n" + dna.substr(19, 19) + '\n');
    const std::string joined = files.write("joined.fa", ">joined\n" + dna.substr(0, 38) + '\n');
    std::string qualities(128, 'I');
    qualities[33] = '!';
    const std::string quality = files.write("quality.fq",
        "@quality\n" + lower.substr(0, 128) + "\n+\n" + qualities + '\n');
    const std::string high_quality = files.write("high_quality.fq",
        "@quality\n" + lower.substr(0, 128) + "\n+\n" + std::string(128, 'I') + '\n');
    const std::string empty = files.write("empty.fa", "");
    const std::string malformed = files.write("broken.fq", "@broken\nACGT\n+\nII\n");
    const auto configs = sixConfigs();
    const std::vector<std::string> paths{quality, raw, boundary, gzip, empty, normalized, raw, joined};
    const auto serial = buildFastxFiles(paths, configs);
    check(serial.size() == paths.size() * configs.size(), "Unexpected serial file-level fixture");
    for (int threads : {1, 4}) sameResults(serial, buildFastxFilesParallel(paths, configs, threads));
    sameResults(buildFastx(raw, configs), buildFastxFilesParallel({raw}, configs, 4));
    sameResults(buildFastxFiles({raw, normalized}, configs),
                buildFastxFilesParallel({raw, normalized}, configs, 64));
    // Normalization/gzip are checked independently of the serial/parallel match.
    for (size_t lane = 0; lane < configs.size(); ++lane) {
        sameSketch(serial[configs.size() + lane], serial[3 * configs.size() + lane]);
        sameSketch(serial[configs.size() + lane], serial[5 * configs.size() + lane]);
        check(serial[2 * configs.size() + lane].stats.accepted_kmers == 0 &&
              serial[2 * configs.size() + lane].stats.candidate_kmers == 0 &&
              serial[7 * configs.size() + lane].stats.accepted_kmers > 0,
              "Builder joined k-mers across record boundaries");
        check(serial[4 * configs.size() + lane].stats.records == 0 &&
              serial[4 * configs.size() + lane].stats.sealed,
              "Empty FASTX file did not retain a sealed empty result");
        check(serial[lane].stats.skipped_low_quality_kmers == 0,
              "Disabled quality filter rejected FASTQ k-mers");
    }

    // FASTA records have no quality scores, so the mixed FASTX panel above
    // must use the default disabled filter. Exercise filtering separately on
    // FASTQ-only inputs without weakening the builder's FASTA rejection rule.
    auto quality_configs = configs;
    for (auto& config : quality_configs) config.minimum_base_quality = 20;
    const std::vector<std::string> quality_paths{quality, high_quality, quality, high_quality};
    const auto serial_quality = buildFastxFiles(quality_paths, quality_configs);
    for (int threads : {1, 4}) {
        sameResults(serial_quality, buildFastxFilesParallel(quality_paths, quality_configs, threads));
        const auto error = throwsMessage<std::invalid_argument>([&] {
            buildFastxFilesParallel({quality, raw}, quality_configs, threads);
        });
        check(error.find("minimum base quality was requested for a FASTA record") != std::string::npos,
              "A quality threshold for FASTA did not retain its original rejection");
    }
    for (size_t lane = 0; lane < configs.size(); ++lane) {
        const auto& low = serial_quality[lane].stats;
        const auto& high = serial_quality[configs.size() + lane].stats;
        check(low.skipped_low_quality_kmers > 0 && high.skipped_low_quality_kmers == 0 &&
              low.accepted_kmers < high.accepted_kmers,
              "FASTQ quality fixture did not exercise low-quality filtering");
    }

    std::vector<SketchConfig> mixed;
    for (auto config : configs) {
        config.aggregation = AggregationMode::OneSketchPerRecord;
        mixed.push_back(config);
        config.aggregation = AggregationMode::OneSketchPerFile;
        mixed.push_back(config);
    }
    const std::vector<std::string> mixed_paths{raw, boundary, quality};
    const auto serial_mixed = buildFastxFiles(mixed_paths, mixed);
    for (int threads : {1, 4})
        sameResults(serial_mixed, buildFastxFilesParallel(mixed_paths, mixed, threads));

    for (auto config : configs) {
        config.aggregation = AggregationMode::OneSketchPerCollection;
        mixed.insert(mixed.begin(), config);
    }
    const auto serial_collection = buildFastxFiles(mixed_paths, mixed);
    check(serial_collection.size() > serial_mixed.size(), "Collection fixture lacks collection results");
    for (size_t index = serial_collection.size() - configs.size(); index < serial_collection.size(); ++index)
        check(serial_collection[index].config.aggregation == AggregationMode::OneSketchPerCollection &&
              serial_collection[index].source.empty() && serial_collection[index].stats.records == 5,
              "Collection mode was split into per-file sketches");
    for (int threads : {1, 4})
        sameResults(serial_collection, buildFastxFilesParallel(mixed_paths, mixed, threads));

    for (int threads : {0, -1})
        (void)throwsMessage<std::invalid_argument>([&] { buildFastxFilesParallel(paths, configs, threads); });
    for (int threads : {1, 4}) {
        (void)throwsMessage<std::invalid_argument>([&] { buildFastxFilesParallel({}, configs, threads); });
        (void)throwsMessage<std::invalid_argument>([&] { buildFastxFilesParallel(paths, {}, threads); });
        auto invalid = configs;
        invalid.front().kmer_size = 0;
        (void)throwsMessage<std::invalid_argument>([&] { buildFastxFilesParallel(paths, invalid, threads); });
        const std::vector<std::string> missing{raw, files.directory + "/missing-first.fa",
                                              quality, files.directory + "/missing-second.fa"};
        const auto expected = throwsMessage<std::runtime_error>([&] { buildFastxFiles(missing, configs); });
        const auto observed = throwsMessage<std::runtime_error>([&] {
            buildFastxFilesParallel(missing, configs, threads);
        });
        check(expected == observed, "Parallel file failure did not preserve original exception/first input");
        (void)throwsMessage<std::invalid_argument>([&] {
            buildFastxFilesParallel({raw, malformed, quality}, configs, threads);
        });
        // A worker policy exception also must return to the caller, not escape
        // the OpenMP region; subsequent calls cannot retain failed build state.
        auto rejecting = configs;
        rejecting.front().ambiguous_policy = AmbiguousPolicy::RejectRecord;
        (void)throwsMessage<std::invalid_argument>([&] {
            buildFastxFilesParallel({joined, raw, quality}, rejecting, threads);
        });
        sameResults(serial, buildFastxFilesParallel(paths, configs, threads));
    }
}
} // namespace

int main() {
    try {
        exercise();
        std::cout << "fastx_parallel_test: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fastx_parallel_test: FAIL: " << error.what() << '\n';
        return 1;
    }
}
