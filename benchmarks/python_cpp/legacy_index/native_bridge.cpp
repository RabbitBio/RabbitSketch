// Experimental binding of the exact indexed CLI engine used by the retained
// C++ measurements. This translation unit contains no sketch/index algorithm.
#include <pybind11/pybind11.h>
#include "sub_command.h"

#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {
std::mutex invocation_mutex;

int run_index(const std::string& algorithm, const std::string& input_list,
              const std::string& output, int threads) {
    std::unique_lock<std::mutex> invocation(invocation_mutex, std::try_to_lock);
    if (!invocation.owns_lock())
        throw std::runtime_error("the experimental native pipeline is already running");
    if (threads < 1) throw std::invalid_argument("threads must be positive");
    if (input_list.empty() || output.empty() || input_list == output)
        throw std::invalid_argument("input list and output must be distinct nonempty paths");
    if (!std::ifstream(input_list))
        throw std::invalid_argument("input list cannot be opened");
    if (std::getenv("RABBIT_FORCE_ALLPAIRS"))
        throw std::invalid_argument("RABBIT_FORCE_ALLPAIRS is incompatible with this indexed bridge");
    const char* repeats = std::getenv("RABBIT_BENCH_QUERY_REPEATS");
    if (repeats && std::string(repeats) != "1")
        throw std::invalid_argument("the indexed bridge requires exactly one native query pass");

    Args args;
    args.listMode = true;
    args.useIndex = true;
    args.inputs = {input_list};
    args.output = output;
    args.threads = threads;
    args.kmerSize = 21;
    args.maxDist = 0.05;
    args.seed = 42;
    args.numaIndex.replicate = true;
    args.numaIndex.max_replica_bytes = size_t(64) << 30;
    args.minhashSize = 1000; // Historical HLL/SetSketch witness-KMV L.
    args.fkmvK = 1024;
    args.hllBits = 13;
    args.ssBits = 13;
    args.ssA = 5.0;
    args.ssBase = 2.0;
    args.bdBbits = 16;
    args.bdSketch64 = 64;
    args.kssdDrlevel = 3;
    args.pmhM = 1024;
    args.pmhMaxL = 0;
    args.pmhSampleDivisor = 1;
#ifdef RABBIT_BRIDGE_PMH
    if (algorithm != "probminhash")
        throw std::invalid_argument("this module contains only the retained optimized PMH engine");
    args.algo = Algo::PROBMINHASH;
#else
    if (algorithm == "fastkmv") args.algo = Algo::FASTKMV;
    else if (algorithm == "hll") args.algo = Algo::HLL;
    else if (algorithm == "setsketch") args.algo = Algo::SETSKETCH;
    else if (algorithm == "bindash") args.algo = Algo::BINDASH;
    else if (algorithm == "kssd") { args.algo = Algo::KSSD; args.kmerSize = 20; }
    else throw std::invalid_argument("this module accepts fastkmv,hll,setsketch,bindash,kssd only");
#endif
    const int result = run_cli(args); // In-process C++ call, never a subprocess.
    if (result != 0)
        throw std::runtime_error("native indexed pipeline returned code " + std::to_string(result));
    return result;
}
} // namespace

PYBIND11_MODULE(RABBIT_BRIDGE_MODULE, module) {
    module.doc() = "Experimental direct binding of the frozen indexed CLI pipeline";
#ifdef RABBIT_BRIDGE_PMH
    module.attr("engine_variant") = "D2";
#else
    module.attr("engine_variant") = "N";
#endif
    module.def("run_index", &run_index, py::arg("algo"), py::arg("input_list"),
               py::arg("output"), py::arg("threads") = 128,
               py::call_guard<py::gil_scoped_release>());
}
