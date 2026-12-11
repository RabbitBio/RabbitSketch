# Python similarity benchmarks

Both drivers accept `fastkmv`, `hll`, `setsketch`, `bindash`, `probminhash`, and
`kssd`. Supply a text file with one readable FASTA/FASTQ path per line. Relative
paths are resolved from the working directory. The target is 8 KiB per sketch.
KSSD uses `k=20` and `drlevel=3`, so its actual size varies by sample. The other
algorithms use `k=21`. Both drivers use seed 42 and a Mash distance cutoff of 0.05.

## Public Python API

With the `rabbitsketch` extension installed, run from the repository root:

```bash
python benchmarks/python_cpp/driver.py --algo fastkmv --route index --stream true \
    --input genomes.list --threads 128 --output fastkmv.tsv --result fastkmv.json
```

For an extension built with CMake, add `--module-dir build-python`.
Choose `--route allpairs` for exhaustive comparison or `--route index` for
inverted-index comparison. The indexed run uses `compare_index`. With
`--stream true`, comparison time includes writing matches and the index
can use NUMA replicas. The default `--stream false` retains matches in memory
and times the TSV write separately. The JSON records construction, index and
comparison times in seconds and process high-water RSS at phase boundaries
in KiB on Linux. Output sample indices follow input order.

## RefSeq 230.list indexed experiment

`legacy_index/python_driver.py` runs the native CLI pipeline used for the
195,631-sample indexed Python experiment. It calls one of two pybind modules
in-process. The PMH module uses the optimized frequency-weighted build. The
original benchmark's native phase markers and TSV formatting run inside that
call. This driver accepts an ordinary input list and fresh output paths.

Build the modules once from a Git clone containing the two baseline commits.
Use Linux with a C++17 compiler, OpenMP, CMake, GNU patch, zlib and libdeflate
development files, Python development headers, and the Python package
`pybind11`. Use the same Python interpreter for building and running.

```bash
PYTHON=python3 bash benchmarks/python_cpp/legacy_index/build.sh build-230-modules
python3 benchmarks/python_cpp/legacy_index/python_driver.py --module-dir build-230-modules \
    --algo probminhash --input genomes.list --threads 128 \
    --output pmh.tsv --result pmh.json 2>pmh-phases.log
```

The build pins the original algorithm revisions and verifies the instrumented
CLI source by SHA-256. The driver records the native call's wall time in
`python_call_wall_s`. Stderr contains the historical `BENCH_PHASE` timestamps
(seconds) and process high-water RSS (KiB). For the original phase total,
subtract `pipeline_start` from `compare_end`.
