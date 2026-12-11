#!/usr/bin/env python3
"""Build FASTX sketches and benchmark the native all-pairs or indexed comparison."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time


def configuration(rs, name, route):
    c = rs.SketchConfig()
    c.kmer_size = 20 if name == 'kssd' else 21
    c.seed = 42
    c.retain_operation_state = route == 'index' and name in ('hll', 'setsketch')
    algorithms = dict(fastkmv=rs.Algorithm.FastKMV, hll=rs.Algorithm.HyperLogLog,
                      setsketch=rs.Algorithm.SetSketch, bindash=rs.Algorithm.BinDash,
                      probminhash=rs.Algorithm.ProbMinHash, kssd=rs.Algorithm.KSSD)
    c.algorithm = algorithms[name]
    if name == 'fastkmv':
        c.sampling, c.resolution = rs.SamplingMode.BottomK, 1024
    elif name in ('hll', 'setsketch'):
        c.sampling, c.resolution = rs.SamplingMode.RegisterPrecision, 13
        c.setsketch_base, c.setsketch_a = 2.0, 5.0
    elif name == 'bindash':
        c.sampling, c.resolution, c.bindash_bits = rs.SamplingMode.AlgorithmNative, 4096, 16
    elif name == 'probminhash':
        c.sampling, c.resolution = rs.SamplingMode.AlgorithmNative, 1024
        c.probminhash_max_l, c.track_abundance = 0, True
        c.weight_semantics = rs.RankWeightSemantics.Frequency
    elif name == 'kssd':
        c.sampling, c.resolution, c.kssd_half_subk = rs.SamplingMode.KssdReduction, 3, 6
    c.validate()
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--algo', choices=('fastkmv', 'hll', 'setsketch', 'bindash', 'probminhash', 'kssd'), required=True)
    p.add_argument('--route', choices=('allpairs', 'index'), required=True)
    p.add_argument('--input', required=True, help='text file with one FASTA/FASTQ path per line')
    p.add_argument('--output', required=True, help='destination for matching pairs (TSV)')
    p.add_argument('--result', required=True, help='destination for timings and memory measurements (JSON)')
    p.add_argument('--module-dir', help='directory containing the built rabbitsketch extension')
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--stream', choices=('true', 'false'), default='false')
    args = p.parse_args()
    if args.threads < 1:
        p.error('--threads must be positive')
    if len({Path(path).resolve() for path in (args.input, args.output, args.result)}) != 3:
        p.error('--input, --output and --result must refer to distinct files')
    if args.module_dir:
        sys.path.insert(0, args.module_dir)
    import rabbitsketch as rs
    c = configuration(rs, args.algo, args.route)
    paths = [s for s in Path(args.input).read_text().splitlines() if s]
    if not paths:
        p.error('input list is empty')
    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    streaming = args.stream == 'true'
    start = time.perf_counter()
    print('BENCH_PHASE build_start', file=sys.stderr, flush=True)
    built = rs.build_fastx_files(paths, [c], args.threads)
    sketches = [item.sketch for item in built]
    build_end = time.perf_counter()
    build_rss = peak()
    print(f'BENCH_PHASE build_end seconds={build_end-start} peak_rss_kib={build_rss}',
          file=sys.stderr, flush=True)
    assert len(sketches) == len(paths)
    index_start = time.perf_counter()
    index = (rs.index_dict(sketches, args.threads, numa_replicate=streaming)
             if args.route == 'index' else None)
    index_end = time.perf_counter()
    index_rss = peak()
    print(f'BENCH_PHASE index_end seconds={index_end-index_start} peak_rss_kib={index_rss}',
          file=sys.stderr, flush=True)
    compare_start = time.perf_counter()
    if streaming:
        matches = (rs.compare_index(index, args.output, 0.05, c.kmer_size, args.threads)
                   if index is not None else
                   rs.compare_allpairs_to_tsv(sketches, args.output, 0.05, args.threads))
    else:
        matches = (rs.compare_index(index, 0.05, c.kmer_size, args.threads) if index is not None
                   else rs.compare_allpairs(sketches, 0.05, args.threads))
    finish = time.perf_counter()
    pipeline_rss = peak()
    print(f'BENCH_PHASE compare_end seconds={finish-compare_start} peak_rss_kib={pipeline_rss}',
          file=sys.stderr, flush=True)
    output_start = time.perf_counter()
    if not streaming:
        matches.write_tsv(args.output)
    output_end = time.perf_counter()
    payload = [len(s.store_hashes()) * (4 if args.algo == 'kssd' else 8)
               if args.algo in ('fastkmv', 'kssd') else 8192 for s in sketches]
    result = dict(language='python', algo=args.algo, route=args.route, nominal_budget_kib=8,
                  k=c.kmer_size, threads=args.threads, samples=len(sketches),
                  config_fingerprint=str(c.fingerprint()),
                  build_s=build_end-start, index_s=index_end-index_start if index is not None else 0.0,
                  compare_s=finish-compare_start, pipeline_s=finish-start,
                  output_s=0.0 if streaming else output_end-output_start,
                  compare_includes_output=streaming,
                  compared_pairs=matches.compared_pairs if streaming else None,
                  build_peak_rss_kib=build_rss,
                  through_index_peak_rss_kib=index_rss, pipeline_peak_rss_kib=pipeline_rss,
                  output_rows=matches.rows if streaming else len(matches),
                  numa_replica_count=index.numa_replica_count if index is not None else 0,
                  numa_replica_bytes=index.numa_replica_bytes if index is not None else 0,
                  potential_pairs=len(sketches)*(len(sketches)-1)//2,
                  index_approximate_candidates=index.approximate_candidates if index is not None else False,
                  query_payload_total_bytes=sum(payload), query_payload_min_bytes=min(payload),
                  query_payload_max_bytes=max(payload),
                  hll_set_witness_bytes_per_sketch=65536 if c.retain_operation_state else 0,
                  module_file=rs.__file__, python_version=sys.version, status='complete')
    Path(args.result).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
