#!/usr/bin/env python3
"""One in-process pybind call into the retained C++ indexed pipeline."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

ALGORITHMS = ('fastkmv', 'hll', 'setsketch', 'bindash', 'probminhash', 'kssd')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algo', choices=ALGORITHMS, required=True)
    for field in ('input', 'output', 'result'):
        parser.add_argument('--' + field, required=True)
    parser.add_argument('--threads', type=int, default=128)
    parser.add_argument('--module-dir', help='directory containing the two benchmark extension modules')
    args = parser.parse_args()
    require(args.threads >= 1, 'threads must be positive')
    if args.module_dir:
        sys.path.insert(0, args.module_dir)
    variant = 'D2' if args.algo == 'probminhash' else 'N'
    module_name = '_rabbitsketch_index_pmh' if variant == 'D2' else '_rabbitsketch_index_numa'
    input_path, output_path, result_path = map(Path, (args.input, args.output, args.result))
    require(len({input_path.resolve(), output_path.resolve(), result_path.resolve()}) == 3,
            'Input/output/result paths must be distinct')
    require(not output_path.exists() and not result_path.exists(), 'Existing output/result retained for review')
    # Match the native list reader: every nonempty line is one sample.
    contents = input_path.read_bytes()
    samples = sum(bool(line) for line in contents.split(b'\n'))
    require(samples > 0 and b'\r' not in contents, 'Input list must contain nonempty LF-only paths')
    for path in contents.split(b'\n'):
        if path:
            require(os.path.isfile(path) and os.access(path, os.R_OK),
                    'Unreadable sample: ' + os.fsdecode(path))
    module = importlib.import_module(module_name)
    require(module.engine_variant == variant, 'Native bridge reports the wrong source variant')
    begin = time.perf_counter()
    code = module.run_index(args.algo, str(input_path), str(output_path), args.threads)
    wall = time.perf_counter() - begin
    require(code == 0 and output_path.is_file(), 'Native pipeline did not finish with a regular output file')
    configuration = dict(nominal_budget_kib=8, k=20 if args.algo == 'kssd' else 21,
        seed=42, max_distance=0.05, numa_replicate=True, max_replica_bytes=64 << 30,
        fastkmv_k=1024, hll_precision=13, setsketch_precision=13, setsketch_base=2.0,
        setsketch_a=5.0, witness_kmv_l=1000, bindash_bits=16, bindash_sketch64=64,
        kssd_drlevel=3, kssd_half_subk=6, probminhash_m=1024, probminhash_max_l=0,
        probminhash_sample_divisor=1)
    result = dict(status='complete', algo=args.algo, samples=samples, threads=args.threads,
        language='python', route='index', python_call_wall_s=wall, configuration=configuration,
        native_variant=variant, module=module.__file__, module_sha256=digest(module.__file__),
        input_sha256=hashlib.sha256(contents).hexdigest(),
        output_bytes=output_path.stat().st_size, python_version=sys.version,
        timing_scope='Original BENCH_PHASE boundaries; native compare includes historical formatted output.',
        python_call_wall_scope='Entire native call including list loading and post-marker destructors; KSSD CLI previously skipped cleanup.',
        pid=os.getpid())
    temporary = result_path.with_name(result_path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(result_path)


if __name__ == '__main__':
    main()
