#!/usr/bin/env python3
"""Small native-binding contract checks; not a performance benchmark.

Run after building the Python extension:
    python tests/test_python_six_native.py BUILD_DIRECTORY
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import math
from pathlib import Path
import random
import struct
import sys
import tempfile


def bits(value):
    return struct.pack("=d", value)


def build(factory, sequence):
    sketch = factory()
    sketch.update(sequence)
    sketch.finalize()
    assert sketch.sealed
    return sketch


def rejects_without_witnesses(function):
    try:
        function()
    except RuntimeError as error:
        assert "witness" in str(error).lower(), str(error)
    else:
        raise AssertionError("index_dict accepted a sketch without witnesses")


def check_witness_options(rs, left_sequence, right_sequence):
    # Existing defaults and positional forms remain valid. No timing claim is
    # made from these deliberately small inputs.
    assert rs.HyperLogLog().precision == 10
    assert rs.SetSketch().precision == 14
    old_hll = build(lambda: rs.HyperLogLog(8, 21), left_sequence)
    seeded_hll = build(lambda: rs.HyperLogLog(8, 21, 42), left_sequence)
    assert old_hll.core == seeded_hll.core
    assert len(rs.index_dict([old_hll, seeded_hll]).pairs(0.5)) == 1

    specifications = [
        (
            "HLL",
            lambda: rs.HyperLogLog(8, 21, 42),
            lambda: rs.HyperLogLog(8, 21, 42, True),
            lambda: rs.HyperLogLog(8, 21, 42, False),
            lambda: rs.HyperLogLog(8, 21, 42, track_witnesses=False),
        ),
        (
            "SetSketch",
            lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42),
            lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42, True),
            lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42, False),
            lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42, track_witnesses=False),
        ),
    ]
    for name, old, explicit, disabled, disabled_keyword in specifications:
        old_left = build(old, left_sequence)
        explicit_left = build(explicit, left_sequence)
        disabled_left = build(disabled, left_sequence)
        disabled_right = build(disabled_keyword, right_sequence)
        old_right = build(old, right_sequence)
        assert old_left.core == explicit_left.core == disabled_left.core, name
        assert old_right.core == disabled_right.core, name
        assert bits(old_left.jaccard(old_right)) == bits(
            disabled_left.jaccard(disabled_right)
        ), name
        assert bits(old_left.distance(old_right)) == bits(
            disabled_left.distance(disabled_right)
        ), name
        assert bits(old_left.cardinality()) == bits(disabled_left.cardinality()), name
        assert len(rs.index_dict([old_left, explicit_left]).pairs(0.5)) == 1, name
        rejects_without_witnesses(lambda: rs.index_dict([disabled_left, disabled_right]))
        rejects_without_witnesses(
            lambda: type(disabled_left).index_dict([disabled_left, disabled_right])
        )


def check_six_native_classes(rs, left_sequence, right_sequence):
    # Small KSSD parameter universe keeps this an API check; RefSeq benchmark
    # configuration is independently fixed at half_k=10, half_subk=6, dr=3.
    parameters = rs.kssd_parameter_t(10, 4, 1)
    specifications = [
        ("FastKMV", lambda: rs.FastKMV(64, 21, 42), rs.RankBackend.FastKMV, True),
        ("HLL", lambda: rs.HyperLogLog(8, 21, 42, False), rs.RankBackend.HLL, False),
        ("SetSketch", lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42, False),
         rs.RankBackend.SetSketch, False),
        ("BinDash", lambda: rs.BinDash(2, 21, 16, 42, False), rs.RankBackend.BinDash, True),
        ("ProbMinHash", lambda: rs.ProbMinHash(64, 21, 42, 0),
         rs.RankBackend.ProbMinHash, True),
        ("KSSD", lambda: rs.Kssd(parameters, 42), rs.RankBackend.KSSD, True),
    ]
    for name, factory, backend, mash_distance in specifications:
        left = build(factory, left_sequence)
        right = build(factory, right_sequence)
        assert left.metadata().backend == backend, name
        for method in ("update", "finalize", "jaccard", "distance", "index_dict"):
            assert callable(getattr(left, method)), (name, method)
        assert hasattr(left, "cardinality") is (name != "ProbMinHash"), name
        if name == "FastKMV":
            assert not isinstance(left, rs.MinHash), "FastKMV must not use legacy MinHash"
        jaccard = left.jaccard(right)
        distance = left.distance(right)
        assert 0.0 <= jaccard <= 1.0, name
        assert distance >= 0.0 and not math.isnan(distance), name
        assert left.distance(left) == 0.0, name
        expected = (0.0 if jaccard >= 1.0 else
                    math.inf if jaccard <= 0.0 else
                    -math.log(2.0 * jaccard / (1.0 + jaccard)) /
                    left.metadata().kmer_size) if mash_distance else 1.0 - jaccard
        assert math.isclose(distance, expected, rel_tol=1e-14, abs_tol=1e-15), name
        # Distinct Python workers exercise the native distance wrappers after
        # finalization. GIL-release presence is also inspected in the C++ diff;
        # thread scheduling timing is deliberately not used as a test oracle.
        with ThreadPoolExecutor(max_workers=2) as workers:
            values = list(workers.map(lambda _: left.distance(right), range(8)))
        assert all(bits(value) == bits(distance) for value in values), name


def batch_rows(matches):
    assert type(matches).__name__ == "BatchMatches", "result must stay native"
    return [(matches[i].left, matches[i].right,
             bits(matches[i].similarity), bits(matches[i].distance))
            for i in range(len(matches))]


def tsv_rows(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        assert reader.fieldnames == ["left", "right", "similarity", "distance"]
        rows = [(int(row["left"]), int(row["right"]),
                 bits(float(row["similarity"])), bits(float(row["distance"])))
                for row in reader]
    return sorted(rows)


def assert_raises(exception, function):
    try:
        function()
    except exception:
        return
    raise AssertionError(f"expected {exception}")


def rejects_without_truncating(exception, path, function):
    sentinel = b"existing output\nkeep all bytes\n"
    path.write_bytes(sentinel)
    assert_raises(exception, function)
    assert path.read_bytes() == sentinel, "invalid compare_index request truncated output"


def check_streams(rs, sketches, index, directory, name, kmer_size, cutoff, threads):
    expected_full = batch_rows(rs.compare_allpairs(sketches, cutoff, 1))
    expected_index = batch_rows(rs.compare_indexed(index, cutoff, kmer_size, 1))
    full_path = directory / (name + "_stream_full.tsv")
    full = rs.compare_allpairs_to_tsv(sketches, str(full_path), cutoff, threads)
    assert type(full).__name__ == "BatchComparisonSummary"
    assert full.rows == len(expected_full) and tsv_rows(full_path) == expected_full, name
    assert full.compared_pairs == (len(sketches) * (len(sketches) - 1) // 2 if cutoff else 0), name
    index_path = directory / (name + "_stream_index.tsv")
    indexed = rs.compare_indexed_to_tsv(index, str(index_path), cutoff, kmer_size, threads)
    assert indexed.rows == len(expected_index) and tsv_rows(index_path) == expected_index, name
    assert indexed.compared_pairs == (len(index.pairs(0.0, 1)) if cutoff else 0), name
    for source, kwargs, label in (
        (index, {"kmer_size": kmer_size}, "existing_index"),
        (sketches, {}, "collection"),
    ):
        # Collection k is inferred, including the KSSD k=20 configuration.
        matches = rs.compare_index(source, max_distance=cutoff, num_threads=threads, **kwargs)
        assert batch_rows(matches) == expected_index, (name, label)
        canonical_path = directory / (name + "_canonical_" + label + ".tsv")
        summary = rs.compare_index(source, path=str(canonical_path), max_distance=cutoff,
                                   num_threads=threads, **kwargs)
        assert type(summary).__name__ == "BatchComparisonSummary", (name, label)
        assert summary.rows == len(expected_index), (name, label)
        assert summary.compared_pairs == indexed.compared_pairs, (name, label)
        assert tsv_rows(canonical_path) == expected_index, (name, label)


def check_native_compare_index(rs, directory, left_sequence, right_sequence):
    # Native classes and public BuiltSketch collections have distinct Python
    # dispatch paths. Compare every native backend against its explicit index.
    parameters = rs.kssd_parameter_t(10, 4, 1)
    specifications = (
        ("FastKMV", lambda: rs.FastKMV(64, 21, 42)),
        ("HLL", lambda: rs.HyperLogLog(8, 21, 42, True)),
        ("SetSketch", lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42, True)),
        ("BinDash", lambda: rs.BinDash(2, 21, 16, 42, False)),
        ("ProbMinHash", lambda: rs.ProbMinHash(64, 21, 42, 0)),
        ("KSSD", lambda: rs.Kssd(parameters, 42)),
    )
    for name, factory in specifications:
        left = build(factory, left_sequence)
        right = build(factory, right_sequence)
        samples = [left, right, left]
        index = rs.index_dict(samples, num_threads=1)
        kmer_size = left.metadata().kmer_size
        assert kmer_size == (20 if name == "KSSD" else 21), name
        for cutoff in (0.0, 0.05, 2.0):
            expected = batch_rows(rs.compare_indexed(index, cutoff, kmer_size, 1))
            if cutoff == 0.05:
                assert any(row[:2] == (0, 2) for row in expected), name
            for threads in (1, 4):
                actual = rs.compare_index(samples, max_distance=cutoff, num_threads=threads)
                assert batch_rows(actual) == expected, (name, threads, cutoff)
                assert batch_rows(rs.compare_index(index, max_distance=cutoff,
                                                   kmer_size=kmer_size,
                                                   num_threads=threads)) == expected, name
                output = directory / (name + "_native_index.tsv")
                summary = rs.compare_index(samples, path=str(output), max_distance=cutoff,
                                           num_threads=threads)
                assert type(summary).__name__ == "BatchComparisonSummary", name
                assert summary.rows == len(expected) and tsv_rows(output) == expected, name
                assert summary.compared_pairs == (len(index.pairs(0.0, 1)) if cutoff else 0), name
        assert batch_rows(rs.compare_index(samples)) == batch_rows(
            rs.compare_indexed(index, 0.05, kmer_size, 1)), name

    output = directory / "native_invalid_index.tsv"
    for factory in (lambda: rs.HyperLogLog(8, 21, 42, False),
                    lambda: rs.SetSketch(8, 2.0, 5.0, 21, 42, False)):
        samples = [build(factory, left_sequence), build(factory, right_sequence)]
        for cutoff in (0.0, 0.05):
            rejects_without_witnesses(lambda: rs.compare_index(samples, max_distance=cutoff))
            rejects_without_truncating(RuntimeError, output,
                lambda: rs.compare_index(samples, path=str(output), max_distance=cutoff,
                                         num_threads=4))
    for other in (rs.FastKMV(64, 21, 43), rs.FastKMV(64, 20, 42)):
        first = build(lambda: rs.FastKMV(64, 21, 42), left_sequence)
        other.update(right_sequence)
        other.finalize()
        for cutoff in (0.0, 0.05):
            assert_raises(ValueError, lambda: rs.compare_index([first, other], max_distance=cutoff))
            rejects_without_truncating(ValueError, output,
                lambda: rs.compare_index([first, other], path=str(output),
                                         max_distance=cutoff, num_threads=4))


def assert_index_error(matches, index):
    try:
        matches[index]
    except IndexError:
        return
    raise AssertionError(f"BatchMatches accepted out-of-range index {index}")


def small_config(rs, name):
    config = rs.SketchConfig()
    config.algorithm = getattr(rs.Algorithm, name)
    config.kmer_size = 21
    config.seed = 42
    config.resolution = 64
    config.retain_operation_state = name in ("HyperLogLog", "SetSketch")
    if name in ("HyperLogLog", "SetSketch"):
        config.sampling = rs.SamplingMode.RegisterPrecision
        config.resolution = 8
    elif name in ("BinDash", "ProbMinHash"):
        config.sampling = rs.SamplingMode.AlgorithmNative
        if name == "BinDash":
            config.resolution = 128
            config.bindash_bits = 16
        else:
            config.track_abundance = True
            config.weight_semantics = rs.RankWeightSemantics.Frequency
            config.probminhash_max_l = 0
    elif name == "KSSD":
        config.sampling = rs.SamplingMode.KssdReduction
        config.kmer_size = 20
        config.kssd_half_subk = 4
        config.resolution = 1
    config.validate()
    return config


def check_batch_interfaces(rs, directory, left_sequence, right_sequence):
    rng = random.Random(73091)
    unrelated = "".join(rng.choices("ACGT", k=len(left_sequence)))
    paths = []
    for name, sequence in (("a", left_sequence), ("b", right_sequence),
                           ("c", unrelated)):
        path = directory / (name + ".fa")
        path.write_text(f">first\n{sequence[:4096]}\n>second\n{sequence[4096:]}\n",
                        encoding="ascii")
        paths.append(str(path))
    paths.append(paths[0])  # Duplicate paths remain separate ordered samples.

    for name in ("FastKMV", "HyperLogLog", "SetSketch", "BinDash", "ProbMinHash", "KSSD"):
        config = small_config(rs, name)
        # Two arguments retain the original serial API and result ordering.
        serial = rs.build_fastx_files(paths, [config])
        parallel = rs.build_fastx_files(paths, [config], num_threads=4)
        assert len(serial) == len(parallel) == len(paths), name
        assert [item.source for item in serial] == paths, name
        assert [item.source for item in parallel] == paths, name
        for left, right in zip(serial, parallel):
            assert left.sketch.algorithm == right.sketch.algorithm == config.algorithm, name
            assert left.sketch.store_hashes() == right.sketch.store_hashes(), name
            assert left.label == right.label and left.stats.records == right.stats.records == 2, name
            assert left.stats.sealed and right.stats.sealed, name
        sketches = [item.sketch for item in serial]
        parallel_sketches = [item.sketch for item in parallel]
        all_one = rs.compare_allpairs(sketches, max_distance=0.05, num_threads=1)
        all_four = rs.compare_allpairs(parallel_sketches, max_distance=0.05, num_threads=4)
        expected_rows = batch_rows(all_one)
        assert expected_rows == batch_rows(all_four), name
        assert expected_rows == sorted(expected_rows), name
        assert any((row[0], row[1]) == (0, 3) for row in expected_rows), name

        request = rs.QueryRequest()
        request.metric = (rs.QueryMetric.WeightedJaccard if name == "ProbMinHash"
                          else rs.QueryMetric.Jaccard)
        expected_pairs = []
        for left in range(len(sketches)):
            for right in range(left + 1, len(sketches)):
                result = sketches[left].query(sketches[right], request)
                assert result.estimate_available, (name, result.plan.reason)
                similarity = result.value
                distance = (0.0 if similarity >= 1.0 else
                            math.inf if similarity <= 0.0 else
                            -math.log(2.0 * similarity / (1.0 + similarity)) / config.kmer_size)
                if distance < 0.05:
                    expected_pairs.append((left, right, similarity, distance))
        assert [(row[0], row[1]) for row in expected_rows] == [row[:2] for row in expected_pairs], name
        for i, (_, _, similarity, distance) in enumerate(expected_pairs):
            assert bits(all_one[i].similarity) == bits(similarity), name
            assert math.isclose(all_one[i].distance, distance, rel_tol=1e-14, abs_tol=1e-15), name

        indexed_rows = []
        for threads, samples in ((1, sketches), (4, parallel_sketches)):
            index = rs.index_dict(samples, num_threads=threads,
                                 numa_replicate=False, max_replica_bytes=0)
            assert isinstance(index.numa_replica_count, int)
            assert index.numa_replica_bytes == 0
            assert index.approximate_candidates is (name in ("HyperLogLog", "SetSketch")), name
            matches = rs.compare_indexed(index, max_distance=0.05,
                                         kmer_size=config.kmer_size, num_threads=threads)
            rows = batch_rows(matches)
            indexed_rows.append(rows)
            assert set(rows).issubset(set(expected_rows)), name
            assert any((row[0], row[1]) == (0, 3) for row in rows), name
            if not index.approximate_candidates:
                assert rows == expected_rows, name
            for cutoff in (0.0, 0.05, 2.0):
                check_streams(rs, samples, index, directory, name, config.kmer_size, cutoff, threads)
            boundary_values = rs.compare_allpairs(samples, 2.0, 1)
            positive = next((boundary_values[i].distance for i in range(len(boundary_values))
                             if boundary_values[i].distance > 0.0), None)
            if positive is not None:
                for cutoff in (math.nextafter(positive, 0.0), positive,
                               math.nextafter(positive, math.inf)):
                    check_streams(rs, samples, index, directory, name, config.kmer_size, cutoff, threads)
        assert indexed_rows[0] == indexed_rows[1], name

        assert batch_rows(rs.compare_allpairs(sketches)) == expected_rows, name
        assert len(rs.compare_allpairs(sketches, max_distance=0.0, num_threads=4)) == 0, name
        assert all_one[-1].left == all_one[len(all_one) - 1].left
        assert all_one[-len(all_one)].right == all_one[0].right
        assert_index_error(all_one, len(all_one))
        assert_index_error(all_one, -len(all_one) - 1)
        assert_index_error(all_one, -sys.maxsize - 1)
        kept_row = all_four[0]
        kept_values = (kept_row.left, kept_row.right, bits(kept_row.distance))
        del all_four
        gc.collect()
        assert (kept_row.left, kept_row.right, bits(kept_row.distance)) == kept_values

        output = directory / (name + ".tsv")
        all_one.write_tsv(str(output))
        assert tsv_rows(output) == expected_rows, name

    # Collection aggregation cannot be distributed file by file. The parallel
    # wrapper must preserve the original single-collection contract.
    collection = small_config(rs, "FastKMV")
    collection.aggregation = rs.AggregationMode.OneSketchPerCollection
    one = rs.build_fastx_files(paths, [collection])
    four = rs.build_fastx_files(paths, [collection], 4)
    assert len(one) == len(four) == 1
    assert one[0].sketch.store_hashes() == four[0].sketch.store_hashes()
    empty = rs.compare_allpairs([one[0].sketch], num_threads=4)
    assert len(empty) == 0
    assert_index_error(empty, 0)
    assert_index_error(empty, -1)
    index = rs.index_dict([one[0].sketch])
    check_streams(rs, [one[0].sketch], index, directory, "single", collection.kmer_size, 0.05, 4)
    empty_index = rs.index_dict([], numa_replicate=True)
    check_streams(rs, [], empty_index, directory, "empty", 21, 0.05, 4)
    output = directory / "invalid_stream.tsv"
    output.write_text("keep", encoding="ascii")
    for cutoff in (-0.01, math.inf, -math.inf, math.nan):
        assert_raises(ValueError, lambda: rs.compare_allpairs_to_tsv([], str(output), cutoff, 1))
        assert_raises(ValueError, lambda: rs.compare_indexed_to_tsv(empty_index, str(output), cutoff, 21, 1))
        for source in ([], empty_index):
            assert_raises(ValueError, lambda: rs.compare_index(source, max_distance=cutoff))
            rejects_without_truncating(ValueError, output,
                lambda: rs.compare_index(source, path=str(output), max_distance=cutoff,
                                         num_threads=4))
    for threads in (0, -1):
        assert_raises(ValueError, lambda: rs.compare_allpairs_to_tsv([], str(output), 0.0, threads))
        assert_raises(ValueError, lambda: rs.compare_indexed_to_tsv(empty_index, str(output), 0.0, 21, threads))
        for source in ([], empty_index):
            assert_raises(ValueError, lambda: rs.compare_index(source, num_threads=threads))
            rejects_without_truncating(ValueError, output,
                lambda: rs.compare_index(source, path=str(output), num_threads=threads))
    assert_raises(ValueError, lambda: rs.compare_indexed_to_tsv(index, str(output), 0.0, 20, 4))
    rejects_without_truncating(ValueError, output,
        lambda: rs.compare_index(index, path=str(output), max_distance=0.0, kmer_size=20))

    # Validate metadata and witnesses before opening a streaming destination,
    # even with a zero cutoff (which otherwise needs no pair queries).
    first_config = small_config(rs, "FastKMV")
    first = rs.build_fastx_files(paths[:1], [first_config])[0].sketch
    variants = []
    for field, value in (("seed", 43), ("kmer_size", 20)):
        config = small_config(rs, "FastKMV")
        setattr(config, field, value)
        variants.append(rs.build_fastx_files(paths[:1], [config])[0].sketch)
    variants.append(rs.build_fastx_files(paths[:1], [small_config(rs, "HyperLogLog")])[0].sketch)
    for other in variants:
        for cutoff in (0.0, 0.05):
            assert_raises(ValueError, lambda: rs.compare_index([first, other], max_distance=cutoff))
            rejects_without_truncating(ValueError, output,
                lambda: rs.compare_index([first, other], path=str(output),
                                         max_distance=cutoff, num_threads=4))
    for name in ("HyperLogLog", "SetSketch"):
        config = small_config(rs, name)
        config.retain_operation_state = False
        samples = [item.sketch for item in rs.build_fastx_files(paths[:2], [config])]
        for cutoff in (0.0, 0.05):
            rejects_without_witnesses(lambda: rs.compare_index(samples, max_distance=cutoff))
            rejects_without_truncating(RuntimeError, output,
                lambda: rs.compare_index(samples, path=str(output), max_distance=cutoff,
                                         num_threads=4))
    for target in (directory, Path("/dev/full")):
        if not target.exists():
            continue
        assert_raises((OSError, RuntimeError), lambda: rs.compare_allpairs_to_tsv([], str(target)))
        assert_raises((OSError, RuntimeError), lambda: rs.compare_indexed_to_tsv(empty_index, str(target)))
        for source in ([], empty_index):
            assert_raises((OSError, RuntimeError),
                          lambda: rs.compare_index(source, path=str(target)))


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_python_six_native.py BUILD_DIRECTORY")
    sys.path.insert(0, sys.argv[1])
    import rabbitsketch as rs

    rng = random.Random(20261121)
    left = "".join(rng.choices("ACGT", k=8192))
    right = left[:6144] + "NN" + "".join(rng.choices("ACGT", k=2048))
    check_witness_options(rs, left, right)
    check_six_native_classes(rs, left, right)
    with tempfile.TemporaryDirectory(prefix="rabbitsketch-python-six-batch-") as directory:
        check_batch_interfaces(rs, Path(directory), left, right)
        check_native_compare_index(rs, Path(directory), left, right)
    print("Python six native classes and witness options: PASS")


if __name__ == "__main__":
    main()
