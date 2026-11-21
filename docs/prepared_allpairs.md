# Prepared exact all-pairs queries

Homogeneous batches can validate their metadata once and reuse read-only views
of finalized sketches. The prepared APIs retain the original estimator,
floating-point operation order, and left/right argument order:

| Sketch | Preparation | Query |
| --- | --- | --- |
| FastKMV | `PreparedFastKMVPairs(sketches, max_distance)` | `jaccard(i, j)`, `distance(i, j)` |
| Legacy MinHash | `PreparedMinHashPairs(sketches)` | `jaccard(i, j)`, `distance(i, j)` |
| KSSD | `PreparedKssdPairs(sketches, max_distance)` | `jaccard(i, j)`, `distance(i, j)` |
| FracMinHash | `PreparedFracMinHashPairs(sketches)` | `jaccard(i, j)`, `distance(i, j)` |
| HLL | `HyperLogLog::preparePairwiseBatch(sketches)` | `jaccard(i, j)` |
| SetSketch | `SetSketch::preparePairwiseBatch(sketches)` | `jaccard(i, j)` |

HLL and SetSketch accept vectors of pointers to const sketches. The other
preparers accept vectors of mutable pointers; FastKMV, MinHash and KSSD must
already be finalized. FracMinHash materializes its sorted hash views during
preparation. All source objects must outlive their batch and remain unchanged
while the batch is used, including concurrent queries.

Preparation rejects null pointers and incompatible configurations. In
particular, mixed resolutions or FracMinHash scales require the ordinary
pairwise API rather than a homogeneous batch. Ordinary pairwise compatibility
checks remain in place.

FastKMV and KSSD batches constructed with a distance cutoff may return a
rejection sentinel for pairs below the necessary similarity. Apply the original
strict distance cutoff to the returned value. Use the default infinite cutoff
when a complete unfiltered similarity is required; qualifying pairs always
retain the native estimate. See [threshold semantics](pairwise_thresholds.md).

Hash and register arrays are not duplicated. HLL and SetSketch store one
original marginal cardinality estimate per sketch in their batch, without
changing the source object's lazy cache. Query-time integer counts and final
estimator arithmetic retain their original semantics. FastKMV continues to
count the bottom-k prefix of the union, not the intersection of the entire
retained sketches divided by k.

`detail::forEachUpperTrianglePair` changes only traversal order. Called
collectively inside an OpenMP team, it visits every original `i < j` pair
exactly once. `pairwiseTileSize` limits blocks by both sketch bytes and batch
size so that small batches do not leave most workers idle. This traversal
does not generate approximate candidates or perform LSH filtering.

BinDash's `countSameBitsAtLeast` can reject a packed pair only when an exact
upper bound is below the required matching-bin count. Successful calls return
the complete original matching count. Prefix mode uses the first eight bit
planes as a necessary condition, then verifies all retained planes. Rejected
calls set the output count to zero. Packed layout and native distance formulas
are unchanged.

The command-line all-pairs pipeline includes preparation in its comparison
timer. Construction, comparison including preparation/output, and full process
elapsed time remain distinct. Benchmark phase observers are generated in
separate source copies; they are not inserted in pairwise hot loops.

Performance improvements are workload-dependent. Enabling a prepared route in
the CLI requires paired measurements and exact output validation. A diagnostic
panel speedup is not evidence for a full-dataset speedup.
