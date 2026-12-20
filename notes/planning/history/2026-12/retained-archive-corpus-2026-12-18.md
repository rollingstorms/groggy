# Retained archive workload corpus — 2026-12-18

## Scope and finite exit

This is the next bounded component under existing **32.1 / 32.2 / 10.4 / AR6**,
following the [typed archive payload work](archive-typed-values-2026-12-17.md).
It exercises the existing engine; it adds no runtime API, storage format, index
policy, retention policy, dependency or release gate. It is a candidate baseline,
not a before/after optimization claim or a production budget.

The component exit is six maintained case/size configurations, each passing three
fresh plain processes and one separate requested-allocation diagnostic. Successful
recovery must preserve values and topology, accepted history counts, selected
effective states or every frozen source reference, and branch/source identity as
applicable. The runner must preserve failed attempts and terminate timed-out
process descendants. Timings are collected after local compilation/tests stop.

| Family | Source nodes / edges | Revisions after seed | Payload and topology |
| --- | ---: | ---: | --- |
| History | 1,000 / 1,000 | 64 | Scalar node/edge generation columns; ring |
| History | 10,000 / 10,000 | 128 | Same; 129 accepted states including seed |
| Payload | 1,000 / 1,000 | 16 | Node f64 vectors of width 256, 1,024-byte ASCII text; directed hub with one self-loop |
| Payload | 10,000 / 10,000 | 16 | Same payload/topology |
| Groups | 100 / 100 | 8 | Vector/text ring sources; four evidence nodes share each revision |
| Groups | 1,000 / 1,000 | 16 | Same; 17 distinct frozen groups / 68 referencing owner nodes |

Every source revision changes the next residue class of 10% of node IDs and the
corresponding edge generation properties. Effective times are explicit and
monotonic, starting at 10 in steps of 10. This does not certify retroactive/tied
correction performance, arbitrary branch/merge shapes, arbitrary graph degree
families or all property-type combinations. The property content is deterministic;
source namespaces and accepted clocks vary normally between fresh owners.

## What each process verifies

The original captured seed remains unchanged after all revisions. Retained source
column length is `nodes + revisions * nodes / 10`. History/payload cases reopen the
archive, check every node/edge property and endpoint in the current graph, check
effective states at seed/middle/final revision, then restore the saved seed branch
and check its values/topology. Vector contents and text match exact deterministic
expected values, rather than only dimensions or a checksum.

Group cases use the ordinary `create_evidence` entry point for each reference.
Repeated references to the same source revision must reuse one group ID; changed
revisions must produce distinct IDs. The mutable source owner and seed capture are
dropped before saving the destination owner. Recovery verifies every meta-node's
reference, exact group inventory, original source namespace, and all frozen
properties/endpoints for every reference. These cases store snapshots of the
selected sources, not the source owner's entire branch/history manifest. Group
construction time includes repeated normalization/collision checks of the ordinary
entry point; this is not a measurement of independently prepared revision reuse.

Archive save includes existing complete restore validation and sync. The original
owner is dropped before loading, and all rebuilt owners are dropped before the
final allocation checkpoint. Post-recovery fixture assertions have a separate
timer. The owner-release checkpoint still includes fixture/profiler bookkeeping;
requested Rust allocation bytes exclude allocator overhead and OS residency.
Whole-process RSS includes setup, saving, recovery and assertion phases. Plain and
instrumented times are separate. Host load, VM/swap context, disk availability,
compiler, configuration, production source and executable hashes are retained.

## Results and qualification

The six-case finite exit is complete: 24 fresh observations before the source
representation change and 24 at b6742b0f, three plain and one separate allocation
diagnostic for each case. All fixture assertions pass. [Before corpus](../../../../benches/results/retained-archive-corpus-2026-12-18.json)
and [current corpus](../../../../benches/results/retained-archive-typed-source-corpus-2026-12-18.json)
retain all samples/provenance. These separate corpus passes establish workload
baselines; the alternating comparison below supplies the matched optimization
control. One instrumented observation per corpus case is diagnostic, not a
statistical median. Current plain observations follow.

| Case | Source nodes | Revisions | Save median s | Recovery median s | Archive MB | Process RSS median MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| history | 1,000 | 64 | 0.045 | 0.024 | 1.66 | 32.10 |
| history | 10,000 | 128 | 0.651 | 0.431 | 29.63 | 317.93 |
| payload | 1,000 | 16 | 0.118 | 0.057 | 23.88 | 101.65 |
| payload | 10,000 | 16 | 1.460 | 0.630 | 238.81 | 984.65 |
| groups | 100 | 8 | 0.045 | 0.015 | 3.18 | 29.10 |
| groups | 1,000 | 16 | 0.506 | 0.324 | 59.68 | 549.58 |

[Typed frozen-source follow-up and complete qualification](frozen-source-typed-values-2026-12-18.md)
records 12 alternating plain/instrumented comparisons plus 12 corrected one-node
public-Python controls, including the small-call timing variation. The shared
fixture is unchanged across native binaries. The existing native qualification
job now runs tiny smoke fixtures and runner failure controls on Linux, without
performance thresholds or an additional release gate. Stable inventory stays
228 checked / 40 open / 268 rows. The corpus component is complete; its broader
scale/budget parent rows remain open.

## Reproduction and remaining boundaries

[Benchmark instructions](../../../../benches/README.md#retained-history-and-payload-corpus),
[shared native fixture](../../../../benches/support/retained_archive.rs),
[runner](../../../../benches/run_retained_archives.py),
[runner failure controls](../../../../benches/test_retained_archive_runner.py).

This corpus extends the earlier two-version scalar workflow. It does not close
32.1's representative application/budget decisions or 32.2's wider ingestion,
query, history and billion-scale goals. Journal throughput, power-loss/platform
failure corpora, nested retained-source fanout, format upgrades, varied long text
content and much larger dimensionality remain in their existing workstreams.
There is no new required release target or master row, and the main README gains
no benchmark timing headline. Existing owner documentation edits remain separate.
