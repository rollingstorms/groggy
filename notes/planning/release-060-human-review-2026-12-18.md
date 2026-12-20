# 0.6.0 human-review packet — 18 December 2026

**Post-review update:** [PR #1](https://github.com/rollingstorms/groggy/pull/1)
was merged at `1b0bb3eb`. Post-merge qualification and documentation deployment
passed; see [current status](../../RELEASE_STATUS.md). The dated review below is
retained as recorded and does not imply package publication.

**Disposition: steps 1–3 complete; ready for human review.** No known blocking
failure remains in the reviewed supported paths. No merge, tag, documentation
deployment, package upload or release publication has been performed.

## Candidate and scope

- Artifact/build-manifest qualification: **c95e3a97dd078c6c362009625b180c82289be33c**.
- Native/FFI/Python runtime source: all **510 production files** remain identical
  to qualified **d6959170**, fingerprint `753bad61f6be1f15f242356b2e9513e6f7f865fb9ec6c54d01f96e29960a66c3`.
- Public-document corrections and supplied upgrade evidence are committed through
  **aa3492c6d79202778d6f944c90a04d84a3d62cd6**. This handoff adds reporting/qualification links only.
- The [owner-approved split](release-split-2026-12-15.md) remains authoritative:
  **268 unique rows / 228 checked / 40 open**, allocated exactly **22 / 6 / 1 / 11**.
  The shared 22 rows are not 22 unfinished release blockers. No new feature,
  master row, deferral or release gate is introduced.

The review checked the finite [read](release-read-inventory-2026-12-16.md),
[mutation/execution](release-mutation-inventory-2026-12-16.md) and
[storage/workflow](release-storage-inventory-2026-12-16.md) inventories,
source-equivalent qualification, critical code boundaries, package metadata,
public claims and application/migration examples. It is a risk-based pre-human
review, not an independent line-by-line audit of the entire accumulated branch.

## 1. Draft disposition — complete

Both remaining drafts were included in **585e06ca**:

- The historical notebook has one Markdown-only correction pointing to the
  standalone API inventory generator. Notebook schema validates; all **27 code
  cells, recorded outputs and metadata** remain unchanged. It is not relabeled
  or rerun as a current 0.6 notebook.
- The dated documentation note records the standalone reference maintenance and
  its December 18 integration. Its historical build observations remain dated.

The current language atlas was separately executed in a temporary copy:
**40 code cells passed**. That check did not rewrite the historical notebook.

## 2–3. Review findings and corrections — complete

| Finding | Correction / verification |
| --- | --- |
| Package metadata linked to the wrong documentation site; root docs extra installed legacy Sphinx; alternate package advertised unqualified PyPy support | Both entry points use the canonical MkDocs URL and the same docs requirements. The unqualified classifier is removed. Actual-wheel checks now enforce these policies; prior development wheel metadata fails the new guard and both fresh packages pass. Base runtime dependencies are unchanged. |
| Installation guide overstated platforms/Python versions, printed an old version and advertised nonexistent `groggy[all]` | Qualified CPython matrix and unpublished-candidate instructions are explicit; unsupported extra removed; actual-version verification example passes. |
| Builder/performance text promised zero FFI overhead, a universal 100 ns/20x gain, free/lazy views and platform-specific JIT availability | Costs and fallback domains now follow the actual contracts. Captures retain values; register-plan execution is separate from deferred machine-code JIT on every platform. Changed bulk/capture/copy/timing APIs were exercised with small inputs. |
| Durable overview called materialized checkpoints future work; checkpoint page called raw reclamation future work | Explicit supported Unix baseline rewrite/compaction/purge are distinguished from automatic scheduling, arbitrary migrations and general recovery-time/memory bounds. `create_from_graph` is also distinguished from ordinary empty creation and incomplete active exports. Existing API code examples remain unchanged from fresh artifact verification. |
| Neural guide advertised a general GNN/deep-learning framework using conditional pseudocode | Guide now demonstrates feature matrices, activations and bounded matrix differentiation. Two complete examples pass. Conceptual application composition is separated from provided classes; no working capability is removed or new feature deferred. |
| Upgrade guidance needed the actual 0.5.2 boundary and default-selection change | [Upgrade guide](../../docs/releases/upgrade-0.6.0.md) leads with immutable held selections and explains the table-only v2 path, explicit direction, fresh IDs and absent history/namespace guarantees. Snapshot example and local frozen-v2 conversion/reopen checks pass. |

Critical code inspected against those contracts includes
`src/api/batch.rs`, `src/state/publication.rs`, `src/storage/journal.rs`,
`src/ownership.rs`, `python-groggy/src/ffi/api/graph.rs`,
`src/storage/retained_group.rs` and `src/storage/pool/archive.rs`.
The reviewed preparation/append/publication, failure poison/reopen, source-order,
immutable capture and creator-thread boundaries agree with their existing
contracts. No runtime change was needed for the findings above.

## Qualification after the packaging corrections

| Evidence | Result / boundary |
| --- | --- |
| Fresh standard native CI | **1,972 passed / 53 ignored**, 287 result groups including eleven Rust docs; strict all-target Clippy passed. Linux CI is the full-suite origin. |
| Fresh root unpacked wheel | **5,463 Python / one skip / 52 expected warnings**, **347 curated API examples**; all 105 root exports resolve. |
| Fresh alternate-entry wheel | **36 workflow/ownership cases**; both wheels match all 63 packaged Python source files. |
| Fresh platform/source matrix | **21 required jobs / 19 wheels**, extracted-source rebuild passed; publishing skipped. Full Python/docs runs on Linux 3.12; other wheel jobs run bounded ownership/application checks. |
| Actual process-kill recovery | **Three serial parent cases passed**: checkpoint, merge and tracked restoration. Separate from the canonical native count; not a universal power-loss guarantee. |
| Review/tooling checks | **17 release-evidence tooling tests**, README application, current atlas's 40 cells, installation example, two neural examples and held-selection upgrade example pass. |
| Website | All **300 Markdown pages**, including 229 API contracts, have navigation coverage; strict MkDocs build passes and nine mirror/navigation/link regressions pass. Rendering is not a claim that every historical example was executed. |

[Fresh artifact/platform receipt](../benchmarks/release-human-review-ci-qualification-2026-12-18.json),
[local/source/review receipt](../benchmarks/release-human-review-local-qualification-2026-12-18.json),
[CI run 50428321067](https://github.com/rollingstorms/groggy/actions/runs/50428321067).
CI qualifies the runtime and corrected manifests at c95e3a97. Later public-document
and reporting commits preserve those production/build inputs and have their own
local documentation checks. Publication must build the reviewed merged/tagged
candidate, rather than upload an earlier manual-run artifact.

The downloaded root source distribution matches all 510 production files, its
active packaging inputs, README and four legacy fixture files. Maturin adds an
inferred `package.readme = "README.md"` field to the root Cargo manifest; otherwise
its parsed contents match. The alternate `python-groggy/pyproject.toml` is not in
the root sdist; that repository entry point is separately qualified as a wheel.
No byte-identical Cargo manifest or alternate-entry sdist claim is made.

The 53 standard ignores remain visible; they are not counted as passes. Current
API examples and the dedicated serial recovery checks supplement the ordinary
suite. Prior Mac core/focused results remain source-equivalent historical evidence;
this review does not claim a new full Mac integration sweep. Three preexisting
FFI warnings remain. Previous benchmark observations retain their source/workload
limits and were not rerun as new performance claims.

## 0.5.2 upgrade evidence

The [original independent script and receipt](../benchmarks/upgrade-0.5.2-0.6.0-2026-12-18/groggy-upgrade-smoke-receipt.md)
are preserved unchanged with [provenance](../benchmarks/upgrade-0.5.2-0.6.0-2026-12-18/provenance.json).
The reporter ran separate published 0.5.2 and qualified 0.6 environments on
**Linux x86_64 / CPython 3.12.16**, including a fresh-directory rerun.
The supplied 0.6 wheel hash matches the committed CI receipt; the supplied 0.5.2
hash matches official PyPI metadata. This local review did not download/reinstall
those Linux wheels on Mac or relabel the independent run as local execution.

The reported smoke checks scalar types, named node/edge contents, input-copy
preservation, undirected default, explicit directed archive conversion and
fresh-process reopen. It also confirms the old live-selection/new snapshot
behavior and the published `GraphTable.save_bundle` spelling.

Separately, the committed local v2 fixture converts IDs **8 / 3 → 0 / 1** in table
row order and preserves its values/directed edge through a fresh-process archive
reopen. Therefore table conversion is not restoration of original graph IDs,
fact namespace, reservations or historical deltas. Neither smoke certifies
legacy JSON, meta-node/history migration, arbitrary datasets or all platforms.

## Human-review focus and stop point

1. Confirm the bounded release scope and compatibility actions, especially default
   immutable selections, automatic publication/checkpoints, f64 and native Rust
   ownership/enum migrations.
2. Read the upgrade/storage boundaries against the first intended application:
   small bundle migration is demonstrated; arbitrary history migration and a
   multi-client service are not promised.
3. Review the corrected user-facing claims and qualification limits before
   deciding to merge/freeze/tag. Creator-thread live access still has its
   documented PyO3 panic-exception rejection style; supported worker reads use
   detached immutable captures.

Steps **4–5 remain unperformed**. Human review may request concrete fixes; any
new supported-path blocker belongs to its existing row. Broader hardening,
consolidation, memory/workload budgets and previously deferred capabilities keep
their approved follow-up allocations.
