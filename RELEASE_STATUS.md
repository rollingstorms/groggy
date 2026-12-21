# Groggy 0.6.0 release qualification

## Current disposition: published on GitHub and PyPI

[Groggy 0.6.0](https://github.com/rollingstorms/groggy/releases/tag/v0.6.0)
was published on **21 December 2026 UTC** (20 December in the project owner's
local timezone), with tag `v0.6.0` fixed at
**b7c82aa9d1ec4cfae4f5f254462e93d319f95e52**.
The [tagged release workflow](https://github.com/rollingstorms/groggy/actions/runs/50698412943)
passed all **21 qualification jobs plus the PyPI upload job**. The
[PyPI release](https://pypi.org/project/groggy/0.6.0/) contains **19 wheels and one
source distribution**; all 20 SHA-256 values match that workflow's qualified
artifacts. Successful upload exercised the configured publishing authorization.

A fresh **macOS arm64 / CPython 3.12.10** environment installed the published
wheel directly from PyPI. Immutable held views, properties/endpoints, connected
components, adjacency matrix construction and fresh-process archive reopen
passed. A copy of the retained v2 fixture converted to a directed graph and
reopened from a new archive without changing its input bundle. This supplements,
rather than replaces, the independently supplied Linux 0.5.2 smoke; it does not
certify general legacy JSON, meta-node or retained-history migration.
[Publication and smoke receipt](notes/benchmarks/release-publication-0.6.0.json).

[PR #4](https://github.com/rollingstorms/groggy/pull/4) merged the final release
checklist and introductory wording. Its [post-merge qualification](https://github.com/rollingstorms/groggy/actions/runs/50696063096)
and [documentation deployment](https://github.com/rollingstorms/groggy/actions/runs/50696063117)
passed before tagging. The publication-status documentation changes in this
follow-up still need merging and deployment; they do not change the tagged
package or its runtime qualification.

## 1. Scope, implementation and compatibility — complete

- [x] Keep the owner-approved [0.6.0 / 0.6.1 split](notes/planning/release-split-2026-12-15.md).
  The four bounded gates below define release acceptance; broad unfinished
  roadmap parents are not automatically new release blockers.
- [x] Qualify supported immutable graph/table reads, retained source identity,
  temporal reads and documented unsupported routes against the
  [read inventory](notes/planning/release-read-inventory-2026-12-16.md).
- [x] Qualify supported bulk mutation, automatic publication, execution and
  ownership paths against the [mutation inventory](notes/planning/release-mutation-inventory-2026-12-16.md).
- [x] Qualify retained archives, journal recovery and the complete application
  workflow against the [storage/workflow inventory](notes/planning/release-storage-inventory-2026-12-16.md).
- [x] Record migration changes: immutable held selections, automatic mutation
  publication, explicit checkpoints, f64 defaults and native API changes in
  the [release notes](RELEASE_NOTES_0.6.0.md) and [upgrade guide](docs/releases/upgrade-0.6.0.md).
- [x] Preserve the supplied 0.5.2 bundle upgrade script, receipt and hash
  provenance. Its Linux smoke covers a small v2 bundle and fresh-process reopen;
  it does not certify legacy JSON, meta-node or retained-history migration.

## 2. Artifact and platform qualification — complete for the tagged release

- [x] Native tests, strict all-target Clippy and explicit serial process-kill
  checkpoint/merge/tracked-restore recovery checks pass in CI.
- [x] All 19 wheel jobs pass: CPython 3.8–3.12 on Linux x86_64, Windows x86_64
  and macOS Intel; CPython 3.9–3.12 on macOS arm64.
- [x] Each wheel passes unpacked-artifact application and ownership checks;
  Linux / CPython 3.12 also runs the maintained Python and executable-docs suite.
- [x] Source distribution builds, retains resolved lockfiles, rebuilds after
  extraction and passes its artifact smoke checks.
- [x] Package gates check metadata/runtime versions, declared exports, typing
  assets and unwanted Finder metadata. Both package entry points were qualified.
- [x] Keep prior receipts and workload measurements tied to their recorded
  sources and platforms; do not present them as universal scale guarantees.
- [x] Confirm production runtime source under `src/`, `python-groggy/src/` and
  `python-groggy/python/groggy/` is unchanged from the qualified c95e3a97 baseline
  by the three merged PRs.

The [artifact runbook](docs/api/release-qualification.md) defines these checks
and their platform boundaries. CPython 3.13+, PyPy and a native CPython 3.8
macOS arm64 wheel are outside this qualified matrix.

## 3. Review, merges and public documentation — complete for the tagged release

- [x] Merge [PR #1](https://github.com/rollingstorms/groggy/pull/1): core release
  work, reviewed at merge `1b0bb3eb`; post-merge qualification and docs passed.
- [x] Merge [PR #2](https://github.com/rollingstorms/groggy/pull/2): mobile API
  reference at merge `e022ebd1`; post-merge qualification and docs passed.
- [x] Merge [PR #3](https://github.com/rollingstorms/groggy/pull/3): current API
  availability tables, algorithm examples and release wording at `5764a2f3`;
  post-merge qualification and docs passed, including the checkout retry above.
- [x] Merge [PR #4](https://github.com/rollingstorms/groggy/pull/4): detailed release
  checklist, docs introduction and README wording at `b7c82aa9`; post-merge
  qualification and documentation deployment passed.
- [x] Build the complete MkDocs documentation with strict validation and mirror
  the canonical release, roadmap, benchmark and reference documents.
- [x] Split the large API inventory into generated detail pages, retaining a
  complete downloadable reference; verify phone-width navigation and search.
  The deployed landing page was checked at approximately 175 KB HTML. This is
  not a physical-device Safari certification.
- [x] Replace stale probe-based status tables on all 13 class API pages with
  current member inventories. `Exposed` means interface presence, not blanket
  correctness certification; genuine unsupported routes remain labeled.
- [x] Standardize public algorithm examples on `import groggy.algorithms as algos`
  and execute the refreshed algorithm guide examples.
- [x] Reconcile durable-checkpoint and neural-helper claims with their actual
  contracts; retain useful detailed documentation and historical evidence.
- [x] Verify the [live full reference](https://rollingstorms.github.io/groggy/appendices/current-public-api-inventory/)
  and [GraphMatrix page](https://rollingstorms.github.io/groggy/api/graphmatrix/)
  serve the merged documentation.

The [dated human-review packet](notes/planning/release-060-human-review-2026-12-18.md)
retains the original pre-merge findings and qualification limits. It is not a
current publication receipt. The separate reader-guide-refresh branch was not
merged wholesale; a broader editorial rewrite is not an added release gate.

## 4. Final sign-off and release publication — complete

- [x] Obtain owner approval to publish 0.6.0 after the draft and post-merge
  qualification review.
- [x] Merge final release-document corrections in PR #4, verify its main checks
  and freeze `b7c82aa9d1ec4cfae4f5f254462e93d319f95e52` as the release source.
- [x] Confirm the tag was unused, both crate versions and package metadata agree
  on `0.6.0`, and the release-build tag validation passes.
- [x] Review the GitHub `pypi` environment and OIDC workflow; confirm actual
  publishing authorization through the successful upload job.
- [x] Create `v0.6.0` at the approved commit and publish the reviewed GitHub
  release. The tag points to the same source as the release workflow.
- [x] Pass all 21 qualification jobs on the tagged source before uploading.
  Preserve the release run and distribution hashes in the publication receipt.
- [x] Publish the intended 19 wheels and source distribution to PyPI. No tag
  movement, failed upload retry or replacement of qualified artifacts was needed.

## 5. Post-publication verification — package checks complete; docs deployment pending

- [x] Verify the GitHub release's tag/source and links to the release notes,
  upgrade guide and documentation.
- [x] Check official PyPI 0.6.0 metadata, `>=3.8,<3.13` constraints, filenames and
  all 20 distribution hashes against the successful release run's artifacts.
- [x] Install the published Mac arm64 wheel in a fresh CPython 3.12 environment;
  verify properties, immutable captures, connected components, a matrix and
  fresh-process save/reopen. The local development extension was not replaced.
- [x] Exercise the retained legacy v2 fixture's directed conversion and
  fresh-process archive reopen using the published wheel, preserving the input
  copy. The original independent 0.5.2 smoke remains separate evidence.
- [x] Prepare publication-status updates and link the final release run and
  receipt in the canonical documentation.
- [ ] Merge this documentation follow-up and verify its deployment. The tagged
  package is already published; this remaining item updates website wording.

## Follow-up roadmap — unchanged

The master inventory remains **228 checked / 40 open / 268 stable rows**, with
open-row allocation **22 shared / 6 primarily 0.6.1 / 1 later / 11 previously
deferred**. Shared rows have completed bounded 0.6.0 gates plus broader follow-up;
they are not 22 unfinished blockers. No roadmap row is checked off or newly
added by this publication checklist. Known defects in supported release paths
still block publication if discovered.

## Historical qualification evidence

Packaging candidate **c95e3a97dd078c6c362009625b180c82289be33c** passed
**1,972 native / 53 ignored**, **5,463 packaged Python / one skip / 347 API
examples**, alternate-entry **36**, and **all 21 required jobs / 19 wheels plus
source rebuild**. All 510 production files were byte-identical to d6959170;
docs URL/extras/classifier changes received fresh artifact checks.
[Artifact/platform receipt](notes/benchmarks/release-human-review-ci-qualification-2026-12-18.json),
[local/source/review evidence](notes/benchmarks/release-human-review-local-qualification-2026-12-18.json).

That review also executed the atlas's **40 cells** and three serial recovery
parent cases, and built the then-current **300 Markdown pages / 229 API
contracts**, with nine mirror/navigation cases. These are dated observations;
the later mobile-reference split and class-reference work have their own CI
checks and do not inherit those earlier page/test counts as current totals.

## Earlier qualification records

The [historical qualification log](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/releases/history/0.6.0-qualification-log.md)
retains earlier candidate-specific results. The current disposition above and the
human-review packet supersede those snapshots; earlier results do not qualify
later runtime changes.
