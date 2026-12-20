# Groggy 0.6.0 release qualification

## Current disposition: qualified on main; publication pending

The merged candidate is **5764a2f310bb53d9049f96bda2917886016424a4**.
[Release qualification](https://github.com/rollingstorms/groggy/actions/runs/50631267506)
passes all **21 required jobs: native gates, 19 wheels and source rebuild**.
[Documentation build and deployment](https://github.com/rollingstorms/groggy/actions/runs/50631267530)
also pass. The macOS Intel / CPython 3.11 job initially failed during checkout
because the runner could not resolve `github.com`; rerunning that failed job on
the same commit succeeded. No code change or rollback was needed.

This checklist records the verified merged candidate, not a published package.
At this update, **no `v0.6.0` tag or GitHub release exists**; the latest GitHub
release is `v0.5.2`. Main-push qualification correctly skipped package publication.
Later commits need their own applicable checks, and the release workflow must
qualify the exact tagged commit before uploading its newly built artifacts.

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

## 2. Artifact and platform qualification — complete for the merged candidate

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

## 3. Review, merges and public documentation — complete for the merged candidate

- [x] Merge [PR #1](https://github.com/rollingstorms/groggy/pull/1): core release
  work, reviewed at merge `1b0bb3eb`; post-merge qualification and docs passed.
- [x] Merge [PR #2](https://github.com/rollingstorms/groggy/pull/2): mobile API
  reference at merge `e022ebd1`; post-merge qualification and docs passed.
- [x] Merge [PR #3](https://github.com/rollingstorms/groggy/pull/3): current API
  availability tables, algorithm examples and release wording at `5764a2f3`;
  post-merge qualification and docs passed, including the checkout retry above.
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

## 4. Final sign-off and release publication — pending

These are the remaining release actions, in order. Merging the PRs did not
publish the package.

- [ ] Confirm owner approval to publish 0.6.0 after reviewing the release notes,
  migration boundaries, supported matrix and current deployed documentation.
- [ ] Merge any final release-document corrections and verify their checks.
  Freeze and record the exact main commit selected for the tag; if it differs
  from the candidate above, review the difference and its qualification evidence.
- [ ] Check that `v0.6.0` remains unused and that both crate versions, Python
  runtime/package metadata and the intended release tag agree at `0.6.0`.
  Existing artifact checks enforce this again on the release build.
- [ ] Review the GitHub `pypi` environment and PyPI publishing authorization for
  this repository/workflow. Successful builds and skipped publish jobs do not
  demonstrate successful upload authorization.
- [ ] Create `v0.6.0` at the approved frozen commit and prepare the GitHub release
  using the reviewed notes and migration links.
- [ ] Publish the GitHub release to trigger the release-event workflow. A tag
  alone, a main push or a manual qualification run does not upload packages.
- [ ] Require all 21 qualification jobs to pass on the exact tagged source.
  Retain that run's receipts and artifact hashes; use its artifacts rather than
  earlier manual-run or main-push wheels.
- [ ] Confirm the dependent PyPI upload job succeeds and the intended 19 wheels
  and source distribution are available for 0.6.0. If upload fails, inspect its
  actual state before retrying; do not move the tag to conceal a source change.

## 5. Post-publication verification — pending

- [ ] Verify the GitHub release points to the approved tag/commit and links to
  the correct notes, upgrade guide and documentation.
- [ ] Check official PyPI 0.6.0 metadata, Python constraints and distribution
  hashes against the successful release run's artifacts.
- [ ] Install the published package in a fresh external or CI environment and
  run a small graph/property/algorithm example plus save/reopen. Keep local
  development on the in-tree build; do not replace its installed extension.
- [ ] Exercise the documented 0.5.2 v2 bundle conversion/reopen path against the
  published package, retaining the existing migration limitations.
- [ ] Update release status and notes from publication-pending to published,
  link the final release run/receipts, and verify documentation deployment.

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
