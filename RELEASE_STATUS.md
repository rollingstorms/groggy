# Groggy 0.6.0 release qualification

## Merged into main; publication pending

[PR #1](https://github.com/rollingstorms/groggy/pull/1) was merged at
**1b0bb3ebdc8714275bb1be1918ec7ed65254827c**. Its tree matches the reviewed PR
head. The post-merge [release qualification](https://github.com/rollingstorms/groggy/actions/runs/50573317593)
passes all 21 native/wheel/source jobs, and the [documentation build and deployment](https://github.com/rollingstorms/groggy/actions/runs/50573317516)
passes. Package publication was skipped on the main-push event.

The [human-review packet](notes/planning/release-060-human-review-2026-12-18.md)
retains the pre-merge review and its evidence boundaries. The following receipts
qualify their recorded sources; final publication must build the exact tagged
commit after its own gates pass.

Fresh packaging candidate **c95e3a97dd078c6c362009625b180c82289be33c** passes **1,972 native / 53 ignored**,
**5,463 packaged Python / one skip / 347 API examples**, alternate-entry **36**,
and **all 21 required jobs / 19 wheels plus source rebuild**. All 510 production
files remain byte-identical to d6959170; docs URL/extras/classifier changes are
covered by fresh artifact checks. [Artifact/platform receipt](notes/benchmarks/release-human-review-ci-qualification-2026-12-18.json),
[local/source/review evidence](notes/benchmarks/release-human-review-local-qualification-2026-12-18.json).

Current atlas: **40 cells pass**. Serial checkpoint/merge/tracked-restore recovery:
**three parent cases pass**. Site: **300 Markdown pages / 229 API contracts**,
strict build and nine link/navigation cases pass. The supplied Linux 0.5.2 bundle
smoke script/receipt are preserved; hash provenance and the narrower local v2
fixture check are separate from general legacy JSON/meta/history guarantees.

Inventory remains **228 checked / 40 open / 268 stable rows**, allocation
**22 / 6 / 1 / 11**. Earlier source/manifest-specific receipts remain historical.
**Main is merged and the documentation is deployed. Tagging and package
publication remain separate release actions.**

## Earlier qualification records

The [historical qualification log](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/releases/history/0.6.0-qualification-log.md)
retains earlier candidate-specific results. The current disposition above and the
human-review packet supersede those snapshots; earlier results do not qualify
later runtime changes.
