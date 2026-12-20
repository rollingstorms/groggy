# Groggy 0.6.0 release qualification

## Ready for human review — 2026-12-18

Steps **1–3 are complete**: both documentation drafts are resolved, the finite
0.6.0 release review is recorded, and the identified metadata/documentation
contradictions are corrected. No known blocker remains in the reviewed supported
paths. [Human-review packet](notes/planning/release-060-human-review-2026-12-18.md).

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
**Stopped before merge, tag, site deployment, package upload or publication.**
Human review is next; final publication must build the reviewed merged/tagged head.

## Earlier qualification records

The [historical qualification log](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/releases/history/0.6.0-qualification-log.md)
retains earlier candidate-specific results. The current disposition above and the
human-review packet supersede those snapshots; earlier results do not qualify
later runtime changes.
