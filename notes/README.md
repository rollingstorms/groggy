# Project notes

User documentation and API contracts live in [docs](../docs/index.md). This folder
contains planning decisions, development records and supporting release evidence.

## Current work

- [0.6.0 status](../RELEASE_STATUS.md) and [human-review packet](planning/release-060-human-review-2026-12-18.md).
- [Flat checklist](planning/graph-engine-flat-checklist.md) — the stable implementation inventory.
- [Release split](planning/release-split-2026-12-15.md) — 0.6.0 gates and follow-up scope.
- [Planning index](planning/README.md) — roadmap, decisions and workbook answers.
- [Benchmark evidence](benchmarks/README.md) and [maintained benchmark suite](../benches/README.md).
- [Release index](releases/README.md) — current notes and historical releases.

## Supporting material

[Architecture](architecture/), [development](development/), [testing](testing/),
[documentation maintenance](documentation/) and [maintenance scripts](scripts/)
remain in their existing folders. These records can describe earlier behavior;
the current API contracts and release scope take precedence.

## Historical records

Completed dated planning reports and raw benchmark receipts are grouped by month
under their respective `history/` folders. Generated repository scans are kept
in [generated inventories](history/generated-inventories/). They are snapshots,
not a current API reference or work queue.

The [relocation map](history/relocated-paths.json) maps old repository paths to
their current locations. Frozen evidence files retain their original bytes,
including capture-time paths; resolve those paths through the map or the recorded
Git revision. New runs should use a dated subfolder rather than add loose files.
