# Release and benchmark evidence

The [maintained benchmark suite](../../benches/README.md) is the starting point
for running benchmarks and reading scoped performance results. This folder holds
qualification receipts and historical development measurements.

## Current 0.6.0 review evidence

- [Local/source qualification](release-human-review-local-qualification-2026-12-18.json).
- [Required CI and platform qualification](release-human-review-ci-qualification-2026-12-18.json).
- [Primary wheel](release-human-review-wheel-qualification-2026-12-18.json) and [alternate packaging wheel](release-human-review-alternate-wheel-qualification-2026-12-18.json).
- [Supplied 0.5.2 bundle upgrade evidence](upgrade-0.5.2-0.6.0-2026-12-18/groggy-upgrade-smoke-receipt.md).
- [Human-review packet](../planning/release-060-human-review-2026-12-18.md) explains qualification scope and limitations.

## Historical measurements

[October](history/2026-10/), [November](history/2026-11/) and
[December](history/2026-12/) retain the original raw records. Frozen JSON receipts
are byte-for-byte unchanged. They qualify their recorded candidate, workload and
platform, not every later version. Original repository paths inside those files
can be resolved with the [relocation map](../history/relocated-paths.json) or at
their captured Git revision.

Place new development measurements in `history/YYYY-MM/` or a named dated run
folder. Keep only the current review receipts at the top level. Maintained
benchmark programs and their published result sets belong in `benches/`.
