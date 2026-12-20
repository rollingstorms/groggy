# Current release evidence

Use the [maintained benchmark suite](../../benches/README.md) for benchmark
programs and scoped performance results. This folder retains only the evidence
supporting the current 0.6.0 review:

- [Local/source qualification](release-human-review-local-qualification-2026-12-18.json).
- [CI/platform qualification](release-human-review-ci-qualification-2026-12-18.json).
- [Primary wheel](release-human-review-wheel-qualification-2026-12-18.json) and [alternate-entry wheel](release-human-review-alternate-wheel-qualification-2026-12-18.json).
- [Supplied 0.5.2 bundle-upgrade receipt](upgrade-0.5.2-0.6.0-2026-12-18/groggy-upgrade-smoke-receipt.md), its original script and provenance.

The [human-review packet](../planning/release-060-human-review-2026-12-18.md)
explains the scope and limitations. Frozen receipts are unchanged; embedded paths
refer to the captured source revision, not necessarily the current checkout.
Older receipts and development measurements remain in Git history. Maintained
benchmark result sets remain in `benches/results/`. Executable test fixtures live
in `tests/data/`, rather than depending on a historical notes archive.
