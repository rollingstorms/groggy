# Qualifying the embedded 0.6.0 release

## Shared archive dependency collection — 2026-12-18

[Exact-source collector qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/shared-source-walk-2026-12-18.md)
at d6959170 passes native/Python/docs, all 21 required platform jobs / 19 wheels
and source rebuild; downloaded source matches 510 production files. The same four
finite supported-path contracts apply, without broader scale certification.

## Streamed source identity — 2026-12-18

[Current source/measurement boundaries](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/source-identity-streaming-2026-12-18.md)
record ba425a26's identity-buffer removal and exact legacy-byte oracle. Full native
CI, local packaged/docs and all 21 required platform jobs / 19 wheels pass;
downloaded source matches all 510 production files. A single Python-setup stall
was retried successfully. The same finite supported-path contracts apply. Earlier source-specific
qualification below remains historical; no new release gate is added.

The [2026-12-18 frozen-source qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/frozen-source-typed-values-2026-12-18.md)
requalifies the same four finite gates at b6742b0f, including old archive/journal
fixtures, bidirectional readers and malformed source controls. The existing native
job also executes the tiny retained-workload/runner conformance cases and uploads
their observations. Larger timing runs remain separately scoped, without CI
performance thresholds or an additional release gate.

This runbook qualifies the bounded scope in [the release notes](../../RELEASE_NOTES_0.6.0.md).
The [current release checklist](../../RELEASE_STATUS.md) separates completed
qualification from pending sign-off, publication and post-publication verification. The [owner-approved release split](../../notes/planning/release-split-2026-12-15.md)
defines four finite gates rather than requiring every broad original-vision row:
supported reads; mutation/execution/ownership; storage/workflow; final docs/artifacts.
The [read inventory](../../notes/planning/release-read-inventory-2026-12-16.md) and
[mutation inventory](../../notes/planning/release-mutation-inventory-2026-12-16.md)
map supported routes to their contracts and conformance evidence. Known incorrect
supported behavior remains a blocker regardless of a parent's follow-up target.
Commands build and inspect artifacts without installing a
Groggy wheel. Publishing is a separate release action.

Latest [exact-source qualification and execution bounds](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-validation-memory-2026-12-17.md)
use the standard full native suite in CI plus local Mac core/archive/recovery,
packaged Python and documentation checks. An interrupted local full sweep is
explicitly excluded from successful full-suite claims. Qualification may span
recorded environments; each result retains its source and platform boundary.

The subsequent [typed archive payload qualification](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-12/archive-typed-values-2026-12-17.md)
retains the same source/platform bounds and additionally checks old/new archive
readers, valid map reordering and invalid unselected values. No storage-version
or performance-budget change is implied.

## Artifact gates

Use a clean checkout of the intended commit. Python, Rust, Maturin 1.9.0 and the
existing test dependencies must be available. Qualification pins Rust 1.96.1
(the locally verified compiler) rather than following new stable lint changes. Select the Python interpreter
explicitly; the current PyO3 dependency is not qualified for Python 3.13 or later.
Both package entry points declare `>=3.8,<3.13`, matching that build limit.

```sh
export GROGGY_PYTHON=/absolute/path/to/venv/bin/python
export GROGGY_RELEASE_OUT=/absolute/path/to/empty/release-output
export CARGO_TARGET_DIR="$PWD/python-groggy/target"
export CARGO_INCREMENTAL=0
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=0
export PYO3_PYTHON="$GROGGY_PYTHON"
```

Cargo lockfiles are currently ignored for library development. Resolve them once
for a fresh checkout, then retain those exact files through qualification. The
source distribution must contain both resolved lockfiles. Offline commands below
require cached dependencies; initial resolution needs network access when the
cache is empty. This is a locked qualification build, not a bit-for-bit build
reproducibility claim across fresh dependency resolutions.

```sh
cargo generate-lockfile
cargo generate-lockfile --manifest-path python-groggy/Cargo.toml
maturin build --release --offline --locked --interpreter "$GROGGY_PYTHON" --out "$GROGGY_RELEASE_OUT/root"
"$GROGGY_PYTHON" notes/scripts/verify_release_wheel.py "$GROGGY_RELEASE_OUT/root" --tests maintained --report "$GROGGY_RELEASE_OUT/root.json"
maturin sdist --out "$GROGGY_RELEASE_OUT/source"
"$GROGGY_PYTHON" notes/scripts/verify_release_sdist.py "$GROGGY_RELEASE_OUT/source" --offline --out "$GROGGY_RELEASE_OUT/rebuilt" --report "$GROGGY_RELEASE_OUT/source.json"
```

Also build from `python-groggy/` using the same interpreter and absolute target
directory, with a fresh output directory, then run the wheel verifier on that
directory. This checks the alternate packaging entry point. The source verifier
extracts to a temporary directory, refuses escaping/link members, requires both
lockfiles, builds with `--locked`, and runs the same isolated wheel smoke.

The wheel gate rejects Finder .DS_Store payloads and verifies metadata/runtime/native version agreement, all declared
exports, typing assets, immutable/f64/numerical smoke and the complete
[archive/journal application workflow](core-release-workflow.md). `--tests
maintained` additionally runs the maintained Python suite and curated executable
docs against the extracted artifact. `--tests ownership` runs the smaller
workflow/foreign-finalization suite. Only the test phase enables site-packages
for test dependencies; isolated smoke runs with `-I -S`. Neither installs a wheel.

Receipts are written only after success and include wheel SHA256 values. Existing
report paths reject to avoid retaining a stale success receipt. `--release-tag
v0.6.0` additionally requires the tag and both crate versions to agree.

## Native and performance gates

```sh
cargo test --offline --locked
cargo test --offline --locked --lib killed_checkpoint_process -- --ignored --test-threads=1
cargo clippy --offline --locked --all-targets -- -D warnings
git diff --check
```

The explicit serial checkpoint-process suite is a Unix process-recovery check;
it supplements ordinary tests rather than certifying arbitrary filesystem or
power-loss behavior. Preserve documented platform boundaries.

Reuse `benches/core_workflow_scale.rs`. Build with `cargo bench --offline --locked
--bench core_workflow_scale --no-run`; run the emitted executable in three fresh
processes each with arguments `1000` and `100000`, after builds/tests stop. On
macOS, `/usr/bin/time -l` provides process CPU/RSS in addition to the fixture's
per-operation times. Retain all raw samples and report medians and RSS ranges.
The [ownership receipt](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/python-owner-lifetime-2026-11-14.md)
records the earlier baseline and matched Python-access comparison. The
[current storage/workflow exit](../../notes/planning/release-storage-inventory-2026-12-16.md)
records the latest 1k/10k/100k rerun. These bounded measurements are evidence,
not a universal performance threshold.

## CI and publication boundary

[The artifact workflow](../../.github/workflows/publish.yml) can be run manually
to qualify without publishing. It builds and exercises wheels for CPython
3.8–3.12 on Linux x86_64, Windows x86_64 and macOS Intel, and 3.9–3.12 on macOS
arm64. There is no native CPython 3.8 macOS arm64 wheel target. PyPy and newer
CPython releases have no qualification claim here. The runner labels follow
[GitHub's runner inventory](https://github.com/actions/runner-images); interpreter
selection follows [Maturin's action](https://github.com/PyO3/maturin-action).

Each wheel must pass the workflow and ownership gate before upload. Linux 3.12
also runs the full maintained Python/docs gate. Native tests, serial checkpoint
recovery, strict Clippy and rebuilding an extracted source distribution must all
pass before publishing can start. Wheel receipts upload separately from package
artifacts; only qualified wheels and the source distribution reach PyPI.

The publish job runs only for a published tag release, requires all qualification
jobs and retains the existing PyPI environment boundary. This configuration is
not evidence of a successful CI run. Review the actual matrix results, artifact
hashes, supported scope and migration notes before creating/publishing the release.


## Preserve manual CI evidence

After manual artifact qualification completes, download the same run's metadata,
completed log and `qualification-*` receipts. Use
`notes/scripts/summarize_release_ci.py` to compare them with the pinned local
receipt; it verifies the exact matrix, skipped publication, source equivalence,
tracked manifests, artifact version/scope/hashes and native test evidence. It
performs no dispatch or publication and refuses an existing output path. See
[the evidence procedure](https://github.com/rollingstorms/groggy/blob/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes/planning/history/2026-11/release-ci-evidence-2026-11-27.md).
Lockfiles are regenerated by CI; matching tracked manifests does not establish
matching dependency locks or bit-for-bit binary identity.
