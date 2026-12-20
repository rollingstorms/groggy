# 17.2 — Evidence correction and withdrawal finite exit

Implementation source: **6b6feb5b**, unchanged from the 17.1 qualified runtime.
This exit verifies existing typed reference/property deltas; it adds no lifecycle
abstraction, implicit ontology or new storage format. **17.2 complete** within the finite explicit-change model below. Fixture commit
**86ec398a**; all production code remains identical to 6b6feb5b.

## Existing row and accepted model

17.2 requires corrections/invalidation to be recorded historically without erasing
retained evidence, and defines their recovery/pruning behavior. The owner's model
uses changes to the meta-node's properties separately from changes to a subnode's
properties. Meta membership/source revisions receive new immutable references.
Explicit effective time, later accepted equal-time writes and optional explicit
recorded cutoffs retain their existing meaning. No permanent audit pins, automatic
expiry or mandatory grace period are added.

## Finite exit inventory

| Requirement | Existing implementation and added qualification |
| --- | --- |
| Correct content and supporting source explicitly | Retain the replacement qualified source, then publish one GraphWriter node-attribute batch for content and typed contains_subgraph. The episode identity stays unchanged; its old source revision and content stay historical. Retention is a separately accepted metadata step, not part of that setter transaction. |
| Withdraw support without erasing content | Publish an explicit caller-owned validity property such as valid=false. This example policy does not deactivate/delete the episode or source fact, cascade to other evidence, or impose a reserved field. |
| Repeated evidence and precise source versions | Two episodes support the same stable fact. Correcting one replaces only its exact source pin; the independent episode still supports the older source. Fact lookups retain exact revision coordinates. |
| Effective and recorded reconstruction | Before/after effective reads distinguish correction and withdrawal boundaries. Backdated same-time late correction wins in fresh reads; old captures and explicit earlier recorded cutoffs retain prior content/source/validity. |
| Atomic mutation rejection | Unknown group references and invalid installed schema reject the whole multi-property batch, preserving content, validity, head, pending state and journal bytes. No individual field leaks through. |
| Persistence and incomplete writes | Native archive, Python owned restore, durable reopen, checkpoint and backup preserve original/corrected/withdrawn states and raw bytes. An incomplete trailing correction frame restores the preceding complete property batch. Explicitly retained but unused replacement sources remain eligible for explicit purge. |
| Explicit reclamation and readable pins | Purge preserves revisions used by retained property history/shared branches. Pruning an unshared correction branch permits its new source to be reclaimed, preserving the main branch's original source and content. Already returned immutable reads remain readable after purge/owner closure. |

Native evidence: `tests/evidence_lifecycle.rs`. Python evidence:
`tests/test_evidence_lifecycle.py` (automatic, manual compatibility and durable
owners; nine cases). Shared acceptance/failure machinery is unchanged; its append
rollback/indeterminate/forged-source qualification is recorded in the
[17.1 exit](atomic-evidence-exit-2026-12-09.md).

[Public executable workflow](../../../../docs/api/evidence-lifecycle.md).

## Contract boundaries

- The library does not infer which episodes are valid. Select an effective/
  recorded view and apply the application's explicit validity predicate before
  building a group index. An unfiltered index intentionally includes all selected
  typed references, including withdrawn support.
- Source-fact edits and episode edits occur in their respective owners. Correcting
  evidence does not silently mutate source facts, other episodes or confidence.
- Ordinary typed setters remain flexible. Source-qualified identity queries reject
  opaque legacy sources; they never guess that a newly referenced legacy group is
  qualified evidence.
- Retain-first/reference-switch-second can leave an unreferenced source after a
  rejected correction. Explicit purge handles that metadata. No combined atomic
  correction/import helper or automatic retry request ID is claimed.
- Existing explicit branch/purge policy applies. Retained history is not promised
  forever after an explicit destructive reclamation. Open immutable reads keep
  their own source payloads; no new retention pin policy is introduced.
- Application-specific withdrawal propagation, evidence weighting, extraction and
  external adapter semantics are outside this core row, not implied new tasks.

## Qualification

Fresh full native gate: **1,861 passes** including ten doctests / **53 ignored**,
strict all-target Clippy and root formatting. The earlier 6b6feb5b serial process-
kill recovery gate is reused with all production files unchanged. Fresh unpacked
wheel gate: **5,257 maintained Python passes / one skipped / 52 established
warnings**, **339 executable API examples**, **nine focused lifecycle cases**.
Python 3.8 grammar and scoped Black/isort pass.

All **506 production files** match both fixture commit 86ec398a and runtime
6b6feb5b; all **63 packaged Python files** match the exact previously built wheel.
[Local receipt](../../../benchmarks/history/2026-12/evidence-lifecycle-local-qualification-2026-12-09.json),
[wheel receipt](../../../benchmarks/history/2026-12/evidence-lifecycle-wheel-qualification-2026-12-09.json).
The [platform run](https://github.com/rollingstorms/groggy/actions/runs/48329212521)
targets production-equivalent 6b6feb5b; its native/maintained tests predate the nine
new lifecycle fixtures/example. These local cases are not claimed as CI results.
No publication. Master: **223 checked / 45 open; 34 release-scope / 11 deferred**.
