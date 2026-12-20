# Working child topology — 2026-12-03

Current performance follow-up: [append-only geometry](append-geometry-2026-12-03.md) improves the baseline recorded below. Working-child platform qualification is complete at `382b7b74`; the later optimization has separate local evidence and a verified successful matrix.
The [provisional removal follow-up](provisional-removal-2026-12-03.md) extends the historical boundary recorded below.

Completed native child-frame component of existing 09.4b.2 / 30.1 / AR7.8, with
performance evidence under 32.3. No stable checklist row is added. Broader
execution/frontend and provisional destructive mutation requirements remain open.

## Implemented owner contract

The settled scope/rollback decision now runs through the shared executor:

- A working child contains surviving original inputs and creations in its execution
  subtree. Sibling creations do not enter implicitly. An enclosing frame sees its
  descendants' creations; later explicit parent-authorized selections can adopt
  those provisional entities.
- Previously returned graph/table values keep their immutable read pins. A fresh
  capture reads the updated working state. Pass-through retains the prior source.
- Every selector validates before the foreach body begins. Required inputs are
  checked again immediately before each child starts. An earlier child's removal
  or endpoint edit that invalidates a later child's required selection rejects the
  whole atomic operation, including prior additions and output changes.
- Native creation, accepted-node/edge removal and accepted-edge rewiring compose
  through ordinary nested loops/foreach in memory and detached durable execution.
  They retain one checked publication, canonical cascades, schema/coordinate checks,
  explicit/default clocks, allocation rollback and journal recovery.
- Added endpoint positions remain batch-global. A child can use only its original
  authorized inputs or its subtree's creations. Numeric IDs still identify accepted
  entities. A sibling's provisional node is rejected rather than imported by ID.

## Architecture

`property_batch/frames.rs` holds transient invocation authority separately from
read snapshots and persistent entity identity. Creation ranges propagate to the
active frame and its ancestors; contiguous ranges coalesce. Ordinary root writes
allocate no per-entity ownership metadata. Completed child metadata is reclaimed,
so sibling invocation metadata does not accumulate with the result count.

`StepExecutor` installs/restores frame authority around each invocation. Nested
loops inherit it; foreach establishes a new child. The existing pending capture
kernel applies liveness to working membership without changing earlier views.
Output validation checks the child's authorized membership and the output's own
immutable source, rather than rebinding it to pre-loop or final topology.

Structural leaf kernels retain accepted root authority where required by canonical
cascade rescue; working children refresh selected reads. Topology containers
prepare their sealed body before choosing that refresh boundary. This correction
was required by the full compatibility suite: an indiscriminate refresh made an
edge disappear before an existing caller could rewire it away from a removed
endpoint. Original accepted edge authority permits the same explicit rescue within
a child. Later-child required-input invalidation still rejects before that child.

There is no new FFI business logic, public method signature, storage format or
persistent ownership system. Prepared effects discard frame metadata and use the
existing canonical mixed batch and publication coordinator.

## Explicit remaining boundaries

- Provisional entity removal and provisional-edge endpoint revision retain the
  existing accepted-target guards. Extending them must use canonical added refs
  and lifetime/history validation, not drop intermediate edits or guess clocks.
- Duplicate structural edits and property writes to entities removed in the same
  batch retain their canonical validation rules.
- Unported/custom containers remain unsupported. Native leaves and ordinary
  loops/foreach do not grant owner access to a detached worker.
- General frontend/IR coverage, custom/streaming execution and broader certification
  stay in the existing parent rows. No complete-executor or production scale claim.

## Verification

Implementation commits: `3bd83492` and cascade-rescue correction `382b7b74`.
The initial candidate is superseded; its cancelled matrix is not final evidence.

Focused checks include 28 pending-batch/frame unit tests, 201 Python compatibility
cases, worker proposals, schema/stale/cancellation rejection, and all five injected
journal failure phases for root and child samplers. Existing compatibility tests
that required child topology to reject are updated to the approved behavior;
malformed/unported and wrong-output rejection coverage remains.

New public Python cases exercise directed/undirected, sparse IDs, zero/repeated
loops, nested child creation, explicit ancestor adoption, parallel edges/self loops,
property refresh, accepted endpoint edits/cascade rescue, owner cascades, immutable
issued captures after removal/owner close, later-child invalidation, failed outputs,
and provisional-removal rejection. Memory and durable results are compared directly;
recovery and effective-time reads use explicit expected states.

Final local qualification and measured controls are recorded separately below.
[Platform run 47097183441](https://github.com/rollingstorms/groggy/actions/runs/47097183441)
passed all 21 qualification jobs, 19 wheels and source rebuilding at `382b7b74`;
[verified CI receipt](../../../benchmarks/history/2026-12/working-child-topology-ci-qualification-2026-12-03.json).
Maintained Python/docs ran on Linux 3.12; other wheels ran application/ownership
checks and source rebuilding ran smoke checks. Publication was skipped.
No release tag or package publication was made. Fixed inventory remains **218
checked / 50 open / 268 total**: **41 expanded-release rows and nine deferred**.

## Final local qualification

At exact source **382b7b74adbce9bc6c27082175b98667a7039a68**:
**1,743 Rust tests** (53 ignored), **4,105 packaged Python tests** (one skipped,
23 established warnings), **311 executable examples**, strict all-target Clippy,
formatting, Python 3.8 syntax, all **501 production files** compared to the source
archive, and all **62 packaged Python/stub files** compared byte-for-byte. One
serial SIGKILL checkpoint-recovery test passes separately. [Local receipt](../../../benchmarks/history/2026-12/working-child-topology-local-qualification-2026-12-03.json)
and [wheel receipt](../../../benchmarks/history/2026-12/working-child-topology-wheel-qualification-2026-12-03.json).

## Bounded performance controls

The [raw performance receipt](../../../benchmarks/history/2026-12/working-child-topology-performance-2026-12-03.json)
pins qualified unpacked wheels at `b895b4c7` and `382b7b74`, the helper, every sample
and all correctness checks. Six serial runs contain 24 cases / 120 timed samples,
after two warmups per case. No local qualification jobs overlapped measurement;
the machine is not otherwise load-isolated. Graph/journal setup is excluded;
public-call timing includes handles, marshalling, execution and acceptance/sync.

At 5,000 unchanged-topology input nodes:

| Call | Before | After |
| --- | ---: | ---: |
| Memory, readonly | 12.926 ms | 12.967 ms |
| Memory, property attachment | 24.878 ms | 24.830 ms |
| Durable, readonly | 25.062 ms | 25.207 ms |
| Durable, property attachment | 48.386 ms | 49.525 ms |

This supports bounded compatibility, not a universal no-regression or speed claim.
The new feature has no before timing because it previously rejected: adding one
node in each of 1,000 children (2,000 final nodes) measures **87.816 ms memory /
101.379 ms durable** without further property attachment, and **96.643 / 109.678 ms**
with attachment to all working child members. All original read pins and all final
owner values/counts are checked after timing.

Changing topology still rebuilds global prepared geometry. In this fixture,
100 → 1,000 input nodes grows creation-only memory time **1.775 → 87.816 ms**;
that is superlinear growth, not an established scalable mutation budget. It is the
already-recorded changing-topology/performance remainder under 32.3. Creation
ranges address authority/metadata, not this global reconstruction cost. No
allocator/RSS, billion-node, service-latency or production-scale guarantee follows.

The [subsequent append-only optimization](append-geometry-2026-12-03.md) now
implements this concrete follow-up within 32.3: append-only prepared geometry updates
for the same immutable source/root, retaining copy-on-write when earlier geometry
is held. Removals, rewires or source/root changes must still invalidate/revalidate;
invalid dirty targets must never enter a successful cache. Compare this same
creation fixture after that change before making a scalability claim.
