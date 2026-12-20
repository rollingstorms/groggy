# Graph engine roadmap

Groggy is an existing Rust graph engine with a Python interface. The goal is a
coherent system for graph storage, immutable analysis, temporal history and
numerical computation. This is an orientation to that goal, not a replacement
checklist or a new definition of completion.

The [flat checklist](graph-engine-flat-checklist.md) retains all implementation
items and their exact states. The [release split](release-split-2026-12-15.md)
allocates remaining work. The [human-review packet](release-060-human-review-2026-12-18.md)
records the qualified 0.6.0 candidate. Removing obsolete notes does not retire
features, settle open questions or complete any checklist row.

## Graph model and coordinated changes

Preserve the established graph model, stable entity identity, columnar properties,
directed and undirected topology, parallel edges and self-loops. An empty graph
is a supported construction state; one node is the smallest meaningful graph.
Keep allocation, active membership and retained history distinct.

Supported mutations must validate before publication, reject atomically and share
native coordination across direct, bulk, table and execution entry points.
Remaining conformance, liveness, adjacency and coordinator work is tracked in
items 1–9 and AR1–AR3/AR5; supported-path defects still block release.

## State, time and retention

Accepted changes produce deltas. A commit is an explicit checkpoint, rather than
a requirement to make ordinary accepted writes visible. Effective timestamps
can be supplied per change; recorded-time cutoffs are explicit read inputs.
Immutable views retain their selected state after later edits.

Preserve reconstructed temporal reads, explicit restoration modes, branch/merge
policies, property history, pruning and recoverable retention. Entity restoration
requires an explicit retained target. Group revisions create new immutable
references. Accepted details and unresolved questions remain in the workbook
records and method contracts; items 10–18 and 26–27 retain their full scope.

## Queries, tables and retrieval

Graph, table and matrix representations must preserve source identity and declared
ownership. Table operations and graph selections must agree on values, topology
and explicit writeback. Indexes are transient immutable read objects built and
rebuilt explicitly.

Complete the remaining query/expression consolidation without changing working
APIs. Lexical, vector and hybrid retrieval remain on the full roadmap with their
existing deferrals; they are not silently added to 0.6.1. See items 19–27 and AR7.7.

## Algorithms and numerical computing

Maintain correct graph algorithms and the unified array, vector and matrix
libraries, including supported dense/sparse operations, decompositions and
automatic differentiation. Numerical domain and ownership limits remain explicit;
a NumPy-like convenience does not imply full NumPy compatibility.

The completed numerical work remains completed. Remaining algorithm certification,
independent comparisons, allocation/throughput work and module consolidation stay
under items 28–29, 31–32 and AR7. New algorithms and broader capabilities follow
the release allocation, rather than becoming unbounded hardening prerequisites.

## Composable execution and architecture

Keep algorithms and data structures in Rust, FFI focused on translation and
ownership, and Python focused on a consistent user-facing API. Continue reducing
duplicated execution and numerical paths behind those interfaces.

Supported builders and pipelines must preserve captured state, child scopes,
checked mutation, cancellation and one atomic acceptance. Compatible alternate
route parity and consolidation remain distinct from new custom/streaming
execution capabilities. Machine-code JIT remains deferred. See item 30 and
AR4–AR7, especially AR7.8 and AR7.11.

## Persistence, scale and release quality

Distinguish active exports, retained portable archives and recoverable durable
storage. Keep format versions, recovery validation, single-writer ownership and
explicit storage checkpoint/reclamation boundaries clear. Automatic checkpoint
schedules, general recovery-time bounds and multi-client service deployment are
not current release promises.

Use maintained benchmark fixtures, independent references and recovery/failure
checks to guide improvements. Broader scale certification, performance budgets,
observability and operational work remain under items 31–34 and AR6–AR7.

## Current release direction

0.6.0 delivers the qualified implemented core after human review. 0.6.1 targets
compatible hardening, broader coverage, performance and internal consolidation.
Larger new capabilities and previously unscheduled deferrals retain their separate
allocation. All 268 checklist IDs and completion states remain authoritative;
there is no second chronological progress ledger to reconcile.
