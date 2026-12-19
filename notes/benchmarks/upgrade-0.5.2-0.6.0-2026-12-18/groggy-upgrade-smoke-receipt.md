# Groggy 0.5.2 → 0.6.0 upgrade smoke-test receipt

**Result:** PASS for the tested Python v2 bundle → 0.6 archive workflow. This was run independently of the Groggy release CI on cloud Linux x86_64, CPython 3.12.16, in separate virtual environments. The original run was Dec 18, 2026 ET; this receipt includes output from a fresh-directory rerun later that evening. This is one smoke test, not a full migration certification.

## Verified wheel SHA-256 hashes

```text
ca9cd0811e4d9bdade952a71dec9e09b514dfb138828aa160e30723df62e54f8  groggy-0.5.2-cp312-cp312-manylinux_2_34_x86_64.whl
06062a79fea28d71bc39ce54630d3a2a66aafee642d9db42b918e1ec4adcb845  groggy-0.6.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
```

The first wheel is from [PyPI 0.5.2](https://pypi.org/pypi/groggy/0.5.2/json). The second is the [Linux CPython 3.12 wheel artifact](https://github.com/rollingstorms/groggy/actions/runs/50392203472/artifacts/17268193435) from [GitHub Actions run 50392203472](https://github.com/rollingstorms/groggy/actions/runs/50392203472), runtime commit `d69591703bf73a1a6c7646327b6d99b2fe439fd4`. The wheel digest matches the [checked-in CI qualification receipt](https://github.com/rollingstorms/groggy/blob/c0d2e5048b63645663dc1dfdbe24c8fc0b9631df/notes/benchmarks/shared-source-walk-ci-qualification-2026-12-18.json). Both SHA-256 values above were computed from the downloaded wheel bytes.

## Observations

- The installed PyPI 0.5.2 wheel did not expose `Graph.save_bundle()`. The fixture was created using `GraphTable(nodes=g.nodes.table(), edges=g.edges.table()).save_bundle(...)`, producing a v2 bundle.
- Both versions reopened the bundle and agreed on three named nodes, two edges with matching named endpoints, and integer, boolean, float and string values. This compares graph content rather than assuming original graph IDs survive table reconstruction. The 0.6 input copy stayed byte-identical. 0.6 wrote and reloaded a new archive.
- Both versions rebuilt the legacy bundle as undirected with default `to_graph()`. In 0.6, explicitly calling `to_graph(directed=True)` and reopening its archive in a fresh process preserved direction and weighted endpoints.
- The node filter selected Draft and Ship on both versions. A held selection reflected a later write under 0.5.2; under 0.6 it kept the original value while a fresh selection saw the write.
- Not tested: legacy native JSON, meta-node/retained-history migration from 0.5.2, other OS/Python builds, or arbitrary user datasets.

## Reproduce

Install the two named wheels in separate CPython 3.12 virtual environments, with their declared dependencies. In a fresh directory containing the attached, unchanged `groggy-upgrade-smoke.py`, set `OLD_PYTHON` and `NEW_PYTHON` to their Python executables, then run:

```bash
set -e
for mode in make-old read-old same-api publish; do
  "$OLD_PYTHON" groggy-upgrade-smoke.py "$mode"
done
for mode in read-new same-api publish; do
  "$NEW_PYTHON" groggy-upgrade-smoke.py "$mode"
done
diff -qr fixture/old.bundle fixture/old-for-06-checked.bundle
"$NEW_PYTHON" - <<'PY'
from pathlib import Path
from groggy import GraphTable
g = GraphTable.load_bundle("fixture/old-for-06-checked.bundle").to_graph(directed=True)
assert g.is_directed
g.save_archive(Path("fixture/converted-directed.gga"))
PY
"$NEW_PYTHON" - <<'PY'
from pathlib import Path
from groggy import Graph
g = Graph.load_archive(Path("fixture/converted-directed.gga"))
assert g.is_directed and len(g.nodes) == 3 and len(g.edges) == 2
edges = [
    (g.get_node_attr(a, "name"), g.get_node_attr(b, "name"), g.get_edge_attr(i, "weight"))
    for i, (a, b) in enumerate(g.edge_endpoints(j) for j in range(2))
]
assert edges == [("Draft", "Review", 1.25), ("Review", "Ship", 2.5)], edges
PY
```

## Fresh-directory rerun output

```text
Python 3.12.16
Linux x86_64
ca9cd0811e4d9bdade952a71dec9e09b514dfb138828aa160e30723df62e54f8  groggy-0.5.2-cp312-cp312-manylinux_2_34_x86_64.whl
06062a79fea28d71bc39ce54630d3a2a66aafee642d9db42b918e1ec4adcb845  groggy-0.6.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
VERSION 0.5.2
Graph.save_bundle exists: False
VERSION 0.5.2
{"nodes": [["Draft", 2, true], ["Review", 3, false], ["Ship", 5, true]], "edges": [["Draft", "Review", "depends", 1.25], ["Review", "Ship", "approves", 2.5]]}
Restored directed: False
VERSION 0.5.2
Filter names: ['Draft', 'Ship']
VERSION 0.5.2
initial None
after add None
before [1]
held [2] fresh [2]
VERSION 0.6.0
{"nodes": [["Draft", 2, true], ["Review", 3, false], ["Ship", 5, true]], "edges": [["Draft", "Review", "depends", 1.25], ["Review", "Ship", "approves", 2.5]]}
Restored directed: False
{"nodes": [["Draft", 2, true], ["Review", 3, false], ["Ship", 5, true]], "edges": [["Draft", "Review", "depends", 1.25], ["Review", "Ship", "approves", 2.5]]}
VERSION 0.6.0
Filter names: ['Draft', 'Ship']
VERSION 0.6.0
initial 0
after add 1
before [1]
held [1] fresh [2]
Directed conversion and fresh-process reopen passed: [('Draft', 'Review', 1.25), ('Review', 'Ship', 2.5)]
Original and 0.6 input copy are byte-identical.
```
