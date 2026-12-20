"""Retained history on durable workers uses accepted lineage and pending membership."""

import pytest

from groggy import DurableGraph, Graph, GraphBatch, Pipeline
from groggy.builder import step_pipeline


def step(kind, **params):
    return {"id": kind, "params": params}


def pipeline(steps):
    return Pipeline([step_pipeline("retained history", steps, atomic=True)])


def fixture(path, directed=False):
    graph = Graph(directed=directed)
    batch = GraphBatch(effective_at=0)
    for score in [1, 2, 3]:
        batch.add_node(score=score)
    graph.writer().apply_batch(batch)
    first = graph.current_state_id
    batch = GraphBatch(effective_at=0)
    for a, b in [(0, 1), (1, 2), (2, 2)]:
        batch.add_edge(a, b)
    graph.writer().apply_batch(batch)
    previous = graph.current_state_id
    graph.writer().set_node_attr(0, "score", 5, effective_at=0)
    return DurableGraph.create_from_graph(path, graph), first, previous


def query(case, first, previous, head):
    if case in ["count", "sum", "avg", "min", "max", "first", "last"]:
        return step(
            "temporal.window_aggregate",
            attr="score",
            function=case,
            start=first,
            end=head,
            output="history",
        )
    if case in ["existed_at", "created_after", "created_before"]:
        return step(
            "temporal.filter",
            predicate=case,
            commit=0 if case == "created_after" else first,
            output="history",
        )
    if case == "modified_in_range":
        return step(
            "temporal.filter",
            predicate=case,
            start=previous + 1,
            end=head,
            output="history",
        )
    if case.startswith("changed_"):
        return step(
            "temporal.mark_changed_nodes",
            change_type=case[8:],
            start=first,
            end=head,
            output="history",
        )
    return step(
        "temporal.window",
        start=0 if case == "empty_root" else first,
        end=0 if case == "empty_root" else head,
        output="history",
    )


CASES = [
    ("count", [2, 1]),
    ("sum", [6.0, 3.0]),
    ("avg", [3.0, 3.0]),
    ("min", [1.0, 3.0]),
    ("max", [5.0, 3.0]),
    ("first", [1, 3]),
    ("last", [5, 3]),
    ("existed_at", [1, 1]),
    ("created_after", [1, 1]),
    ("created_before", [0, 0]),
    ("modified_in_range", [1, 0]),
    ("changed_created", [1, 1]),
    ("changed_deleted", [0, 0]),
    ("changed_modified", [1, 1]),
    ("changed_any", [1, 1]),
    ("window", [1, 1]),
    ("empty_root", [0, 0]),
]


@pytest.mark.parametrize("case,expected", CASES)
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("frame", ["flat", "loop", "foreach"])
def test_history_queries_use_accepted_values_with_surviving_pending_selection(
    tmp_path, case, expected, directed, frame
):
    path = tmp_path / "queries.journal"
    store, first, previous = fixture(path, directed)
    head = store.current_state_id
    retained = store.read_view()
    body = [
        query(case, first, previous, head),
        step("core.attach_node_attr", source="history", attr="answer", effective_at=20),
    ]
    if frame == "loop":
        body = [step("iter.loop", iterations=2, body=body)]
    elif frame == "foreach":
        body = [
            step("sample.iterate_nodes", target="seeds"),
            step("sample.for_each", source="seeds", target="mapped", body=body),
        ]
    result = pipeline(
        [
            step("graph.set_edge_endpoints", revisions=[[0, 0, 2]], effective_at=10),
            step("graph.remove_nodes", ids=[1], effective_at=10),
            step("core.init_nodes", target="prefix", value=99),
            step(
                "core.attach_node_attr", source="prefix", attr="score", effective_at=10
            ),
            *body,
        ]
    ).run_durable(store)
    assert result.node_ids == [0, 2]
    assert result.edge_ids == [0, 2]
    assert [result.node_attr(n, "answer") for n in [0, 2]] == expected
    assert [result.node_attr(n, "score") for n in [0, 2]] == [99, 99]
    assert result.edge_endpoints(0) == (0, 2)
    assert retained.edge_endpoints(0) == (0, 1)
    assert retained.node_attr(0, "score") == 5
    assert store.current_state_id == head + 1
    store.close()
    reopened = DurableGraph.open(path)
    assert [reopened.read_view().node_attr(n, "answer") for n in [0, 2]] == expected
    assert reopened.read_view_at(19).node_attr(0, "answer") is None
    assert reopened.read_view_at(20).node_attr(0, "answer") == expected[0]
    reopened.close()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("selected", [[0, 2], [2], []])
def test_snapshot_diffs_cover_full_owner_and_preserve_exact_snapshot_values(
    tmp_path, reverse, selected
):
    path = tmp_path / "diff.journal"
    store, first, _ = fixture(path, True)
    head = store.current_state_id
    before, after = (head, first) if reverse else (first, head)
    result, profile = pipeline(
        [
            step("temporal.snapshot_at", state_id=before, output="before"),
            step("temporal.snapshot_at", state_id=after, output="after"),
            step(
                "temporal.diff_nodes",
                before="before",
                after="after",
                output_prefix="diff",
            ),
            step(
                "temporal.diff_edges",
                before="before",
                after="after",
                output_prefix="diff",
            ),
            step(
                "core.reduce_scalar",
                source="diff_nodes_modified",
                op="sum",
                target="count",
            ),
            step("core.init_nodes", value=0, target="reference"),
            step(
                "core.broadcast_scalar",
                scalar="count",
                reference="reference",
                target="count_rows",
            ),
            step(
                "core.attach_node_attr",
                source="count_rows",
                attr="modified_count",
                effective_at=20,
            ),
            step("graph.from_snapshot", source="after", output="saved"),
            step("graph.emit", source="saved", name="saved"),
        ]
    ).run_durable(store, store.read_view().select_nodes(selected), return_profile=True)
    # Full-owner diffs remain readable even through an empty invocation selection.
    assert [result.node_attr(n, "modified_count") for n in selected] == [1.0] * len(
        selected
    )
    assert result.node_ids == selected
    saved = profile["outputs"]["saved"]
    assert saved.node_ids == [0, 1, 2]
    assert saved.node_attr(0, "modified") is None
    assert saved.node_attr(0, "score") == (1 if reverse else 5)
    assert saved.edge_ids == ([] if reverse else [0, 1, 2])
    assert store.current_state_id == head + bool(selected)
    store.close()
    assert saved.node_attr(0, "score") == (1 if reverse else 5)


@pytest.mark.parametrize("case", ["sum", "existed_at", "changed_any", "window"])
@pytest.mark.parametrize("frame", ["flat", "loop", "foreach"])
def test_provisional_nodes_have_no_invented_history_and_fail_without_any_effect(
    tmp_path, case, frame
):
    path = tmp_path / "provisional.journal"
    store, first, previous = fixture(path)
    head = store.current_state_id
    body = [query(case, first, previous, head)]
    if frame == "loop":
        body = [step("iter.loop", iterations=2, body=body)]
    elif frame == "foreach":
        body = [
            step("sample.iterate_nodes", target="seeds"),
            step("sample.for_each", source="seeds", target="mapped", body=body),
        ]
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="unknown to the owner/retained lineage"):
        pipeline([step("graph.add_nodes", count=1, output="new"), *body]).run_durable(
            store
        )
    assert path.read_bytes() == original
    assert store.current_state_id == head
    assert store.read_view().node_ids == [0, 1, 2]
    result = pipeline([step("graph.add_nodes", count=1, output="new")]).run_durable(
        store
    )
    assert result.node_ids == [0, 1, 2, 3]
    store.close()


@pytest.mark.parametrize(
    "suffix",
    [
        step("temporal.snapshot_at", state_id=0, output="bad"),
        step("temporal.snapshot_at", state_id=999, output="bad"),
        step("temporal.window", start=0, end=999, output="bad"),
        step(
            "temporal.window_aggregate",
            start=0,
            end=999,
            attr="score",
            function="sum",
            output="bad",
        ),
        step("temporal.diff_nodes", before="missing", after="missing"),
        step("temporal.diff_edges", before="missing", after="missing"),
    ],
)
def test_invalid_retained_reads_roll_back_prior_writes_and_journal_bytes(
    tmp_path, suffix
):
    path = tmp_path / "invalid.journal"
    store, _, _ = fixture(path)
    head = store.current_state_id
    original = path.read_bytes()
    with pytest.raises(RuntimeError):
        pipeline(
            [
                step("core.init_nodes", target="prefix", value=99),
                step("core.attach_node_attr", source="prefix", attr="prefix"),
                suffix,
            ]
        ).run_durable(store)
    assert path.read_bytes() == original
    assert store.current_state_id == head
    assert store.read_view().node_attr(0, "prefix") is None
    store.close()


def test_recorded_timestamp_snapshot_is_pinned_and_readonly_creates_no_version(
    tmp_path,
):
    path = tmp_path / "timestamp.journal"
    store, _, _ = fixture(path)
    head = store.current_state_id
    original = path.read_bytes()
    result, profile = pipeline(
        [
            step("temporal.snapshot_at", timestamp=2**63 - 1, output="snapshot"),
            step("graph.from_snapshot", source="snapshot", output="saved"),
            step("graph.emit", source="saved", name="saved"),
        ]
    ).run_durable(store, return_profile=True)
    assert path.read_bytes() == original
    assert result.write_state_id == head == store.current_state_id
    saved = profile["outputs"]["saved"]
    assert saved.node_attr(0, "score") == 5
    store.close()
    assert saved.node_ids == [0, 1, 2]


def test_full_owner_diff_does_not_grant_write_authority_outside_selected_frame(
    tmp_path,
):
    path = tmp_path / "scope.journal"
    store, first, _ = fixture(path)
    head = store.current_state_id
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match="not active"):
        pipeline(
            [
                step("temporal.snapshot_at", state_id=first, output="before"),
                step("temporal.snapshot_at", state_id=head, output="after"),
                step(
                    "temporal.diff_nodes",
                    before="before",
                    after="after",
                    output_prefix="diff",
                ),
                step(
                    "core.attach_node_attr",
                    source="diff_nodes_modified",
                    attr="modified",
                ),
            ]
        ).run_durable(store, store.read_view().select_nodes([]))
    assert path.read_bytes() == original
    assert store.current_state_id == head
    store.close()
