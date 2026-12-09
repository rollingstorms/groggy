"""Schema-bound writes validate whole proposed states in each supported owner mode."""

from contextlib import contextmanager

import pytest

from groggy import DurableGraph, Graph, GraphBatch

POLICY = {
    "node_labels": {"Entity": {"name": {"type": "text"}}},
    "relationship_types": {"Fact": {"weight": {"type": "float64"}}},
}


@contextmanager
def schema_owner(mode, path):
    if mode == "durable":
        with DurableGraph.create(path, schema=POLICY) as graph:
            # The installed durable policy also applies without a session policy.
            yield graph, graph.writer()
    else:
        graph = Graph(manual=mode == "manual")
        yield graph, graph.writer(schema=POLICY)


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
def test_bound_schema_rejects_bulk_unsets_upserts_and_mixed_allocations(mode, tmp_path):
    path = tmp_path / "schema.ggj"
    with schema_owner(mode, path) as (graph, writer):
        nodes = writer.upsert_nodes(
            [
                {"external_id": "a", "labels": ["Entity"], "name": "Ada"},
                {"external_id": "b", "labels": ["Entity"], "name": "Grace"},
            ]
        )
        edge_row = {
            "external_id": "fact",
            "source": nodes[0],
            "target": nodes[1],
            "relationship_type": "Fact",
            "weight": 0.5,
        }
        edge = writer.upsert_edges([edge_row])[0]
        state = writer.state_id
        old = graph.snapshot_at_commit(state)

        mixed = GraphBatch()
        mixed.add_node(labels=["Entity"], name="New")
        mixed.set_node_attr(nodes[0], "name", "Changed")
        mixed.set_edge_attr(edge, "weight", "invalid")
        rejected = [
            lambda: writer.set_node_attrs(
                {"name": {nodes[0]: "Changed", nodes[1]: None}}
            ),
            lambda: writer.unset_node_attrs({"name": nodes}),
            lambda: writer.upsert_nodes([{"external_id": "a", "name": 1}]),
            lambda: writer.upsert_nodes(
                [
                    {"external_id": "new", "labels": ["Entity"], "name": "New"},
                    {"external_id": "a", "name": None},
                ]
            ),
            lambda: writer.set_edge_attrs({"weight": {edge: "invalid"}}),
            lambda: writer.unset_edge_attrs({"weight": [edge]}),
            lambda: writer.upsert_edges([dict(edge_row, weight=1)]),
            lambda: writer.apply_batch(mixed),
        ]
        for operation in rejected:
            before = path.read_bytes() if mode == "durable" else None
            with pytest.raises(ValueError, match="[Ss]chema"):
                operation()
            assert writer.state_id == graph.current_state_id == state
            assert graph.get_node_attr(nodes[0], "name") == "Ada"
            assert graph.get_node_attr(nodes[1], "name") == "Grace"
            assert graph.get_edge_attr(edge, "weight") == 0.5
            if before is not None:
                assert path.read_bytes() == before
            else:
                assert not graph.has_uncommitted_changes()

        # Failed proposed allocation/upsert reserves neither numeric nor external IDs.
        created = writer.upsert_nodes(
            [{"external_id": "new", "labels": ["Entity"], "name": "New"}]
        )[0]
        assert created == nodes[-1] + 1
        writer.set_node_attrs({"name": {nodes[0]: "Changed", nodes[1]: "Updated"}})
        writer.set_edge_attrs({"weight": {edge: 0.75}})
        writer.checkpoint("schema-valid")
        assert old.node_attr(nodes[0], "name").value == "Ada"
        assert old.edge_attr(edge, "weight").value == 0.5
        final = writer.state_id

    if mode == "durable":
        with DurableGraph.open(path) as recovered:
            assert recovered.current_state_id == final
            rule = recovered.schema()["node_labels"]["Entity"]["name"]
            assert rule == {"type": "text", "required": True, "nullable": False}
            assert recovered.get_node_attr(created, "name") == "New"
            assert recovered.get_edge_attr(edge, "weight") == 0.75


@pytest.mark.parametrize("manual", [False, True])
def test_session_policy_does_not_install_but_empty_upserts_and_checkpoints_still_validate(
    manual,
):
    graph = Graph(manual=manual)
    writer = graph.writer(schema=POLICY)
    node = writer.upsert_nodes(
        [{"external_id": "entity", "labels": ["Entity"], "name": "Ada"}]
    )[0]
    first = writer.state_id
    # Direct Graph compatibility writes are flexible outside a schema-bound call.
    graph.set_node_attr(node, "name", 7)
    graph.commit("explicit flexible write", "test")
    writer.refresh()
    invalid = writer.state_id
    assert invalid != first
    assert graph.validate_schema(POLICY)
    for operation in (
        lambda: writer.upsert_nodes([]),
        lambda: writer.upsert_nodes([{"external_id": "entity", "name": 7}]),
        lambda: writer.upsert_edges([]),
        lambda: writer.checkpoint("invalid"),
    ):
        with pytest.raises(ValueError, match="[Ss]chema"):
            operation()
        assert writer.state_id == graph.current_state_id == invalid
    # Whole-proposed-state validation permits an explicit repair of legacy data.
    writer.set_node_attr(node, "name", "Repaired")
    assert not graph.validate_schema(POLICY)
