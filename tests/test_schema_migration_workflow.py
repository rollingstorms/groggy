"""Explicit compatible policy stages preserve atomic data and retained reads."""

import pytest

from groggy import DurableGraph, GraphBatch


def policy(kind):
    return {"node_labels": {"Entity": {"code": {"type": kind}}}}


def test_compatible_schema_migration_reopens_with_retained_original_values(tmp_path):
    path = tmp_path / "migration.ggj"
    backup = tmp_path / "migration-backup.ggj"
    with DurableGraph.create(path, schema=policy("int")) as graph:
        writer = graph.writer()
        nodes = [writer.add_node(labels=["Entity"], code=value) for value in (10, 20)]
        original = graph.current_state_id
        retained = graph.snapshot_at_commit(original)
        graph.create_branch("before-migration", original)
        before = path.read_bytes()
        with pytest.raises(ValueError, match="code"):
            graph.set_schema(policy("text"), original, 0)
        assert path.read_bytes() == before
        assert graph.schema_revision == 0

        # The compatible intermediate still requires the property and rejects Null.
        assert graph.set_schema(policy("any"), original, 0) == 1
        bad = GraphBatch()
        bad.set_node_attr(nodes[0], "code", "10")
        bad.set_node_attr(nodes[1], "code", None)
        before = path.read_bytes()
        with pytest.raises(ValueError, match="code"):
            graph.apply_batch(bad, original, "invalid migration", "test")
        assert graph.current_state_id == original
        assert path.read_bytes() == before
        assert [graph.get_node_attr(node, "code") for node in nodes] == [10, 20]

        batch = GraphBatch()
        for node, value in zip(nodes, ("10", "20")):
            batch.set_node_attr(node, "code", value)
        result = graph.apply_batch(batch, original, "convert codes", "test")
        migrated = result["state_id"]
        assert graph.set_schema(policy("text"), migrated, 1) == 2
        assert retained.node_attr(nodes[0], "code").value == 10
        before = path.read_bytes()
        with pytest.raises(ValueError, match="code"):
            graph.checkout_branch("before-migration", migrated)
        assert graph.current_state_id == migrated
        assert path.read_bytes() == before
        graph.backup(backup)

    for candidate in (path, backup):
        with DurableGraph.open(candidate) as recovered:
            assert recovered.schema_revision == 2
            assert recovered.schema()["node_labels"]["Entity"]["code"]["type"] == "text"
            values = [recovered.get_node_attr(node, "code") for node in nodes]
            assert values == ["10", "20"]
            prior = recovered.snapshot_at_commit(original)
            assert prior.node_attr(nodes[1], "code").value == 20
    assert retained.node_attr(nodes[0], "code").value == 10


def test_label_relation_and_property_rename_is_one_atomic_ontology_data_stage(tmp_path):
    old_policy = {
        "node_labels": {"Person": {"name": {"type": "text"}}},
        "relationship_types": {"KNOWS": {"score": {"type": "int"}}},
    }
    new_policy = {
        "node_labels": {"Agent": {"display_name": {"type": "text"}}},
        "relationship_types": {"RELATED": {"confidence": {"type": "float64"}}},
    }
    intermediate = {
        section: {**old_policy[section], **new_policy[section]}
        for section in old_policy
    }
    path = tmp_path / "ontology.ggj"
    backup = tmp_path / "ontology-backup.ggj"
    with DurableGraph.create(path, schema=old_policy) as graph:
        writer = graph.writer()
        nodes = [
            writer.add_node(labels=["Person"], name=name) for name in ("Ada", "Grace")
        ]
        edge = writer.add_edge(nodes[0], nodes[1], relationship_type="KNOWS", score=9)
        original = graph.current_state_id
        retained = graph.snapshot_at_commit(original)
        assert graph.set_schema(intermediate, original, 0) == 1

        def migration(complete):
            batch = GraphBatch()
            for index, (node, name) in enumerate(zip(nodes, ("Ada", "Grace"))):
                batch.set_node_attr(node, "labels", ["Agent"])
                batch.unset_node_attr(node, "name")
                if complete or index == 0:
                    batch.set_node_attr(node, "display_name", name)
            batch.set_edge_attr(edge, "relationship_type", "RELATED")
            batch.unset_edge_attr(edge, "score")
            batch.set_edge_attr(edge, "confidence", 0.9)
            return batch

        unchanged = path.read_bytes()
        with pytest.raises(ValueError, match="display_name"):
            graph.apply_batch(migration(False), original, "incomplete ontology", "test")
        assert path.read_bytes() == unchanged
        assert graph.current_state_id == original
        assert graph.get_node_attr(nodes[0], "labels") == ["Person"]
        assert graph.get_node_attr(nodes[0], "name") == "Ada"
        assert graph.get_edge_attr(edge, "relationship_type") == "KNOWS"
        assert graph.get_edge_attr(edge, "confidence") is None

        migrated = graph.apply_batch(
            migration(True), original, "rename ontology", "test"
        )["state_id"]
        assert migrated == original + 1
        assert graph.set_schema(new_policy, migrated, 1) == 2
        assert retained.node_attr(nodes[0], "labels").value == ["Person"]
        assert retained.node_attr(nodes[0], "name").value == "Ada"
        assert retained.edge_attr(edge, "relationship_type").value == "KNOWS"
        assert retained.edge_attr(edge, "score").value == 9
        graph.backup(backup)

    for candidate in (path, backup):
        with DurableGraph.open(candidate) as graph:
            assert graph.current_state_id == migrated
            assert graph.schema_revision == 2
            for node, name in zip(nodes, ("Ada", "Grace")):
                assert graph.get_node_attr(node, "labels") == ["Agent"]
                assert graph.get_node_attr(node, "name") is None
                assert graph.get_node_attr(node, "display_name") == name
            assert graph.get_edge_attr(edge, "relationship_type") == "RELATED"
            assert graph.get_edge_attr(edge, "score") is None
            assert graph.get_edge_attr(edge, "confidence") == 0.9
            prior = graph.snapshot_at_commit(original)
            assert prior.edge_attr(edge, "score").value == 9
