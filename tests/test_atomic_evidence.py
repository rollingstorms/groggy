"""First-class evidence accepts qualified source, meta identity and content together."""

from contextlib import contextmanager
from pathlib import Path

import pytest

from groggy import AttrValue, DurableGraph, Graph

POLICY = {
    "node_labels": {
        "Episode": {
            "content": {"type": "text"},
            "contains_subgraph": {"type": "subgraph_ref"},
        }
    }
}


def source():
    graph = Graph(directed=True)
    graph.writer().upsert_nodes(
        [{"external_id": "a", "raw": bytes(range(256)) * 256}, {"external_id": "b"}],
        effective_at=10,
    )
    graph.writer().upsert_edges(
        [
            {
                "external_id": name,
                "source": 0,
                "target": 1,
                "weight": i,
                "embedding": [1.0000000000000002, -0.0],
            }
            for i, name in enumerate(["fact", "parallel"])
        ],
        effective_at=20,
    )
    return graph


@contextmanager
def owner(mode, path):
    if mode == "durable":
        with DurableGraph.create(path, schema=POLICY) as graph:
            yield graph
    else:
        yield Graph(manual=mode == "manual")


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
@pytest.mark.parametrize("explicit_time", [False, True])
def test_evidence_source_content_and_identity_accept_together(
    mode, explicit_time, tmp_path
):
    facts = source()
    view = facts.read_view().select_edges([0])
    identity = facts.edge_identity(0)
    path, backup = tmp_path / "journal", tmp_path / "backup"
    with owner(mode, path) as graph:
        head, prior = graph.current_state_id, graph.read_view()
        at = {"effective_at": 40} if explicit_time else {}
        attrs = {
            "labels": ["Episode"],
            "content": "Original text: café, 雪.\n" * 100,
            "raw": b"\x00\xff",
            "details": {"source": "example", "value": [1, None]},
        }
        episode = graph.create_evidence(view, attrs=attrs, expected_state=head, **at)
        assert episode == 0 and prior.node_ids == []
        assert graph.current_state_id == head + int(mode != "manual" or explicit_time)
        assert graph.get_node_attr(episode, "entity_type") == "meta"
        assert graph.get_node_attr(episode, "content") == attrs["content"]
        assert graph.get_node_attr(episode, "raw") == b"\x00\xff"
        assert graph.get_node_attr(episode, "details") == attrs["details"]
        index = graph.build_group_index()
        rows = index.fact_node_references(identity)
        assert len(rows) == 1 and rows[0][1:] == (episode, "contains_subgraph")
        pinned = index.group_view(rows[0][0])
        assert pinned.source_id == facts.source_id != graph.source_id
        assert pinned.edge_identity(0) == identity
        assert pinned.edge_attr(0, "embedding") == [1.0000000000000002, -0.0]
        assert pinned.node_attr(0, "raw") == bytes(range(256)) * 256
        assert pinned.write_state_id is None
        if explicit_time:
            assert graph.read_view_at(39).node_ids == []
            assert (
                graph.read_view_at(40).meta_subgraph(episode).edge_identity(0)
                == identity
            )
        elif mode == "manual":
            assert graph.has_uncommitted_changes()
            graph.commit("evidence and content", "test")
        if mode == "durable":
            graph.backup(backup)
            final = graph.current_state_id
    if mode == "durable":
        for file in [path, backup]:
            with DurableGraph.open(file) as recovered:
                assert recovered.current_state_id == final
                assert recovered.get_node_attr(episode, "content") == attrs["content"]
                assert (
                    recovered.build_group_index().fact_node_references(identity) == rows
                )
    assert pinned.edge_attr(0, "weight") == 0


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
def test_rejected_evidence_leaves_no_registered_source_node_or_publication(
    mode, tmp_path
):
    facts = source()
    view = facts.read_view().select_edges([0])
    probe = Graph()
    candidate = probe.retain_group(view, kind="evidence")
    path = tmp_path / "journal"
    with owner(mode, path) as graph:
        invalid = [
            {"entity_type": "base"},
            {"external_id": "bypass"},
            {"contains_subgraph": AttrValue.subgraph_ref(candidate)},
            {"other": AttrValue.subgraph_ref(candidate)},
            {"content": object()},
            {"labels": 7},
        ]
        if mode == "durable":
            invalid += [{"labels": ["Episode"]}, {"labels": ["Episode"], "content": 7}]
        for attrs in invalid:
            head = graph.current_state_id
            before = path.read_bytes() if mode == "durable" else None
            with pytest.raises((ValueError, TypeError)):
                graph.create_evidence(view, attrs=attrs)
            assert graph.current_state_id == head and graph.read_view().node_ids == []
            assert graph.build_group_index().group_ids == []
            with pytest.raises(ValueError):
                graph.create_meta_node(candidate)
            if before is not None:
                assert path.read_bytes() == before
            else:
                assert not graph.has_uncommitted_changes()
        with pytest.raises(ValueError, match="[Ss]tale"):
            graph.create_evidence(view, expected_state=99)
        with pytest.raises(ValueError):
            graph.create_meta_node(candidate)
        assert (
            graph.create_evidence(
                view, attrs={"labels": ["Episode"], "content": "valid"}
            )
            == 0
        )


def test_repeated_durable_evidence_reuses_source_payload_and_keeps_parallel_facts_separate(
    tmp_path,
):
    facts = source()
    identity = facts.edge_identity(0)
    path = tmp_path / "journal"
    with DurableGraph.create(path) as graph:
        initial = path.stat().st_size
        first = graph.create_evidence(facts.read_view().select_edges([0]))
        first_size = path.stat().st_size
        second = graph.create_evidence(facts.read_view().select_edges([0]))
        second_size = path.stat().st_size
        assert first == 0 and second == 1
        assert second_size - first_size < (first_size - initial) / 10
        graph.create_evidence(facts.read_view().select_edges([1]))
        index = graph.build_group_index()
        rows = index.fact_node_references(identity)
        assert len(rows) == 2
        assert rows[0][0] == rows[1][0]
        assert {row[1] for row in rows} == {first, second}
        assert len(index.fact_node_references(facts.edge_identity(1))) == 1
        graph.checkpoint_storage()
    with DurableGraph.open(path) as graph:
        assert graph.build_group_index().fact_node_references(identity) == rows


def test_nested_evidence_sources_remain_qualified_and_recover_after_source_owners_close(
    tmp_path,
):
    facts = source()
    identity = facts.edge_identity(0)
    parent = Graph()
    other = source()
    other_fact = other.edge_identity(0)
    parent.create_evidence(facts.read_view().select_edges([0]))
    parent.create_evidence(other.read_view().select_edges([0]))
    path = tmp_path / "journal"
    with DurableGraph.create(path) as graph:
        episode = graph.create_evidence(
            parent.read_view(), attrs={"content": "Envelope"}, effective_at=40
        )
        index = graph.build_group_index()
        assert index.fact_node_references(identity) == []
        rows = index.fact_node_references(identity, recursive=True)
        assert len(rows) == 1 and rows[0][1:] == (episode, "contains_subgraph")
        other_rows = index.fact_node_references(other_fact, recursive=True)
        assert len(other_rows) == 1 and other_rows[0][1:] == rows[0][1:]
        assert other_rows[0][0] != rows[0][0]
        graph.verify_storage()
    del facts, parent
    with DurableGraph.open(path) as recovered:
        assert (
            recovered.build_group_index().fact_node_references(identity, recursive=True)
            == rows
        )
    assert index.group_view(rows[0][0]).edge_identity(0) == identity


def test_opaque_legacy_sources_and_owners_require_explicit_qualification():
    legacy = Path(__file__).parent / "data/source_identity_legacy/archive.gga"
    unknown = Graph.load_archive(legacy)
    root = Graph()
    selected = unknown.read_view().select_edges([0])
    with pytest.raises(ValueError, match="qualified source"):
        root.create_evidence(selected)
    unknown.initialize_source_identity()
    # Destination initialization cannot silently qualify nested legacy sources.
    with pytest.raises(ValueError, match="qualified source"):
        root.create_evidence(unknown.read_view())
    assert root.create_evidence(unknown.read_view().select_edges([0])) == 0
    unqualified_owner = Graph.load_archive(legacy)
    with pytest.raises(ValueError, match="owner"):
        unqualified_owner.create_evidence(root.read_view())
    unqualified_owner.initialize_source_identity()
    assert unqualified_owner.create_evidence(root.read_view()) == 2


@pytest.mark.parametrize("durable", [False, True])
def test_evidence_pins_survive_explicit_branch_pruning_purge_and_owner_close(
    tmp_path, durable
):
    facts = source()
    fact = facts.edge_identity(0)
    base = Graph()
    base.writer().upsert_nodes([{"external_id": "baseline"}], effective_at=0)
    path, backup = tmp_path / "journal", tmp_path / "backup"
    graph = DurableGraph.create_from_graph(path, base) if durable else base
    root = graph.current_state_id
    if durable:
        graph.create_branch("discard", root)
        graph.checkout_branch("discard", root)
    else:
        graph.create_branch("discard")
        graph.checkout_branch("discard")
    episode = graph.create_evidence(
        facts.read_view().select_edges([0]),
        attrs={"content": "Retain original evidence"},
        effective_at=40,
    )
    gone = graph.current_state_id
    pin = graph.read_view_at(40)
    index = pin.build_group_index()
    rows = index.fact_node_references(fact)
    assert len(rows) == 1
    if durable:
        graph.checkout_branch("main", gone)
        assert graph.prune_branch("discard", expected_state=root) == 1
    else:
        graph.checkout_branch("main")
        assert graph.prune_branch("discard") == 1
    report = graph.purge_unreferenced()
    if durable:
        report = report["purge"]
    assert rows[0][0] in report["removed_groups"]
    with pytest.raises(ValueError, match="allocated"):
        graph.node_identity(episode)
    assert graph.current_state_id == root
    assert index.fact_node_references(fact) == rows
    assert index.group_view(rows[0][0]).edge_identity(0) == fact
    assert pin.node_attr(episode, "content") == "Retain original evidence"
    if durable:
        graph.verify_storage()
        graph.backup(backup)
        graph.close()
        with DurableGraph.open(backup) as recovered:
            assert recovered.current_state_id == root
            assert recovered.build_group_index().fact_groups(fact) == []
    del graph, facts, base
    assert index.group_view(rows[0][0]).edge_attr(0, "weight") == 0


def test_one_episode_supports_multiple_facts_with_explicit_temporal_source_pins(
    tmp_path,
):
    facts = source()
    first, parallel = facts.edge_identity(0), facts.edge_identity(1)
    cutoff = facts.publication_metadata(facts.current_state_id)["recorded_at"]
    facts.writer().set_edge_attrs({"weight": {0: 9}}, effective_at=30)
    pinned = facts.read_view_at(50, recorded_by=cutoff)
    assert pinned.edge_attr(0, "weight") == 0
    path = tmp_path / "journal"
    with DurableGraph.create(path) as graph:
        episode = graph.create_evidence(
            pinned, attrs={"content": "Original fact versions"}, effective_at=40
        )
        index = graph.build_group_index()
        rows = index.fact_node_references(first)
        assert index.fact_node_references(parallel) == rows
        assert index.fact_node_references(facts.node_identity(0)) == rows
        assert index.fact_groups(graph.node_identity(episode)) == []
        retained = index.group_view(rows[0][0])
        assert retained.read_time == pinned.read_time
        assert retained.edge_attr(0, "weight") == 0
        facts.writer().remove_nodes([0], effective_at=60)
        assert index.fact_node_references(first) == rows
    del facts
    with DurableGraph.open(path) as recovered:
        index = recovered.build_group_index()
        assert index.fact_node_references(first) == rows
        assert index.group_view(rows[0][0]).read_time == pinned.read_time
        assert index.group_view(rows[0][0]).edge_attr(0, "weight") == 0
