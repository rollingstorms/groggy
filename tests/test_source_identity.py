"""Qualified fact keys retain their logical source independently of version pins."""

import shutil
from pathlib import Path
from uuid import UUID

import pytest

from groggy import AttrValue, DurableGraph, Graph, GraphBatch

LEGACY = Path(__file__).parent / "data" / "source_identity_legacy"


def source():
    graph = Graph(directed=True)
    nodes = graph.writer().upsert_nodes(
        [{"external_id": "a", "value": 7}, {"external_id": "b"}], effective_at=10
    )
    graph.writer().upsert_edges(
        [
            {"external_id": name, "source": nodes[0], "target": nodes[1], "weight": i}
            for i, name in enumerate(["first", "parallel"])
        ],
        effective_at=20,
    )
    return graph


def test_fact_keys_separate_domains_and_owners_and_survive_renames_and_rewiring():
    graph, other = source(), source()
    key, edge = graph.node_identity(0), graph.edge_identity(0)
    assert UUID(graph.source_id).version == 4
    assert key == (graph.source_id, "node", 0)
    assert edge == (graph.source_id, "edge", 0)
    assert key != edge and key != other.node_identity(0)
    before = graph.read_view()
    captured = graph.snapshot_at_commit(graph.current_state_id)
    graph.set_node_external_id(0, "renamed")
    graph.set_edge_endpoints(0, 1, 0)
    assert graph.node_identity(0) == key
    assert graph.edge_identity(0) == edge
    assert before.edge_endpoints(0) == (0, 1)
    graph.remove_node(0)
    assert graph.node_identity(0) == key and graph.edge_identity(0) == edge
    assert captured.node_identity(0) == before.node_identity(0) == key
    assert captured.read_view().edge_identity(0) == edge
    assert captured.read_view().write_state_id is None
    assert graph.read_view_at(20).edge_identity(0) == edge
    with pytest.raises(ValueError, match="outside"):
        graph.read_view().node_identity(0)
    with pytest.raises(ValueError, match="allocated"):
        graph.node_identity(999)
    with pytest.raises(ValueError, match="outside"):
        before.select_nodes([1]).node_identity(0)


def test_retained_versions_keep_source_identity_and_distinct_owner_namespaces(tmp_path):
    graph, other = source(), source()
    root = Graph()
    old = root.retain_group(graph.read_view().select_edges([0]), kind="evidence")
    same = root.retain_group(graph.read_view().select_edges([0]), kind="evidence")
    unrelated = root.retain_group(other.read_view().select_edges([0]), kind="evidence")
    assert same == old and unrelated != old
    first = root.create_meta_node(old, attrs={"content": "original evidence"})
    second = root.create_meta_node(unrelated, attrs={"content": "another source"})
    identity = graph.edge_identity(0)
    old_index = root.build_group_index()
    graph.writer().set_edge_attrs({"weight": {0: 9}}, effective_at=30)
    graph.set_edge_external_id(0, "renamed-fact")
    newer = root.retain_group(graph.read_view().select_edges([0]), kind="evidence")
    root.create_meta_node(newer, attrs={"content": "later evidence"})
    assert newer != old
    frozen = root.read_view()
    assert frozen.source_id == root.source_id != graph.source_id
    assert frozen.meta_subgraph(first).edge_identity(0) == identity
    assert frozen.meta_subgraph(second).edge_identity(0) != identity
    assert old_index.group_view(old).edge_identity(0) == identity
    path = tmp_path / "archive"
    root.save_archive(path)
    restored = Graph.load_archive(path)
    assert restored.source_id == root.source_id
    index = restored.build_group_index()
    assert index.group_view(old).edge_identity(0) == identity
    assert index.group_view(newer).edge_identity(0) == identity
    assert index.group_view(old).edge_attr(0, "weight") == 0
    assert index.group_view(newer).edge_attr(0, "weight") == 9
    del graph, other, root
    assert index.group_view(old).edge_identity(0) == identity


def test_full_restoration_keeps_logical_identity_without_granting_writes(tmp_path):
    graph = source()
    selected = graph.read_view()
    identity = graph.edge_identity(0)
    owned = graph.snapshot_at_commit(graph.current_state_id, owned=True)
    restored = owned.to_graph()
    assert restored.source_id == graph.source_id
    assert restored.edge_identity(0) == identity
    batch = GraphBatch()
    batch.set_node_attr(0, "value", 99)
    head = restored.current_state_id
    with pytest.raises(ValueError):
        restored.apply_view_batch(selected, batch, "foreign physical owner", "test")
    assert restored.current_state_id == head and restored.get_node_attr(0, "value") == 7
    # A separately owned selected-data copy allocates a new logical namespace.
    copied = selected.to_graph()
    assert copied.source_id != graph.source_id
    assert copied.edge_identity(0) != identity
    store = DurableGraph.create_from_graph(tmp_path / "journal", graph)
    assert store.source_id == graph.source_id
    assert store.edge_identity(0) == identity
    store.close()


def test_durable_source_keys_survive_reopen_backup_checkpoint_and_retained_sources(
    tmp_path,
):
    path, backup = tmp_path / "journal", tmp_path / "backup"
    graph = source()
    identity = graph.edge_identity(0)
    with DurableGraph.create_from_graph(path, graph) as store:
        group = store.retain_group(graph.read_view().select_edges([0]), kind="evidence")
        meta = store.create_meta_node(group)
        before, head = path.read_bytes(), store.current_state_id
        assert store.initialize_source_identity() == graph.source_id
        assert path.read_bytes() == before and store.current_state_id == head
        assert store.read_view().edge_identity(0) == identity
        frozen = store.read_view().meta_subgraph(meta)
        store.backup(backup)
        store.checkpoint_storage()
        assert store.edge_identity(0) == identity
    for file in [path, backup]:
        with DurableGraph.open(file) as store:
            assert store.edge_identity(0) == identity
            assert (
                store.build_group_index().group_view(group).edge_identity(0) == identity
            )
    assert frozen.edge_identity(0) == identity


@pytest.mark.parametrize("storage", ["archive", "journal"])
def test_true_legacy_storage_stays_unqualified_until_explicit_initialization(
    tmp_path, storage
):
    file = tmp_path / storage
    shutil.copyfile(
        LEGACY / ("archive.gga" if storage == "archive" else "journal.ggj"), file
    )
    graph = (
        Graph.load_archive(file) if storage == "archive" else DurableGraph.open(file)
    )
    head, old = graph.current_state_id, graph.read_view()
    before = file.read_bytes()
    assert graph.source_id is None and old.source_id is None
    for call in [lambda: graph.node_identity(0), lambda: old.edge_identity(0)]:
        with pytest.raises(ValueError, match="unqualified"):
            call()
    assert file.read_bytes() == before
    source_id = graph.initialize_source_identity()
    assert graph.node_identity(0) == (source_id, "node", 0)
    assert graph.edge_identity(0) == (source_id, "edge", 0)
    assert graph.current_state_id == head
    assert old.source_id is None
    assert graph.read_view().meta_subgraph(1).source_id is None
    if storage == "archive":
        saved = tmp_path / "qualified"
        graph.save_archive(saved)
        recovered = Graph.load_archive(saved)
        assert recovered.source_id == source_id
        assert Graph.load_archive(file).source_id is None
    else:
        accepted = file.read_bytes()
        assert graph.initialize_source_identity() == source_id
        assert file.read_bytes() == accepted
        graph.close()
        with DurableGraph.open(file) as recovered:
            assert recovered.source_id == source_id
            assert recovered.node_identity(0) == (source_id, "node", 0)


@pytest.mark.parametrize("bad", [True, -1, 0.5, "0", 2**100])
def test_identity_controls_reject_non_ids_without_mutation(bad, tmp_path):
    graph = source()
    with DurableGraph.create_from_graph(tmp_path / "journal", graph) as durable:
        snapshot = graph.snapshot_at_commit(graph.current_state_id)
        for owner in [graph, graph.read_view(), snapshot, durable]:
            for method in [owner.node_identity, owner.edge_identity]:
                with pytest.raises((TypeError, ValueError, OverflowError)):
                    method(bad)
        assert durable.current_state_id == graph.current_state_id


def test_fact_reference_queries_report_stable_identity_and_supported_version_pins():
    graph, other, root = source(), source(), Graph()
    identity = graph.edge_identity(0)
    old = root.retain_group(graph.read_view().select_edges([0]), kind="evidence")
    episodes = [root.create_meta_node(old), root.create_meta_node(old)]
    foreign = root.retain_group(other.read_view().select_edges([0]), kind="evidence")
    root.create_meta_node(foreign)
    parallel = root.retain_group(graph.read_view().select_edges([1]), kind="evidence")
    root.create_meta_node(parallel)
    frozen = root.build_group_index()
    graph.writer().set_edge_attrs({"weight": {0: 9}}, effective_at=30)
    graph.set_edge_external_id(0, "renamed")
    newer = root.retain_group(graph.read_view().select_edges([0]), kind="evidence")
    later = root.create_meta_node(newer)
    edge = root.add_edge(episodes[0], later)
    root.set_edge_attr(edge, "evidence", AttrValue.subgraph_ref(old))
    index, head = root.build_group_index(), root.current_state_id
    assert index.fact_groups(identity) == sorted([old, newer])
    assert index.fact_node_references(identity) == sorted(
        [(old, episode, "contains_subgraph") for episode in episodes]
        + [(newer, later, "contains_subgraph")]
    )
    assert index.fact_edge_references(identity) == [(old, edge, "evidence")]
    assert frozen.fact_groups(identity) == [old]
    assert index.group_view(old).edge_attr(0, "weight") == 0
    assert index.group_view(newer).edge_attr(0, "weight") == 9
    assert index.fact_groups((identity[0].upper(), "edge", identity[2])) == sorted(
        [old, newer]
    )
    assert index.fact_groups((Graph().source_id, "edge", 0)) == []
    assert index.fact_groups((identity[0], "edge", 999)) == []
    assert root.current_state_id == head


def test_nested_fact_lookup_has_explicit_recursive_scope_and_preserves_old_readers(
    tmp_path,
):
    graph, parent, root = source(), Graph(), Graph()
    fact = graph.edge_identity(0)
    child = parent.retain_group(graph.read_view().select_edges([0]), kind="evidence")
    parent.create_meta_node(child)
    outer = root.retain_group(parent.read_view(), kind="envelope")
    episode = root.create_meta_node(outer)
    index = root.build_group_index()
    assert index.fact_groups(fact) == [child]
    assert index.fact_node_references(fact) == []
    assert index.fact_node_references(fact, recursive=True) == [
        (child, episode, "contains_subgraph")
    ]
    path = tmp_path / "graph"
    root.save_archive(path)
    restored = Graph.load_archive(path)
    assert restored.build_group_index().fact_node_references(
        fact, recursive=True
    ) == index.fact_node_references(fact, recursive=True)
    root.remove_node(episode)
    assert root.build_group_index().fact_groups(fact) == []
    assert index.fact_groups(fact) == [child]


def test_opaque_legacy_sources_reject_complete_fact_lookup_until_explicitly_replaced():
    legacy = Graph.load_archive(LEGACY / "archive.gga")
    root = Graph()
    unqualified = root.retain_group(
        legacy.read_view().select_edges([0]), kind="evidence"
    )
    first = root.create_meta_node(unqualified)
    index = root.build_group_index()
    legacy.initialize_source_identity()
    fact = legacy.edge_identity(0)
    for query in [
        index.fact_groups,
        index.fact_node_references,
        index.fact_edge_references,
    ]:
        with pytest.raises(ValueError, match="qualified source"):
            query(fact)
    qualified = root.retain_group(legacy.read_view().select_edges([0]), kind="evidence")
    second = root.create_meta_node(qualified)
    # Scope is explicit; an old immutable source is never silently relabeled.
    selected = root.read_view().select_nodes([second]).build_group_index()
    assert selected.fact_groups(fact) == [qualified]
    assert selected.fact_node_references(fact) == [
        (qualified, second, "contains_subgraph")
    ]
    assert root.read_view().meta_subgraph(first).source_id is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        ("bad", "edge", 0),
        ("00000000-0000-0000-0000-000000000000", "edge", 0),
        ("a", "edge"),
        ("00000000-0000-4000-8000-000000000001", "unknown", 0),
        ("00000000-0000-4000-8000-000000000001", "edge", True),
    ],
)
def test_fact_lookup_rejects_malformed_qualified_references(bad):
    index = Graph().build_group_index()
    for query in [
        index.fact_groups,
        index.fact_node_references,
        index.fact_edge_references,
    ]:
        with pytest.raises((TypeError, ValueError, OverflowError)):
            query(bad)
