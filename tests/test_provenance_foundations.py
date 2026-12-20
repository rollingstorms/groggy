"""Qualify existing evidence foundations without claiming a first-class link API."""

import pytest

from groggy import DurableGraph, Graph


def fact_source():
    source = Graph(directed=True)
    a, b = source.upsert_nodes(
        [{"external_id": "entity-a"}, {"external_id": "entity-b"}]
    )
    first, parallel = source.upsert_edges(
        [
            {"external_id": name, "source": a, "target": b, "weight": weight}
            for name, weight in [("fact-a", 1), ("fact-b", 2)]
        ]
    )
    return source, first, parallel


def evidence_episode(owner, source, fact, content):
    # Retention is explicit; meta identity/reference and initial content share a
    # single checked mutation. This does not combine group retention with it.
    group = owner.retain_group(source.read_view().select_edges([fact]), kind="evidence")
    episode = owner.create_meta_node(group, attrs={"content": content})
    return group, episode


@pytest.mark.parametrize("durable", [False, True])
def test_repeated_evidence_keeps_supported_versions_parallel_identity_and_content(
    tmp_path, durable
):
    source, fact, parallel = fact_source()
    path, backup = tmp_path / "evidence", tmp_path / "backup"
    owner = DurableGraph.create(path) if durable else Graph()
    text = "Full source: café, 雪, and a retained fact.\n" * 80
    blob = bytes(range(256))
    old_group, first = evidence_episode(owner, source, fact, text)
    same_group, second = evidence_episode(owner, source, fact, blob)
    parallel_group, third = evidence_episode(
        owner, source, parallel, "independent fact"
    )
    assert same_group == old_group
    old_index = owner.build_group_index()
    assert old_index.node_references(old_group) == [
        (first, "contains_subgraph"),
        (second, "contains_subgraph"),
    ]
    assert old_index.group_view(old_group).edge_ids == [fact]
    assert old_index.group_view(parallel_group).edge_ids == [parallel]

    source.writer().set_edge_attrs({"weight": {fact: 9}}, effective_at=25)
    new_group, fourth = evidence_episode(owner, source, fact, "later support")
    assert new_group != old_group
    newer = owner.build_group_index()
    source.writer().remove_edges([fact], effective_at=30)
    del source
    assert newer.group_view(old_group).edge_attr(fact, "weight") == 1
    assert newer.group_view(new_group).edge_attr(fact, "weight") == 9
    assert newer.group_view(old_group).edge_attr(fact, "external_id") == "fact-a"
    assert (
        newer.group_view(parallel_group).edge_attr(parallel, "external_id") == "fact-b"
    )
    assert newer.node_references(new_group) == [(fourth, "contains_subgraph")]
    assert old_index.group_ids == sorted([old_group, parallel_group])
    assert owner.get_node_attr(first, "content") == text
    assert owner.get_node_attr(second, "content") == blob
    assert owner.get_node_attr(third, "content") == "independent fact"
    if durable:
        head, before = owner.current_state_id, path.read_bytes()
        owner.build_group_index()
        assert owner.current_state_id == head and path.read_bytes() == before
        owner.backup(backup)
        owner.close()
        for journal in [path, backup]:
            with DurableGraph.open(journal) as recovered:
                index = recovered.build_group_index()
                assert index.group_ids == newer.group_ids
                assert index.group_view(old_group).edge_attr(fact, "weight") == 1
                assert index.group_view(new_group).edge_attr(fact, "weight") == 9
                assert recovered.get_node_attr(first, "content") == text
                assert recovered.get_node_attr(second, "content") == blob
                assert index.node_references(old_group) == newer.node_references(
                    old_group
                )
    del owner
    assert old_index.group_view(old_group).edge_attr(fact, "weight") == 1


def test_external_rename_is_not_a_new_fact_or_a_frozen_name_lookup():
    source, fact, _ = fact_source()
    owner = Graph()
    old_group, _ = evidence_episode(owner, source, fact, "original name")
    source.set_edge_external_id(fact, "fact-renamed")
    new_group, _ = evidence_episode(owner, source, fact, "renamed fact")
    assert source.allocated_entity_for_external_id("fact-a") == ("edge", fact)
    assert source.allocated_entity_for_external_id("fact-renamed") == ("edge", fact)
    assert source.edge_by_external_id("fact-a") is None
    assert source.edge_by_external_id("fact-renamed") == fact
    index = owner.build_group_index()
    assert index.group_view(old_group).edge_attr(fact, "external_id") == "fact-a"
    assert index.group_view(new_group).edge_attr(fact, "external_id") == "fact-renamed"
    # A future continuing-identity query cannot just compare these frozen names.
    assert old_group != new_group


def test_equal_local_fact_numbers_in_independent_sources_are_not_joined():
    first, fact, _ = fact_source()
    second, other, _ = fact_source()
    assert fact == other
    second.set_edge_external_id(other, "unrelated-fact")
    owner = Graph()
    left, episode_a = evidence_episode(owner, first, fact, "left source")
    right, episode_b = evidence_episode(owner, second, other, "right source")
    index = owner.build_group_index()
    assert left != right
    assert index.node_references(left) == [(episode_a, "contains_subgraph")]
    assert index.node_references(right) == [(episode_b, "contains_subgraph")]
    assert index.group_view(left).edge_attr(fact, "external_id") == "fact-a"
    assert index.group_view(right).edge_attr(other, "external_id") == "unrelated-fact"
