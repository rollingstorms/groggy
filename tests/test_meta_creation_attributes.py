"""Meta reference and initial episode properties use one native acceptance."""

from contextlib import contextmanager

import pytest

from groggy import AttrValue, DurableGraph, Graph

POLICY = {"node_labels": {"Episode": {"content": {"type": "text"}}}}


@contextmanager
def owner(mode, path):
    if mode == "durable":
        with DurableGraph.create(path, schema=POLICY) as graph:
            yield graph
    else:
        yield Graph(manual=mode == "manual")


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
@pytest.mark.parametrize("explicit_time", [False, True])
def test_initial_meta_content_kinds_and_source_are_one_mutation(
    mode, explicit_time, tmp_path
):
    path, backup = tmp_path / "episodes", tmp_path / "backup"
    source = Graph()
    source.add_node(value=7)
    with owner(mode, path) as graph:
        group = graph.retain_group(source.read_view(), kind="evidence")
        old, head = graph.read_view(), graph.current_state_id
        content = "Retained original evidence: café, 雪.\n" * 100
        attrs = {
            "labels": ["Z", "Episode"],
            "content": content,
            "raw": bytes(range(256)),
            "optional": None,
            "details": {"source": ["one", "two"], "present": True},
            "vector": [1.0000000000000002, -0.0],
        }
        at = {"effective_at": 20} if explicit_time else {}
        node = graph.create_meta_node(group, attrs=attrs, **at)
        attrs["content"] = "caller changed its dictionary"
        published = mode != "manual" or explicit_time
        assert node == 0
        assert graph.current_state_id == head + int(published)
        assert old.node_ids == []
        assert graph.get_node_attr(node, "content") == content
        assert graph.get_node_attr(node, "raw") == bytes(range(256))
        assert graph.get_node_attr(node, "details") == {
            "source": ["one", "two"],
            "present": True,
        }
        assert graph.get_node_attr(node, "vector") == [1.0000000000000002, -0.0]
        assert graph.get_node_attr(node, "labels") == ["Episode", "Z"]
        assert graph.get_node_attr(node, "entity_type") == "meta"
        assert graph.read_view().node_attr(node, "optional") is None
        assert graph.build_group_index().node_references(group) == [
            (node, "contains_subgraph")
        ]
        assert graph.read_view().meta_subgraph(node).node_attr(0, "value") == 7
        if explicit_time:
            assert graph.read_view_at(19).node_ids == []
            view = graph.read_view_at(20)
            assert view.node_attr(node, "content") == content
            assert view.node_attr(node, "entity_type") == "meta"
        if mode == "manual" and not explicit_time:
            assert graph.has_uncommitted_changes()
            graph.commit("episode with content", "test")
        final = graph.current_state_id
        if mode == "durable":
            graph.backup(backup)
    if mode == "durable":
        for journal in [path, backup]:
            with DurableGraph.open(journal) as recovered:
                assert recovered.current_state_id == final
                assert recovered.get_node_attr(node, "content") == content
                assert recovered.get_node_attr(node, "raw") == bytes(range(256))
                assert recovered.build_group_index().node_references(group) == [
                    (node, "contains_subgraph")
                ]


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
def test_bad_meta_properties_do_not_allocate_or_publish(mode, tmp_path):
    path = tmp_path / "episodes"
    with owner(mode, path) as graph:
        group = graph.retain_group(Graph().read_view())
        invalid = [
            {"entity_type": "base"},
            {"external_id": "bypass"},
            {"contains_subgraph": AttrValue.subgraph_ref(group)},
            {"labels": 7},
            {"labels": ["duplicate", "duplicate"]},
            {"content": object()},
            {"other_source": AttrValue.subgraph_ref(0)},
        ]
        for attrs in invalid:
            head = graph.current_state_id
            before = path.read_bytes() if mode == "durable" else None
            with pytest.raises((ValueError, TypeError)):
                graph.create_meta_node(group, attrs=attrs)
            assert graph.current_state_id == head
            assert graph.read_view().node_ids == []
            if before is not None:
                assert path.read_bytes() == before
            else:
                assert not graph.has_uncommitted_changes()
        assert (
            graph.create_meta_node(
                group, attrs={"labels": ["Episode"], "content": "valid"}
            )
            == 0
        )


def test_required_episode_schema_is_checked_before_durable_acceptance(tmp_path):
    path = tmp_path / "episodes"
    with DurableGraph.create(path, schema=POLICY) as graph:
        group = graph.retain_group(Graph().read_view())
        before, head = path.read_bytes(), graph.current_state_id
        for attrs in [{"labels": ["Episode"]}, {"labels": ["Episode"], "content": 7}]:
            with pytest.raises(ValueError, match="[Ss]chema"):
                graph.create_meta_node(group, attrs=attrs, effective_at=20)
            assert path.read_bytes() == before
            assert graph.current_state_id == head
        assert (
            graph.create_meta_node(
                group,
                attrs={"labels": ["Episode"], "content": "valid"},
                effective_at=20,
            )
            == 0
        )
        assert graph.current_state_id == head + 1


def test_manual_meta_attributes_preserve_pending_work_and_reject_timed_flush():
    graph = Graph(manual=True)
    original = graph.add_node(value=7)
    group = graph.retain_group(graph.read_view())
    old, head = graph.read_view(), graph.current_state_id
    attrs = {
        "content": "pending episode",
        "extra_source": AttrValue.subgraph_ref(group),
    }
    with pytest.raises(ValueError):
        graph.create_meta_node(group, attrs=attrs, effective_at=20)
    assert graph.current_state_id == head
    assert graph.read_view().node_ids == [original]
    assert graph.has_uncommitted_changes()
    meta = graph.create_meta_node(group, attrs=attrs)
    assert meta == 1
    assert old.node_ids == [original]
    assert graph.current_state_id == head
    assert graph.get_node_attr(original, "value") == 7
    assert graph.build_group_index().node_references(group) == [
        (meta, "contains_subgraph"),
        (meta, "extra_source"),
    ]
    graph.commit("whole pending graph", "test")
    assert graph.current_state_id == head + 1
    assert graph.get_node_attr(meta, "content") == "pending episode"
