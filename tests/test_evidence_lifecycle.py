"""Corrections and withdrawal reuse explicit typed, timed bulk property deltas."""

from contextlib import contextmanager

import pytest

from groggy import AttrValue, DurableGraph, Graph


@contextmanager
def owner(mode, path):
    if mode == "durable":
        with DurableGraph.create(
            path,
            schema={
                "node_labels": {
                    "Episode": {
                        "content": {"type": "text"},
                        "valid": {"type": "bool"},
                        "contains_subgraph": {"type": "subgraph_ref"},
                    }
                }
            },
        ) as graph:
            yield graph
    else:
        yield Graph(manual=mode == "manual")


def facts():
    graph = Graph()
    graph.writer().upsert_nodes([{"external_id": "fact", "value": 1}], effective_at=1)
    return graph


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
def test_correction_and_withdrawal_are_explicit_retained_property_changes(
    mode, tmp_path
):
    source = facts()
    identity = source.node_identity(0)
    path, backup = tmp_path / "journal", tmp_path / "backup"
    with owner(mode, path) as graph:
        attrs = {"labels": ["Episode"], "content": "original", "valid": True}
        episode = graph.create_evidence(
            source.read_view_at(1), attrs=attrs, effective_at=10
        )
        other = graph.create_evidence(
            source.read_view_at(1), attrs=attrs, effective_at=10
        )
        old = graph.read_view_at(25)
        (old_version,) = old.build_group_index().fact_groups(identity)
        before_correction = graph.publication_metadata(graph.current_state_id)[
            "recorded_at"
        ]
        source.writer().set_node_attrs({"value": {0: 2}}, effective_at=2)
        head = graph.current_state_id
        new_version = graph.retain_group(source.read_view_at(2), kind="evidence")
        assert graph.current_state_id == head  # explicit source retention is metadata
        graph.writer().set_node_attrs(
            {
                "content": {episode: "corrected"},
                "contains_subgraph": {episode: AttrValue.subgraph_ref(new_version)},
                "raw": {episode: b"\x00\xff"},
            },
            effective_at=20,
        )
        assert graph.current_state_id == head + 1
        corrected = graph.read_view_at(25)
        corrected_cutoff = graph.publication_metadata(graph.current_state_id)[
            "recorded_at"
        ]
        rows = corrected.build_group_index().fact_node_references(identity)
        assert rows == sorted(
            [
                (old_version, other, "contains_subgraph"),
                (new_version, episode, "contains_subgraph"),
            ]
        )
        assert corrected.meta_subgraph(episode).node_attr(0, "value") == 2
        assert corrected.meta_subgraph(other).node_attr(0, "value") == 1
        assert source.node_identity(0) == identity
        assert old.node_attr(episode, "content") == "original"
        assert old.meta_subgraph(episode).node_attr(0, "value") == 1
        assert (
            graph.read_view_at(25, recorded_by=before_correction).node_attr(
                episode, "content"
            )
            == "original"
        )
        head = graph.current_state_id
        graph.writer().set_node_attrs({"valid": {episode: False}}, effective_at=30)
        assert graph.current_state_id == head + 1
        assert graph.read_view_at(29).node_attr(episode, "valid") is True
        assert graph.read_view_at(30).node_attr(episode, "valid") is False
        # Validity is an explicit application property, not structural removal.
        assert graph.node_identity(episode) and graph.read_view().node_ids == [
            episode,
            other,
        ]
        assert (
            graph.read_view_at(30).build_group_index().fact_node_references(identity)
            == rows
        )
        active = graph.read_view_at(30).filter_nodes("valid == true")
        assert active.node_ids == [other]
        assert active.build_group_index().fact_node_references(identity) == [
            (old_version, other, "contains_subgraph")
        ]
        graph.writer().set_node_attrs(
            {"content": {episode: "late correction"}}, effective_at=20
        )
        assert graph.read_view_at(25).node_attr(episode, "content") == "late correction"
        assert corrected.node_attr(episode, "content") == "corrected"
        assert (
            graph.read_view_at(25, recorded_by=corrected_cutoff).node_attr(
                episode, "content"
            )
            == "corrected"
        )
        report = graph.purge_unreferenced()
        if mode == "durable":
            report = report["purge"]
        assert old_version not in report["removed_groups"]
        assert new_version not in report["removed_groups"]
        if mode == "durable":
            graph.checkpoint_storage()
            graph.backup(backup)
        else:
            restored = graph.snapshot_at_commit(
                graph.current_state_id, owned=True
            ).to_graph()
            assert restored.read_view_at(15).node_attr(episode, "content") == "original"
    del source
    assert old.meta_subgraph(episode).node_attr(0, "value") == 1
    if mode == "durable":
        for file in [path, backup]:
            with DurableGraph.open(file) as recovered:
                assert (
                    recovered.read_view_at(15).node_attr(episode, "content")
                    == "original"
                )
                assert (
                    recovered.read_view_at(25).node_attr(episode, "content")
                    == "late correction"
                )
                assert recovered.read_view_at(30).node_attr(episode, "valid") is False
                assert (
                    recovered.read_view_at(30).node_attr(episode, "raw") == b"\x00\xff"
                )
                assert (
                    recovered.read_view_at(30)
                    .build_group_index()
                    .fact_node_references(identity)
                    == rows
                )
                assert (
                    recovered.read_view_at(25, recorded_by=corrected_cutoff).node_attr(
                        episode, "content"
                    )
                    == "corrected"
                )


@pytest.mark.parametrize("mode", ["automatic", "manual", "durable"])
def test_invalid_evidence_correction_is_one_rejected_bulk_batch(mode, tmp_path):
    source = facts()
    path = tmp_path / "journal"
    with owner(mode, path) as graph:
        episode = graph.create_evidence(
            source.read_view(),
            attrs={"labels": ["Episode"], "content": "original", "valid": True},
        )
        if mode == "manual":
            graph.commit("initial", "test")
        head = graph.current_state_id
        before = path.read_bytes() if mode == "durable" else None
        with pytest.raises(ValueError):
            graph.writer().set_node_attrs(
                {
                    "content": {episode: "must not appear"},
                    "valid": {episode: False},
                    "contains_subgraph": {episode: AttrValue.subgraph_ref(1)},
                },
                effective_at=30,
            )
        assert graph.current_state_id == head
        assert graph.get_node_attr(episode, "content") == "original"
        assert graph.get_node_attr(episode, "valid") is True
        if mode != "durable":
            assert not graph.has_uncommitted_changes()
        if mode == "durable":
            with pytest.raises(ValueError):
                graph.writer().set_node_attrs(
                    {"content": {episode: 3}, "valid": {episode: False}},
                    effective_at=30,
                )
            assert path.read_bytes() == before


@pytest.mark.parametrize("durable", [False, True])
def test_pruning_correction_branch_reclaims_only_unshared_versions_and_keeps_open_reads(
    tmp_path, durable
):
    source = facts()
    path = tmp_path / "journal"
    graph = DurableGraph.create(path) if durable else Graph()
    episode = graph.create_evidence(
        source.read_view(),
        attrs={"content": "original", "valid": True},
        effective_at=10,
    )
    baseline = graph.current_state_id
    original = graph.read_view()
    identity = source.node_identity(0)
    (old_version,) = original.build_group_index().fact_groups(identity)
    if durable:
        graph.create_branch("correction", baseline)
        graph.checkout_branch("correction", baseline)
    else:
        graph.create_branch("correction")
        graph.checkout_branch("correction")
    source.set_node_attr(0, "value", 2)
    new_version = graph.retain_group(source.read_view(), kind="evidence")
    graph.writer().set_node_attrs(
        {
            "contains_subgraph": {episode: AttrValue.subgraph_ref(new_version)},
            "content": {episode: "corrected"},
            "valid": {episode: False},
        },
        effective_at=20,
    )
    pin = graph.read_view_at(20)
    changed = graph.current_state_id
    if durable:
        graph.checkout_branch("main", changed)
        graph.prune_branch("correction", expected_state=baseline)
    else:
        graph.checkout_branch("main")
        graph.prune_branch("correction")
    report = graph.purge_unreferenced()
    if durable:
        report = report["purge"]
    assert new_version in report["removed_groups"]
    assert old_version not in report["removed_groups"]
    assert graph.get_node_attr(episode, "content") == "original"
    assert graph.get_node_attr(episode, "valid") is True
    assert pin.meta_subgraph(episode).node_attr(0, "value") == 2
    assert pin.node_attr(episode, "valid") is False
    if durable:
        graph.close()
        with DurableGraph.open(path) as recovered:
            assert recovered.get_node_attr(episode, "content") == "original"
            assert recovered.build_group_index().fact_groups(identity) == [old_version]
    del graph, source
    assert pin.meta_subgraph(episode).node_attr(0, "value") == 2


def test_partial_correction_frame_recovers_previous_properties_and_explicitly_retained_sources(
    tmp_path,
):
    source = facts()
    path = tmp_path / "journal"
    with DurableGraph.create(path) as graph:
        episode = graph.create_evidence(
            source.read_view(),
            attrs={"content": "original", "valid": True},
            effective_at=10,
        )
        identity = source.node_identity(0)
        original = graph.read_view()
        (old_version,) = original.build_group_index().fact_groups(identity)
        source.set_node_attr(0, "value", 2)
        new_version = graph.retain_group(source.read_view(), kind="evidence")
        prefix = path.read_bytes()
        head = graph.current_state_id
        graph.writer().set_node_attrs(
            {
                "contains_subgraph": {episode: AttrValue.subgraph_ref(new_version)},
                "content": {episode: "replacement"},
                "valid": {episode: False},
            },
            effective_at=20,
        )
        complete = path.read_bytes()
    partial = tmp_path / "partial-journal"
    partial.write_bytes(complete[: len(prefix) + (len(complete) - len(prefix)) // 2])
    with DurableGraph.open(partial) as recovered:
        assert recovered.current_state_id == head
        assert recovered.get_node_attr(episode, "content") == "original"
        assert recovered.get_node_attr(episode, "valid") is True
        assert recovered.build_group_index().fact_groups(identity) == [old_version]
        assert partial.read_bytes() == prefix
        report = recovered.purge_unreferenced()["purge"]
        assert new_version in report["removed_groups"]
        assert old_version not in report["removed_groups"]
    assert original.meta_subgraph(episode).node_attr(0, "value") == 1
