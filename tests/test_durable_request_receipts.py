"""Durable mixed-batch retries return original IDs without another acceptance."""

import os

import pytest

from groggy import DurableGraph, GraphBatch


def proposal(value=1):
    batch = GraphBatch(effective_at=-7)
    a = batch.add_node(value=value)
    b = batch.add_node(value=2)
    batch.add_edge(a, b, weight=0.5)
    return batch


def test_retry_reopen_checkpoint_backup_and_writer_state(tmp_path):
    path = tmp_path / "requests.ggj"
    with DurableGraph.create(path) as graph:
        writer = graph.writer(author="test")
        first = writer.apply_batch(proposal(), "ingest", request_id="episode")
        later = writer.add_node(value=3)
        head = graph.current_state_id
        before = path.read_bytes()
        assert writer.apply_batch(proposal(), "ingest", request_id="episode") == first
        assert graph.current_state_id == head
        assert writer.state_id == first["state_id"]
        assert path.read_bytes() == before
        with pytest.raises(ValueError):
            writer.add_node(value=4)
        writer.refresh()
        with pytest.raises(ValueError, match="different contents"):
            writer.apply_batch(proposal(9), "ingest", request_id="episode")
        if os.name == "posix":
            graph.checkpoint_storage(expected_state=head)
        graph.backup(tmp_path / "backup.ggj")
    for source in [path, tmp_path / "backup.ggj"]:
        with DurableGraph.open(source) as graph:
            before = source.read_bytes()
            result = graph.apply_batch(
                proposal(), 0, "ingest", "test", request_id="episode"
            )
            assert result == first
            assert graph.current_state_id == head
            assert source.read_bytes() == before
            assert graph.forget_request("episode", head)
            assert not graph.forget_request("episode", head)
            result = graph.apply_batch(
                proposal(), head, "ingest", "test", request_id="episode"
            )
            assert result["added_nodes"][0] > later


def test_empty_key_invalid_batch_and_foreign_coordinate_do_not_consume_ids(tmp_path):
    with DurableGraph.create(tmp_path / "r.ggj") as graph:
        with pytest.raises(ValueError, match="must not be empty"):
            graph.apply_batch(proposal(), 0, "m", "a", request_id="")
        bad = GraphBatch()
        bad.remove_node(99)
        with pytest.raises(ValueError):
            graph.apply_batch(bad, 0, "m", "a", request_id="key")
        first = graph.apply_batch(proposal(), 0, "m", "a", request_id="key")
        assert first["added_nodes"] == [0, 1]
        coordinate = graph.write_coordinate()
    with DurableGraph.open(tmp_path / "r.ggj") as graph:
        with pytest.raises(ValueError, match="Foreign write coordinate"):
            graph.apply_batch(
                proposal(),
                0,
                "m",
                "a",
                request_id="key",
                expected_coordinate=coordinate,
            )
        assert graph.apply_batch(proposal(), 0, "m", "a", request_id="key") == first


@pytest.mark.parametrize("value", [True, 1.0, None])
def test_exact_typed_contents_reject_same_key_with_other_logical_values(
    tmp_path, value
):
    with DurableGraph.create(tmp_path / "r.ggj") as graph:
        graph.apply_batch(proposal(1), 0, "m", "a", request_id="key")
        before = (tmp_path / "r.ggj").read_bytes()
        with pytest.raises(ValueError, match="different contents"):
            graph.apply_batch(proposal(value), 0, "m", "a", request_id="key")
        assert (tmp_path / "r.ggj").read_bytes() == before
