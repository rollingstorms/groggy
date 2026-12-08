"""Upsert no-op detection must preserve exact accepted floating payloads."""

import struct

import pytest

from groggy import DurableGraph, Graph


def from_bits(bits):
    return struct.unpack("!d", struct.pack("!Q", bits))[0]


def bits(value):
    values = value if isinstance(value, list) else [value]
    return [struct.pack("!d", item) for item in values]


PAIRS = [
    (0.0, -0.0),
    (from_bits(0x7FF8000000000001), from_bits(0x7FF800000000007B)),
    ([0.0], [-0.0]),
    ([from_bits(0x7FF8000000000001)], [from_bits(0x7FF800000000007B)]),
]


@pytest.mark.parametrize("manual", [False, True])
@pytest.mark.parametrize("before,after", PAIRS)
def test_graph_upserts_preserve_exact_changes_and_skip_exact_repeats(
    manual, before, after
):
    graph = Graph(manual=manual)
    graph.upsert_nodes([{"external_id": "node", "payload": before}])
    graph.upsert_edges(
        [{"external_id": "edge", "source": 0, "target": 0, "payload": before}]
    )
    first = graph.commit("before", "test")
    old = graph.snapshot_at_commit(first)
    node = {"external_id": "node", "payload": after}
    edge = {"external_id": "edge", "source": 0, "target": 0, "payload": after}
    graph.upsert_nodes([node])
    graph.upsert_edges([edge])
    last = graph.commit("after", "test")
    assert last != first
    assert bits(graph.get_node_attr(0, "payload")) == bits(after)
    assert bits(graph.get_edge_attr(0, "payload")) == bits(after)
    assert bits(old.node_attr(0, "payload").value) == bits(before)
    assert bits(old.edge_attr(0, "payload").value) == bits(before)
    graph.upsert_nodes([node])
    graph.upsert_edges([edge])
    assert graph.current_state_id == last
    assert not graph.has_uncommitted_changes()


@pytest.mark.parametrize("before,after", PAIRS)
def test_durable_upserts_replay_exact_changes_and_skip_journal_writes(
    tmp_path, before, after
):
    path = tmp_path / "payload.ggj"
    with DurableGraph.create(path) as graph:
        writer = graph.writer()
        writer.upsert_nodes([{"external_id": "node", "payload": before}])
        writer.upsert_edges(
            [{"external_id": "edge", "source": 0, "target": 0, "payload": before}]
        )
        node = {"external_id": "node", "payload": after}
        edge = {"external_id": "edge", "source": 0, "target": 0, "payload": after}
        writer.upsert_nodes([node])
        writer.upsert_edges([edge])
        state = writer.state_id
        recorded = path.read_bytes()
        writer.upsert_nodes([node])
        writer.upsert_edges([edge])
        assert writer.state_id == state
        assert path.read_bytes() == recorded
    with DurableGraph.open(path) as graph:
        assert graph.current_state_id == state
        assert bits(graph.get_node_attr(0, "payload")) == bits(after)
        assert bits(graph.get_edge_attr(0, "payload")) == bits(after)
