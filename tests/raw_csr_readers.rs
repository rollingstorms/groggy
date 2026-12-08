//! Public raw adjacency readers validate caller-owned buffers, not graph liveness.
use groggy::algorithms::pathfinding::utils::bfs_layers_csr;
use groggy::state::topology::Csr;
use std::collections::VecDeque;

#[test]
fn compatibility_bfs_rejects_out_of_range_source_without_panicking() {
    let csr = Csr {
        offsets: vec![0, 0],
        neighbors: vec![],
    };
    let mut distances = vec![42];
    let mut queue = VecDeque::from([42]);
    assert_eq!(
        bfs_layers_csr(&csr, &[10], 1, &mut distances, &mut queue),
        0
    );
    assert!(distances.is_empty());
    assert!(queue.is_empty());
}

use groggy::algorithms::pathfinding::utils::{
    dijkstra_csr, try_bfs_layers_csr, try_dijkstra_csr, DijkstraState,
};
use std::collections::{BinaryHeap, HashMap};

#[test]
fn malformed_buffers_and_node_mappings_clear_both_algorithms_outputs() {
    let cases = [
        (Csr::default(), vec![], 0),
        (
            Csr {
                offsets: vec![0],
                neighbors: vec![],
            },
            vec![],
            0,
        ),
        (
            Csr {
                offsets: vec![],
                neighbors: vec![0],
            },
            vec![],
            0,
        ),
        (
            Csr {
                offsets: vec![1, 1],
                neighbors: vec![0],
            },
            vec![5],
            0,
        ),
        (
            Csr {
                offsets: vec![0, 2, 1],
                neighbors: vec![0],
            },
            vec![5, 9],
            0,
        ),
        (
            Csr {
                offsets: vec![0, usize::MAX],
                neighbors: vec![],
            },
            vec![5],
            0,
        ),
        (
            Csr {
                offsets: vec![0, 1],
                neighbors: vec![1],
            },
            vec![5],
            0,
        ),
        (
            Csr {
                offsets: vec![0, 0, 0],
                neighbors: vec![],
            },
            vec![5],
            0,
        ),
        (
            Csr {
                offsets: vec![0, 0, 0],
                neighbors: vec![],
            },
            vec![5, 5],
            0,
        ),
        (
            Csr {
                offsets: vec![0, 0],
                neighbors: vec![],
            },
            vec![5],
            1,
        ),
    ];
    for (csr, nodes, source) in cases {
        let mut bfs = vec![88];
        let mut queue = VecDeque::from([88]);
        assert!(try_bfs_layers_csr(&csr, &nodes, source, &mut bfs, &mut queue).is_err());
        assert!(bfs.is_empty() && queue.is_empty());
        let mut distances = vec![88.];
        let mut heap: BinaryHeap<DijkstraState> = BinaryHeap::new();
        assert!(try_dijkstra_csr(&csr, &nodes, source, None, &mut distances, &mut heap).is_err());
        assert!(distances.is_empty() && heap.is_empty());
        assert_eq!(
            dijkstra_csr(&csr, &nodes, source, None, &mut distances, &mut heap),
            0
        );
        assert!(distances.is_empty() && heap.is_empty());
    }
}

#[test]
fn invalid_unreachable_weights_and_accumulated_overflow_reject_without_partial_results() {
    // Row 2 is disconnected from source 0, but its edge is still validated.
    let csr = Csr {
        offsets: vec![0, 1, 1, 2],
        neighbors: vec![1, 2],
    };
    let nodes = [91, 7, 43];
    let mut distances = Vec::with_capacity(3);
    let mut heap: BinaryHeap<DijkstraState> = BinaryHeap::with_capacity(3);
    for bad in [-1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let weights = HashMap::from([((43, 43), bad)]);
        assert!(
            try_dijkstra_csr(&csr, &nodes, 0, Some(&weights), &mut distances, &mut heap).is_err()
        );
        assert!(distances.is_empty() && heap.is_empty());
        assert!(distances.capacity() >= 3 && heap.capacity() >= 3);
    }
    let csr = Csr {
        offsets: vec![0, 1, 2, 2],
        neighbors: vec![1, 2],
    };
    let weights = HashMap::from([((91, 7), f64::MAX), ((7, 43), f64::MAX)]);
    assert!(
        try_dijkstra_csr(&csr, &nodes, 0, Some(&weights), &mut distances, &mut heap)
            .unwrap_err()
            .to_string()
            .contains("overflow")
    );
    assert!(distances.is_empty() && heap.is_empty());
    // An entry outside the supplied topology is not a traversable weight.
    let weights = HashMap::from([((999, 999), f64::NAN)]);
    assert_eq!(
        try_dijkstra_csr(&csr, &nodes, 0, Some(&weights), &mut distances, &mut heap).unwrap(),
        3
    );
    assert_eq!(distances, [0., 1., 2.]);
    assert!(heap.is_empty());
}

#[test]
fn singleton_loops_parallel_occurrences_and_zero_cycles_keep_reusable_buffers() {
    for csr in [
        Csr {
            offsets: vec![0, 0],
            neighbors: vec![],
        },
        Csr {
            offsets: vec![0, 2],
            neighbors: vec![0, 0],
        },
    ] {
        let mut distances = Vec::with_capacity(4);
        let mut queue = VecDeque::with_capacity(4);
        assert_eq!(
            try_bfs_layers_csr(&csr, &[usize::MAX], 0, &mut distances, &mut queue).unwrap(),
            1
        );
        assert_eq!(distances, [0]);
        assert!(queue.is_empty() && distances.capacity() >= 4);
    }
    let csr = Csr {
        offsets: vec![0, 3, 4],
        neighbors: vec![1, 0, 1, 0],
    };
    let weights = HashMap::from([((91, 7), -0.), ((7, 91), 0.)]);
    let mut distances = Vec::with_capacity(4);
    let mut heap: BinaryHeap<DijkstraState> = BinaryHeap::with_capacity(4);
    for _ in 0..3 {
        assert_eq!(
            try_dijkstra_csr(&csr, &[91, 7], 0, Some(&weights), &mut distances, &mut heap).unwrap(),
            2
        );
        assert_eq!(distances, [0., 0.]);
        assert!(heap.is_empty() && distances.capacity() >= 4);
    }
}

#[test]
fn all_small_topologies_match_independent_hop_and_weighted_closure() {
    let nodes = [91, 7, 43]; // Dense row order need not be sorted by ID.
    for reverse in [false, true] {
        for mask in 0u16..512 {
            let mut adjacency = vec![Vec::new(); 3];
            let mut weights = HashMap::new();
            let mut hops = [[f64::INFINITY; 3]; 3];
            let mut costs = hops;
            for u in 0..3 {
                hops[u][u] = 0.;
                costs[u][u] = 0.;
                for v in 0..3 {
                    if mask & (1 << (u * 3 + v)) == 0 {
                        continue;
                    }
                    let weight = ((u + v) % 3) as f64;
                    // Include duplicate occurrences and unsorted rows.
                    adjacency[u].extend([v, v]);
                    weights.insert((nodes[u], nodes[v]), weight);
                    hops[u][v] = hops[u][v].min(1.);
                    costs[u][v] = costs[u][v].min(weight);
                    if reverse {
                        adjacency[v].push(u);
                        weights.insert((nodes[v], nodes[u]), weight);
                        hops[v][u] = hops[v][u].min(1.);
                        costs[v][u] = costs[v][u].min(weight);
                    }
                }
            }
            for k in 0..3 {
                for u in 0..3 {
                    for v in 0..3 {
                        hops[u][v] = hops[u][v].min(hops[u][k] + hops[k][v]);
                        costs[u][v] = costs[u][v].min(costs[u][k] + costs[k][v]);
                    }
                }
            }
            let mut csr = Csr {
                offsets: vec![0],
                neighbors: vec![],
            };
            for mut row in adjacency {
                row.reverse();
                csr.neighbors.extend(row);
                csr.offsets.push(csr.neighbors.len());
            }
            assert!(csr.validate().is_ok());
            for source in 0..3 {
                let mut bfs = Vec::new();
                let mut queue = VecDeque::new();
                let count = try_bfs_layers_csr(&csr, &nodes, source, &mut bfs, &mut queue).unwrap();
                assert_eq!(count, hops[source].iter().filter(|d| d.is_finite()).count());
                for v in 0..3 {
                    assert_eq!(
                        bfs[v],
                        if hops[source][v].is_finite() {
                            hops[source][v] as usize
                        } else {
                            usize::MAX
                        }
                    );
                }
                let mut distances = Vec::new();
                let mut heap = BinaryHeap::new();
                let count = try_dijkstra_csr(
                    &csr,
                    &nodes,
                    source,
                    Some(&weights),
                    &mut distances,
                    &mut heap,
                )
                .unwrap();
                assert_eq!(
                    count,
                    costs[source].iter().filter(|d| d.is_finite()).count()
                );
                assert_eq!(distances, costs[source]);
            }
        }
    }
}

#[test]
fn captured_input_remains_readable_after_owner_deactivation() {
    let mut graph = groggy::Graph::new_with_type(groggy::types::GraphType::Directed);
    let nodes = graph.add_nodes(3).unwrap();
    graph.add_edge(nodes[0], nodes[1]).unwrap();
    graph.add_edge(nodes[1], nodes[2]).unwrap();
    let input = graph.read_view().unwrap().algorithm_input().unwrap();
    graph.remove_node(nodes[1]).unwrap();
    let mut bfs = Vec::new();
    let mut queue = VecDeque::new();
    assert_eq!(
        try_bfs_layers_csr(input.csr(), input.node_ids(), 0, &mut bfs, &mut queue).unwrap(),
        3
    );
    assert_eq!(bfs, [0, 1, 2]);
    assert_eq!(
        input.bfs_distances(nodes[0], None).unwrap(),
        vec![(nodes[0], 0), (nodes[1], 1), (nodes[2], 2)]
    );
    let mut distances = Vec::new();
    let mut heap = BinaryHeap::new();
    assert_eq!(
        try_dijkstra_csr(
            input.csr(),
            input.node_ids(),
            0,
            None,
            &mut distances,
            &mut heap
        )
        .unwrap(),
        3
    );
    assert_eq!(distances, [0., 1., 2.]);
    assert_eq!(
        input.dijkstra_distances(nodes[0], None, None).unwrap(),
        vec![(nodes[0], 0.), (nodes[1], 1.), (nodes[2], 2.)]
    );
}
