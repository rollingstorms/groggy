//! Bounded retained-history, payload and frozen-source archive workloads.
//! Assertions are part of the measurement: a quick but incorrect read is a failure.
use groggy::{AttrValue as V, BatchEdgeRef as E, BatchNodeRef as N, Graph, GraphBatch};
use serde_json::json;
use std::{collections::HashMap, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    History,
    Payload,
    Groups,
}

impl Case {
    fn parse(value: &str) -> Result<Self> {
        match value {
            "history" => Ok(Self::History),
            "payload" => Ok(Self::Payload),
            "groups" => Ok(Self::Groups),
            _ => Err("case must be history, payload or groups".into()),
        }
    }
}

#[derive(Debug)]
pub struct Config {
    pub case: Case,
    pub nodes: usize,
    pub revisions: usize,
    pub vector_width: usize,
    pub text_bytes: usize,
    pub references_per_revision: usize,
}

impl Config {
    pub fn args() -> Result<Self> {
        // Cargo appends --bench for harness=false executables.
        let args: Vec<_> = std::env::args()
            .skip(1)
            .filter(|arg| arg != "--bench")
            .collect();
        if args.len() != 3 {
            return Err(
                "usage: <history|payload|groups> <nodes divisible by 10> <revisions>".into(),
            );
        }
        let case = Case::parse(&args[0])?;
        let nodes: usize = args[1].parse()?;
        let revisions: usize = args[2].parse()?;
        // Fixture bounds prevent accidental unbounded allocations; no engine budget is implied.
        if nodes < 10 || !nodes.is_multiple_of(10) || !(1..=256).contains(&revisions) {
            return Err(
                "fixture requires nodes >=10 divisible by10 and revisions in1..=256".into(),
            );
        }
        Ok(Self {
            case,
            nodes,
            revisions,
            vector_width: if case == Case::History { 0 } else { 256 },
            text_bytes: if case == Case::History { 0 } else { 1024 },
            references_per_revision: if case == Case::Groups { 4 } else { 0 },
        })
    }
}

fn generation(node: usize, revision: usize) -> usize {
    let residue = node % 10;
    let distance = (revision % 10 + 10 - residue) % 10;
    revision.saturating_sub(distance)
}

fn vector(node: usize, revision: usize, width: usize) -> V {
    V::Float64Vec(
        (0..width)
            .map(|i| node as f64 + revision as f64 / 512.0 + i as f64 / 1024.0)
            .collect(),
    )
}

fn text(node: usize, revision: usize, width: usize) -> V {
    let prefix = format!("node={node:012};revision={revision:04};");
    V::Text(format!("{prefix}{}", "x".repeat(width - prefix.len())))
}

fn batch(config: &Config, revision: usize) -> GraphBatch {
    let seed = revision == 0;
    let mut batch = GraphBatch {
        add_nodes: if seed { config.nodes } else { 0 },
        effective_at: Some(10 + revision as i64 * 10),
        ..Default::default()
    };
    if seed {
        batch.add_edges = (0..config.nodes)
            .map(|i| {
                if config.case == Case::Payload {
                    // Hub with one self-loop, versus low-degree rings in the other fixtures.
                    (N::Added(0), N::Added(i))
                } else {
                    (N::Added(i), N::Added((i + 1) % config.nodes))
                }
            })
            .collect();
    }
    for id in 0..config.nodes {
        if !seed && id % 10 != revision % 10 {
            continue;
        }
        let node = if seed { N::Added(id) } else { N::Existing(id) };
        let edge = if seed { E::Added(id) } else { E::Existing(id) };
        batch
            .node_attrs
            .entry("generation".into())
            .or_default()
            .push((node, V::Int(revision as i64)));
        batch
            .edge_attrs
            .entry("generation".into())
            .or_default()
            .push((edge, V::Int(revision as i64)));
        if config.vector_width > 0 {
            batch
                .node_attrs
                .entry("embedding".into())
                .or_default()
                .push((node, vector(id, revision, config.vector_width)));
            batch
                .node_attrs
                .entry("content".into())
                .or_default()
                .push((node, text(id, revision, config.text_bytes)));
        }
    }
    batch
}

fn verify_view(view: &groggy::GraphView, config: &Config, revision: usize) -> Result<usize> {
    assert_eq!(view.node_count(), config.nodes);
    assert_eq!(view.edge_count(), config.nodes);
    for id in 0..config.nodes {
        let value = V::Int(generation(id, revision) as i64);
        assert_eq!(
            view.node_attr(id, &"generation".into())?,
            Some(value.clone())
        );
        assert_eq!(view.edge_attr(id, &"generation".into())?, Some(value));
        assert_eq!(
            view.edge_endpoints(id)?,
            if config.case == Case::Payload {
                (0, id)
            } else {
                (id, (id + 1) % config.nodes)
            }
        );
        if config.vector_width > 0 {
            let revision = generation(id, revision);
            assert_eq!(
                view.node_attr(id, &"embedding".into())?,
                Some(vector(id, revision, config.vector_width))
            );
            assert_eq!(
                view.node_attr(id, &"content".into())?,
                Some(text(id, revision, config.text_bytes))
            );
        }
    }
    Ok(config.nodes)
}

pub fn run(config: Config, mut checkpoint: impl FnMut(&'static str)) -> Result<serde_json::Value> {
    let start = Instant::now();
    let mut source = Graph::new_directed();
    source.apply_batch(batch(&config, 0), 0, "seed".into(), "bench".into())?;
    source.create_branch("seed".into())?;
    let mut owner = Graph::new_directed();
    let mut groups = Vec::new();
    let mut metadata = Vec::new();
    let mut source_groups_seconds = 0.0;
    let mut revisions_seconds = 0.0;
    let mut captured = None;
    checkpoint("seed");
    for revision in 0..=config.revisions {
        if revision > 0 {
            let start = Instant::now();
            source.apply_batch(
                batch(&config, revision),
                source.current_state_id(),
                "revision".into(),
                "bench".into(),
            )?;
            revisions_seconds += start.elapsed().as_secs_f64();
        }
        if config.case == Case::Groups {
            let start = Instant::now();
            let view = source.read_view()?;
            let mut expected = None;
            for _ in 0..config.references_per_revision {
                let node = owner.create_evidence(
                    &view,
                    HashMap::new(),
                    owner.current_state_id(),
                    Some(10 + revision as i64 * 10),
                )?;
                let Some(V::SubgraphRef(group)) =
                    owner.get_node_attr(node, &"contains_subgraph".into())?
                else {
                    return Err("missing retained reference".into());
                };
                assert!(expected.is_none_or(|previous| previous == group));
                expected = Some(group);
                metadata.push((node, group, revision));
            }
            let group = expected.ok_or("missing group")?;
            assert!(!groups.contains(&group));
            groups.push(group);
            source_groups_seconds += start.elapsed().as_secs_f64();
        }
        if revision == 0 {
            captured = Some(source.read_view()?);
        }
    }
    let setup_seconds = start.elapsed().as_secs_f64();
    checkpoint("revisions_and_groups");
    // An old capture must remain unchanged after all source revisions.
    let mut checked_rows = verify_view(
        captured.as_ref().ok_or("missing initial capture")?,
        &config,
        0,
    )?;
    drop(captured);
    let retained_generation_values = source
        .pool()
        .get_node_attribute_column(&"generation".into())
        .ok_or("missing generation column")?
        .len();
    assert_eq!(
        retained_generation_values,
        config.nodes + config.revisions * (config.nodes / 10)
    );
    let source_id = source.source_id();
    let mut graph = if config.case == Case::Groups {
        // Source owner and read handles must be gone before archive/recovery measurement.
        drop(source);
        owner
    } else {
        drop(owner);
        source
    };
    let expected_head = graph.current_state_id();
    let expected_records = graph.history_records().len();
    let expected_groups = groups.len();
    let expected_nodes = graph.node_count();
    let expected_edges = graph.edge_count();
    assert_eq!(graph.pool().subgraph_count(), expected_groups);
    checkpoint("release_source_and_reads");
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("retained.gga");
    let start = Instant::now();
    graph.save_archive(&path)?;
    let save_seconds = start.elapsed().as_secs_f64();
    checkpoint("archive_save");
    let archive_bytes = std::fs::metadata(&path)?.len();
    drop(graph);
    checkpoint("release_owner");
    let start = Instant::now();
    graph = Graph::load_archive(&path)?;
    let recovery_seconds = start.elapsed().as_secs_f64();
    checkpoint("archive_recovery");
    assert_eq!(graph.current_state_id(), expected_head);
    assert_eq!(graph.history_records().len(), expected_records);
    assert_eq!(graph.node_count(), expected_nodes);
    assert_eq!(graph.edge_count(), expected_edges);
    assert_eq!(graph.pool().subgraph_count(), expected_groups);
    let start = Instant::now();
    if config.case == Case::Groups {
        let index = graph.build_group_index()?;
        let mut actual = index.group_ids();
        actual.sort_unstable();
        groups.sort_unstable();
        assert_eq!(actual, groups);
        for (node, group, revision) in metadata {
            assert_eq!(
                graph.get_node_attr(node, &"contains_subgraph".into())?,
                Some(V::SubgraphRef(group))
            );
            let view = index.group_view(group)?;
            assert_eq!(view.source_id(), source_id);
            checked_rows += verify_view(&view, &config, revision)?;
        }
    } else {
        checked_rows += verify_view(&graph.read_view()?, &config, config.revisions)?;
        for revision in [0, config.revisions / 2, config.revisions] {
            let view = graph.read_view_at(10 + revision as i64 * 10, None)?;
            checked_rows += verify_view(&view, &config, revision)?;
        }
        graph.checkout_branch("seed".into())?;
        checked_rows += verify_view(&graph.read_view()?, &config, 0)?;
    }
    let validation_seconds = start.elapsed().as_secs_f64();
    checkpoint("recovered_checks");
    drop(graph);
    checkpoint("release_recovered_owner");
    Ok(json!({
        "case":format!("{:?}", config.case).to_lowercase(),"source_nodes":config.nodes,"source_edges":config.nodes,
        "revisions":config.revisions,"changed_fraction_per_revision":0.1,
        "vector_width":config.vector_width,"text_utf8_bytes":config.text_bytes,
        "references_per_revision":config.references_per_revision,"retained_groups":expected_groups,
        "owner_nodes":expected_nodes,"owner_edges":expected_edges,"history_records":expected_records,
        "retained_generation_values_in_source":retained_generation_values,"checked_node_rows":checked_rows,
        "setup_seconds":setup_seconds,"revisions_seconds":revisions_seconds,"source_groups_seconds":source_groups_seconds,
        "archive_save_seconds":save_seconds,"archive_recovery_seconds":recovery_seconds,
        "recovered_validation_seconds":validation_seconds,"archive_bytes":archive_bytes,
        "scope":"full retained archive; release source/captured views before save and original owner before reopen; save includes sync and full validation; recovery validates all retained data; explicit post-recovery checks separate; no journal throughput, power-loss certification or general budget"
    }))
}
