//! Groggy - A Modular Graph Library with Git-like Version Control

// Allow remaining clippy lints for now - these can be addressed in future cleanup
#![allow(clippy::needless_range_loop)]
#![allow(clippy::new_without_default)]
#![allow(clippy::too_many_lines)]
#![allow(clippy::module_inception)]
#![allow(clippy::similar_names)]
#![allow(clippy::cast_lossless)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::missing_errors_doc)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::unwrap_or_default)]
#![allow(clippy::map_clone)]
#![allow(clippy::iter_kv_map)]
#![allow(clippy::only_used_in_recursion)]
#![allow(clippy::unnecessary_mut_passed)]
#![allow(clippy::useless_conversion)]
#![allow(clippy::type_complexity)]
#![allow(clippy::for_kv_map)]
#![allow(clippy::derivable_impls)]
#![allow(clippy::unnecessary_cast)]
#![allow(clippy::implicit_saturating_sub)]
#![allow(clippy::unnecessary_map_or)]
#![allow(clippy::get_first)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::format_in_format_args)]
#![allow(clippy::unused_enumerate_index)]
#![allow(clippy::let_and_return)]
//!
//! LIBRARY OVERVIEW:
//! This library provides a comprehensive system for managing graphs with full
//! history tracking, branching, and versioning capabilities. Think "Git for graphs"
//! with high-performance columnar storage and advanced query capabilities.
//!
//! CORE ARCHITECTURE:
//! ```text
//!     ┌─────────────────────────────────────────────────────────┐
//!     │                    Graph (Main API)                    │
//!     │              Smart Coordinator & Facade                │
//!     └─────────────────────┬───────────────────────────────────┘
//!                           │
//!           ┌───────────────┼───────────────┐
//!           │               │               │
//!     ┌─────▼─────┐  ┌─────▼─────┐  ┌─────▼─────┐
//!     │GraphStore │  │ History   │  │  Query    │
//!     │(Storage)  │  │ System    │  │ Engine    │
//!     │           │  │(Git-like) │  │(Analysis) │
//!     └───────────┘  └───────────┘  └───────────┘
//! ```
//!
//! KEY DESIGN PRINCIPLES:
//! - **Immutable History**: All changes are preserved, enabling time-travel
//! - **Columnar Storage**: Efficient bulk operations for ML/analytics workloads
//! - **Content Addressing**: Automatic deduplication of identical changes
//! - **Smart Coordination**: Graph facade manages component interactions intelligently
//! - **Zero-Copy Views**: Read historical states without materializing full copies
//!
//! PERFORMANCE CHARACTERISTICS:
//! - Node/Edge Operations: O(1) amortized
//! - Attribute Access: O(1) with columnar storage
//! - History Operations: O(log n) with content addressing
//! - Query Operations: O(n) with optimizations for common patterns
//! - Memory Usage: Delta-compressed with configurable limits
//!
//! USAGE EXAMPLES:
//!
//! ```rust,no_run
//! use groggy::{Graph, AttrValue};
//!
//! // Create a new graph
//! let mut graph = Graph::new();
//!
//! // Build the graph structure
//! let alice = graph.add_node().unwrap();
//! let bob = graph.add_node().unwrap();
//! let friendship = graph.add_edge(alice, bob).unwrap();
//!
//! // Set rich attributes
//! graph.set_node_attr(alice, "name".to_string(), AttrValue::Text("Alice".to_string())).unwrap();
//! graph.set_node_attr(alice, "age".to_string(), AttrValue::Int(28)).unwrap();
//! graph.set_edge_attr(friendship, "strength".to_string(), AttrValue::Float(0.9)).unwrap();
//!
//! // Explicitly checkpoint the already published state
//! let commit1 = graph.commit("Initial social network".to_string(), "data_team".to_string()).unwrap();
//!
//! // Work with branches like Git
//! graph.create_branch("experiment".to_string()).unwrap();
//! graph.checkout_branch("experiment".to_string()).unwrap();
//!
//! // Make experimental changes
//! let charlie = graph.add_node().unwrap();
//! graph.set_node_attr(charlie, "name".to_string(), AttrValue::Text("Charlie".to_string())).unwrap();
//!
//! // Advanced querying (TODO: Update when NodeFilter API is finalized)
//! // let adults = graph.find_nodes(NodeFilter::AttributeFilter {...}).unwrap();
//!
//! // Time travel - view the graph at any point in history (TODO: Implement)
//! // let historical_view = graph.view_at_commit(commit1).unwrap();
//! // assert_eq!(historical_view.node_count(), 2); // Before Charlie was added
//!
//! // Merge branches with conflict resolution (TODO: Implement)
//! // graph.checkout_branch("main").unwrap();
//! // graph.merge_branch("experiment", "data_team").unwrap();
//! ```
//!
//! ADVANCED FEATURES (TODO: Update when query API is implemented):
//!
//! ```ignore
//! use groggy::{Graph, GraphQuery, AggregationType};
//!
//! let mut graph = Graph::new();
//! // ... build graph ...
//!
//! // Complex analytical queries
//! let query = GraphQuery::builder()
//!     .find_nodes(NodeFilter::Attribute("type", AttributeFilter::Equals("person")))
//!     .aggregate("age", AggregationType::Average)
//!     .group_by("department")
//!     .limit(100)
//!     .build();
//!
//! let results = graph.execute_query(query).unwrap();
//!
//! // Bulk operations for performance
//! let node_ids = graph.add_nodes(1000).unwrap(); // Add 1000 nodes efficiently
//! graph.set_node_attrs_bulk("initialized",
//!     node_ids.iter().map(|&id| (id, AttrValue::Bool(true))).collect()
//! ).unwrap();
//!
//! // Graph analytics
//! let degree_dist = graph.degree_distribution().unwrap();
//! let communities = graph.detect_communities().unwrap();
//! let centrality = graph.compute_centrality(CentralityType::Betweenness).unwrap();
//! ```

// Core type definitions
pub mod errors;
pub mod ownership;
pub mod types;

// Core functionality
pub mod algorithms;
pub mod core; // Core data structures and algorithms // Algorithm runtime and pipeline system

// Reorganized module structure
pub mod entities; // Concrete entity implementations (Node, MetaNode, Edge, MetaEdge)
pub mod query; // Query and traversal functionality
pub mod state; // State management
pub mod storage; // Storage and view types
pub mod subgraphs; // Subgraph types and operations
pub mod temporal; // Temporal snapshot utilities
pub mod traits;
pub mod utils; // Utilities and configuration // Graph entity traits

// Native display formatting/rendering and compatibility frontends
pub mod display;

// Visualization module for interactive graph exploration
pub mod viz;

// Public API
pub mod api {
    pub mod batch;
    pub mod graph;
    pub mod writer;
}

// Re-export commonly used types and the main API
pub use api::batch::{BatchChangeRef, BatchEdgeRef, BatchNodeRef, BatchResult, GraphBatch};
pub use api::graph::{
    EdgeUpsert, ExternalEntityRef, FactIdentity, Graph, GraphMergeOptions, GraphMergeOutcome,
    GraphMergePlan, GraphMergeReadPlan, GraphPublicationOptions, GraphSchema, IntegrityCheckPlan,
    IntegrityReport, NodeUpsert, PoolCompactionOutcome, PoolCompactionPlan, PoolCompactionReport,
    PreparedArchive, PropertyConstraint, PropertyKind, PurgeOutcome, PurgePlan, PurgeReport,
    SchemaViolation, SourceId, StateRestoreMode, StateRestoreOutcome, StateRestorePlan,
    ViewBatchResult, WriteCoordinate, EXTERNAL_ID, LABELS, RELATIONSHIP_TYPE,
};
pub use api::writer::GraphWriter;
pub use errors::{GraphError, GraphResult};
pub use state::change::EdgeEndpointChange;
pub use state::checkpoint::Checkpoint;
pub use state::publication::{ChangeKey, PublicationMetadata, TimestampMicros};
pub use state::{CommitDiffPlan, HistoricalView, HistoryForest, RecordedReadPlan, ViewSummary};
pub use storage::journal::DurableGraph;
pub use types::{
    AttrName, AttrValue, AttrValueType, BranchName, CalendarDate, EdgeId, FixedDuration, NodeId,
    NumericType, StateId, UtcInstant,
};
pub use utils::{convert::*, GraphConfig};
// pub use query::{
//     AttributeFilter, NumericComparison, StringComparison, MultiCriteria, Criterion,
//     filter_nodes_by_attributes, filter_edges_by_attributes,
//     filter_by_numeric_comparison, filter_by_string_comparison, filter_by_multi_criteria,
// };
pub use state::{Branch, BranchInfo, RefManager, TagInfo};
pub use state::{StateMetadata, StateObject};

// Re-export core types for advanced usage
pub use storage::{
    AdjacencyMatrix, AdjacencyMatrixBuilder, Axis, BaseTable, GraphMatrix, GraphPool, JoinType,
    MatrixFormat, MatrixProperties, MatrixType, NumArray,
};

// Backward compatibility alias
pub use state::{ChangeTracker, ColumnDelta, DeltaObject, GraphSpace};
pub use storage::array::NumArray as StatsArray;
pub use subgraphs::{
    AggregationFunction, ComponentSubgraph, FilteredSubgraph, GraphView, HierarchicalOperations,
    MetaNode, NeighborhoodSubgraph, SimilarityMetric,
};
pub use temporal::TemporalSnapshot;

/// Library version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Library name
pub const NAME: &str = env!("CARGO_PKG_NAME");

/// Get library information
pub fn info() -> LibraryInfo {
    LibraryInfo {
        name: NAME.to_string(),
        version: VERSION.to_string(),
        description: "A modular graph and history management library".to_string(),
    }
}

/// Library information
#[derive(Debug, Clone)]
pub struct LibraryInfo {
    pub name: String,
    pub version: String,
    pub description: String,
}

impl LibraryInfo {
    /// Get a formatted string representation
    pub fn banner(&self) -> String {
        format!("{} v{} - {}", self.name, self.version, self.description)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_library_info() {
        let info = info();
        assert_eq!(info.name, NAME);
        assert_eq!(info.version, VERSION);
        assert!(!info.banner().is_empty());
    }

    #[test]
    fn test_basic_integration() {
        // Test that all the main components work together
        let mut graph = Graph::new_manual();

        // Basic graph operations
        let node1 = graph.add_node().unwrap();
        let node2 = graph.add_node().unwrap();
        let edge = graph.add_edge(node1, node2).unwrap();

        // Attributes
        graph
            .set_node_attr(
                node1,
                "name".to_string(),
                AttrValue::Text("Alice".to_string()),
            )
            .unwrap();
        graph
            .set_edge_attr(edge, "weight".to_string(), AttrValue::Float(1.5))
            .unwrap();

        // History
        let _state1 = graph
            .commit("Initial commit".to_string(), "test_user".to_string())
            .unwrap();

        // Branching
        graph.create_branch("test_branch".to_string()).unwrap();
        graph.checkout_branch("test_branch".to_string()).unwrap();

        // More changes
        let node3 = graph.add_node().unwrap();
        graph
            .set_node_attr(node3, "value".to_string(), AttrValue::Int(42))
            .unwrap();
        let _state2 = graph
            .commit("Add node3".to_string(), "test_user".to_string())
            .unwrap();

        // Views
        // TODO: Re-enable when view_at_state is implemented
        // let view = graph.view_at_state(state1).unwrap();
        // assert_eq!(view.state_id(), state1);

        // Stats
        let stats = graph.statistics();
        assert_eq!(stats.node_count, 3);
        assert_eq!(stats.edge_count, 1);
        // TODO: Re-enable when current_branch field is available in statistics
        // assert_eq!(stats.current_branch, "test_branch".to_string());

        // Filtering
        use crate::query::NodeFilter;
        let filter = NodeFilter::AttributeEquals {
            name: "name".to_string(),
            value: AttrValue::Text("Alice".to_string()),
        };
        let filtered = graph.find_nodes(filter).unwrap();
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0], node1);

        // TODO: Re-enable when tag functionality is implemented
        // Tags
        // graph.create_tag("v1.0".to_string(), Some(state2)).unwrap();
        // let tags = graph.list_tags();
        // assert_eq!(tags.len(), 1);
        // assert_eq!(tags[0].name, "v1.0");
        // assert_eq!(tags[0].state_id, state2);
    }

    #[test]
    fn test_error_handling() {
        let mut graph = Graph::new_manual();

        // Test invalid operations
        let result = graph.add_edge(999, 1000);
        assert!(result.is_err());

        let result = graph.get_node_attr(999, &"nonexistent".to_string());
        assert!(result.is_err());

        let result = graph.checkout_branch("nonexistent_branch".to_string());
        assert!(result.is_err());
    }

    // TODO: Re-enable when configuration API is implemented
    // #[test]
    // fn test_configuration() {
    //     let config = GraphConfig::default();
    //     let graph = Graph::with_config(config.clone());
    //
    //     assert_eq!(graph.config().max_states, config.max_states);
    //     assert_eq!(graph.config().enable_gc, config.enable_gc);
    // }
}
