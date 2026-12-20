//! Binary, checksummed, append-only transaction storage for checked publications.
//! One locked writer owns the file. Successful writes sync the journal before
//! publishing memory; recovery replays only complete, validated records.
mod baseline;
mod checkpoint;
mod merge;
mod receipts;
mod restore;
pub use receipts::BatchRequest;
use receipts::{RequestReceipt, RequestReceipts};
mod verification;
pub use checkpoint::StorageCheckpointReport;
pub use verification::{
    StorageIntegrityReport, StorageVerificationOutcome, StorageVerificationPlan,
};

use super::retained_group as value_codec;
use crate::{
    BatchChangeRef, BatchEdgeRef, BatchNodeRef, BatchResult, Graph, GraphBatch, GraphConfig,
    GraphError, GraphResult, GraphSchema, PublicationMetadata, StateId, TimestampMicros,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"GROGGYJ1";
const FRAME: &[u8; 8] = b"GFRAME01";
const HEADER_SIZE: usize = 32;
const MAX_RECORD: usize = 256 * 1024 * 1024;

fn validate_group_refs<'a>(
    graph: &Graph,
    values: impl Iterator<Item = &'a crate::AttrValue>,
) -> GraphResult<()> {
    let groups = graph.pool().retained_groups();
    for value in values {
        if let crate::AttrValue::SubgraphRef(id) = value {
            if !groups.contains_key(id) {
                return Err(invalid(format!(
                    "SubgraphRef {id} requires a persisted frozen group"
                )));
            }
        }
    }
    Ok(())
}
fn install_meta_kinds(
    prepared: &mut crate::api::batch::PreparedPublication,
    first: usize,
    positions: &[usize],
) -> GraphResult<()> {
    let mut seen = std::collections::HashSet::new();
    for &position in positions {
        if position >= prepared.batch.add_nodes || !seen.insert(position) {
            return Err(invalid("Invalid stored meta-node position"));
        }
        let id = first + position;
        if !prepared
            .batch
            .node_attrs
            .get("contains_subgraph")
            .is_some_and(|rows| {
                rows.iter().any(|(node, value)| {
                    *node == id && matches!(value, crate::AttrValue::SubgraphRef(_))
                })
            })
        {
            return Err(invalid("Stored meta-node lacks a group reference"));
        }
    }
    if !positions.is_empty() {
        prepared.batch.node_attrs.insert(
            "entity_type".into(),
            positions
                .iter()
                .map(|&position| (first + position, crate::AttrValue::Text("meta".into())))
                .collect(),
        );
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredBatch {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    sources: Vec<(
        crate::types::SubgraphId,
        super::retained_group::GroupDocument,
    )>,
    add_nodes: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    meta_nodes: Vec<usize>,
    add_edges: Vec<(BatchNodeRef, BatchNodeRef)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    edge_endpoints: Vec<(usize, BatchNodeRef, BatchNodeRef)>,
    node_attrs: BTreeMap<String, Vec<(BatchNodeRef, Value)>>,
    edge_attrs: BTreeMap<String, Vec<(BatchEdgeRef, Value)>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    unset_node_attrs: BTreeMap<String, Vec<BatchNodeRef>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    unset_edge_attrs: BTreeMap<String, Vec<BatchEdgeRef>>,
    remove_nodes: Vec<BatchNodeRef>,
    remove_edges: Vec<BatchEdgeRef>,
    node_external_ids: Vec<(BatchNodeRef, String)>,
    edge_external_ids: Vec<(BatchEdgeRef, String)>,
    effective_at: Option<TimestampMicros>,
    change_times: Vec<(BatchChangeRef, TimestampMicros)>,
}
impl StoredBatch {
    fn encode(batch: &GraphBatch) -> GraphResult<Self> {
        Ok(Self {
            sources: Vec::new(),
            add_nodes: batch.add_nodes,
            meta_nodes: Vec::new(),
            add_edges: batch.add_edges.clone(),
            edge_endpoints: batch.edge_endpoints.clone(),
            node_attrs: batch
                .node_attrs
                .iter()
                .map(|(name, values)| {
                    Ok((
                        name.clone(),
                        values
                            .iter()
                            .map(|(id, value)| Ok((*id, value_codec::encode(value)?)))
                            .collect::<GraphResult<_>>()?,
                    ))
                })
                .collect::<GraphResult<_>>()?,
            edge_attrs: batch
                .edge_attrs
                .iter()
                .map(|(name, values)| {
                    Ok((
                        name.clone(),
                        values
                            .iter()
                            .map(|(id, value)| Ok((*id, value_codec::encode(value)?)))
                            .collect::<GraphResult<_>>()?,
                    ))
                })
                .collect::<GraphResult<_>>()?,
            unset_node_attrs: batch.unset_node_attrs.clone().into_iter().collect(),
            unset_edge_attrs: batch.unset_edge_attrs.clone().into_iter().collect(),
            remove_nodes: batch.remove_nodes.clone(),
            remove_edges: batch.remove_edges.clone(),
            node_external_ids: batch.node_external_ids.clone(),
            edge_external_ids: batch.edge_external_ids.clone(),
            effective_at: batch.effective_at,
            change_times: batch.change_times.clone(),
        })
    }
    fn decode(self) -> GraphResult<GraphBatch> {
        Ok(GraphBatch {
            add_nodes: self.add_nodes,
            add_edges: self.add_edges,
            edge_endpoints: self.edge_endpoints,
            node_attrs: self
                .node_attrs
                .into_iter()
                .map(|(name, values)| {
                    Ok((
                        name,
                        values
                            .into_iter()
                            .map(|(id, value)| Ok((id, value_codec::decode(value)?)))
                            .collect::<GraphResult<_>>()?,
                    ))
                })
                .collect::<GraphResult<_>>()?,
            edge_attrs: self
                .edge_attrs
                .into_iter()
                .map(|(name, values)| {
                    Ok((
                        name,
                        values
                            .into_iter()
                            .map(|(id, value)| Ok((id, value_codec::decode(value)?)))
                            .collect::<GraphResult<_>>()?,
                    ))
                })
                .collect::<GraphResult<_>>()?,
            unset_node_attrs: self.unset_node_attrs.into_iter().collect(),
            unset_edge_attrs: self.unset_edge_attrs.into_iter().collect(),
            remove_nodes: self.remove_nodes,
            remove_edges: self.remove_edges,
            node_external_ids: self.node_external_ids,
            edge_external_ids: self.edge_external_ids,
            effective_at: self.effective_at,
            change_times: self.change_times,
        })
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Record {
    InitArchive {
        archive: Box<crate::api::graph::archive::GraphArchive>,
        schema: Option<GraphSchema>,
        #[serde(default)]
        schema_revision: u64,
        #[serde(
            default,
            skip_serializing_if = "BTreeMap::is_empty",
            deserialize_with = "receipts::deserialize_catalog"
        )]
        requests: RequestReceipts,
    },
    Init {
        config: GraphConfig,
        schema: Option<GraphSchema>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_id: Option<crate::SourceId>,
    },
    QualifySource {
        source_id: crate::SourceId,
    },
    ForgetRequest {
        id: String,
    },
    Batch {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        expected_state: StateId,
        batch: Box<StoredBatch>,
        metadata: PublicationMetadata,
        message: String,
        author: String,
        additional_schema: Option<GraphSchema>,
    },
    Merge {
        resolved: Box<merge::StoredMerge>,
        options: crate::GraphMergeOptions,
        metadata: PublicationMetadata,
        message: String,
        author: String,
        additional_schema: Option<GraphSchema>,
    },
    RetainGroups {
        groups: Vec<(
            crate::types::SubgraphId,
            super::retained_group::GroupDocument,
        )>,
    },
    CreateBranch {
        name: String,
    },
    CheckoutBranch {
        name: String,
    },
    TrackedRestore {
        expected_state: StateId,
        target_state: StateId,
        branch: String,
        options: crate::GraphMergeOptions,
        metadata: PublicationMetadata,
        message: String,
        author: String,
        additional_schema: Option<GraphSchema>,
    },
    RestoreState {
        expected_state: StateId,
        target_state: StateId,
        branch: String,
        additional_schema: Option<GraphSchema>,
    },
    CollectHistory {
        expected_state: StateId,
        branch: Option<String>,
        removed: Vec<StateId>,
    },
    Schema {
        schema: Option<GraphSchema>,
        revision: u64,
    },
    Checkpoint {
        record: crate::Checkpoint,
    },
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    sequence: u64,
    record: Record,
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
enum Failure {
    BeforeHeader,
    AfterHeader,
    AfterPayload,
    AfterSync,
    Rollback,
}

/// A single-writer durable graph. Normal mutation is available only through
/// validated publications; no mutable Graph handle is exposed.
/// The binary journal retains all accepted batches, branches and schema policy.
pub struct DurableGraph {
    graph: Graph,
    file: File,
    path: PathBuf,
    schema: Option<GraphSchema>,
    schema_revision: u64,
    next_sequence: u64,
    requests: RequestReceipts,
    poisoned: bool,
    recovered_tail_bytes: u64,
    #[cfg(test)]
    failure: Option<Failure>,
    #[cfg(test)]
    checkpoint_failure: Option<checkpoint::CheckpointFailure>,
}
fn invalid(message: impl std::fmt::Display) -> GraphError {
    GraphError::InvalidInput(format!("Invalid graph journal: {message}"))
}
fn io_error(path: &Path, operation: &str, error: impl std::fmt::Display) -> GraphError {
    GraphError::IoError {
        operation: operation.into(),
        path: path.to_string_lossy().into(),
        underlying_error: error.to_string(),
    }
}
fn lock(file: &File, path: &Path) -> GraphResult<()> {
    file.try_lock()
        .map_err(|e| io_error(path, "lock_graph_journal", e))
}
fn encode(entry: &Entry) -> GraphResult<Vec<u8>> {
    encode_record(entry.sequence, &entry.record)
}
fn encode_record(sequence: u64, record: &Record) -> GraphResult<Vec<u8>> {
    #[derive(Serialize)]
    struct EntryRef<'a> {
        sequence: u64,
        record: &'a Record,
    }
    let entry = EntryRef { sequence, record };
    let mut payload = Vec::new();
    ciborium::ser::into_writer(&entry, &mut payload).map_err(invalid)?;
    if payload.len() > MAX_RECORD {
        return Err(invalid("record exceeds 256 MiB limit"));
    }
    let length = payload.len() as u64;
    let mut frame = Vec::with_capacity(HEADER_SIZE + payload.len());
    frame.extend_from_slice(FRAME);
    frame.extend_from_slice(&length.to_le_bytes());
    frame.extend_from_slice(&(!length).to_le_bytes());
    frame.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&payload).to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}
impl DurableGraph {
    /// Create a new binary journal. Existing files are never overwritten.
    pub fn create(
        path: &Path,
        config: GraphConfig,
        schema: Option<GraphSchema>,
    ) -> GraphResult<Self> {
        config.validate().map_err(invalid)?;
        let graph = Graph::with_config_manual(config.clone())?;
        let source_id = graph.source_id();
        Self::create_initialized(
            path,
            graph,
            schema.clone(),
            Record::Init {
                config,
                schema,
                source_id,
            },
        )
    }

    /// Start a new journal from a complete clean graph, preserving retained history,
    /// raw columns, inactive identities and allocation. Source ownership is unchanged.
    /// Existing files are never overwritten; the baseline is one synced logical record,
    /// streamed into bounded physical fragments when larger than 8 MiB.
    pub fn create_from_graph(
        path: &Path,
        source: &Graph,
        schema: Option<GraphSchema>,
    ) -> GraphResult<Self> {
        let archive = source.archive_document()?;
        let graph = archive.clone().restore()?;
        Self::create_initialized(
            path,
            graph,
            schema.clone(),
            Record::InitArchive {
                archive: Box::new(archive),
                schema,
                schema_revision: 0,
                requests: BTreeMap::new(),
            },
        )
    }

    fn create_initialized(
        path: &Path,
        graph: Graph,
        schema: Option<GraphSchema>,
        record: Record,
    ) -> GraphResult<Self> {
        if let Some(schema) = &schema {
            graph.check_schema_policy(schema)?;
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut temporary = tempfile::NamedTempFile::new_in(parent)
            .map_err(|e| io_error(path, "prepare_graph_journal", e))?;
        temporary
            .write_all(MAGIC)
            .map_err(|e| io_error(path, "write_journal_header", e))?;
        baseline::write_initial_record(&mut temporary, &record)?;
        temporary
            .as_file()
            .sync_all()
            .map_err(|e| io_error(path, "sync_initialization", e))?;
        lock(temporary.as_file(), path)?;
        let file = temporary
            .persist_noclobber(path)
            .map_err(|e| io_error(path, "create_graph_journal", e.error))?;
        let mut store = Self {
            graph,
            file,
            path: path.into(),
            schema: schema.clone(),
            schema_revision: 0,
            next_sequence: 0,
            requests: BTreeMap::new(),
            poisoned: false,
            recovered_tail_bytes: 0,
            #[cfg(test)]
            failure: None,
            #[cfg(test)]
            checkpoint_failure: None,
        };
        store.next_sequence = 1;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        crate::storage::filesystem::sync_directory(parent)
            .map_err(|e| io_error(parent, "sync_journal_directory", e))?;
        Ok(store)
    }
    /// Explicitly qualify legacy allocation identity in a synced metadata record.
    /// Existing namespace returns unchanged without appending or publishing.
    pub fn initialize_source_identity(&mut self) -> GraphResult<crate::SourceId> {
        self.ready()?;
        if let Some(id) = self.graph.source_id() {
            return Ok(id);
        }
        let id = crate::SourceId::new();
        self.append(Record::QualifySource { source_id: id })?;
        self.graph.install_source_identity(Some(id));
        Ok(id)
    }
    /// Reopen under an exclusive OS file lock. A partial final frame is discarded;
    /// complete checksum failures, bad versions and semantic corruption are errors.
    pub fn open(path: &Path) -> GraphResult<Self> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|e| io_error(path, "open_graph_journal", e))?;
        lock(&file, path)?;
        let RecoveredJournal {
            graph,
            schema,
            schema_revision,
            requests,
            sequence,
            length,
            position,
        } = read_journal(&mut file, path)?;
        let recovered_tail_bytes = length - position;
        if recovered_tail_bytes > 0 {
            file.set_len(position)
                .and_then(|_| file.sync_all())
                .map_err(|e| io_error(path, "truncate_incomplete_journal_tail", e))?;
        }
        file.seek(SeekFrom::End(0))
            .map_err(|e| io_error(path, "seek_journal", e))?;
        Ok(Self {
            graph,
            file,
            path: path.into(),
            schema,
            schema_revision,
            next_sequence: sequence,
            requests,
            poisoned: false,
            recovered_tail_bytes,
            #[cfg(test)]
            failure: None,
            #[cfg(test)]
            checkpoint_failure: None,
        })
    }
    fn ready(&self) -> GraphResult<()> {
        if self.poisoned {
            Err(invalid(
                "store requires reopen after an indeterminate publication failure",
            ))
        } else {
            Ok(())
        }
    }
    fn write_frame(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        #[cfg(test)]
        if self.failure == Some(Failure::BeforeHeader) {
            return Err(std::io::Error::other("injected before header"));
        }
        self.file.write_all(&bytes[..HEADER_SIZE])?;
        #[cfg(test)]
        if self.failure == Some(Failure::AfterHeader) {
            return Err(std::io::Error::other("injected after header"));
        }
        self.file.write_all(&bytes[HEADER_SIZE..])?;
        #[cfg(test)]
        if self.failure == Some(Failure::AfterPayload) {
            return Err(std::io::Error::other("injected after payload"));
        }
        self.file.sync_all()?;
        #[cfg(test)]
        if matches!(self.failure, Some(Failure::AfterSync | Failure::Rollback)) {
            return Err(std::io::Error::other("injected after sync"));
        }
        Ok(())
    }
    fn rollback_append(&mut self, offset: u64) -> std::io::Result<()> {
        #[cfg(test)]
        if self.failure == Some(Failure::Rollback) {
            return Err(std::io::Error::other("injected rollback failure"));
        }
        self.file.set_len(offset).and_then(|_| self.file.sync_all())
    }
    fn append(&mut self, record: Record) -> GraphResult<()> {
        self.ready()?;
        if self.next_sequence == u64::MAX {
            return Err(invalid("sequence exhausted"));
        }
        let bytes = encode(&Entry {
            sequence: self.next_sequence,
            record,
        })?;
        let start = self
            .file
            .seek(SeekFrom::End(0))
            .map_err(|e| io_error(&self.path, "seek_journal", e))?;
        if let Err(error) = self.write_frame(&bytes) {
            if let Err(rollback) = self.rollback_append(start) {
                self.poisoned = true;
                return Err(io_error(
                    &self.path,
                    "indeterminate_journal_write",
                    format!("{error}; rollback failed: {rollback}; reopen required"),
                ));
            }
            return Err(io_error(&self.path, "append_graph_journal", error));
        }
        self.next_sequence += 1;
        Ok(())
    }
    fn replay(
        graph: &mut Graph,
        schema: &mut Option<GraphSchema>,
        revision: &mut u64,
        requests: &mut RequestReceipts,
        record: Record,
    ) -> GraphResult<()> {
        match record {
            Record::QualifySource { source_id } => {
                if graph.source_id().is_some() {
                    return Err(invalid("Source identity is already initialized"));
                }
                graph.install_source_identity(Some(source_id));
            }
            Record::ForgetRequest { id } => {
                if requests.remove(&id).is_none() {
                    return Err(invalid("unknown forgotten request"));
                }
            }
            Record::Batch {
                request_id,
                expected_state,
                mut batch,
                metadata,
                message,
                author,
                additional_schema,
            } => {
                let request = request_id
                    .map(|id| {
                        receipts::validate_key(&id)?;
                        if requests.contains_key(&id) {
                            return Err(invalid("duplicate request execution"));
                        }
                        let payload = receipts::payload(
                            &batch,
                            &message,
                            &author,
                            additional_schema.as_ref(),
                        )?;
                        Ok((id, payload))
                    })
                    .transpose()?;
                if !batch.sources.is_empty() {
                    if batch
                        .sources
                        .iter()
                        .any(|(_, source)| !source.has_source_identity())
                    {
                        return Err(invalid(
                            "Evidence batch contains an unqualified source revision",
                        ));
                    }
                    let documents = std::mem::take(&mut batch.sources);
                    let groups = graph.pool_mut().prepare_group_documents(documents)?;
                    for source in groups {
                        graph.pool_mut().install_stored_subgraph(source);
                    }
                }
                let meta_nodes = batch.meta_nodes.clone();
                let batch = batch.decode()?;
                validate_group_refs(
                    graph,
                    batch
                        .node_attrs
                        .values()
                        .flatten()
                        .map(|(_, v)| v)
                        .chain(batch.edge_attrs.values().flatten().map(|(_, v)| v)),
                )?;
                let first_node = graph.pool().statistics().node_count;
                let mut prepared = graph.prepare_publication_with_additional_schema_at(
                    batch,
                    expected_state,
                    schema.as_ref(),
                    additional_schema.as_ref(),
                    Some(metadata.recorded_at),
                )?;
                install_meta_kinds(&mut prepared, first_node, &meta_nodes)?;
                graph.restore_publication_clock(&mut prepared, metadata)?;
                let result = graph.execute_publication(prepared, message, author)?;
                if let Some((id, payload)) = request {
                    requests.insert(id, RequestReceipt { payload, result });
                }
            }
            Record::Merge {
                resolved,
                options,
                metadata,
                message,
                author,
                additional_schema,
            } => {
                let outcome = resolved.outcome(graph)?;
                let prepared = graph.prepare_merge_publication(
                    outcome,
                    &options,
                    schema.as_ref(),
                    additional_schema.as_ref(),
                    Some(metadata.recorded_at),
                )?;
                if metadata != prepared.metadata {
                    return Err(invalid(
                        "merge publication metadata does not match resolved changes",
                    ));
                }
                graph.execute_merge_publication(prepared, message, author)?;
            }
            Record::RetainGroups { groups } => {
                let prepared = graph.pool_mut().prepare_group_documents(groups)?;
                for group in prepared {
                    graph.pool_mut().install_stored_subgraph(group);
                }
            }
            Record::CreateBranch { name } => graph.create_branch(name)?,
            Record::CheckoutBranch { name } => {
                graph.checkout_branch(name)?;
                if let Some(schema) = schema {
                    graph.check_schema_policy(schema)?;
                }
            }
            Record::TrackedRestore {
                expected_state,
                target_state,
                branch,
                options,
                metadata,
                message,
                author,
                additional_schema,
            } => {
                let outcome = graph
                    .prepare_state_restore(
                        target_state,
                        expected_state,
                        crate::StateRestoreMode::Tracked,
                    )?
                    .execute()?;
                if outcome.branch() != branch {
                    return Err(invalid(
                        "tracked restoration branch differs from selected branch",
                    ));
                }
                let prepared = graph.prepare_tracked_restore(
                    outcome,
                    &options,
                    schema.as_ref(),
                    additional_schema.as_ref(),
                    Some(metadata.recorded_at),
                )?;
                if prepared.metadata != metadata {
                    return Err(invalid(
                        "tracked restoration metadata differs from actual changes",
                    ));
                }
                graph.execute_snapshot_publication(prepared, message, author)?;
            }
            Record::RestoreState {
                expected_state,
                target_state,
                branch,
                additional_schema,
            } => {
                let outcome = graph
                    .prepare_state_restore(
                        target_state,
                        expected_state,
                        crate::StateRestoreMode::Switch,
                    )?
                    .execute()?;
                if outcome.branch() != branch {
                    return Err(invalid("restoration branch differs from selected branch"));
                }
                let bindings = graph.validate_state_restore(&outcome, schema.as_ref())?;
                if let Some(policy) = additional_schema {
                    outcome.check_schema(&policy)?;
                }
                graph.install_validated_state_restore(outcome, bindings)?;
            }
            Record::CollectHistory {
                expected_state,
                branch,
                removed,
            } => {
                graph.validate_write_head(expected_state)?;
                let prepared = graph.prepare_history_collection(branch)?;
                if prepared.removed != removed {
                    return Err(invalid(
                        "history collection does not match retained references",
                    ));
                }
                graph.execute_history_collection(prepared)?;
            }
            Record::Schema {
                schema: policy,
                revision: next,
            } => {
                if revision.checked_add(1) != Some(next) {
                    return Err(invalid("invalid schema revision"));
                }
                if let Some(schema) = &policy {
                    graph.check_schema_policy(schema)?;
                }
                *schema = policy;
                *revision = next;
            }
            Record::Checkpoint { record } => graph.record_checkpoint(record)?,
            Record::Init { .. } | Record::InitArchive { .. } => {
                return Err(invalid("duplicate initialization"))
            }
        }
        Ok(())
    }
    /// Copy all accepted history to a separately recoverable journal.
    /// The destination must not exist. A synced sibling temporary file is
    /// published without replacing existing files, then its directory is synced.
    /// A directory-sync error can leave a complete destination: reconcile it
    /// before retrying. The source graph and its journal remain unchanged.
    pub fn backup(&mut self, destination: &Path) -> GraphResult<()> {
        self.ready()?;
        self.graph
            .validate_write_head(self.graph.current_state_id())?;
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut temporary = tempfile::NamedTempFile::new_in(parent)
            .map_err(|e| io_error(destination, "create_backup_temporary", e))?;
        let mut source = self
            .file
            .try_clone()
            .map_err(|e| io_error(&self.path, "clone_journal_for_backup", e))?;
        source
            .seek(SeekFrom::Start(0))
            .map_err(|e| io_error(&self.path, "seek_backup_source", e))?;
        std::io::copy(&mut source, temporary.as_file_mut())
            .and_then(|_| temporary.as_file().sync_all())
            .map_err(|e| io_error(destination, "copy_and_sync_backup", e))?;
        // Verify the copied record stream before exposing its destination name.
        // This also rejects a corrupt source without poisoning or replacing it.
        let verified = Self::open(temporary.path())?;
        if verified.recovered_tail_bytes() != 0 {
            return Err(invalid("backup source has an incomplete journal tail"));
        }
        drop(verified);
        temporary
            .persist_noclobber(destination)
            .map_err(|e| io_error(destination, "publish_backup_without_overwrite", e.error))?;
        crate::storage::filesystem::sync_directory(parent)
            .map_err(|e| io_error(parent, "sync_backup_directory", e))?;
        Ok(())
    }

    /// Read through a checked immutable handle; failed durable execution requires reopening.
    pub fn graph(&self) -> GraphResult<&Graph> {
        self.ready()?;
        Ok(&self.graph)
    }
    /// Number of discarded bytes from a partial final frame on the last open.
    pub fn recovered_tail_bytes(&self) -> u64 {
        self.recovered_tail_bytes
    }
    /// Installed policy revision, persisted independently of data version IDs.
    pub fn schema_revision(&self) -> u64 {
        self.schema_revision
    }
    /// Current installed schema. Mutation requires set_schema and a durable journal record.
    pub fn schema(&self) -> Option<&GraphSchema> {
        self.schema.as_ref()
    }
    /// Persist and sync an accepted transaction before publishing its in-memory state.
    pub fn apply_batch(
        &mut self,
        batch: GraphBatch,
        expected_state: StateId,
        message: String,
        author: String,
    ) -> GraphResult<BatchResult> {
        self.apply_batch_with_schema(batch, expected_state, message, author, None)
    }

    /// An optional stricter per-call policy is checked in addition to the installed policy.
    pub fn apply_batch_with_schema(
        &mut self,
        batch: GraphBatch,
        expected_state: StateId,
        message: String,
        author: String,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<BatchResult> {
        self.ready()?;
        let stored = StoredBatch::encode(&batch)?;
        let prepared = self.graph.prepare_publication_with_additional_schema(
            batch,
            expected_state,
            self.schema.as_ref(),
            additional_schema,
        )?;
        self.execute_prepared_batch(
            prepared,
            stored,
            expected_state,
            message,
            author,
            additional_schema,
        )
    }

    /// Pipeline staging has already checked its selected inputs. Acceptance uses
    /// owner-wide canonical cascade rules, not apply_view_batch's stricter scope.
    /// Complete the returned pin before journal append/sync makes anything visible.
    pub(crate) fn accept_pipeline_batch(
        &mut self,
        coordinate: crate::api::graph::WriteCoordinate,
        allocation: Option<(crate::NodeId, crate::EdgeId)>,
        batch: Option<GraphBatch>,
        selection: &crate::GraphView,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<crate::GraphView> {
        self.ready()?;
        self.graph.validate_write_coordinate(&coordinate)?;
        self.graph.validate_allocation_expectation(allocation)?;
        let full = self.graph.read_view()?;
        let Some(batch) = batch else {
            if let Some(schema) = additional_schema {
                self.graph.check_schema_at(schema, coordinate.state_id())?;
            }
            return crate::GraphView::from_membership(
                full.read_state().clone(),
                selection.nodes().clone(),
                selection.edges().clone(),
            );
        };
        let stored = StoredBatch::encode(&batch)?;
        let prepared = self.graph.prepare_view_publication(
            &full,
            batch,
            self.schema.as_ref(),
            additional_schema,
        )?;
        let output = crate::GraphView::from_membership(
            prepared.view.read_state().clone(),
            selection.nodes().clone(),
            selection.edges().clone(),
        )?;
        let batch = self.execute_prepared_batch(
            prepared.publication,
            stored,
            prepared.expected_state,
            "atomic pipeline effects".into(),
            "groggy".into(),
            additional_schema,
        )?;
        Ok(self.graph.accepted_view_result(batch, output).view)
    }

    /// Persist an explicit immutable source group before it is referenced by a batch.
    pub fn retain_group(
        &mut self,
        source: &crate::GraphView,
        kind: String,
    ) -> GraphResult<crate::types::SubgraphId> {
        let root = super::retained_group::RetainedGroup::new(source.clone(), kind)?;
        self.retain_group_revision(root)
    }
    /// Persist a revision whose immutable payload was prepared off the owner thread.
    pub fn retain_group_revision(
        &mut self,
        root: super::retained_group::RetainedGroup,
    ) -> GraphResult<crate::types::SubgraphId> {
        self.ready()?;
        let id = root.id();
        if let Some(old) = self.graph.pool().retained_groups().get(&id) {
            if old.same_content(&root)? {
                return Ok(id);
            }
            return Err(invalid("Frozen group value collision"));
        }
        let groups = super::retained_group::documents(&root)?;
        let prepared = self
            .graph
            .pool_mut()
            .prepare_group_documents(groups.clone())?;
        self.append(Record::RetainGroups { groups })?;
        for group in prepared {
            self.graph.pool_mut().install_stored_subgraph(group);
        }
        Ok(id)
    }

    /// Publish a meta-node referencing an already persisted immutable group.
    pub fn create_meta_node(
        &mut self,
        group: crate::types::SubgraphId,
        expected_state: StateId,
        effective_at: Option<i64>,
    ) -> GraphResult<crate::NodeId> {
        self.create_meta_node_with_attrs(group, Default::default(), expected_state, effective_at)
    }

    /// Publish a meta-node and initial properties as one durable batch. Group
    /// retention remains explicit and must have completed before this call.
    pub fn create_meta_node_with_attrs(
        &mut self,
        group: crate::types::SubgraphId,
        attrs: std::collections::HashMap<crate::AttrName, crate::AttrValue>,
        expected_state: StateId,
        effective_at: Option<i64>,
    ) -> GraphResult<crate::NodeId> {
        self.ready()?;
        if !self.graph.pool().retained_groups().contains_key(&group) {
            return Err(invalid("Meta-node requires a persisted frozen group"));
        }
        let batch = self
            .graph
            .prepare_meta_node_creation(group, attrs, effective_at)?;
        let mut stored = StoredBatch::encode(&batch)?;
        stored.meta_nodes = vec![0];
        let first = self.graph.pool().statistics().node_count;
        let mut prepared =
            self.graph
                .prepare_publication(batch, expected_state, self.schema.as_ref())?;
        install_meta_kinds(&mut prepared, first, &[0])?;
        let result = self.execute_prepared_batch(
            prepared,
            stored,
            expected_state,
            "create_meta_node".into(),
            "groggy".into(),
            None,
        )?;
        Ok(result.added_nodes[0])
    }

    /// Retain a qualified source and create its evidence meta-node in one frame.
    pub fn create_evidence(
        &mut self,
        source: &crate::GraphView,
        attrs: std::collections::HashMap<crate::AttrName, crate::AttrValue>,
        expected_state: StateId,
        effective_at: Option<i64>,
    ) -> GraphResult<crate::NodeId> {
        self.create_evidence_revision(
            super::retained_group::RetainedGroup::for_evidence(source.clone())?,
            attrs,
            expected_state,
            effective_at,
        )
    }
    /// Accept independently prepared evidence without exposing source registration
    /// before the synced publication. Already retained source payloads are reused.
    pub fn create_evidence_revision(
        &mut self,
        source: super::retained_group::RetainedGroup,
        attrs: std::collections::HashMap<crate::AttrName, crate::AttrValue>,
        expected_state: StateId,
        effective_at: Option<i64>,
    ) -> GraphResult<crate::NodeId> {
        self.ready()?;
        source.validate_qualified_sources()?;
        if self.graph.source_id().is_none() {
            return Err(invalid(
                "Initialize the evidence owner's source identity explicitly",
            ));
        }
        let id = source.id();
        let existing = self.graph.pool().retained_groups();
        let (documents, groups) = if let Some(old) = existing.get(&id) {
            if !old.same_content(&source)? {
                return Err(invalid("Frozen evidence source collision"));
            }
            (Vec::new(), Vec::new())
        } else {
            let all = super::retained_group::documents(&source)?;
            drop(source);
            let groups = self.graph.pool_mut().prepare_group_documents(all.clone())?;
            let documents = all
                .into_iter()
                .filter(|(id, _)| !existing.contains_key(id))
                .collect();
            (documents, groups)
        };
        drop(existing);
        let batch = self
            .graph
            .meta_node_creation_batch(id, attrs, effective_at)?;
        let mut stored = StoredBatch::encode(&batch)?;
        stored.meta_nodes = vec![0];
        stored.sources = documents;
        let first = self.graph.pool().statistics().node_count;
        let mut prepared = self.graph.prepare_publication_with_sources(
            batch,
            expected_state,
            self.schema.as_ref(),
            &groups,
        )?;
        install_meta_kinds(&mut prepared, first, &[0])?;
        let result = self.execute_prepared_batch_with_sources(
            prepared,
            (stored, groups, None),
            expected_state,
            "create_evidence".into(),
            "groggy".into(),
            None,
        )?;
        Ok(result.added_nodes[0])
    }

    /// Capture the current durable head as an immutable selection with write provenance.
    pub fn read_view(&self) -> GraphResult<crate::GraphView> {
        self.graph()?.read_view()
    }

    /// Capture immutable publication ancestry for detached effective-time replay.
    pub fn prepare_read_at(
        &self,
        effective_at: i64,
        recorded_by: Option<i64>,
    ) -> GraphResult<crate::state::effective_read::EffectiveReadPlan> {
        self.graph()?.prepare_read_at(effective_at, recorded_by)
    }

    /// Prepare using explicit legacy source inputs, without changing stored history.
    pub fn prepare_effective_read(
        &self,
        effective_at: i64,
        options: crate::state::effective_read::EffectiveReadOptions,
    ) -> GraphResult<crate::state::effective_read::EffectiveReadPlan> {
        self.graph()?.prepare_effective_read(effective_at, options)
    }
    /// Prepare an effective read with explicit caller-assigned legacy clocks.
    pub fn prepare_read_at_with_legacy(
        &self,
        effective_at: i64,
        recorded_by: Option<i64>,
        legacy: std::collections::BTreeMap<StateId, crate::PublicationMetadata>,
    ) -> GraphResult<crate::state::effective_read::EffectiveReadPlan> {
        self.graph()?
            .prepare_read_at_with_legacy(effective_at, recorded_by, legacy)
    }
    /// Reconstruct a read-only effective-time state from the accepted durable head.
    pub fn read_view_at(
        &self,
        effective_at: i64,
        recorded_by: Option<i64>,
    ) -> GraphResult<crate::GraphView> {
        self.prepare_read_at(effective_at, recorded_by)?.read_view()
    }

    /// Sync and publish one batch scoped to a current immutable view, returning a new view.
    pub fn apply_view_batch(
        &mut self,
        view: &crate::GraphView,
        batch: GraphBatch,
        message: String,
        author: String,
    ) -> GraphResult<crate::ViewBatchResult> {
        self.apply_view_batch_with_schema(view, batch, message, author, None)
    }

    /// Check both installed durable schema and optional stricter per-call policy.
    pub fn apply_view_batch_with_schema(
        &mut self,
        view: &crate::GraphView,
        batch: GraphBatch,
        message: String,
        author: String,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<crate::ViewBatchResult> {
        self.ready()?;
        let stored = StoredBatch::encode(&batch)?;
        let prepared = self.graph.prepare_view_publication(
            view,
            batch,
            self.schema.as_ref(),
            additional_schema,
        )?;
        let batch = self.execute_prepared_batch(
            prepared.publication,
            stored,
            prepared.expected_state,
            message,
            author,
            additional_schema,
        )?;
        Ok(self.graph.accepted_view_result(batch, prepared.view))
    }

    fn execute_prepared_batch(
        &mut self,
        prepared: crate::api::batch::PreparedPublication,
        stored: StoredBatch,
        expected_state: StateId,
        message: String,
        author: String,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<BatchResult> {
        self.execute_prepared_batch_with_sources(
            prepared,
            (stored, Vec::new(), None),
            expected_state,
            message,
            author,
            additional_schema,
        )
    }
    fn execute_prepared_batch_with_sources(
        &mut self,
        prepared: crate::api::batch::PreparedPublication,
        staged: (
            StoredBatch,
            Vec<crate::storage::pool::PreparedStoredSubgraph>,
            Option<(String, Vec<u8>)>,
        ),
        expected_state: StateId,
        message: String,
        author: String,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<BatchResult> {
        let (stored, sources, request) = staged;
        let allowed = (!sources.is_empty()).then(|| {
            sources
                .iter()
                .map(|source| source.id)
                .collect::<std::collections::HashSet<_>>()
        });
        validate_group_refs(
            &self.graph,
            prepared
                .batch
                .node_attrs
                .values()
                .flatten()
                .map(|(_, v)| v)
                .chain(prepared.batch.edge_attrs.values().flatten().map(|(_, v)| v))
                .filter(|value| !matches!(value, crate::AttrValue::SubgraphRef(id) if allowed.as_ref().is_some_and(|ids| ids.contains(id)))),
        )?;
        self.append(Record::Batch {
            request_id: request.as_ref().map(|(id, _)| id.clone()),
            expected_state,
            batch: Box::new(stored),
            metadata: prepared.metadata.clone(),
            message: message.clone(),
            author: author.clone(),
            additional_schema: additional_schema.cloned(),
        })?;
        for source in sources {
            self.graph.pool_mut().install_stored_subgraph(source);
        }
        match self.graph.execute_publication(prepared, message, author) {
            Ok(result) => {
                if let Some((id, payload)) = request {
                    self.requests.insert(
                        id,
                        RequestReceipt {
                            payload,
                            result: result.clone(),
                        },
                    );
                }
                Ok(result)
            }
            Err(error) => {
                self.poisoned = true;
                Err(io_error(
                    &self.path,
                    "durable_execution_requires_reopen",
                    error,
                ))
            }
        }
    }
    /// Managed node upserts with the same durable boundary; identical payloads are no-ops.
    pub fn upsert_nodes(
        &mut self,
        rows: Vec<crate::NodeUpsert>,
        expected_state: StateId,
        author: String,
        effective_at: Option<TimestampMicros>,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<(Vec<crate::NodeId>, StateId)> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        let (mut batch, ids) = self.graph.published_node_upserts(rows)?;
        batch.effective_at = effective_at;
        self.publish_upsert(
            batch,
            expected_state,
            author,
            "upsert_nodes",
            additional_schema,
        )?;
        Ok((ids, self.graph.current_state_id()))
    }
    /// Managed edge upserts retain endpoint identity and do not publish identical payloads.
    pub fn upsert_edges(
        &mut self,
        rows: Vec<crate::EdgeUpsert>,
        expected_state: StateId,
        author: String,
        effective_at: Option<TimestampMicros>,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<(Vec<crate::EdgeId>, StateId)> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        let (mut batch, ids) = self.graph.published_edge_upserts(rows)?;
        batch.effective_at = effective_at;
        self.publish_upsert(
            batch,
            expected_state,
            author,
            "upsert_edges",
            additional_schema,
        )?;
        Ok((ids, self.graph.current_state_id()))
    }
    fn publish_upsert(
        &mut self,
        batch: GraphBatch,
        expected: StateId,
        author: String,
        message: &str,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<()> {
        if batch.has_operations() {
            self.apply_batch_with_schema(
                batch,
                expected,
                message.into(),
                author,
                additional_schema,
            )?;
        } else {
            if let Some(schema) = &self.schema {
                self.graph.check_schema_policy(schema)?;
            }
            if let Some(schema) = additional_schema {
                self.graph.check_schema_policy(schema)?;
            }
        }
        Ok(())
    }
    /// Install/remove policy only after its current graph passes; revision is durable.
    pub fn set_schema(
        &mut self,
        schema: Option<GraphSchema>,
        expected_state: StateId,
        expected_revision: u64,
    ) -> GraphResult<u64> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        if expected_revision != self.schema_revision {
            return Err(invalid("stale schema revision"));
        }
        if let Some(policy) = &schema {
            self.graph.check_schema_policy(policy)?;
        }
        let revision = self
            .schema_revision
            .checked_add(1)
            .ok_or_else(|| invalid("schema revision exhausted"))?;
        self.append(Record::Schema {
            schema: schema.clone(),
            revision,
        })?;
        self.schema = schema;
        self.schema_revision = revision;
        Ok(revision)
    }
    /// Sync an explicit checkpoint annotation before making it visible in memory.
    /// The checkpoint preserves the selected state ID and its original clocks.
    pub fn checkpoint(
        &mut self,
        expected_state: StateId,
        message: String,
        author: String,
    ) -> GraphResult<StateId> {
        self.checkpoint_with_schema(expected_state, message, author, None)
    }
    /// Check an additional checkpoint policy before writing the durable annotation.
    pub fn checkpoint_with_schema(
        &mut self,
        expected_state: StateId,
        message: String,
        author: String,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<StateId> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        if let Some(schema) = additional_schema {
            self.graph.check_schema_policy(schema)?;
        }
        let record = self
            .graph
            .prepare_checkpoint(expected_state, message, author)?;
        self.append(Record::Checkpoint {
            record: record.clone(),
        })?;
        if let Err(error) = self.graph.record_checkpoint(record) {
            self.poisoned = true;
            return Err(error);
        }
        Ok(expected_state)
    }

    /// Create a durable branch from the selected clean head.
    /// Explicitly prune one non-current, non-main branch and unreachable history.
    pub fn prune_branch(&mut self, name: String, expected_state: StateId) -> GraphResult<usize> {
        self.collect_history(Some(name), expected_state)
    }
    /// Explicitly collect unreachable history without deleting any branch reference.
    pub fn gc_history(&mut self, expected_state: StateId) -> GraphResult<usize> {
        self.collect_history(None, expected_state)
    }
    fn collect_history(
        &mut self,
        branch: Option<String>,
        expected_state: StateId,
    ) -> GraphResult<usize> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        let prepared = self.graph.prepare_history_collection(branch)?;
        if prepared.branch.is_none() && prepared.removed.is_empty() {
            return Ok(0);
        }
        self.append(Record::CollectHistory {
            expected_state,
            branch: prepared.branch.clone(),
            removed: prepared.removed.clone(),
        })?;
        match self.graph.execute_history_collection(prepared) {
            Ok(removed) => Ok(removed),
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    /// Restore an explicit retained published state; preserve history until separate collection.
    pub fn restore_state(
        &mut self,
        target: StateId,
        expected_state: StateId,
        mode: crate::StateRestoreMode,
    ) -> GraphResult<StateId> {
        let outcome = self
            .graph()?
            .prepare_state_restore(target, expected_state, mode)?
            .execute()?;
        self.finish_state_restore(outcome)
    }
    /// Finish detached reconstruction using the currently installed schema.
    pub fn finish_state_restore(
        &mut self,
        outcome: crate::StateRestoreOutcome,
    ) -> GraphResult<StateId> {
        self.finish_state_restore_with_schema(outcome, None)
    }
    /// Apply an optional stricter call policy in addition to the installed schema.
    pub fn finish_state_restore_with_schema(
        &mut self,
        outcome: crate::StateRestoreOutcome,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<StateId> {
        self.finish_state_restore_with_options(
            outcome,
            crate::GraphMergeOptions::default(),
            "restore".into(),
            "writer".into(),
            additional_schema,
        )
    }
    /// Restore the explicitly captured mode under both installed and per-call policy.
    pub fn finish_state_restore_with_options(
        &mut self,
        outcome: crate::StateRestoreOutcome,
        options: crate::GraphMergeOptions,
        message: String,
        author: String,
        additional_schema: Option<&GraphSchema>,
    ) -> GraphResult<StateId> {
        self.ready()?;
        if outcome.mode() == crate::StateRestoreMode::Tracked {
            return self.finish_tracked_restore(
                outcome,
                options,
                message,
                author,
                additional_schema,
            );
        }
        Graph::validate_switch_options(&options)?;
        let bindings = self
            .graph
            .validate_state_restore(&outcome, self.schema.as_ref())?;
        if let Some(schema) = additional_schema {
            outcome.check_schema(schema)?;
        }
        if outcome.target_state() == self.graph.current_state_id() {
            return Ok(outcome.target_state());
        }
        self.append(Record::RestoreState {
            expected_state: outcome.expected_state(),
            target_state: outcome.target_state(),
            branch: outcome.branch().to_owned(),
            additional_schema: additional_schema.cloned(),
        })?;
        match self
            .graph
            .install_validated_state_restore(outcome, bindings)
        {
            Ok(state) => Ok(state),
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    pub fn create_branch(&mut self, name: String, expected_state: StateId) -> GraphResult<()> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        if self
            .graph
            .list_branches()
            .iter()
            .any(|branch| branch.name == name)
        {
            return Err(invalid("branch already exists"));
        }
        self.append(Record::CreateBranch { name: name.clone() })?;
        if let Err(error) = self.graph.create_branch(name) {
            self.poisoned = true;
            return Err(error);
        }
        Ok(())
    }
    /// Switch branches under the installed policy, preserving lifetime allocations.
    pub fn checkout_branch(&mut self, name: String, expected_state: StateId) -> GraphResult<()> {
        self.ready()?;
        self.graph.validate_write_head(expected_state)?;
        let target = self
            .graph
            .list_branches()
            .into_iter()
            .find(|branch| branch.name == name)
            .ok_or_else(|| invalid("branch does not exist"))?;
        // Check the target before writing the journal. It is an immutable selected state.
        if let Some(schema) = &self.schema {
            self.graph.check_schema_at(schema, target.head)?;
        }
        self.append(Record::CheckoutBranch { name: name.clone() })?;
        if let Err(error) = self.graph.checkout_branch(name) {
            self.poisoned = true;
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn durable_sampler_append_failures_do_not_return_samples_or_consume_ids() {
        use crate::algorithms::{
            builder::StepSamplePipeline, AlgorithmOutput, AlgorithmParams, AlgorithmSpec, Context,
        };
        for child_topology in [false, true] {
            let mut params = AlgorithmParams::new();
            let root = serde_json::json!({"id":"graph.add_nodes","params":{"count":2,"output":"new","effective_at":10}});
            let capture = serde_json::json!([
                {"id":"graph.capture_staged","params":{"output":"pending"}},
                {"id":"graph.emit","params":{"source":"pending","name":"discard"}},
                {"id":"sample.iterate_nodes","params":{"target":"__sample_output__"}}
            ]);
            let steps = if child_topology {
                let mut body = vec![
                    serde_json::json!({"id":"graph.add_nodes","params":{"count":1,"output":"created","effective_at":10}}),
                ];
                body.extend(capture.as_array().unwrap().clone());
                serde_json::json!([root,
                    {"id":"sample.iterate_nodes","params":{"target":"seeds"}},
                    {"id":"sample.for_each","params":{"source":"seeds","target":"__sample_output__","body":body}}
                ])
            } else {
                let mut steps = vec![root];
                steps.extend(capture.as_array().unwrap().clone());
                serde_json::Value::Array(steps)
            };
            params.set_text(
                "steps",
                serde_json::json!({"atomic":true,"steps":steps}).to_string(),
            );
            let sampler = StepSamplePipeline::try_from_spec(&AlgorithmSpec {
                id: "builder.sample_pipeline".into(),
                params,
            })
            .unwrap();
            for failure in [
                Failure::BeforeHeader,
                Failure::AfterHeader,
                Failure::AfterPayload,
                Failure::AfterSync,
                Failure::Rollback,
            ] {
                let directory = tempfile::tempdir().unwrap();
                let path = directory.path().join("sampler.ggj");
                let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
                let source = store.read_view().unwrap();
                let bytes = std::fs::read(&path).unwrap();
                let mut ctx = Context::new();
                ctx.add_output("prior", AlgorithmOutput::GraphView(source.clone()));
                store.failure = Some(failure);
                assert!(sampler.run_durable(&mut ctx, &mut store, &source).is_err());
                let outputs = ctx.take_outputs();
                assert_eq!(outputs.len(), 1);
                assert!(outputs.contains_key("prior"));
                if failure == Failure::Rollback {
                    assert!(store.graph().is_err());
                } else {
                    assert_eq!(std::fs::read(&path).unwrap(), bytes);
                    assert_eq!(store.graph().unwrap().current_state_id(), 0);
                    assert_eq!(store.graph().unwrap().pool().statistics().node_count, 0);
                    store.failure = None;
                    let samples = sampler.run_durable(&mut ctx, &mut store, &source).unwrap();
                    let expected = if child_topology {
                        vec![vec![0], vec![2], vec![1], vec![3]]
                    } else {
                        vec![vec![0], vec![1]]
                    };
                    assert_eq!(
                        samples
                            .iter()
                            .map(|view| view.node_ids())
                            .collect::<Vec<_>>(),
                        expected
                    );
                }
                drop(store);
                let reopened = DurableGraph::open(&path).unwrap();
                assert_eq!(reopened.graph().unwrap().current_state_id(), 1);
                assert_eq!(
                    reopened.read_view_at(10, None).unwrap().node_ids(),
                    if child_topology {
                        vec![0, 1, 2, 3]
                    } else {
                        vec![0, 1]
                    }
                );
            }
        }
    }

    fn pipeline_fixture() -> crate::algorithms::Pipeline {
        crate::algorithms::PipelineBuilder::new()
            .with_algorithm("builder.step_pipeline", |p| {
                p.set_text(
                    "steps",
                    r#"{"atomic":true,"steps":[
                {"id":"graph.add_nodes","params":{"count":2,"output":"new","effective_at":10}},
                {"id":"graph.capture_staged","params":{"output":"pending"}},
                {"id":"graph.emit","params":{"source":"pending","name":"pending"}}
            ]}"#,
                );
            })
            .build(crate::algorithms::global_registry())
            .unwrap()
    }

    #[test]
    fn durable_pipeline_append_failures_restore_outputs_state_and_allocation() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("pipeline.ggj");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let source = store.read_view().unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let p = pipeline_fixture();
            let mut ctx = crate::algorithms::Context::new();
            ctx.add_output(
                "old",
                crate::algorithms::AlgorithmOutput::GraphView(source.clone()),
            );
            store.failure = Some(failure);
            assert!(p.run_durable(&mut ctx, &mut store, &source).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(store.graph().unwrap().current_state_id(), 0);
            assert_eq!(store.graph().unwrap().pool().statistics().node_count, 0);
            let outputs = ctx.take_outputs();
            assert_eq!(outputs.len(), 1);
            assert!(outputs.contains_key("old"));
            store.failure = None;
            assert_eq!(
                p.run_durable(&mut ctx, &mut store, &source)
                    .unwrap()
                    .node_ids(),
                vec![0, 1]
            );
            drop(store);
            let reopened = DurableGraph::open(&path).unwrap();
            assert_eq!(
                reopened.read_view_at(10, None).unwrap().node_ids(),
                vec![0, 1]
            );
            assert_eq!(reopened.graph().unwrap().current_state_id(), 1);
        }
    }

    #[test]
    fn durable_pipeline_indeterminate_append_requires_reopen_without_accepted_outputs() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("pipeline.ggj");
        let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let source = store.read_view().unwrap();
        let p = pipeline_fixture();
        let mut ctx = crate::algorithms::Context::new();
        ctx.add_output(
            "old",
            crate::algorithms::AlgorithmOutput::GraphView(source.clone()),
        );
        store.failure = Some(Failure::Rollback);
        assert!(p.run_durable(&mut ctx, &mut store, &source).is_err());
        assert!(store.graph().is_err());
        let outputs = ctx.take_outputs();
        assert_eq!(outputs.len(), 1);
        assert!(outputs.contains_key("old"));
        drop(store);
        let reopened = DurableGraph::open(&path).unwrap();
        assert_eq!(reopened.graph().unwrap().current_state_id(), 1);
        assert_eq!(reopened.read_view().unwrap().node_ids(), vec![0, 1]);
    }

    fn pending(store: &DurableGraph) -> (Record, PublicationMetadata) {
        let batch = GraphBatch {
            add_nodes: 1,
            ..Default::default()
        };
        let metadata = store
            .graph
            .prepare_publication(batch.clone(), 0, None)
            .unwrap()
            .metadata;
        (
            Record::Batch {
                request_id: None,
                expected_state: 0,
                batch: Box::new(StoredBatch::encode(&batch).unwrap()),
                metadata: metadata.clone(),
                message: "crash".into(),
                author: "test".into(),
                additional_schema: None,
            },
            metadata,
        )
    }
    #[test]
    fn checkpoint_write_failures_do_not_expose_metadata_or_consume_version_ids() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("checkpoints.ggj");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let original = std::fs::read(&path).unwrap();
            store.failure = Some(failure);
            assert!(store
                .checkpoint(0, "rejected".into(), "test".into())
                .is_err());
            assert!(store.graph().unwrap().checkpoints().is_empty());
            assert_eq!(store.graph().unwrap().current_state_id(), 0);
            assert_eq!(std::fs::read(&path).unwrap(), original);
            store.failure = None;
            assert_eq!(
                store
                    .checkpoint(0, "accepted".into(), "test".into())
                    .unwrap(),
                0
            );
            let result = store
                .apply_batch(
                    GraphBatch {
                        add_nodes: 1,
                        ..Default::default()
                    },
                    0,
                    "node".into(),
                    "test".into(),
                )
                .unwrap();
            assert_eq!(result.state_id, 1);
        }
    }
    #[test]
    fn checkpoint_synced_before_memory_publication_recovers_original_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoints.ggj");
        let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let record = store
            .graph
            .prepare_checkpoint(0, "empty".into(), "test".into())
            .unwrap();
        store
            .append(Record::Checkpoint {
                record: record.clone(),
            })
            .unwrap();
        assert!(store.graph.checkpoints().is_empty());
        drop(store);
        let recovered = DurableGraph::open(&path).unwrap();
        assert_eq!(recovered.graph().unwrap().checkpoints(), &[record]);
        assert_eq!(recovered.graph().unwrap().current_state_id(), 0);
    }

    #[test]
    fn recovery_rejects_checkpoint_records_for_a_different_head_or_branch() {
        for wrong_branch in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("bad-checkpoint.ggj");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let mut record = store
                .graph
                .prepare_checkpoint(0, "bad".into(), "test".into())
                .unwrap();
            if wrong_branch {
                record.branch = "other".into();
            } else {
                record.state_id = 10;
            }
            store.append(Record::Checkpoint { record }).unwrap();
            drop(store);
            assert!(DurableGraph::open(&path).is_err());
        }
    }

    #[test]
    fn synced_record_replays_after_crash_before_memory_publication() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("graph.ggj");
        let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let (record, metadata) = pending(&store);
        store.append(record).unwrap();
        assert_eq!(store.graph.node_count(), 0);
        drop(store);
        let recovered = DurableGraph::open(&path).unwrap();
        assert_eq!(recovered.graph().unwrap().node_count(), 1);
        assert_eq!(
            recovered
                .graph()
                .unwrap()
                .publication_metadata(1)
                .unwrap()
                .unwrap(),
            metadata
        );
    }
    #[test]
    fn partial_header_and_payload_boundaries_never_replay_partial_transaction() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("graph.ggj");
        let store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let (record, _) = pending(&store);
        let frame = encode(&Entry {
            sequence: 1,
            record,
        })
        .unwrap();
        drop(store);
        let baseline = std::fs::read(&path).unwrap();
        let cuts = (0..=HEADER_SIZE).chain([HEADER_SIZE + 1, frame.len() / 2, frame.len() - 1]);
        for cut in cuts {
            let mut bytes = baseline.clone();
            bytes.extend_from_slice(&frame[..cut]);
            std::fs::write(&path, bytes).unwrap();
            let recovered = DurableGraph::open(&path).unwrap();
            assert_eq!(recovered.graph().unwrap().node_count(), 0, "cut={cut}");
            assert_eq!(recovered.recovered_tail_bytes(), cut as u64);
            drop(recovered);
            assert_eq!(std::fs::read(&path).unwrap(), baseline);
        }
    }
    #[test]
    fn damaged_length_is_corruption_not_a_recoverable_tail() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("graph.ggj");
        let store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let (record, _) = pending(&store);
        let mut frame = encode(&Entry {
            sequence: 1,
            record,
        })
        .unwrap();
        drop(store);
        frame[8] ^= 1;
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(&frame);
        std::fs::write(&path, &bytes).unwrap();
        assert!(DurableGraph::open(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
    #[test]
    fn failed_write_and_failed_rollback_poison_store_without_exposing_graph() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("graph.ggj");
        let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let before = std::fs::read(&path).unwrap();
        // Replace only the test instance's file descriptor with a read-only one.
        store.file = File::open(&path).unwrap();
        assert!(store
            .apply_batch(
                GraphBatch {
                    add_nodes: 1,
                    ..Default::default()
                },
                0,
                "failed".into(),
                "test".into()
            )
            .is_err());
        assert!(store.graph().is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        drop(store);
        assert_eq!(
            DurableGraph::open(&path)
                .unwrap()
                .graph()
                .unwrap()
                .node_count(),
            0
        );
    }
    #[test]
    fn endpoint_revision_append_failures_preserve_old_endpoints_and_retry_replays_original_clocks()
    {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("endpoint.ggj");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let initial = store
                .apply_batch(
                    GraphBatch {
                        add_nodes: 3,
                        add_edges: vec![(BatchNodeRef::Added(0), BatchNodeRef::Added(1))],
                        effective_at: Some(10),
                        ..Default::default()
                    },
                    0,
                    "initial".into(),
                    "test".into(),
                )
                .unwrap()
                .state_id;
            let pin = store.graph().unwrap().read_view().unwrap();
            let before = std::fs::read(&path).unwrap();
            let revision = GraphBatch {
                edge_endpoints: vec![(0, BatchNodeRef::Existing(2), BatchNodeRef::Existing(1))],
                effective_at: Some(20),
                ..Default::default()
            };
            store.failure = Some(failure);
            assert!(store
                .apply_batch(revision.clone(), initial, "failed".into(), "test".into())
                .is_err());
            assert_eq!(std::fs::read(&path).unwrap(), before);
            assert_eq!(store.graph().unwrap().edge_endpoints(0).unwrap(), (0, 1));
            store.failure = None;
            let accepted = store
                .apply_batch(revision, initial, "retry".into(), "test".into())
                .unwrap()
                .state_id;
            let clocks = store
                .graph()
                .unwrap()
                .publication_metadata(accepted)
                .unwrap();
            assert_eq!(pin.edge_endpoints(0).unwrap(), (0, 1));
            drop(store);
            let recovered = DurableGraph::open(&path).unwrap();
            assert_eq!(
                recovered.graph().unwrap().edge_endpoints(0).unwrap(),
                (2, 1)
            );
            assert_eq!(
                recovered
                    .graph()
                    .unwrap()
                    .publication_metadata(accepted)
                    .unwrap(),
                clocks
            );
            recovered.check_integrity().unwrap();
        }
    }

    #[test]
    fn injected_failures_roll_back_before_exposing_any_graph_mutation() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("graph.ggj");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let baseline = std::fs::read(&path).unwrap();
            store.failure = Some(failure);
            assert!(store
                .apply_batch(
                    GraphBatch {
                        add_nodes: 1,
                        ..Default::default()
                    },
                    0,
                    "failure".into(),
                    "test".into()
                )
                .is_err());
            assert_eq!(store.graph().unwrap().node_count(), 0);
            assert_eq!(std::fs::read(&path).unwrap(), baseline);
            store.failure = None;
            assert_eq!(
                store
                    .apply_batch(
                        GraphBatch {
                            add_nodes: 1,
                            ..Default::default()
                        },
                        0,
                        "retry".into(),
                        "test".into()
                    )
                    .unwrap()
                    .added_nodes,
                vec![0]
            );
        }
    }
    #[test]
    fn indeterminate_synced_write_requires_reopen_and_reconciliation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("graph.ggj");
        let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        store.failure = Some(Failure::Rollback);
        assert!(store
            .apply_batch(
                GraphBatch {
                    add_nodes: 1,
                    ..Default::default()
                },
                0,
                "ambiguous".into(),
                "test".into()
            )
            .is_err());
        assert!(store.graph().is_err());
        drop(store);
        assert_eq!(
            DurableGraph::open(&path)
                .unwrap()
                .graph()
                .unwrap()
                .node_count(),
            1
        );
    }
}

#[cfg(test)]
mod branch_failure_tests {
    use super::*;
    #[test]
    fn branch_metadata_and_selection_failures_roll_back_journal_before_exposure() {
        for checkout in [false, true] {
            for failure in [
                Failure::BeforeHeader,
                Failure::AfterHeader,
                Failure::AfterPayload,
                Failure::AfterSync,
            ] {
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("branches.ggj");
                let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
                store.create_branch("root".into(), 0).unwrap();
                let head = store
                    .apply_batch(
                        GraphBatch {
                            add_nodes: 1,
                            ..Default::default()
                        },
                        0,
                        "node".into(),
                        "test".into(),
                    )
                    .unwrap()
                    .state_id;
                let baseline = std::fs::read(&path).unwrap();
                let before = store.graph.list_branches();
                store.failure = Some(failure);
                let result = if checkout {
                    store.checkout_branch("root".into(), head)
                } else {
                    store.create_branch("new".into(), head)
                };
                assert!(result.is_err());
                assert_eq!(std::fs::read(&path).unwrap(), baseline);
                assert_eq!(store.graph.current_state_id(), head);
                assert_eq!(store.graph.node_count(), 1);
                assert_eq!(store.graph.list_branches().len(), before.len());
                assert_eq!(
                    store
                        .graph
                        .list_branches()
                        .iter()
                        .filter(|b| b.is_current)
                        .map(|b| b.name.clone())
                        .collect::<Vec<_>>(),
                    vec!["main"]
                );
                store.failure = None;
                if checkout {
                    store.checkout_branch("root".into(), head).unwrap();
                } else {
                    store.create_branch("new".into(), head).unwrap();
                }
                drop(store);
                let recovered = DurableGraph::open(&path).unwrap();
                assert_eq!(
                    recovered.graph().unwrap().current_state_id(),
                    if checkout { 0 } else { head }
                );
                assert_eq!(recovered.graph().unwrap().pool().statistics().node_count, 1);
            }
        }
    }
}

#[cfg(test)]
mod history_collection_failure_tests {
    use super::*;
    #[test]
    fn prune_failures_preserve_references_and_history_until_record_acceptance() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("prune.ggj");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let root = store
                .apply_batch(
                    GraphBatch {
                        add_nodes: 1,
                        ..Default::default()
                    },
                    0,
                    "root".into(),
                    "test".into(),
                )
                .unwrap()
                .state_id;
            store.create_branch("discard".into(), root).unwrap();
            store.checkout_branch("discard".into(), root).unwrap();
            let gone = store
                .apply_batch(
                    GraphBatch {
                        add_nodes: 1,
                        ..Default::default()
                    },
                    root,
                    "side".into(),
                    "test".into(),
                )
                .unwrap()
                .state_id;
            store.checkout_branch("main".into(), gone).unwrap();
            let baseline = std::fs::read(&path).unwrap();
            store.failure = Some(failure);
            assert!(store.prune_branch("discard".into(), root).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), baseline);
            assert!(store.graph().unwrap().snapshot_at_commit(gone).is_ok());
            assert_eq!(store.graph().unwrap().list_branches().len(), 2);
            store.failure = None;
            assert_eq!(store.prune_branch("discard".into(), root).unwrap(), 1);
            assert!(store.graph().unwrap().snapshot_at_commit(gone).is_err());
            drop(store);
            let recovered = DurableGraph::open(&path).unwrap();
            assert_eq!(recovered.graph().unwrap().current_state_id(), root);
            assert_eq!(recovered.graph().unwrap().list_branches().len(), 1);
            assert!(recovered.graph().unwrap().snapshot_at_commit(gone).is_err());
        }
    }
}

/// Shared recovery parser. Framing and semantic replay never alter source bytes.
struct RecoveredJournal {
    graph: Graph,
    schema: Option<GraphSchema>,
    schema_revision: u64,
    requests: RequestReceipts,
    sequence: u64,
    length: u64,
    position: u64,
}
fn read_journal(file: &mut File, path: &Path) -> GraphResult<RecoveredJournal> {
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .map_err(|e| io_error(path, "read_journal_header", e))?;
    if &magic != MAGIC {
        return Err(invalid("unsupported format/version"));
    }
    let length = file
        .metadata()
        .map_err(|e| io_error(path, "stat_journal", e))?
        .len();
    let mut position = 8u64;
    let mut sequence = 0u64;
    let mut graph = None;
    let mut schema = None;
    let mut schema_revision = 0;
    let mut requests = BTreeMap::new();
    while position < length {
        let remaining = length - position;
        if remaining < HEADER_SIZE as u64 {
            let mut tail = vec![0; remaining as usize];
            file.read_exact(&mut tail)
                .map_err(|e| io_error(path, "read_journal_tail", e))?;
            let prefix = tail.len().min(FRAME.len());
            if tail[..prefix] != FRAME[..prefix] && tail[..prefix] != baseline::BEGIN[..prefix] {
                return Err(invalid("corrupt partial frame marker"));
            }
            break;
        }
        let mut header = [0u8; HEADER_SIZE];
        file.read_exact(&mut header)
            .map_err(|e| io_error(path, "read_frame_header", e))?;
        let (entry, consumed) = if &header[..8] == baseline::BEGIN {
            if sequence != 0 || graph.is_some() {
                return Err(invalid("duplicate initialization"));
            }
            baseline::read_chunked(file, header, position, length)?
        } else {
            if &header[..8] != FRAME {
                return Err(invalid("bad frame marker"));
            }
            let number = |start| {
                let mut bytes = [0; 8];
                bytes.copy_from_slice(&header[start..start + 8]);
                u64::from_le_bytes(bytes)
            };
            let count = number(8);
            if number(16) != !count {
                return Err(invalid("frame length checksum mismatch"));
            }
            if count > MAX_RECORD as u64 {
                return Err(invalid("record exceeds 256 MiB limit"));
            }
            if count > remaining - HEADER_SIZE as u64 {
                break;
            }
            let mut payload = vec![0; count as usize];
            file.read_exact(&mut payload)
                .map_err(|e| io_error(path, "read_frame_payload", e))?;
            if xxhash_rust::xxh3::xxh3_64(&payload) != number(24) {
                return Err(invalid("frame checksum mismatch"));
            }
            let mut cursor = Cursor::new(&payload);
            let entry: Entry = ciborium::de::from_reader(&mut cursor).map_err(invalid)?;
            if cursor.position() != count {
                return Err(invalid("trailing bytes in frame"));
            }
            (entry, HEADER_SIZE as u64 + count)
        };
        if entry.sequence != sequence {
            return Err(invalid("noncontiguous record sequence"));
        }
        match entry.record {
            Record::Init {
                config,
                schema: policy,
                source_id,
            } if graph.is_none() && sequence == 0 => {
                config.validate().map_err(invalid)?;
                let mut candidate = Graph::with_config_manual(config)?;
                candidate.install_source_identity(source_id);
                if let Some(schema) = &policy {
                    candidate.check_schema_policy(schema)?;
                }
                graph = Some(candidate);
                schema = policy;
            }
            Record::InitArchive {
                archive,
                schema: policy,
                schema_revision: stored_revision,
                requests: stored_requests,
            } if graph.is_none() && sequence == 0 => {
                let candidate = archive.restore()?;
                if let Some(schema) = &policy {
                    candidate.check_schema_policy(schema)?;
                }
                receipts::validate_catalog(&stored_requests, &candidate)?;
                graph = Some(candidate);
                schema = policy;
                schema_revision = stored_revision;
                requests = stored_requests;
            }
            Record::Init { .. } | Record::InitArchive { .. } => {
                return Err(invalid("duplicate initialization"))
            }
            record => {
                let graph = graph
                    .as_mut()
                    .ok_or_else(|| invalid("missing initialization"))?;
                DurableGraph::replay(
                    graph,
                    &mut schema,
                    &mut schema_revision,
                    &mut requests,
                    record,
                )?;
            }
        }
        sequence = sequence
            .checked_add(1)
            .ok_or_else(|| invalid("sequence exhausted"))?;
        position += consumed;
    }
    let graph = graph.ok_or_else(|| invalid("journal initialization is incomplete"))?;
    Ok(RecoveredJournal {
        graph,
        schema,
        schema_revision,
        requests,
        sequence,
        length,
        position,
    })
}

#[cfg(test)]
mod state_restore_failure_tests {
    use super::*;
    use crate::AttrValue;

    fn source() -> (Graph, StateId, StateId) {
        let mut graph = Graph::new();
        graph.add_node().unwrap();
        graph.set_node_labels(0, vec!["Entity".into()]).unwrap();
        graph
            .set_node_attr(0, "value".into(), AttrValue::Text("old".into()))
            .unwrap();
        let target = graph.current_state_id();
        graph
            .set_node_attr(0, "value".into(), AttrValue::Int(2))
            .unwrap();
        let current = graph.current_state_id();
        (graph, target, current)
    }

    #[test]
    fn restore_append_failures_leave_selection_bytes_history_and_pins_unchanged() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("restore.ggj");
            let (graph, target, current) = source();
            let mut store = DurableGraph::create_from_graph(&path, &graph, None).unwrap();
            let pin = store.graph().unwrap().read_view().unwrap();
            let index = pin.build_index(&["value".into()], &[], true).unwrap();
            let query = crate::query::NodeFilter::AttributeEquals {
                name: "value".into(),
                value: AttrValue::Int(2),
            };
            let baseline = std::fs::read(&path).unwrap();
            let versions = store.graph().unwrap().history_records().len();
            store.failure = Some(failure);
            assert!(store
                .restore_state(target, current, crate::StateRestoreMode::Switch)
                .is_err());
            assert_eq!(std::fs::read(&path).unwrap(), baseline);
            assert_eq!(store.graph().unwrap().current_state_id(), current);
            assert_eq!(store.graph().unwrap().history_records().len(), versions);
            assert_eq!(index.find_nodes(&query, false).unwrap(), vec![0]);
            assert_eq!(
                index
                    .rebuild(store.read_view().unwrap())
                    .unwrap()
                    .find_nodes(&query, false)
                    .unwrap(),
                vec![0]
            );
            assert_eq!(
                store
                    .graph()
                    .unwrap()
                    .get_node_attr(0, &"value".into())
                    .unwrap(),
                Some(AttrValue::Int(2))
            );
            store.failure = None;
            assert_eq!(
                store
                    .restore_state(target, current, crate::StateRestoreMode::Switch)
                    .unwrap(),
                target
            );
            assert_eq!(
                pin.node_attr(0, &"value".into()).unwrap(),
                Some(AttrValue::Int(2))
            );
            assert_eq!(index.find_nodes(&query, false).unwrap(), vec![0]);
            assert!(index
                .rebuild(store.read_view().unwrap())
                .unwrap()
                .find_nodes(&query, false)
                .unwrap()
                .is_empty());
            drop(store);
            let reopened = DurableGraph::open(&path).unwrap();
            assert_eq!(reopened.graph().unwrap().current_state_id(), target);
            assert_eq!(reopened.graph().unwrap().history_records().len(), versions);
            assert_eq!(index.find_nodes(&query, false).unwrap(), vec![0]);
            assert!(index
                .rebuild(reopened.read_view().unwrap())
                .unwrap()
                .find_nodes(&query, false)
                .unwrap()
                .is_empty());
            assert_eq!(
                reopened
                    .graph()
                    .unwrap()
                    .get_node_attr(0, &"value".into())
                    .unwrap(),
                Some(AttrValue::Text("old".into()))
            );
        }
    }

    #[test]
    fn synced_restore_before_memory_install_recovers_and_semantic_corruption_never_repairs_bytes() {
        for variant in 0..5 {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("restore.ggj");
            let (graph, target, current) = source();
            let mut store = DurableGraph::create_from_graph(&path, &graph, None).unwrap();
            let additional_schema = if variant == 4 {
                Some(
                    GraphSchema::from_json(
                        r#"{"node_labels":{"Entity":{"value":{"type":"int"}}}}"#,
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            store
                .append(Record::RestoreState {
                    expected_state: if variant == 1 { target } else { current },
                    target_state: if variant == 2 { current + 100 } else { target },
                    branch: if variant == 3 { "other" } else { "main" }.into(),
                    additional_schema,
                })
                .unwrap();
            // Simulate termination after sync but before in-memory selection.
            assert_eq!(store.graph().unwrap().current_state_id(), current);
            drop(store);
            let bytes = std::fs::read(&path).unwrap();
            let recovered = DurableGraph::open(&path);
            if variant == 0 {
                let recovered = recovered.unwrap();
                assert_eq!(recovered.graph().unwrap().current_state_id(), target);
                assert!(recovered
                    .graph()
                    .unwrap()
                    .snapshot_at_commit(current)
                    .is_ok());
            } else {
                assert!(recovered.is_err(), "variant {variant}");
            }
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }
}

#[cfg(test)]
mod source_identity_tests {
    use super::*;
    fn legacy(path: &Path) -> DurableGraph {
        let mut graph = Graph::new_manual();
        graph.install_source_identity(None);
        DurableGraph::create_initialized(
            path,
            graph,
            None,
            Record::Init {
                config: GraphConfig::new(),
                schema: None,
                source_id: None,
            },
        )
        .unwrap()
    }
    #[test]
    fn namespace_append_failures_preserve_unqualified_storage_and_retry_once() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("legacy");
            let mut graph = legacy(&path);
            let bytes = std::fs::read(&path).unwrap();
            graph.failure = Some(failure);
            assert!(graph.initialize_source_identity().is_err());
            assert_eq!(graph.graph.source_id(), None);
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            graph.failure = None;
            let id = graph.initialize_source_identity().unwrap();
            let accepted = std::fs::read(&path).unwrap();
            assert_eq!(graph.initialize_source_identity().unwrap(), id);
            assert_eq!(std::fs::read(&path).unwrap(), accepted);
            assert_eq!(graph.graph.current_state_id(), 0);
            drop(graph);
            assert_eq!(
                DurableGraph::open(&path).unwrap().graph.source_id(),
                Some(id)
            );
        }
    }
    #[test]
    fn indeterminate_namespace_write_requires_reopen_and_recovers_accepted_identity() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("legacy");
        let mut graph = legacy(&path);
        graph.failure = Some(Failure::Rollback);
        assert!(graph.initialize_source_identity().is_err());
        assert_eq!(graph.graph.source_id(), None);
        assert!(graph.initialize_source_identity().is_err());
        drop(graph);
        let mut recovered = DurableGraph::open(&path).unwrap();
        let id = recovered.graph.source_id().unwrap();
        assert_eq!(recovered.initialize_source_identity().unwrap(), id);
    }
}

#[cfg(test)]
mod atomic_evidence_tests {
    use super::*;
    fn source() -> crate::GraphView {
        let mut graph = Graph::new();
        graph.add_node().unwrap();
        graph
            .set_node_attr(
                0,
                "raw".into(),
                crate::AttrValue::Text("source content".repeat(1024)),
            )
            .unwrap();
        graph.read_view().unwrap()
    }
    #[test]
    fn rejected_evidence_appends_never_register_sources_nodes_or_partial_content() {
        for failure in [
            Failure::BeforeHeader,
            Failure::AfterHeader,
            Failure::AfterPayload,
            Failure::AfterSync,
        ] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("evidence");
            let mut graph = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let source = source();
            graph.failure = Some(failure);
            assert!(graph
                .create_evidence(&source, Default::default(), 0, Some(20))
                .is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(graph.graph.pool().subgraph_count(), 0);
            assert_eq!(graph.graph.node_count(), 0);
            assert_eq!(graph.graph.current_state_id(), 0);
            graph.failure = None;
            assert_eq!(
                graph
                    .create_evidence(&source, Default::default(), 0, Some(20))
                    .unwrap(),
                0
            );
            let first_bytes = std::fs::metadata(&path).unwrap().len();
            assert_eq!(
                graph
                    .create_evidence(&source, Default::default(), 1, Some(21))
                    .unwrap(),
                1
            );
            let second_bytes = std::fs::metadata(&path).unwrap().len();
            assert!(second_bytes - first_bytes < first_bytes / 2); // no repeated source payload
            drop(graph);
            let graph = DurableGraph::open(&path).unwrap();
            assert_eq!(graph.graph.node_count(), 2);
            assert_eq!(graph.graph.pool().subgraph_count(), 1);
            assert_eq!(graph.graph.current_state_id(), 2);
        }
    }
    #[test]
    fn complete_forged_or_opaque_source_frames_reject_without_repairing_storage() {
        for opaque in [false, true] {
            let temp = tempfile::tempdir().unwrap();
            let path = temp.path().join("evidence");
            let mut store = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
            let revision =
                super::super::retained_group::RetainedGroup::for_evidence(source()).unwrap();
            let id = revision.id();
            let documents = super::super::retained_group::documents(&revision).unwrap();
            let staged = store
                .graph
                .pool_mut()
                .prepare_group_documents(documents.clone())
                .unwrap();
            let batch = store
                .graph
                .meta_node_creation_batch(id, Default::default(), Some(20))
                .unwrap();
            let mut prepared = store
                .graph
                .prepare_publication_with_sources(batch.clone(), 0, None, &staged)
                .unwrap();
            install_meta_kinds(&mut prepared, 0, &[0]).unwrap();
            let mut stored = StoredBatch::encode(&batch).unwrap();
            stored.meta_nodes = vec![0];
            stored.sources = documents;
            let last = stored.sources.len() - 1;
            let mut value = serde_json::to_value(&stored.sources[last].1).unwrap();
            if opaque {
                value.as_object_mut().unwrap().remove("source_id");
                value["version"] = serde_json::json!(1);
            } else {
                value["source_id"] = serde_json::json!(crate::SourceId::new().to_string());
            }
            stored.sources[last].1 = serde_json::from_value(value).unwrap();
            store
                .append(Record::Batch {
                    request_id: None,
                    expected_state: 0,
                    batch: Box::new(stored),
                    metadata: prepared.metadata,
                    message: "create_evidence".into(),
                    author: "test".into(),
                    additional_schema: None,
                })
                .unwrap();
            drop(store);
            let bytes = std::fs::read(&path).unwrap();
            assert!(DurableGraph::open(&path).is_err());
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
        }
    }
    #[test]
    fn indeterminate_evidence_frame_recovers_one_complete_source_and_episode() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("evidence");
        let mut graph = DurableGraph::create(&path, GraphConfig::new(), None).unwrap();
        let source = source();
        let fact = source
            .fact_identity(crate::ExternalEntityRef::Node(0))
            .unwrap();
        graph.failure = Some(Failure::Rollback);
        assert!(graph
            .create_evidence(&source, Default::default(), 0, Some(20))
            .is_err());
        assert!(graph.graph().is_err());
        drop(graph);
        let graph = DurableGraph::open(&path).unwrap();
        assert_eq!(graph.graph.current_state_id(), 1);
        assert_eq!(graph.graph.node_count(), 1);
        assert_eq!(graph.graph.pool().subgraph_count(), 1);
        assert_eq!(
            graph
                .read_view()
                .unwrap()
                .build_group_index()
                .unwrap()
                .fact_node_references(fact, false)
                .unwrap()
                .len(),
            1
        );
    }
}
