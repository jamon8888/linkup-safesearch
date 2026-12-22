//! Durable storage for the sanitized search corpus.
//!
//! This module is deliberately the only place where the corpus database is
//! opened. Its interface accepts [`CorpusDoc`] values whose text is already
//! pseudonymized. The encrypted vault remains the only storage for originals.
//!
//! SQLite FTS5 is used for the durable lexical index. Vector records are
//! stored as little-endian `f32` blobs with model and dimension metadata so a
//! later search adapter can load them. This tranche does not implement ANN or
//! claim that the vector table is an ANN index.

use crate::rag::CorpusDoc;
use anyhow::{Context, Result, bail};
use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

const SCHEMA_VERSION: i64 = 1;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS corpus_documents (
    id TEXT PRIMARY KEY NOT NULL,
    source_token TEXT NOT NULL,
    sanitized_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    CHECK (source_token GLOB '[[]DOC_[0-9A-Fa-f]*[]]')
);

CREATE VIRTUAL TABLE IF NOT EXISTS corpus_documents_fts USING fts5(
    doc_id UNINDEXED,
    source_token UNINDEXED,
    sanitized_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS corpus_chunk_vectors (
    chunk_id TEXT NOT NULL,
    doc_id TEXT NOT NULL REFERENCES corpus_documents(id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK (dimensions > 0),
    vector_f32 BLOB NOT NULL,
    content_hash TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (chunk_id, model_id)
);

CREATE INDEX IF NOT EXISTS corpus_chunk_vectors_doc_idx
    ON corpus_chunk_vectors (doc_id);
"#;

/// The seam used by the server and by future storage adapters.
pub trait CorpusStore: Send + Sync {
    fn load_documents(&self) -> Result<Vec<CorpusDoc>>;
    fn upsert_document(&self, document: &CorpusDoc) -> Result<()>;
    fn clear(&self) -> Result<()>;
    fn lexical_search(&self, query: &str, limit: usize) -> Result<Vec<LexicalHit>>;
    fn put_vectors(&self, vectors: &[VectorRecord]) -> Result<()>;
    fn load_vectors(&self, model_id: &str) -> Result<Vec<VectorRecord>>;
}

/// A safe, durable lexical result. The snippet is sanitized by construction.
#[derive(Debug, Clone, PartialEq)]
pub struct LexicalHit {
    pub doc_id: String,
    pub source_token: String,
    pub snippet: String,
    pub score: f64,
}

/// Vector storage format reserved for the durable search adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorRecord {
    pub chunk_id: String,
    pub doc_id: String,
    pub model_id: String,
    pub dimensions: usize,
    pub values: Vec<f32>,
}

/// SQLite-backed corpus adapter. The database contains sanitized text only.
pub struct SqliteCorpusStore {
    path: PathBuf,
    connection: Mutex<Connection>,
}

impl SqliteCorpusStore {
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating corpus directory {}", parent.display()))?;
        }
        let connection = Connection::open(&path)
            .with_context(|| format!("opening corpus database {}", path.display()))?;
        connection.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = FULL;",
        )?;
        let current_version: i64 =
            connection.query_row("PRAGMA user_version", [], |row| row.get(0))?;
        if current_version > SCHEMA_VERSION {
            bail!(
                "corpus database schema version {current_version} is newer than supported version {SCHEMA_VERSION}"
            );
        }
        let tx = connection.unchecked_transaction()?;
        tx.execute_batch(SCHEMA)
            .with_context(|| format!("initializing corpus database {}", path.display()))?;
        if current_version < SCHEMA_VERSION {
            tx.execute_batch(&format!("PRAGMA user_version = {SCHEMA_VERSION}"))?;
        }
        tx.commit()?;
        restrict_database_permissions(&path)?;
        Ok(Self {
            path,
            connection: Mutex::new(connection),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl CorpusStore for SqliteCorpusStore {
    fn load_documents(&self) -> Result<Vec<CorpusDoc>> {
        let connection = self.connection.lock().expect("corpus database lock");
        let mut statement = connection.prepare(
            "SELECT id, source_token, sanitized_text FROM corpus_documents ORDER BY created_at, id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(CorpusDoc {
                id: row.get(0)?,
                source: row.get(1)?,
                text: row.get(2)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("loading sanitized corpus documents")
    }

    fn upsert_document(&self, document: &CorpusDoc) -> Result<()> {
        validate_document(document)?;
        let content_hash = content_hash(&document.text);
        let now = unix_timestamp();
        let connection = self.connection.lock().expect("corpus database lock");
        let tx = connection.unchecked_transaction()?;
        tx.execute(
            "INSERT INTO corpus_documents
                (id, source_token, sanitized_text, content_hash, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?5)
             ON CONFLICT(id) DO UPDATE SET
                source_token = excluded.source_token,
                sanitized_text = excluded.sanitized_text,
                content_hash = excluded.content_hash,
                updated_at = excluded.updated_at",
            params![
                document.id,
                document.source,
                document.text,
                content_hash,
                now
            ],
        )?;
        tx.execute(
            "DELETE FROM corpus_documents_fts WHERE doc_id = ?1",
            params![document.id],
        )?;
        tx.execute(
            "INSERT INTO corpus_documents_fts (doc_id, source_token, sanitized_text)
             VALUES (?1, ?2, ?3)",
            params![document.id, document.source, document.text],
        )?;
        tx.commit()?;
        restrict_database_permissions(&self.path)?;
        Ok(())
    }

    fn clear(&self) -> Result<()> {
        let connection = self.connection.lock().expect("corpus database lock");
        let tx = connection.unchecked_transaction()?;
        tx.execute("DELETE FROM corpus_chunk_vectors", [])?;
        tx.execute("DELETE FROM corpus_documents_fts", [])?;
        tx.execute("DELETE FROM corpus_documents", [])?;
        tx.commit()?;
        restrict_database_permissions(&self.path)?;
        Ok(())
    }

    fn lexical_search(&self, query: &str, limit: usize) -> Result<Vec<LexicalHit>> {
        let query = fts_query(query);
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let connection = self.connection.lock().expect("corpus database lock");
        let mut statement = connection.prepare(
            "SELECT doc_id, source_token,
                    snippet(corpus_documents_fts, 2, '', '', ' … ', 24),
                    bm25(corpus_documents_fts)
             FROM corpus_documents_fts
             WHERE corpus_documents_fts MATCH ?1
             ORDER BY bm25(corpus_documents_fts), doc_id
             LIMIT ?2",
        )?;
        let rows = statement.query_map(params![query, limit as i64], |row| {
            Ok(LexicalHit {
                doc_id: row.get(0)?,
                source_token: row.get(1)?,
                snippet: row.get(2)?,
                score: row.get(3)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("searching sanitized corpus with FTS5")
    }

    /// Replaces the stored vectors for the model ids present in `vectors`.
    ///
    /// A full index build supplies every chunk of the current chunking, so old chunk
    /// identities (for example after `chunk_chars` changes) must not survive and make
    /// startup restoration fail on unknown chunk ids.
    fn put_vectors(&self, vectors: &[VectorRecord]) -> Result<()> {
        let connection = self.connection.lock().expect("corpus database lock");
        let tx = connection.unchecked_transaction()?;
        let mut replaced_models = std::collections::HashSet::new();
        for vector in vectors {
            validate_vector(vector)?;
            if replaced_models.insert(vector.model_id.as_str()) {
                tx.execute(
                    "DELETE FROM corpus_chunk_vectors WHERE model_id = ?1",
                    params![vector.model_id],
                )?;
            }
            let bytes = vector
                .values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>();
            let inserted = tx.execute(
                "INSERT INTO corpus_chunk_vectors
                    (chunk_id, doc_id, model_id, dimensions, vector_f32, content_hash, created_at)
                 SELECT ?1, ?2, ?3, ?4, ?5, content_hash, ?6
                 FROM corpus_documents WHERE id = ?2
                 ON CONFLICT(chunk_id, model_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    dimensions = excluded.dimensions,
                    vector_f32 = excluded.vector_f32,
                    content_hash = excluded.content_hash,
                    created_at = excluded.created_at",
                params![
                    vector.chunk_id,
                    vector.doc_id,
                    vector.model_id,
                    vector.dimensions as i64,
                    bytes,
                    unix_timestamp()
                ],
            )?;
            if inserted != 1 {
                bail!("durable vector references unknown document");
            }
        }
        tx.commit()?;
        restrict_database_permissions(&self.path)?;
        Ok(())
    }

    fn load_vectors(&self, model_id: &str) -> Result<Vec<VectorRecord>> {
        let connection = self.connection.lock().expect("corpus database lock");
        let mut statement = connection.prepare(
            "SELECT chunk_id, doc_id, model_id, dimensions, vector_f32, content_hash
             FROM corpus_chunk_vectors WHERE model_id = ?1 ORDER BY chunk_id",
        )?;
        let rows = statement.query_map(params![model_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, i64>(3)?,
                row.get::<_, Vec<u8>>(4)?,
                row.get::<_, String>(5)?,
            ))
        })?;
        let mut raw = Vec::new();
        let mut doc_ids = std::collections::HashSet::new();
        for row in rows {
            let (chunk_id, doc_id, model_id, dimensions, bytes, content_hash) = row?;
            doc_ids.insert(doc_id.clone());
            raw.push((chunk_id, doc_id, model_id, dimensions, bytes, content_hash));
        }
        if raw.is_empty() {
            return Ok(Vec::new());
        }

        // Hash each distinct referenced document once, not once per chunk vector.
        let mut doc_hashes = std::collections::HashMap::with_capacity(doc_ids.len());
        {
            let mut documents = connection
                .prepare("SELECT id, content_hash, sanitized_text FROM corpus_documents")?;
            let rows = documents.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            for row in rows {
                let (id, stored_hash, sanitized_text) = row?;
                if !doc_ids.contains(&id) {
                    continue;
                }
                let actual_hash = content_hash(&sanitized_text);
                if stored_hash != actual_hash {
                    bail!("sanitized document content hash mismatch for document {id}");
                }
                doc_hashes.insert(id, actual_hash);
            }
        }

        let mut out = Vec::new();
        for (chunk_id, doc_id, model_id, dimensions, bytes, vector_content_hash) in raw {
            let Some(document_content_hash) = doc_hashes.get(&doc_id) else {
                bail!("durable vector references unknown document {doc_id}");
            };
            if vector_content_hash != document_content_hash.as_str() {
                bail!("stale vector content hash for chunk {chunk_id}");
            }
            let (chunks, remainder) = bytes.as_chunks::<4>();
            if !remainder.is_empty() {
                bail!("invalid vector byte length for chunk {chunk_id}");
            }
            let values = chunks
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect::<Vec<_>>();
            if dimensions <= 0 || values.len() != dimensions as usize {
                bail!("invalid vector dimensions for chunk {chunk_id}");
            }
            if values.iter().any(|value| !value.is_finite()) {
                bail!("invalid vector value for chunk {chunk_id}");
            }
            out.push(VectorRecord {
                chunk_id,
                doc_id,
                model_id,
                dimensions: dimensions as usize,
                values,
            });
        }
        Ok(out)
    }
}

fn validate_document(document: &CorpusDoc) -> Result<()> {
    if document.id.trim().is_empty() || document.text.trim().is_empty() {
        bail!("a corpus document needs a non-empty id and sanitized text");
    }
    if !is_source_token(&document.source) {
        bail!("corpus source must be an opaque [DOC_*] token, never a file name");
    }
    Ok(())
}

fn validate_vector(vector: &VectorRecord) -> Result<()> {
    if vector.chunk_id.trim().is_empty()
        || vector.doc_id.trim().is_empty()
        || vector.model_id.trim().is_empty()
        || vector.dimensions == 0
        || vector.values.len() != vector.dimensions
    {
        bail!("invalid durable vector record");
    }
    if vector.values.iter().any(|value| !value.is_finite()) {
        bail!("durable vector contains a non-finite value");
    }
    Ok(())
}

fn is_source_token(source: &str) -> bool {
    let Some(inner) = source
        .strip_prefix("[DOC_")
        .and_then(|s| s.strip_suffix(']'))
    else {
        return false;
    };
    !inner.is_empty() && inner.chars().all(|c| c.is_ascii_hexdigit())
}

fn fts_query(query: &str) -> String {
    query
        .split_whitespace()
        .filter(|term| !term.is_empty())
        .map(|term| format!("\"{}\"", term.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" AND ")
}

fn content_hash(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Stable identity for a sanitized document. It never uses the original file name.
pub fn sanitized_document_id(text: &str) -> String {
    format!("D{}", &content_hash(text)[..24])
}

/// Stable source label used in memory, citations and the SQLite corpus.
pub fn sanitized_source_token(document_id: &str) -> String {
    let suffix = document_id.strip_prefix('D').unwrap_or(document_id);
    format!("[DOC_{}]", &suffix[..suffix.len().min(24)])
}

fn unix_timestamp() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

fn restrict_database_permissions(path: &Path) -> Result<()> {
    restrict_file_permissions(path)?;
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let sidecar = PathBuf::from(sidecar);
        if sidecar.exists() {
            restrict_file_permissions(&sidecar)?;
        }
    }
    Ok(())
}

fn restrict_file_permissions(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut permissions = std::fs::metadata(path)?.permissions();
        permissions.set_mode(0o600);
        std::fs::set_permissions(path, permissions)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn document(text: &str) -> CorpusDoc {
        let id = sanitized_document_id(text);
        CorpusDoc {
            source: sanitized_source_token(&id),
            id,
            text: text.to_string(),
        }
    }

    #[test]
    fn persists_reload_is_idempotent_and_does_not_store_file_names_or_pii() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("corpus.sqlite");
        let sanitized = "[PERSON_1] a signé [EMAIL_1] pour le contrat de rupture.";
        let store = SqliteCorpusStore::open(&path).unwrap();
        let doc = document(sanitized);
        store.upsert_document(&doc).unwrap();
        store.upsert_document(&doc).unwrap();
        let loaded = store.load_documents().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, doc.id);
        assert_eq!(loaded[0].source, doc.source);
        assert_eq!(loaded[0].text, doc.text);
        let hits = store.lexical_search("contrat rupture", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source_token, doc.source);
        assert!(!hits[0].snippet.contains("Jean Dupont"));
        drop(store);

        let bytes = std::fs::read(&path).unwrap();
        assert!(!String::from_utf8_lossy(&bytes).contains("Jean Dupont"));
        assert!(!String::from_utf8_lossy(&bytes).contains("jean.dupont@example.test"));

        let reopened = SqliteCorpusStore::open(&path).unwrap();
        let reloaded = reopened.load_documents().unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].id, doc.id);
        assert_eq!(reloaded[0].source, doc.source);
        assert_eq!(reloaded[0].text, doc.text);
    }

    #[test]
    fn rejects_a_real_file_name_at_the_storage_seam() {
        let dir = tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.sqlite")).unwrap();
        let error = store
            .upsert_document(&CorpusDoc {
                id: "D1".into(),
                source: "Contrat_Dupont.txt".into(),
                text: "[PERSON_1] contrat".into(),
            })
            .unwrap_err();
        assert!(error.to_string().contains("opaque"));
    }

    #[test]
    fn stores_and_reloads_vectors_without_claiming_ann() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("corpus.sqlite");
        let store = SqliteCorpusStore::open(&path).unwrap();
        let doc = document("[PERSON_1] contrat");
        store.upsert_document(&doc).unwrap();
        let vector = VectorRecord {
            chunk_id: "chunk-1".into(),
            doc_id: doc.id.clone(),
            model_id: "test-model".into(),
            dimensions: 3,
            values: vec![0.25, -1.0, 2.5],
        };
        store.put_vectors(std::slice::from_ref(&vector)).unwrap();
        assert_eq!(
            store.load_vectors("test-model").unwrap(),
            vec![vector.clone()]
        );
        drop(store);

        let reopened = SqliteCorpusStore::open(&path).unwrap();
        assert_eq!(reopened.load_vectors("test-model").unwrap(), vec![vector]);
    }

    #[test]
    fn loads_many_vectors_for_one_document_and_detects_a_single_stale_chunk() {
        let dir = tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.sqlite")).unwrap();
        let doc = document("[PERSON_1] contrat de rupture brutale");
        store.upsert_document(&doc).unwrap();
        let records = (0..8)
            .map(|i| VectorRecord {
                chunk_id: format!("chunk-{i}"),
                doc_id: doc.id.clone(),
                model_id: "test-model".into(),
                dimensions: 2,
                values: vec![i as f32, -(i as f32)],
            })
            .collect::<Vec<_>>();
        store.put_vectors(&records).unwrap();
        assert_eq!(store.load_vectors("test-model").unwrap(), records);

        let connection = store.connection.lock().unwrap();
        connection
            .execute(
                "UPDATE corpus_chunk_vectors SET content_hash = 'stale'
                 WHERE chunk_id = 'chunk-4'",
                [],
            )
            .unwrap();
        drop(connection);
        let error = store.load_vectors("test-model").unwrap_err();
        assert!(error.to_string().contains("stale vector content hash"));
    }

    #[test]
    fn replacing_vectors_prunes_stale_chunk_identities_for_the_same_model() {
        let dir = tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.sqlite")).unwrap();
        let doc = document("[PERSON_1] contrat");
        store.upsert_document(&doc).unwrap();
        let other_model = VectorRecord {
            chunk_id: "chunk-1".into(),
            doc_id: doc.id.clone(),
            model_id: "other-model".into(),
            dimensions: 1,
            values: vec![0.5],
        };
        store
            .put_vectors(&[
                VectorRecord {
                    model_id: "test-model".into(),
                    ..other_model.clone()
                },
                other_model.clone(),
            ])
            .unwrap();

        let replacement = VectorRecord {
            chunk_id: "chunk-2".into(),
            model_id: "test-model".into(),
            values: vec![-0.5],
            ..other_model.clone()
        };
        store
            .put_vectors(std::slice::from_ref(&replacement))
            .unwrap();

        assert_eq!(store.load_vectors("test-model").unwrap(), vec![replacement]);
        assert_eq!(
            store.load_vectors("other-model").unwrap(),
            vec![other_model]
        );
    }

    #[test]
    fn rejects_vectors_for_unknown_documents() {
        let dir = tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.sqlite")).unwrap();
        let error = store
            .put_vectors(&[VectorRecord {
                chunk_id: "chunk-unknown".into(),
                doc_id: "Ddoes-not-exist".into(),
                model_id: "test-model".into(),
                dimensions: 1,
                values: vec![1.0],
            }])
            .unwrap_err();
        assert!(error.to_string().contains("unknown document"));
        assert!(store.load_vectors("test-model").unwrap().is_empty());
    }

    #[test]
    fn rejects_vectors_when_sanitized_document_content_changes() {
        let dir = tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.sqlite")).unwrap();
        let original = document("[PERSON_1] contrat initial");
        store.upsert_document(&original).unwrap();
        store
            .put_vectors(&[VectorRecord {
                chunk_id: "chunk-stale".into(),
                doc_id: original.id.clone(),
                model_id: "test-model".into(),
                dimensions: 2,
                values: vec![0.5, -0.25],
            }])
            .unwrap();

        store
            .upsert_document(&CorpusDoc {
                id: original.id.clone(),
                source: original.source.clone(),
                text: "[PERSON_1] contrat modifié".into(),
            })
            .unwrap();

        let error = store.load_vectors("test-model").unwrap_err();
        assert!(error.to_string().contains("stale vector content hash"));
    }

    #[test]
    fn upgrades_a_pre_vector_database_schema() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("corpus.sqlite");
        let connection = Connection::open(&path).unwrap();
        connection
            .execute_batch(
                "CREATE TABLE corpus_documents (
                    id TEXT PRIMARY KEY NOT NULL,
                    source_token TEXT NOT NULL,
                    sanitized_text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                PRAGMA user_version = 0;",
            )
            .unwrap();
        drop(connection);

        let store = SqliteCorpusStore::open(&path).unwrap();
        let version: i64 = store
            .connection
            .lock()
            .unwrap()
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        assert!(store.load_vectors("test-model").unwrap().is_empty());
    }

    #[test]
    fn rejects_a_database_with_a_newer_schema_version() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("corpus.sqlite");
        let connection = Connection::open(&path).unwrap();
        connection
            .execute_batch(&format!("PRAGMA user_version = {};", SCHEMA_VERSION + 1))
            .unwrap();
        drop(connection);

        let error = SqliteCorpusStore::open(&path).err().unwrap();
        assert!(error.to_string().contains("newer than supported version"));
    }

    #[test]
    fn rejects_corrupted_dimensions_and_non_finite_values() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("corpus.sqlite");
        let store = SqliteCorpusStore::open(&path).unwrap();
        let doc = document("[PERSON_1] contrat");
        store.upsert_document(&doc).unwrap();
        let vector = VectorRecord {
            chunk_id: "chunk-1".into(),
            doc_id: doc.id.clone(),
            model_id: "test-model".into(),
            dimensions: 2,
            values: vec![0.25, -1.0],
        };
        store.put_vectors(std::slice::from_ref(&vector)).unwrap();

        let error = store
            .put_vectors(&[VectorRecord {
                values: vec![f32::NAN, 1.0],
                ..vector.clone()
            }])
            .unwrap_err();
        assert!(error.to_string().contains("non-finite"));

        {
            let connection = store.connection.lock().unwrap();
            connection
                .execute(
                    "UPDATE corpus_chunk_vectors SET dimensions = 3 WHERE chunk_id = 'chunk-1'",
                    [],
                )
                .unwrap();
        }
        let error = store.load_vectors("test-model").unwrap_err();
        assert!(error.to_string().contains("invalid vector dimensions"));

        {
            let connection = store.connection.lock().unwrap();
            connection
                .execute(
                    "UPDATE corpus_chunk_vectors
                     SET dimensions = 2, vector_f32 = X'0000C07F0000803F'
                     WHERE chunk_id = 'chunk-1'",
                    [],
                )
                .unwrap();
        }
        let error = store.load_vectors("test-model").unwrap_err();
        assert!(error.to_string().contains("invalid vector value"));
    }

    #[test]
    fn rejects_vectors_when_stored_document_hash_no_longer_matches_text() {
        let dir = tempdir().unwrap();
        let store = SqliteCorpusStore::open(dir.path().join("corpus.sqlite")).unwrap();
        let doc = document("[PERSON_1] contrat initial");
        store.upsert_document(&doc).unwrap();
        store
            .put_vectors(&[VectorRecord {
                chunk_id: "chunk-1".into(),
                doc_id: doc.id.clone(),
                model_id: "test-model".into(),
                dimensions: 1,
                values: vec![1.0],
            }])
            .unwrap();

        store
            .connection
            .lock()
            .unwrap()
            .execute(
                "UPDATE corpus_documents SET sanitized_text = '[PERSON_1] contrat altéré' WHERE id = ?1",
                params![doc.id],
            )
            .unwrap();

        let error = store.load_vectors("test-model").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("sanitized document content hash mismatch")
        );
    }
}
