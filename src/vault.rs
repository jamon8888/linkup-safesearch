//! The vault: the only place where original values and pseudonymization tokens meet.
//!
//! xberg allocates tokens (`[PERSON_1]`) per extraction pass, so two documents of the same
//! dossier would both contain a *different* `[PERSON_1]`. The vault re-allocates tokens at
//! dossier level (same original -> same token, across every document), keeps the mapping
//! encrypted at rest with xberg's AES-256-GCM + scrypt format, and offers the guard rails
//! used before anything leaves the machine.

use anyhow::{Context, Result, bail};
use regex::{Captures, Regex};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::LazyLock;
use xberg::text::redaction::{
    RehydrationMap, SubjectMatch, decrypt_map, encrypt_map, find_subject, forget_subject,
};

/// Matches any `[CATEGORY_N]` token.
pub static TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[([A-Z][A-Z0-9_]*?)_(\d+)\]").expect("valid token regex"));

/// Category reserved for source file names (file names routinely contain client names).
pub const DOC_CATEGORY: &str = "DOC";

const MIN_PASSPHRASE_CHARS: usize = 12;

/// Split `[PERSON_12]` into `("PERSON", 12)`.
pub fn parse_token(token: &str) -> Option<(String, u32)> {
    let caps = TOKEN_RE.captures(token)?;
    if caps.get(0)?.as_str() != token {
        return None;
    }
    Some((caps[1].to_string(), caps[2].parse().ok()?))
}

/// A run of text after rehydration. `token` is set for placeholders; `restored` tells whether the
/// vault knew it (an unknown or forgotten token stays as the bare placeholder).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Segment {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    pub restored: bool,
}

#[derive(Debug, Default)]
pub struct RehydrateStats {
    pub restored: usize,
    pub unknown_tokens: Vec<String>,
}

#[derive(Debug, Default, Clone)]
pub struct Vault {
    /// token -> original
    entries: BTreeMap<String, String>,
    /// (category, original) -> token
    index: HashMap<(String, String), String>,
    /// category -> highest number allocated
    counters: HashMap<String, u32>,
}

impl Vault {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of live mappings (tombstones excluded).
    pub fn len(&self) -> usize {
        self.entries.values().filter(|o| !o.is_empty()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn from_map(map: RehydrationMap) -> Self {
        let mut vault = Self::new();
        for (token, original) in map {
            if let Some((category, n)) = parse_token(&token) {
                let counter = vault.counters.entry(category.clone()).or_insert(0);
                *counter = (*counter).max(n);
                // An empty original is a tombstone (forgotten subject): keep it so the number is
                // never handed out again, but never index it.
                if !original.is_empty() {
                    vault
                        .index
                        .insert((category, original.clone()), token.clone());
                }
            }
            vault.entries.insert(token, original);
        }
        vault
    }

    pub fn to_map(&self) -> RehydrationMap {
        self.entries
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Open an encrypted vault, or start an empty one if the file does not exist yet.
    pub fn open(path: &Path, passphrase: &str) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let blob =
            std::fs::read(path).with_context(|| format!("reading vault {}", path.display()))?;
        let map = decrypt_map(&blob, passphrase).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self::from_map(map))
    }

    /// Open an existing vault; fail if it is missing (used by rehydrate/find/forget/cite).
    pub fn open_existing(path: &Path, passphrase: &str) -> Result<Self> {
        if !path.exists() {
            bail!("vault {} does not exist", path.display());
        }
        Self::open(path, passphrase)
    }

    /// Encrypt and write atomically, owner-only permissions.
    pub fn save(&self, path: &Path, passphrase: &str) -> Result<()> {
        check_passphrase(passphrase)?;
        let blob = encrypt_map(&self.to_map(), passphrase).map_err(|e| anyhow::anyhow!("{e}"))?;
        let tmp = path.with_extension("xpii.tmp");
        std::fs::write(&tmp, blob).with_context(|| format!("writing {}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Dossier-level token for `(category, original)`: reuse if known, allocate otherwise.
    pub fn register(&mut self, category: &str, original: &str) -> String {
        let key = (category.to_string(), original.to_string());
        if let Some(token) = self.index.get(&key) {
            return token.clone();
        }
        let counter = self.counters.entry(category.to_string()).or_insert(0);
        *counter += 1;
        let token = format!("[{category}_{counter}]");
        self.entries.insert(token.clone(), original.to_string());
        self.index.insert(key, token.clone());
        token
    }

    /// Take the per-document map xberg produced and rewrite `text` so that every local token
    /// becomes the dossier-level token. Single pass, so `[PERSON_1] -> [PERSON_2]` followed by
    /// `[PERSON_2] -> [PERSON_3]` can never cascade.
    pub fn adopt(&mut self, local: &RehydrationMap, text: &str) -> String {
        let mut translate: HashMap<&str, String> = HashMap::new();
        for (local_token, original) in local {
            if let Some((category, _)) = parse_token(local_token) {
                let global = self.register(&category, original);
                translate.insert(local_token.as_str(), global);
            }
        }
        TOKEN_RE
            .replace_all(text, |caps: &Captures| {
                translate
                    .get(&caps[0])
                    .cloned()
                    .unwrap_or_else(|| caps[0].to_string())
            })
            .into_owned()
    }

    /// Replace every known original (case-insensitive, longest first) with its token, so a query
    /// typed with real names can be searched in the pseudonymized corpus.
    pub fn pseudonymize(&self, text: &str) -> String {
        let mut pairs: Vec<(&String, &String)> = self
            .entries
            .iter()
            .filter(|(_, o)| o.chars().count() >= 3)
            .map(|(t, o)| (o, t))
            .collect();
        pairs.sort_by(|a, b| {
            b.0.chars()
                .count()
                .cmp(&a.0.chars().count())
                .then(a.1.cmp(b.1))
        });
        if pairs.is_empty() {
            return text.to_string();
        }
        let mut by_lower: HashMap<String, String> = HashMap::new();
        let mut alts = Vec::new();
        for (original, token) in pairs {
            let key = original.to_lowercase();
            if by_lower.contains_key(&key) {
                continue;
            }
            by_lower.insert(key, token.clone());
            let mut alt = regex::escape(original);
            if original.chars().next().is_some_and(char::is_alphanumeric) {
                alt = format!(r"\b{alt}");
            }
            if original.chars().last().is_some_and(char::is_alphanumeric) {
                alt = format!(r"{alt}\b");
            }
            alts.push(alt);
        }
        match Regex::new(&format!("(?i){}", alts.join("|"))) {
            Ok(re) => re
                .replace_all(text, |c: &Captures| {
                    by_lower
                        .get(&c[0].to_lowercase())
                        .cloned()
                        .unwrap_or_else(|| c[0].to_string())
                })
                .into_owned(),
            Err(_) => text.to_string(),
        }
    }

    /// The original value behind one token (None when unknown or forgotten).
    pub fn find_original(&self, token: &str) -> Option<String> {
        self.entries.get(token).filter(|o| !o.is_empty()).cloned()
    }

    /// Put the original values back. Unknown tokens (e.g. forgotten subjects) are left as-is.
    pub fn rehydrate(&self, text: &str) -> (String, RehydrateStats) {
        let mut stats = RehydrateStats::default();
        let out = TOKEN_RE
            .replace_all(text, |caps: &Captures| {
                match self.entries.get(&caps[0]).filter(|o| !o.is_empty()) {
                    Some(original) => {
                        stats.restored += 1;
                        original.clone()
                    }
                    None => {
                        if !stats.unknown_tokens.contains(&caps[0].to_string()) {
                            stats.unknown_tokens.push(caps[0].to_string());
                        }
                        caps[0].to_string()
                    }
                }
            })
            .into_owned();
        (out, stats)
    }

    /// Rehydrate into segments so a UI can highlight restored values (plain / restored / unknown token).
    pub fn rehydrate_segments(&self, text: &str) -> Vec<Segment> {
        let mut out = Vec::new();
        let mut last = 0;
        for m in TOKEN_RE.find_iter(text) {
            if m.start() > last {
                out.push(Segment {
                    text: text[last..m.start()].to_string(),
                    token: None,
                    restored: false,
                });
            }
            match self.entries.get(m.as_str()).filter(|o| !o.is_empty()) {
                Some(original) => out.push(Segment {
                    text: original.clone(),
                    token: Some(m.as_str().to_string()),
                    restored: true,
                }),
                None => out.push(Segment {
                    text: m.as_str().to_string(),
                    token: Some(m.as_str().to_string()),
                    restored: false,
                }),
            }
            last = m.end();
        }
        if last < text.len() {
            out.push(Segment {
                text: text[last..].to_string(),
                token: None,
                restored: false,
            });
        }
        out
    }

    /// Egress guard: refuse to let `text` leave the machine if it contains a vault token or any
    /// original value. Used before every call to an external API.
    pub fn egress_check(&self, text: &str) -> Result<()> {
        check_no_tokens(text)?;
        self.check_no_originals(text)
    }

    /// Like [`Self::egress_check`] but tokens are allowed: for sanitized passages sent to a model
    /// the user chose, where a token is by design and an *original value* is the leak.
    pub fn check_no_originals(&self, text: &str) -> Result<()> {
        let haystack = text.to_lowercase();
        for (token, original) in &self.entries {
            if original.chars().count() >= 3 && haystack.contains(&original.to_lowercase()) {
                bail!("egress blocked: outbound text contains the original value behind {token}");
            }
        }
        Ok(())
    }

    pub fn find(&self, query: &str) -> Vec<SubjectMatch> {
        let live: RehydrationMap = self
            .entries
            .iter()
            .filter(|(_, o)| !o.is_empty())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        find_subject(&live, query)
    }

    /// Right to erasure for one subject: drop every mapping whose token or original matches.
    ///
    /// The original is erased but the token stays in the vault as an empty *tombstone*: sanitized
    /// files already written still contain that token, so the number must never be reassigned to
    /// another person (it would rehydrate to the wrong name).
    pub fn forget(&mut self, query: &str) -> Vec<SubjectMatch> {
        let mut map: RehydrationMap = self
            .entries
            .iter()
            .filter(|(_, o)| !o.is_empty())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let removed = forget_subject(&mut map, query);
        let mut next = self.to_map();
        for m in &removed {
            next.insert(m.token.clone(), String::new());
        }
        *self = Self::from_map(next);
        removed
    }
}

/// Tokens carry no identity, but an *outbound* query should not contain any: it means the
/// caller passed document text where only public references belong.
pub fn check_no_tokens(text: &str) -> Result<()> {
    if let Some(m) = TOKEN_RE.find(text) {
        bail!(
            "egress blocked: outbound text contains pseudonymization token {}",
            m.as_str()
        );
    }
    Ok(())
}

pub fn check_passphrase(passphrase: &str) -> Result<()> {
    if passphrase.chars().count() < MIN_PASSPHRASE_CHARS {
        bail!(
            "passphrase must be at least {MIN_PASSPHRASE_CHARS} characters (set LINKUP_SAFESEARCH_PASSPHRASE)"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(pairs: &[(&str, &str)]) -> RehydrationMap {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn same_person_gets_same_token_across_documents() {
        let mut vault = Vault::new();
        let doc1 = vault.adopt(
            &local(&[("[PERSON_1]", "Jean Dupont")]),
            "Contrat de [PERSON_1].",
        );
        let doc2 = vault.adopt(
            &local(&[("[PERSON_1]", "Marie Curie"), ("[PERSON_2]", "Jean Dupont")]),
            "[PERSON_1] a assigné [PERSON_2].",
        );
        assert_eq!(doc1, "Contrat de [PERSON_1].");
        // Marie Curie is new -> PERSON_2; Jean Dupont keeps PERSON_1. No cascade despite the swap.
        assert_eq!(doc2, "[PERSON_2] a assigné [PERSON_1].");
        assert_eq!(vault.len(), 2);
    }

    #[test]
    fn rehydrate_round_trip_and_unknown_tokens() {
        let mut vault = Vault::new();
        let safe = vault.adopt(
            &local(&[("[EMAIL_1]", "a@b.fr")]),
            "Écrire à [EMAIL_1] ou [PERSON_9].",
        );
        let (back, stats) = vault.rehydrate(&safe);
        assert_eq!(back, "Écrire à a@b.fr ou [PERSON_9].");
        assert_eq!(stats.restored, 1);
        assert_eq!(stats.unknown_tokens, vec!["[PERSON_9]".to_string()]);
    }

    #[test]
    fn forget_makes_subject_unrecoverable_and_never_reuses_token() {
        let mut vault = Vault::new();
        vault.register("PERSON", "Jean Dupont");
        vault.register("PERSON", "Marie Curie");
        let removed = vault.forget("dupont");
        assert_eq!(removed.len(), 1);
        let (text, stats) = vault.rehydrate("[PERSON_1] / [PERSON_2]");
        assert_eq!(text, "[PERSON_1] / Marie Curie");
        assert_eq!(stats.unknown_tokens, vec!["[PERSON_1]".to_string()]);
        assert_eq!(vault.len(), 1);
        // Numbering stays monotonic, also after a save/reload round trip.
        assert_eq!(vault.register("PERSON", "Paul Martin"), "[PERSON_3]");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.xpii");
        vault.save(&path, "correct horse battery").unwrap();
        let mut reopened = Vault::open(&path, "correct horse battery").unwrap();
        assert_eq!(reopened.register("PERSON", "Zoé Durand"), "[PERSON_4]");
        assert!(reopened.find("dupont").is_empty());
    }

    #[test]
    fn egress_guard_blocks_originals_and_tokens() {
        let mut vault = Vault::new();
        vault.register("PERSON", "Jean Dupont");
        assert!(
            vault
                .egress_check("article L. 442-1 du code de commerce")
                .is_ok()
        );
        assert!(vault.egress_check("jugement Jean Dupont c/ X").is_err());
        assert!(vault.egress_check("[PERSON_1] c/ X").is_err());
    }

    #[test]
    fn encrypted_file_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.xpii");
        let mut vault = Vault::new();
        vault.register("IBAN", "FR7630006000011234567890189");
        vault.save(&path, "correct horse battery").unwrap();
        let raw = std::fs::read(&path).unwrap();
        assert!(!String::from_utf8_lossy(&raw).contains("FR76"));
        let reopened = Vault::open(&path, "correct horse battery").unwrap();
        assert_eq!(reopened.len(), 1);
        assert!(Vault::open(&path, "wrong passphrase!!").is_err());
        assert!(vault.save(&path, "short").is_err());
    }

    #[test]
    fn segments_mark_restored_and_unknown_tokens() {
        let mut vault = Vault::new();
        vault.register("PERSON", "Jean Dupont");
        let segs = vault.rehydrate_segments("Pour [PERSON_1] et [PERSON_7], fin.");
        let flat: Vec<(&str, bool)> = segs.iter().map(|s| (s.text.as_str(), s.restored)).collect();
        assert_eq!(
            flat,
            vec![
                ("Pour ", false),
                ("Jean Dupont", true),
                (" et ", false),
                ("[PERSON_7]", false),
                (", fin.", false)
            ]
        );
        assert_eq!(segs[1].token.as_deref(), Some("[PERSON_1]"));
        assert!(vault.rehydrate_segments("").is_empty());
    }

    #[test]
    fn parse_token_shapes() {
        assert_eq!(
            parse_token("[CASE_NUMBER_12]"),
            Some(("CASE_NUMBER".into(), 12))
        );
        assert_eq!(parse_token("[PERSON_1] x"), None);
        assert_eq!(parse_token("PERSON_1"), None);
    }

    #[test]
    fn pseudonymize_maps_names_case_insensitively_longest_first() {
        let mut v = Vault::new();
        let full = v.register("PERSON", "Jean Dupont");
        let last = v.register("PERSON", "Dupont");
        let city = v.register("CITY", "Paris");
        assert_eq!(
            v.pseudonymize("Que reproche-t-on à JEAN DUPONT à Paris ?"),
            format!("Que reproche-t-on à {full} à {city} ?")
        );
        assert_eq!(
            v.pseudonymize("le dossier Dupont"),
            format!("le dossier {last}")
        );
        // word boundaries: no replacement inside another word
        assert_eq!(v.pseudonymize("Parisien"), "Parisien");
        assert_eq!(Vault::new().pseudonymize("rien"), "rien");
    }
}
