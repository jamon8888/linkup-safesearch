//! End-to-end: real xberg extraction + redaction + vault on a synthetic dossier.
//! Runs offline (no GLiNER, no network): the deterministic layers carry the guarantees.

use linkup_safesearch::ingest::{IngestOptions, run};
use linkup_safesearch::legal::Term;
use linkup_safesearch::vault::Vault;
use std::path::Path;

const PASS: &str = "correct-horse-battery-staple";

fn dossier() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("Contrat_Dupont.txt"),
        "Jean Dupont (jean.dupont@acme.fr, 06 12 34 56 78) paie sur l'IBAN FR76 3000 6000 0112 3456 7890 189.\n\
         Dossier RG n° 21/01234. Voir l'article 1240 du Code civil.\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("note.md"),
        "# Note\nJean Dupont a écrit à marie.curie@labo.fr le 3 mars. Contactez le 06 98 76 54 32.\n",
    )
    .unwrap();
    dir
}

fn opts(input: &Path, out: &Path, vault: &Path, terms: Vec<Term>) -> IngestOptions {
    IngestOptions {
        inputs: vec![input.to_path_buf()],
        out_dir: out.to_path_buf(),
        vault_path: vault.to_path_buf(),
        passphrase: PASS.to_string(),
        ner_model: None,
        min_score: 0.5,
        chunk_chars: 256,
        terms,
        detector: None,
        layers: linkup_safesearch::legal::Layers::default(),
        ocr_languages: vec!["eng".into()],
    }
}

fn all_output(out: &Path) -> String {
    std::fs::read_dir(out)
        .unwrap()
        .map(|e| std::fs::read_to_string(e.unwrap().path()).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
}

#[tokio::test]
async fn nothing_identifying_survives_and_everything_comes_back() {
    let (src, work) = (dossier(), tempfile::tempdir().unwrap());
    let (out, vault_path) = (work.path().join("out"), work.path().join("v.xpii"));
    let terms = vec![
        Term::parse("PERSON=Jean Dupont").unwrap(),
        Term::parse("PERSON=Marie Curie").unwrap(),
    ];

    let manifest = run(&opts(src.path(), &out, &vault_path, terms))
        .await
        .unwrap();
    assert!(manifest.failures.is_empty(), "{:?}", manifest.failures);
    assert_eq!(manifest.documents.len(), 2);

    // 1. no original value in any output (sanitized files + manifest), file names included.
    let text = all_output(&out).to_lowercase();
    for secret in [
        "dupont", "curie", "acme.fr", "fr76", "06 12 34", "06 98 76", "21/01234", "contrat_",
        "note.md",
    ] {
        assert!(!text.contains(secret), "leaked {secret:?} in:\n{text}");
    }
    // 2. public references stay readable: that is what citation checking needs.
    assert!(text.contains("article 1240 du code civil"));

    // 3. the same person is the same token across documents.
    let vault = Vault::open_existing(&vault_path, PASS).unwrap();
    let person = vault.find("jean dupont");
    assert_eq!(
        person.len(),
        1,
        "one dossier-level token for Jean Dupont: {person:?}"
    );
    let token = &person[0].token;
    let (a, b) = (
        std::fs::read_to_string(out.join("doc-001.md")).unwrap(),
        std::fs::read_to_string(out.join("doc-002.md")).unwrap(),
    );
    assert!(
        a.contains(token.as_str()) && b.contains(token.as_str()),
        "{token} must appear in both docs"
    );

    // 4. rehydration restores the originals.
    let (restored, stats) = vault.rehydrate(&a);
    assert!(stats.unknown_tokens.is_empty());
    assert!(
        restored.contains("Jean Dupont") && restored.contains("FR76 3000 6000 0112 3456 7890 189")
    );
}

#[tokio::test]
async fn re_ingesting_into_the_same_vault_keeps_tokens_stable() {
    let (src, work) = (dossier(), tempfile::tempdir().unwrap());
    let vault_path = work.path().join("v.xpii");
    let terms = || vec![Term::parse("PERSON=Jean Dupont").unwrap()];

    run(&opts(
        src.path(),
        &work.path().join("out1"),
        &vault_path,
        terms(),
    ))
    .await
    .unwrap();
    let first = std::fs::read_to_string(work.path().join("out1/doc-001.md")).unwrap();
    run(&opts(
        src.path(),
        &work.path().join("out2"),
        &vault_path,
        terms(),
    ))
    .await
    .unwrap();
    // Same inputs, same vault: the person keeps their token, and each source path keeps its doc id.
    let token = Vault::open_existing(&vault_path, PASS)
        .unwrap()
        .find("jean dupont")[0]
        .token
        .clone();
    assert!(first.contains(&token));
    let second = std::fs::read_to_string(work.path().join("out2/doc-001.md")).unwrap();
    assert_eq!(
        first, second,
        "re-ingesting an unchanged document must be deterministic"
    );
}

#[tokio::test]
async fn wrong_passphrase_never_touches_the_vault() {
    let (src, work) = (dossier(), tempfile::tempdir().unwrap());
    let vault_path = work.path().join("v.xpii");
    run(&opts(
        src.path(),
        &work.path().join("out"),
        &vault_path,
        vec![],
    ))
    .await
    .unwrap();
    let before = std::fs::read(&vault_path).unwrap();
    let mut bad = opts(src.path(), &work.path().join("out2"), &vault_path, vec![]);
    bad.passphrase = "another-passphrase-entirely".into();
    assert!(run(&bad).await.is_err());
    assert_eq!(std::fs::read(&vault_path).unwrap(), before);
}

fn fixture(dir: &Path, json: &str) -> std::sync::Arc<linkup_safesearch::detector::Detector> {
    let f = dir.join("ner.json");
    std::fs::write(&f, json).unwrap();
    std::sync::Arc::new(linkup_safesearch::detector::Detector::from_fixture(&f).unwrap())
}

#[tokio::test]
async fn per_label_policy_redact_observe_off_through_the_whole_pipeline() {
    use linkup_safesearch::detector::{LabelMode, LabelPolicy};
    let work = tempfile::tempdir().unwrap();
    let src = work.path().join("in");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        src.join("a.txt"),
        "Lettre de Zoé Martin, née le 07/11/1967, habite à Lyon, code interne XK-99.\n",
    )
    .unwrap();
    let det = fixture(
        work.path(),
        r#"[{"label":"person","text":"Zoé Martin","score":0.9},{"label":"city","text":"Lyon","score":0.9},{"label":"password","text":"XK-99","score":0.9}]"#,
    );
    let run_with = |tag: &str, policy: LabelPolicy| {
        let mut o = opts(
            &src,
            &work.path().join(format!("out-{tag}")),
            &work.path().join(format!("v-{tag}.xpii")),
            vec![],
        );
        o.detector = Some(det.clone());
        o.layers.labels = policy;
        async move {
            let m = run(&o).await.unwrap();
            (
                std::fs::read_to_string(o.out_dir.join("doc-001.md")).unwrap(),
                m,
            )
        }
    };
    // defaults: person and password redacted, city observed (left in place, reported)
    let (text, m) = run_with("default", LabelPolicy::default()).await;
    assert!(
        !text.contains("Zoé Martin") && !text.contains("XK-99"),
        "{text}"
    );
    assert!(
        text.contains("Lyon"),
        "city is observe-only by default: {text}"
    );
    let det_report = m.documents[0].detector.as_ref().unwrap();
    assert_eq!(det_report.stats.observed, 1);
    assert_eq!(det_report.observed[0].text, "Lyon");
    assert_eq!(det_report.stats.by_label["city"].mode, "observe");
    // the detector report serialises counts only: observed values are for the live UI, not the manifest
    assert!(
        serde_json::to_value(det_report)
            .unwrap()
            .get("observed")
            .is_none()
    );
    // city=redact removes it, person=off leaves the name
    let mut p = LabelPolicy::default();
    p.0.insert("city".into(), LabelMode::Redact);
    p.0.insert("person".into(), LabelMode::Off);
    let (text, m) = run_with("custom", p).await;
    assert!(
        !text.contains("Lyon") && text.contains("Zoé Martin"),
        "{text}"
    );
    assert_eq!(
        m.documents[0]
            .detector
            .as_ref()
            .unwrap()
            .stats
            .dropped_label_off,
        1
    );
}

#[tokio::test]
async fn search_runs_on_sanitized_text_and_a_real_name_query_finds_its_token() {
    use linkup_safesearch::rag::{CorpusDoc, Embedder, Mode, extractive_answer, quick_index};
    let (src, work) = (dossier(), tempfile::tempdir().unwrap());
    let (out, vault_path) = (work.path().join("out"), work.path().join("v.xpii"));
    let terms = vec![
        Term::parse("PERSON=Jean Dupont").unwrap(),
        Term::parse("PERSON=Marie Curie").unwrap(),
    ];
    let manifest = run(&opts(src.path(), &out, &vault_path, terms))
        .await
        .unwrap();
    let docs: Vec<CorpusDoc> = manifest
        .documents
        .iter()
        .map(|d| CorpusDoc {
            id: d.id.clone(),
            source: d.source.clone(),
            text: d.sanitized.clone(),
        })
        .collect();
    // nothing indexed contains an original
    let blob = docs
        .iter()
        .map(|d| d.text.to_lowercase())
        .collect::<String>();
    assert!(!blob.contains("dupont") && !blob.contains("acme.fr"));

    let vault = Vault::open_existing(&vault_path, PASS).unwrap();
    let index = quick_index(docs, Embedder::hashing()).await.unwrap();
    let q = vault.pseudonymize("Que sait-on de Jean Dupont et de l'IBAN ?");
    assert!(q.contains("[PERSON_") && !q.contains("Dupont"), "{q}");
    let hits = index.search(&q, 3, Mode::Hybrid).await.unwrap();
    assert!(!hits.is_empty());
    let ans = extractive_answer(&index, &q, &hits, 3).await.unwrap();
    assert!(!ans.citations.is_empty() && ans.citations.iter().all(|c| c.verified));
    // citations are shown back with the originals only through the vault
    let shown = vault.rehydrate(&ans.citations[0].quote).0;
    assert!(
        shown.contains("Jean Dupont") || shown.contains("FR76") || !shown.contains('['),
        "{shown}"
    );
}
