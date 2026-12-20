//! A research experiment over the Linkup API: questions x arms, with latency, estimated cost,
//! source counts, the share of *official* sources, an optional `/fetch` grounding check and an
//! optional `/tasks` batch-vs-concurrent comparison.
//!
//! Honest limits: the cost is the documented price table, not billing data (credits before/after
//! are recorded when the API lets us read them); "official ratio" is a proxy for source quality,
//! "grounded" only checks that a number from the question appears on the cited page. Neither is a
//! judgement of answer correctness, which still needs a lawyer.

use crate::cite::host_is_official;
use crate::linkup::{self, Client, FetchRequest, Op, ResearchRequest, SearchRequest};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Arm {
    /// `search` or `research`
    pub kind: String,
    /// search: flash|fast|standard|deep. research: S|M|L|XL.
    pub depth: String,
    /// search: searchResults|sourcedAnswer|structured. research: sourcedAnswer|structured.
    pub output_type: String,
    /// research only: answer|investigate|research
    #[serde(default)]
    pub mode: Option<String>,
}

impl Arm {
    pub fn name(&self) -> String {
        format!("{}/{}/{}", self.kind, self.depth, self.output_type)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Spec {
    pub questions: Vec<String>,
    pub arms: Vec<Arm>,
    #[serde(default)]
    pub budget_usd: Option<f64>,
    /// Restrict every search/research to the official legal domains.
    #[serde(default)]
    pub official_only: bool,
    /// Fetch up to two official URLs per run and check that a number from the question appears.
    #[serde(default)]
    pub ground_check: bool,
    /// Compare one `/tasks` batch with the same searches sent concurrently.
    #[serde(default)]
    pub batch_comparison: bool,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
}

fn default_concurrency() -> usize {
    4
}

#[derive(Debug, Default)]
pub struct Progress {
    pub total: AtomicUsize,
    pub done: AtomicUsize,
    pub log: Mutex<Vec<String>>,
}

impl Progress {
    fn note(&self, line: String) {
        let mut log = self.log.lock().expect("progress log");
        if log.len() < 500 {
            log.push(line);
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Grounding {
    pub pages_checked: usize,
    pub pages_with_key_number: usize,
    pub key_numbers: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Run {
    pub question: usize,
    pub arm: String,
    pub ok: bool,
    pub error: Option<String>,
    pub latency_ms: u128,
    pub est_cost_usd: f64,
    pub attempts: u32,
    pub sources: usize,
    pub official_sources: usize,
    pub answer_chars: usize,
    pub preview: String,
    pub grounding: Option<Grounding>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArmSummary {
    pub arm: String,
    pub runs: usize,
    pub ok: usize,
    pub median_latency_ms: u128,
    pub max_latency_ms: u128,
    pub est_cost_usd: f64,
    pub mean_sources: f64,
    /// official sources / all sources over the successful runs (None when there were no sources).
    pub official_ratio: Option<f64>,
    pub mean_answer_chars: f64,
    pub grounded_pages: Option<(usize, usize)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchResult {
    pub items: usize,
    pub arm: String,
    pub concurrent_wall_ms: u128,
    pub batch_wall_ms: u128,
    pub concurrent_ok: usize,
    pub batch_ok: usize,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub base_url: String,
    pub questions: Vec<String>,
    pub runs: Vec<Run>,
    pub arms: Vec<ArmSummary>,
    pub batch: Option<BatchResult>,
    pub est_spent_usd: f64,
    pub credits_before: Option<f64>,
    pub credits_after: Option<f64>,
    pub budget_usd: Option<f64>,
    pub skipped_for_budget: usize,
    pub elapsed_ms: u128,
}

static NUMBER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d[\d./-]*\d|\d{3,}").expect("number regex"));

/// Numbers that identify an authority in a question: "1240", "442-1", "2016/679".
pub fn key_numbers(question: &str) -> Vec<String> {
    let mut v: Vec<String> = NUMBER_RE
        .find_iter(question)
        .map(|m| m.as_str().trim_matches(['.', '-', '/']).to_string())
        .collect();
    v.retain(|n| n.len() >= 3);
    v.sort();
    v.dedup();
    v
}

fn search_request(arm: &Arm, q: &str, official_only: bool) -> SearchRequest {
    let mut r = linkup::search_request(q, &arm.depth, &arm.output_type);
    if arm.output_type == "structured" {
        r.structured_output_schema = Some(linkup::answer_schema());
        r.include_sources = Some(true);
    }
    if official_only {
        r.include_domains = crate::cite::OFFICIAL_DOMAINS
            .iter()
            .map(|d| d.to_string())
            .collect();
    }
    r
}

fn research_request(arm: &Arm, q: &str, official_only: bool) -> ResearchRequest {
    ResearchRequest {
        q: q.to_string(),
        mode: arm.mode.clone(),
        reasoning_depth: Some(arm.depth.clone()),
        output_type: arm.output_type.clone(),
        structured_output_schema: (arm.output_type == "structured").then(linkup::answer_schema),
        include_domains: if official_only {
            crate::cite::OFFICIAL_DOMAINS
                .iter()
                .map(|d| d.to_string())
                .collect()
        } else {
            vec![]
        },
        ..Default::default()
    }
}

struct Outcome {
    body: Value,
    latency_ms: u128,
    cost: f64,
    attempts: u32,
}

async fn execute(
    client: &Client,
    arm: &Arm,
    q: &str,
    spec: &Spec,
    poll: Duration,
) -> Result<Outcome, linkup::LinkupError> {
    if arm.kind == "research" {
        let started = Instant::now();
        let first = client
            .research_start(&research_request(arm, q, spec.official_only))
            .await?;
        let id = first
            .body
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let done = client
            .wait(Op::ResearchGet, &id, poll, Duration::from_secs(25 * 60))
            .await?;
        if linkup::envelope_status(&done.body) == "failed" {
            let msg = done
                .body
                .get("error")
                .map(|e| e.to_string())
                .unwrap_or_default();
            return Err(linkup::LinkupError {
                status: None,
                code: "JOB_FAILED".into(),
                message: msg,
                details: vec![],
            });
        }
        return Ok(Outcome {
            body: done.body,
            latency_ms: started.elapsed().as_millis(),
            cost: first.est_cost_usd,
            attempts: first.attempts,
        });
    }
    let call = client
        .search(&search_request(arm, q, spec.official_only))
        .await?;
    Ok(Outcome {
        body: call.body,
        latency_ms: call.latency_ms,
        cost: call.est_cost_usd,
        attempts: call.attempts,
    })
}

async fn ground(client: &Client, urls: &[String], question: &str) -> Option<Grounding> {
    let numbers = key_numbers(question);
    if numbers.is_empty() {
        return None;
    }
    let mut checked = 0;
    let mut with = 0;
    for url in urls.iter().filter(|u| host_is_official(u)).take(2) {
        let Ok(call) = client
            .fetch(&FetchRequest {
                url: url.clone(),
                ..Default::default()
            })
            .await
        else {
            continue;
        };
        checked += 1;
        let page = call
            .body
            .get("markdown")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();
        if numbers.iter().any(|n| page.contains(&n.to_lowercase())) {
            with += 1;
        }
    }
    Some(Grounding {
        pages_checked: checked,
        pages_with_key_number: with,
        key_numbers: numbers,
    })
}

/// Run the experiment. `poll` is the research polling interval (the docs ask for 5-10 s).
pub async fn run(
    client: &Client,
    spec: &Spec,
    poll: Duration,
    progress: Arc<Progress>,
) -> anyhow::Result<Report> {
    anyhow::ensure!(!spec.questions.is_empty(), "no question");
    anyhow::ensure!(!spec.arms.is_empty(), "no arm");
    anyhow::ensure!(
        spec.questions.len() <= 50,
        "at most 50 questions per experiment"
    );
    for arm in &spec.arms {
        match arm.kind.as_str() {
            "search" => search_request(arm, "probe", false)
                .validate()
                .map_err(|e| anyhow::anyhow!("arm {}: {e}", arm.name()))?,
            "research" => research_request(arm, "probe", false)
                .validate()
                .map_err(|e| anyhow::anyhow!("arm {}: {e}", arm.name()))?,
            other => anyhow::bail!("arm kind {other:?}: search | research"),
        }
    }
    let started = Instant::now();
    let credits_before = client.credits().await.ok();
    let jobs: Vec<(usize, Arm)> = (0..spec.questions.len())
        .flat_map(|qi| spec.arms.iter().cloned().map(move |a| (qi, a)))
        .collect();
    progress.total.store(
        jobs.len() + usize::from(spec.batch_comparison),
        Ordering::SeqCst,
    );

    let gate = Arc::new(Semaphore::new(spec.concurrency.clamp(1, 8)));
    let mut set = tokio::task::JoinSet::new();
    for (idx, (qi, arm)) in jobs.into_iter().enumerate() {
        let (client, gate, spec, progress) =
            (client.clone(), gate.clone(), spec.clone(), progress.clone());
        set.spawn(async move {
            let _permit = gate.acquire().await.expect("semaphore open");
            let q = spec.questions[qi].clone();
            let run = match execute(&client, &arm, &q, &spec, poll).await {
                Ok(o) => {
                    let urls = linkup::source_urls(&o.body);
                    let official = urls.iter().filter(|u| host_is_official(u)).count();
                    let text = linkup::answer_text(&o.body);
                    let grounding = if spec.ground_check {
                        ground(&client, &urls, &q).await
                    } else {
                        None
                    };
                    Run {
                        question: qi,
                        arm: arm.name(),
                        ok: true,
                        error: None,
                        latency_ms: o.latency_ms,
                        est_cost_usd: o.cost,
                        attempts: o.attempts,
                        sources: urls.len(),
                        official_sources: official,
                        answer_chars: text.chars().count(),
                        preview: text.chars().take(300).collect(),
                        grounding,
                    }
                }
                Err(e) => Run {
                    question: qi,
                    arm: arm.name(),
                    ok: false,
                    error: Some(e.to_string()),
                    latency_ms: 0,
                    est_cost_usd: 0.0,
                    attempts: 0,
                    sources: 0,
                    official_sources: 0,
                    answer_chars: 0,
                    preview: String::new(),
                    grounding: None,
                },
            };
            progress.done.fetch_add(1, Ordering::SeqCst);
            progress.note(format!(
                "q{} {} -> {}",
                qi + 1,
                run.arm,
                if run.ok {
                    format!("{} ms, {} source(s)", run.latency_ms, run.sources)
                } else {
                    run.error.clone().unwrap_or_default()
                }
            ));
            (idx, run)
        });
    }
    let mut runs = Vec::new();
    while let Some(joined) = set.join_next().await {
        runs.push(joined?);
    }
    runs.sort_by_key(|(i, _)| *i);
    let runs: Vec<Run> = runs.into_iter().map(|(_, r)| r).collect();
    let skipped = runs
        .iter()
        .filter(|r| {
            r.error
                .as_deref()
                .is_some_and(|e| e.contains("budget guard"))
        })
        .count();

    let batch = if spec.batch_comparison {
        let r = batch_comparison(client, spec).await;
        progress.done.fetch_add(1, Ordering::SeqCst);
        progress.note("batch comparison finished".into());
        r
    } else {
        None
    };

    let credits_after = client.credits().await.ok();
    Ok(Report {
        base_url: client.base_url().to_string(),
        questions: spec.questions.clone(),
        arms: summarize(&runs, &spec.arms),
        runs,
        batch,
        est_spent_usd: client.spent(),
        credits_before,
        credits_after,
        budget_usd: spec.budget_usd,
        skipped_for_budget: skipped,
        elapsed_ms: started.elapsed().as_millis(),
    })
}

async fn batch_comparison(client: &Client, spec: &Spec) -> Option<BatchResult> {
    let arm = spec.arms.iter().find(|a| a.kind == "search")?;
    let requests: Vec<SearchRequest> = spec
        .questions
        .iter()
        .take(100)
        .map(|q| search_request(arm, q, spec.official_only))
        .collect();

    let t = Instant::now();
    let mut set = tokio::task::JoinSet::new();
    for r in requests.clone() {
        let c = client.clone();
        set.spawn(async move { c.search(&r).await.is_ok() });
    }
    let mut concurrent_ok = 0;
    while let Some(Ok(ok)) = set.join_next().await {
        concurrent_ok += usize::from(ok);
    }
    let concurrent_wall_ms = t.elapsed().as_millis();

    let t = Instant::now();
    let items: Vec<Value> = requests
        .iter()
        .map(|r| json!({"type": "search", "input": r}))
        .collect();
    let mut batch_ok = 0;
    if let Ok(created) = client
        .call(Op::TasksCreate, None, Some(&Value::Array(items)))
        .await
        && let Some(envelopes) = created.body.as_array()
    {
        for e in envelopes {
            let Some(id) = e.get("id").and_then(Value::as_str) else {
                continue;
            };
            if let Ok(done) = client
                .wait(
                    Op::TaskGet,
                    id,
                    Duration::from_millis(700),
                    Duration::from_secs(300),
                )
                .await
                && linkup::envelope_status(&done.body) == "completed"
            {
                batch_ok += 1;
            }
        }
    }
    Some(BatchResult {
        items: requests.len(),
        arm: arm.name(),
        concurrent_wall_ms,
        batch_wall_ms: t.elapsed().as_millis(),
        concurrent_ok,
        batch_ok,
        note: "Tasks have no batch discount (same per-call price). The batch wall time includes status polling.".into(),
    })
}

fn summarize(runs: &[Run], arms: &[Arm]) -> Vec<ArmSummary> {
    arms.iter()
        .map(|arm| {
            let name = arm.name();
            let mine: Vec<&Run> = runs.iter().filter(|r| r.arm == name).collect();
            let ok: Vec<&Run> = mine.iter().copied().filter(|r| r.ok).collect();
            let mut lat: Vec<u128> = ok.iter().map(|r| r.latency_ms).collect();
            lat.sort_unstable();
            let sources: usize = ok.iter().map(|r| r.sources).sum();
            let official: usize = ok.iter().map(|r| r.official_sources).sum();
            let grounded: Vec<&Grounding> =
                ok.iter().filter_map(|r| r.grounding.as_ref()).collect();
            let mean = |f: fn(&Run) -> usize| {
                if ok.is_empty() {
                    0.0
                } else {
                    ok.iter().map(|r| f(r)).sum::<usize>() as f64 / ok.len() as f64
                }
            };
            ArmSummary {
                arm: name,
                runs: mine.len(),
                ok: ok.len(),
                median_latency_ms: lat.get(lat.len() / 2).copied().unwrap_or(0),
                max_latency_ms: lat.last().copied().unwrap_or(0),
                est_cost_usd: mine.iter().map(|r| r.est_cost_usd).sum(),
                mean_sources: mean(|r| r.sources),
                official_ratio: (sources > 0).then(|| official as f64 / sources as f64),
                mean_answer_chars: mean(|r| r.answer_chars),
                grounded_pages: (!grounded.is_empty()).then(|| {
                    (
                        grounded.iter().map(|g| g.pages_with_key_number).sum(),
                        grounded.iter().map(|g| g.pages_checked).sum(),
                    )
                }),
            }
        })
        .collect()
}

/// A readable report, for the page and for `--out report.md`.
pub fn to_markdown(r: &Report, mock: bool) -> String {
    let mut md = String::new();
    md.push_str("# Linkup research experiment\n\n");
    if mock {
        md.push_str("> **MOCK**: these numbers come from the offline mock, not from Linkup. They prove the harness works, nothing about Linkup.\n\n");
    }
    md.push_str(&format!(
        "- base URL: `{}`\n- {} question(s), {} run(s), {:.1}s wall time\n- estimated spend: **${:.3}** (price table){}\n",
        r.base_url,
        r.questions.len(),
        r.runs.len(),
        r.elapsed_ms as f64 / 1000.0,
        r.est_spent_usd,
        match (r.credits_before, r.credits_after) {
            (Some(a), Some(b)) => format!("; credits {a:.3} -> {b:.3} (measured: {:.3})", a - b),
            _ => String::new(),
        }
    ));
    if let Some(b) = r.budget_usd {
        md.push_str(&format!(
            "- budget ${b:.2}, {} run(s) skipped by the budget guard\n",
            r.skipped_for_budget
        ));
    }
    md.push_str("\n## Arms\n\n| arm | ok/runs | median ms | max ms | est. cost | sources | official | answer chars | grounded |\n|---|---|---|---|---|---|---|---|---|\n");
    for a in &r.arms {
        md.push_str(&format!(
            "| {} | {}/{} | {} | {} | ${:.3} | {:.1} | {} | {:.0} | {} |\n",
            a.arm,
            a.ok,
            a.runs,
            a.median_latency_ms,
            a.max_latency_ms,
            a.est_cost_usd,
            a.mean_sources,
            a.official_ratio
                .map(|x| format!("{:.0}%", x * 100.0))
                .unwrap_or_else(|| "-".into()),
            a.mean_answer_chars,
            a.grounded_pages
                .map(|(g, c)| format!("{g}/{c}"))
                .unwrap_or_else(|| "-".into()),
        ));
    }
    if let Some(b) = &r.batch {
        md.push_str(&format!(
            "\n## Tasks batch vs concurrent ({}, {} items)\n\n- concurrent: {} ms ({} ok)\n- /tasks batch: {} ms ({} ok)\n- {}\n",
            b.arm, b.items, b.concurrent_wall_ms, b.concurrent_ok, b.batch_wall_ms, b.batch_ok, b.note
        ));
    }
    md.push_str("\n## Runs\n\n");
    for run in &r.runs {
        let q: String = r.questions[run.question].chars().take(80).collect();
        md.push_str(&format!(
            "- q{} `{}` ({q}): {}\n",
            run.question + 1,
            run.arm,
            if run.ok {
                format!(
                    "{} ms, {} sources ({} official), {} chars",
                    run.latency_ms, run.sources, run.official_sources, run.answer_chars
                )
            } else {
                format!("FAILED: {}", run.error.clone().unwrap_or_default())
            }
        ));
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_numbers_pick_up_authority_identifiers() {
        assert_eq!(
            key_numbers("article L. 442-1 du code de commerce"),
            vec!["442-1"]
        );
        assert_eq!(
            key_numbers("règlement (UE) 2016/679 et 1240"),
            vec!["1240", "2016/679"]
        );
        assert!(key_numbers("rupture brutale").is_empty());
    }

    fn spec(arms: Vec<Arm>) -> Spec {
        Spec {
            questions: vec![
                "article 1240 du Code civil: responsabilité".into(),
                "rupture brutale L. 442-1".into(),
            ],
            arms,
            budget_usd: None,
            official_only: true,
            ground_check: true,
            batch_comparison: true,
            concurrency: 3,
        }
    }

    fn arm(kind: &str, depth: &str, out: &str) -> Arm {
        Arm {
            kind: kind.into(),
            depth: depth.into(),
            output_type: out.into(),
            mode: None,
        }
    }

    #[tokio::test]
    async fn experiment_runs_every_arm_against_the_mock() {
        let base = crate::mock_linkup::spawn().await.unwrap();
        let client = Client::new("k", Some(&base)).unwrap();
        let arms = vec![
            arm("search", "fast", "searchResults"),
            arm("search", "standard", "structured"),
            arm("research", "S", "sourcedAnswer"),
        ];
        let report = run(
            &client,
            &spec(arms),
            Duration::from_millis(5),
            Arc::new(Progress::default()),
        )
        .await
        .unwrap();
        assert_eq!(report.runs.len(), 6);
        assert!(
            report.runs.iter().all(|r| r.ok),
            "{:?}",
            report.runs.iter().filter(|r| !r.ok).collect::<Vec<_>>()
        );
        assert_eq!(report.arms.len(), 3);
        // The mock answers on the requested official domains, so the ratio is 100%.
        assert_eq!(report.arms[0].official_ratio, Some(1.0));
        // Search costs 0.005/0.006, research S costs 0.25, 2 questions each, plus grounding fetches and the batch.
        assert!(report.est_spent_usd > 0.5, "{}", report.est_spent_usd);
        assert!(report.arms[2].est_cost_usd >= 0.5 - 1e-9);
        // The mock page mentions "1240" only: question 1 is grounded on both pages, question 2 ("442-1") on none.
        // The check discriminates, it does not rubber-stamp.
        assert_eq!(report.arms[0].grounded_pages, Some((2, 4)));
        let b = report.batch.as_ref().unwrap();
        assert_eq!((b.items, b.concurrent_ok, b.batch_ok), (2, 2, 2));
        assert!(report.credits_before.unwrap() > report.credits_after.unwrap());
        let md = to_markdown(&report, true);
        assert!(
            md.contains("MOCK")
                && md.contains("search/fast/searchResults")
                && md.contains("Tasks batch")
        );
    }

    #[tokio::test]
    async fn budget_guard_skips_expensive_runs_and_says_so() {
        let base = crate::mock_linkup::spawn().await.unwrap();
        let client = Client::new("k", Some(&base))
            .unwrap()
            .with_budget(Some(0.3));
        let mut s = spec(vec![
            arm("search", "fast", "searchResults"),
            arm("research", "XL", "sourcedAnswer"),
        ]);
        s.ground_check = false;
        s.batch_comparison = false;
        let report = run(
            &client,
            &s,
            Duration::from_millis(5),
            Arc::new(Progress::default()),
        )
        .await
        .unwrap();
        assert_eq!(
            report.skipped_for_budget, 2,
            "both $2.50 research runs refused"
        );
        assert!(client.spent() < 0.3);
        assert!(report.arms[0].ok == 2);
    }

    #[tokio::test]
    async fn invalid_arms_fail_before_spending_anything() {
        let base = crate::mock_linkup::spawn().await.unwrap();
        let client = Client::new("k", Some(&base)).unwrap();
        let err = run(
            &client,
            &spec(vec![arm("search", "turbo", "searchResults")]),
            Duration::from_millis(5),
            Arc::new(Progress::default()),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("depth"), "{err}");
        assert_eq!(client.spent(), 0.0);
    }
}
