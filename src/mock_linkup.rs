//! An offline stand-in for the Linkup API, written from the public documentation.
//!
//! It exists so the client, the experiment harness and the UI can be exercised without an API key
//! or network. **It is not Linkup**: answers are synthetic, latencies are tiny and fixed per depth,
//! and nothing here says anything about Linkup's real quality, speed or pricing. Every response
//! carries `x-linkup-safesearch-mock: 1` and the UI shows a MOCK banner while it is in use.
//!
//! Behaviour that mirrors the documented contract: Bearer auth (401), the error envelope with
//! `details`, async `/research` and `/tasks` envelopes (`pending` -> `processing` -> `completed`),
//! `/extract` answering 403 (closed beta), and `/credits/balance`.

use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::linkup::{self, Op};

#[derive(Default)]
struct Job {
    kind: String,
    input: Value,
    polls: u32,
}

#[derive(Default)]
struct State_ {
    jobs: HashMap<String, Job>,
    balance: f64,
    counter: u64,
}

type Shared = Arc<Mutex<State_>>;

/// Bind on an ephemeral port and serve in the background. Returns the base URL (`.../v1`).
pub async fn spawn() -> anyhow::Result<String> {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let addr = listener.local_addr()?;
    let state: Shared = Arc::new(Mutex::new(State_ {
        balance: 10.0,
        ..Default::default()
    }));
    let v1 = Router::new()
        .route("/search", post(search))
        .route("/fetch", post(fetch))
        .route("/research", post(research_start).get(list_jobs))
        .route("/research/{id}", get(get_job))
        .route("/tasks", post(tasks_create).get(list_jobs))
        .route("/tasks/{id}", get(get_job))
        .route("/extract", post(extract_beta).get(list_jobs))
        .route("/extract/{id}", get(get_job))
        .route("/rewind/search", post(rewind_search))
        .route("/rewind/fetch", post(rewind_fetch))
        .route("/responses", post(responses))
        .route("/credits/balance", get(credits));
    let app = Router::new().nest("/v1", v1).with_state(state);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(format!("http://{addr}/v1"))
}

fn envelope_error(status: u16, code: &str, message: &str, details: Vec<Value>) -> Response {
    let body = json!({"statusCode": status, "error": {"code": code, "message": message, "details": details}});
    stamp(
        (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
            Json(body),
        )
            .into_response(),
    )
}

fn stamp(mut r: Response) -> Response {
    r.headers_mut()
        .insert("x-linkup-safesearch-mock", HeaderValue::from_static("1"));
    r
}

fn ok(body: Value) -> Response {
    stamp(Json(body).into_response())
}

/// `Err(response)` when the key is missing/invalid/out of credit.
fn auth(headers: &HeaderMap) -> Result<(), Response> {
    let key = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("")
        .trim();
    match key {
        "" | "invalid" => Err(envelope_error(
            401,
            "UNAUTHORIZED",
            "Invalid or missing API key",
            vec![],
        )),
        "nocredit" => Err(envelope_error(
            429,
            "INSUFFICIENT_CREDIT",
            "You are out of credit",
            vec![],
        )),
        _ => Ok(()),
    }
}

fn validation(op: Op, body: &Value) -> Result<(), Response> {
    linkup::validate_body(op, body).map_err(|e| {
        let (field, message) = match e.message.split_once(':') {
            Some((f, m)) => (f.trim().to_string(), m.trim().to_string()),
            None => ("body".into(), e.message.clone()),
        };
        envelope_error(
            400,
            "VALIDATION_ERROR",
            "Invalid request",
            vec![json!({"field": field, "message": message})],
        )
    })
}

fn charge(state: &Shared, cost: f64) -> Result<(), Response> {
    let mut s = state.lock().expect("mock state");
    if s.balance < cost {
        return Err(envelope_error(
            429,
            "INSUFFICIENT_CREDIT",
            "You are out of credit",
            vec![],
        ));
    }
    s.balance -= cost;
    Ok(())
}

fn exists_for(q: &str) -> bool {
    let q = q.to_lowercase();
    !(q.contains("bidon") || q.contains("99-99") || q.contains("inexistant") || q.contains("n° 99"))
}

fn official_domains(body: &Value) -> Vec<String> {
    let given: Vec<String> = body
        .get("includeDomains")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    if given.is_empty() {
        vec!["www.service-public.fr".into(), "example.org".into()]
    } else {
        given
    }
}

fn fake_url(domain: &str, q: &str, i: usize) -> String {
    let slug: String = q
        .chars()
        .filter(|c| c.is_alphanumeric())
        .take(24)
        .collect::<String>()
        .to_lowercase();
    format!("https://{domain}/doc/{slug}-{i}")
}

fn fill_from_schema(schema: &Value, q: &str, domains: &[String]) -> Value {
    let mut out = serde_json::Map::new();
    let props = schema
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for (name, spec) in props {
        let ty = spec.get("type").and_then(Value::as_str).unwrap_or("string");
        let v = match (name.as_str(), ty) {
            ("exists", _) => json!(exists_for(q)),
            ("official_url", _) => json!(if exists_for(q) {
                fake_url(&domains[0], q, 0)
            } else {
                String::new()
            }),
            ("status", _) => json!(if exists_for(q) { "in_force" } else { "unknown" }),
            ("evidence", _) => json!(format!("[mock] synthetic evidence for: {q}")),
            ("answer", _) => json!(format!("[mock] synthetic answer for: {q}")),
            (_, "array") => json!([format!("[mock] authority for {q}")]),
            (_, "boolean") => json!(true),
            (_, "number") | (_, "integer") => json!(1),
            _ => json!("[mock]"),
        };
        out.insert(name, v);
    }
    Value::Object(out)
}

async fn run_search(body: &Value) -> Value {
    let depth = body
        .get("depth")
        .and_then(Value::as_str)
        .unwrap_or("standard");
    tokio::time::sleep(Duration::from_millis(match depth {
        "flash" => 5,
        "fast" => 20,
        "standard" => 50,
        _ => 150,
    }))
    .await;
    let q = body.get("q").and_then(Value::as_str).unwrap_or("");
    let domains = official_domains(body);
    let max = body
        .get("maxResults")
        .and_then(Value::as_u64)
        .unwrap_or(10)
        .min(if depth == "deep" { 6 } else { 3 }) as usize;
    let sources: Vec<Value> = domains
        .iter()
        .cycle()
        .take(max.max(1))
        .enumerate()
        .map(|(i, d)| json!({"name": format!("[mock] {d}"), "url": fake_url(d, q, i), "favicon": "", "snippet": format!("[mock] snippet about {q}")}))
        .collect();
    match body
        .get("outputType")
        .and_then(Value::as_str)
        .unwrap_or("searchResults")
    {
        "sourcedAnswer" => {
            json!({"answer": format!("[mock] synthetic answer for: {q}"), "sources": sources})
        }
        "structured" => {
            let schema: Value = body
                .get("structuredOutputSchema")
                .and_then(Value::as_str)
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or(Value::Null);
            let data = fill_from_schema(&schema, q, &domains);
            if body.get("includeSources").and_then(Value::as_bool) == Some(true) {
                json!({"data": data, "sources": sources})
            } else {
                data
            }
        }
        _ => {
            let results: Vec<Value> = sources
                .iter()
                .map(|s| json!({"type": "text", "name": s["name"], "url": s["url"], "content": s["snippet"], "favicon": ""}))
                .collect();
            json!({"results": results})
        }
    }
}

async fn search(State(st): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::Search, &body)) {
        return r;
    }
    if let Err(r) = charge(&st, linkup::estimate(Op::Search, &body)) {
        return r;
    }
    ok(run_search(&body).await)
}

async fn fetch(State(st): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::Fetch, &body)) {
        return r;
    }
    if let Err(r) = charge(&st, linkup::estimate(Op::Fetch, &body)) {
        return r;
    }
    tokio::time::sleep(Duration::from_millis(30)).await;
    let url = body.get("url").and_then(Value::as_str).unwrap_or("");
    let mut out = json!({"markdown": format!("# [mock] page\n\nSynthetic content of {url}. article 1240 du Code civil.")});
    if let Some(schema) = body.get("schema") {
        out["data"] = fill_from_schema(schema, url, &["mock.example".into()]);
    }
    ok(out)
}

fn new_job(st: &Shared, kind: &str, input: Value) -> Value {
    let mut s = st.lock().expect("mock state");
    s.counter += 1;
    let id = format!("mock-{kind}-{:04}", s.counter);
    s.jobs.insert(
        id.clone(),
        Job {
            kind: kind.into(),
            input: input.clone(),
            polls: 0,
        },
    );
    json!({"id": id, "type": kind, "status": "pending", "createdAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-01-01T00:00:00Z", "error": null, "input": input, "output": null})
}

async fn research_start(
    State(st): State<Shared>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::ResearchStart, &body)) {
        return r;
    }
    if let Err(r) = charge(&st, linkup::estimate(Op::ResearchStart, &body)) {
        return r;
    }
    ok(new_job(&st, "research", body))
}

async fn tasks_create(
    State(st): State<Shared>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::TasksCreate, &body)) {
        return r;
    }
    // The direct /extract route is closed beta; do not charge for or enqueue an
    // Extract batch task that could only complete with Search output.
    if body.as_array().is_some_and(|items| {
        items
            .iter()
            .any(|t| t.get("type").and_then(Value::as_str) == Some("extract"))
    }) {
        return envelope_error(
            403,
            "FORBIDDEN",
            "Extract tasks are in closed beta and not enabled for this organization",
            vec![],
        );
    }
    if let Err(r) = charge(&st, linkup::estimate(Op::TasksCreate, &body)) {
        return r;
    }
    let envelopes: Vec<Value> = body
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            new_job(
                &st,
                t.get("type").and_then(Value::as_str).unwrap_or("search"),
                t.get("input").cloned().unwrap_or(Value::Null),
            )
        })
        .collect();
    ok(Value::Array(envelopes))
}

async fn extract_beta(headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::ExtractStart, &body)) {
        return r;
    }
    envelope_error(
        403,
        "FORBIDDEN",
        "Extract is in closed beta and not enabled for this organization",
        vec![],
    )
}

async fn rewind_search(
    State(st): State<Shared>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::RewindSearch, &body)) {
        return r;
    }
    if let Err(r) = charge(&st, linkup::estimate(Op::RewindSearch, &body)) {
        return r;
    }
    let q = body.get("q").and_then(Value::as_str).unwrap_or("");
    let as_of = body.get("asOf").and_then(Value::as_str).unwrap_or("");
    ok(json!({
        "results": [{
            "name": "[mock] historical result",
            "url": fake_url("archive.example.org", q, 0),
            "content": format!("[mock] synthetic revision visible on {as_of}"),
            "validFrom": as_of,
            "validTo": null
        }]
    }))
}

async fn rewind_fetch(
    State(st): State<Shared>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::RewindFetch, &body)) {
        return r;
    }
    if let Err(r) = charge(&st, linkup::estimate(Op::RewindFetch, &body)) {
        return r;
    }
    let url = body.get("url").and_then(Value::as_str).unwrap_or("");
    let as_of = body.get("asOf").and_then(Value::as_str).unwrap_or("");
    ok(json!({
        "name": "[mock] historical page",
        "url": url,
        "content": format!("# [mock] revision\n\nVisible on {as_of}."),
        "validFrom": as_of,
        "validTo": null
    }))
}

async fn responses(headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if let Err(r) = auth(&headers).and_then(|_| validation(Op::Responses, &body)) {
        return r;
    }
    ok(json!({
        "id": "resp_mock_0001",
        "object": "response",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "[mock] Linkup Responses result"}]}]
    }))
}

async fn get_job(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(r) = auth(&headers) {
        return r;
    }
    let (kind, input, polls) = {
        let mut s = st.lock().expect("mock state");
        let Some(job) = s.jobs.get_mut(&id) else {
            return envelope_error(404, "NOT_FOUND", "Unknown id", vec![]);
        };
        job.polls += 1;
        (job.kind.clone(), job.input.clone(), job.polls)
    };
    let status = match polls {
        1 => "pending",
        2 => "processing",
        _ => "completed",
    };
    let output = if status == "completed" {
        match kind.as_str() {
            "research" => {
                let q = input.get("q").and_then(Value::as_str).unwrap_or("");
                let domains = official_domains(&input);
                let src = json!([{"name": "[mock]", "url": fake_url(&domains[0], q, 0), "favicon": "", "snippet": "[mock]"}]);
                if input.get("outputType").and_then(Value::as_str) == Some("structured") {
                    let schema: Value = input
                        .get("structuredOutputSchema")
                        .and_then(Value::as_str)
                        .and_then(|s| serde_json::from_str(s).ok())
                        .unwrap_or(Value::Null);
                    fill_from_schema(&schema, q, &domains)
                } else {
                    json!({"answer": format!("[mock] synthetic research report for: {q}"), "sources": src})
                }
            }
            "fetch" => json!({"markdown": "# [mock] page"}),
            _ => run_search(&input).await,
        }
    } else {
        Value::Null
    };
    ok(
        json!({"id": id, "type": kind, "status": status, "createdAt": "2026-01-01T00:00:00Z", "updatedAt": "2026-01-01T00:00:01Z", "error": null, "input": input, "output": output}),
    )
}

async fn list_jobs(State(st): State<Shared>, headers: HeaderMap) -> Response {
    if let Err(r) = auth(&headers) {
        return r;
    }
    let s = st.lock().expect("mock state");
    let mut ids: Vec<&String> = s.jobs.keys().collect();
    ids.sort();
    ok(json!(
        ids.iter()
            .map(|id| json!({"id": id, "type": s.jobs[*id].kind}))
            .collect::<Vec<_>>()
    ))
}

async fn credits(State(st): State<Shared>, headers: HeaderMap) -> Response {
    if let Err(r) = auth(&headers) {
        return r;
    }
    ok(json!({"balance": st.lock().expect("mock state").balance}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linkup::{
        Client, FetchRequest, ResearchRequest, RewindFetchRequest, RewindSearchRequest,
        answer_schema, search_request,
    };
    use std::time::Duration;

    async fn client(key: &str) -> Client {
        let base = spawn().await.unwrap();
        Client::new(key, Some(&base))
            .unwrap()
            .with_retry(2, Duration::from_millis(5))
    }

    #[tokio::test]
    async fn search_in_the_three_output_types() {
        let c = client("k").await;
        let r = c
            .search(&search_request(
                "article 1240 du Code civil",
                "fast",
                "searchResults",
            ))
            .await
            .unwrap();
        assert!(!linkup::source_urls(&r.body).is_empty());
        let r = c
            .search(&search_request("x", "flash", "sourcedAnswer"))
            .await
            .unwrap();
        assert!(r.body["answer"].as_str().unwrap().contains("[mock]"));
        let mut s = search_request("article 1240 du Code civil", "standard", "structured");
        s.structured_output_schema = Some(crate::cite::schema_string());
        s.include_domains = vec!["legifrance.gouv.fr".into()];
        let r = c.search(&s).await.unwrap();
        assert_eq!(r.body["exists"], true);
        assert!(
            r.body["official_url"]
                .as_str()
                .unwrap()
                .contains("legifrance.gouv.fr")
        );
        s.q = "arrêt bidon n° 99-99.999".into();
        assert_eq!(c.search(&s).await.unwrap().body["exists"], false);
        s.include_sources = Some(true);
        assert!(
            c.search(&s).await.unwrap().body.get("sources").is_some(),
            "envelope with includeSources"
        );
        assert!(
            c.spent() > 0.02 && c.spent() < 0.05,
            "estimated spend {}",
            c.spent()
        );
    }

    #[tokio::test]
    async fn errors_use_linkups_envelope_and_retry_rules() {
        let c = client("invalid").await;
        let e = c
            .search(&search_request("q", "fast", "searchResults"))
            .await
            .unwrap_err();
        assert_eq!((e.status, e.code.as_str()), (Some(401), "UNAUTHORIZED"));
        let e = client("nocredit")
            .await
            .search(&search_request("q", "fast", "searchResults"))
            .await
            .unwrap_err();
        assert_eq!(e.status, Some(429));
        assert_eq!(
            client("nocredit").await.credits().await.unwrap_err().status,
            Some(429)
        );
        // Server-side validation of a raw body (bypassing the typed client).
        let c = client("k").await;
        let bad = json!({"q": "", "depth": "fast", "outputType": "searchResults"});
        let e = c.call(Op::Search, None, Some(&bad)).await.unwrap_err();
        assert_eq!(e.code, "CLIENT_VALIDATION", "caught before sending");
    }

    #[tokio::test]
    async fn research_is_polled_until_completed() {
        let c = client("k").await;
        let req = ResearchRequest {
            q: "rupture brutale".into(),
            reasoning_depth: Some("S".into()),
            output_type: "sourcedAnswer".into(),
            ..Default::default()
        };
        let started = c.research_start(&req).await.unwrap();
        assert_eq!(started.body["status"], "pending");
        let id = started.body["id"].as_str().unwrap().to_string();
        let done = c
            .wait(
                Op::ResearchGet,
                &id,
                Duration::from_millis(5),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert_eq!(done.body["status"], "completed");
        assert!(linkup::answer_text(&done.body).contains("research report"));
        assert!((c.spent() - 0.25).abs() < 1e-9);
    }

    #[tokio::test]
    async fn tasks_batch_returns_one_envelope_per_item() {
        let c = client("k").await;
        let batch = json!([
            {"type": "search", "input": {"q": "a", "depth": "fast", "outputType": "searchResults"}},
            {"type": "fetch", "input": {"url": "https://legifrance.gouv.fr/x"}}
        ]);
        let r = c.call(Op::TasksCreate, None, Some(&batch)).await.unwrap();
        let ids: Vec<String> = r
            .body
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ids.len(), 2);
        let done = c
            .wait(
                Op::TaskGet,
                &ids[0],
                Duration::from_millis(5),
                Duration::from_secs(5),
            )
            .await
            .unwrap();
        assert!(!linkup::source_urls(&done.body).is_empty());
    }

    #[tokio::test]
    async fn extract_batch_task_is_rejected_before_charging() {
        let c = client("k").await;
        let batch = json!([
            {"type": "search", "input": {"q": "a", "depth": "fast", "outputType": "searchResults"}},
            {"type": "extract", "input": {"q": "a", "url": "https://a.fr"}}
        ]);
        let e = c
            .call(Op::TasksCreate, None, Some(&batch))
            .await
            .unwrap_err();
        assert_eq!(e.status, Some(403));
        assert!(e.message.contains("closed beta"));
        assert_eq!(c.spent(), 0.0, "rejected Extract batch must not be charged");
        assert!((c.credits().await.unwrap() - 10.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn fetch_extract_and_credits() {
        let c = client("k").await;
        let f = FetchRequest {
            url: "https://legifrance.gouv.fr/x".into(),
            schema: Some(json!({"type": "object", "properties": {"title": {"type": "string"}}})),
            ..Default::default()
        };
        let r = c.fetch(&f).await.unwrap();
        assert!(
            r.body["markdown"]
                .as_str()
                .unwrap()
                .contains("article 1240")
        );
        assert!(r.body["data"]["title"].is_string());
        let e = c
            .call(
                Op::ExtractStart,
                None,
                Some(&json!({"q": "x", "url": "https://a.fr"})),
            )
            .await
            .unwrap_err();
        assert_eq!(e.status, Some(403), "closed beta");
        let _ = answer_schema();
        assert!((c.credits().await.unwrap() - (10.0 - 0.002)).abs() < 1e-9);
    }

    #[tokio::test]
    async fn rewind_and_responses_are_available_in_the_offline_mock() {
        let c = client("k").await;
        let historical = c
            .rewind_search(&RewindSearchRequest {
                q: "article 1240".into(),
                as_of: "2024-01-01".into(),
                max_results: Some(5),
            })
            .await
            .unwrap();
        assert_eq!(historical.body["results"][0]["validFrom"], "2024-01-01");

        let page = c
            .rewind_fetch(&RewindFetchRequest {
                url: "https://legifrance.gouv.fr/x".into(),
                as_of: "2024-01-01".into(),
            })
            .await
            .unwrap();
        assert!(
            page.body["content"]
                .as_str()
                .unwrap()
                .contains("2024-01-01")
        );

        let response = c
            .call(
                Op::Responses,
                None,
                Some(&json!({"model": "linkup-search", "input": "q"})),
            )
            .await
            .unwrap();
        assert_eq!(response.body["status"], "completed");
    }
}
