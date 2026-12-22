//! A typed client for the whole Linkup API (https://docs.linkup.so, checked December 2026):
//! `/search`, `/fetch`, `/research` (async), `/tasks` (batch, async), `/extract` (closed beta),
//! `/rewind/search`, `/rewind/fetch` (beta), `/responses`, and `/credits/balance`.
//!
//! What it adds on top of raw HTTP, because a legal workflow needs it:
//! - **pre-flight validation** of documented limits (a rejected request is a wasted round-trip);
//! - **Linkup's error envelope** parsed into [`LinkupError`] (code, message, field details);
//! - **retries with backoff** on 500/504 and on 429 *rate limiting* (never on 429 "out of credit");
//! - a **throttle** below the documented 10 QPS per organization;
//! - **cost accounting** from the published price table and a **budget guard** that refuses calls
//!   once the budget is spent. Costs are *estimates* from the price list, not billing data:
//!   compare with `/credits/balance` before and after to see the real number.
//!
//! The base URL is configurable (`LINKUP_BASE_URL`), which is also how the offline mock is plugged in.

use crate::vault::{Vault, check_no_tokens};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEFAULT_BASE_URL: &str = "https://api.linkup.so/v1";

// ------------------------------------------------------------------ errors

#[derive(Debug, Clone, Serialize)]
pub struct LinkupError {
    /// HTTP status, `None` for network errors and client-side validation.
    pub status: Option<u16>,
    /// Linkup's `error.code` (e.g. `VALIDATION_ERROR`), or `CLIENT_VALIDATION` / `BUDGET` / `NETWORK`.
    pub code: String,
    pub message: String,
    /// `error.details`: `[{field, message}]` for validation errors.
    pub details: Vec<Value>,
}

impl fmt::Display for LinkupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.status {
            Some(s) => write!(f, "Linkup HTTP {s} {}: {}", self.code, self.message)?,
            None => write!(f, "{}: {}", self.code, self.message)?,
        }
        for d in &self.details {
            let field = d.get("field").and_then(Value::as_str).unwrap_or("?");
            let msg = d.get("message").and_then(Value::as_str).unwrap_or("");
            write!(f, " [{field}: {msg}]")?;
        }
        Ok(())
    }
}
impl std::error::Error for LinkupError {}

const HINT_429: &str = " (out of credit, or too many concurrent requests)";

impl LinkupError {
    fn client(message: impl Into<String>) -> Self {
        Self {
            status: None,
            code: "CLIENT_VALIDATION".into(),
            message: message.into(),
            details: vec![],
        }
    }

    /// Parse `{"statusCode":400,"error":{"code","message","details":[...]}}`; tolerate other shapes.
    pub fn from_response(status: u16, body: &Value) -> Self {
        let err = body.get("error");
        let (code, message, details) = match err {
            Some(Value::Object(o)) => (
                o.get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("ERROR")
                    .to_string(),
                o.get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("request failed")
                    .to_string(),
                o.get("details")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
            ),
            Some(Value::String(s)) => ("ERROR".into(), s.clone(), vec![]),
            _ => (
                "ERROR".into(),
                body.as_str().unwrap_or("request failed").to_string(),
                vec![],
            ),
        };
        let hint = match status {
            401 => " (invalid or missing API key)",
            402 => " (payment required: x402)",
            403 => " (permission denied: is this feature enabled for your organization?)",
            429 => HINT_429,
            _ => "",
        };
        Self {
            status: Some(status),
            code,
            message: format!("{message}{hint}"),
            details,
        }
    }

    /// 429 is ambiguous in Linkup's docs: out of credit (do not retry) or rate limit (retry).
    fn retryable(&self) -> bool {
        match self.status {
            Some(500) | Some(504) | None => {
                self.code != "CLIENT_VALIDATION" && self.code != "BUDGET"
            }
            Some(429) => !self
                .message
                .replace(HINT_429, "")
                .to_lowercase()
                .contains("credit"),
            _ => false,
        }
    }
}

// ------------------------------------------------------------------ pricing

/// Documented price per call in USD. Estimates: see the module docs.
pub fn search_cost(depth: &str, output_type: &str) -> f64 {
    let answer = output_type != "searchResults";
    match (depth == "deep", answer) {
        (false, false) => 0.005,
        (false, true) => 0.006,
        (true, false) => 0.05,
        (true, true) => 0.055,
    }
}

pub fn fetch_cost(mode: &str, render_js: bool, with_schema: bool) -> f64 {
    let base = match (mode == "pro", render_js) {
        (false, false) => 0.001,
        (false, true) => 0.005,
        (true, false) => 0.005,
        (true, true) => 0.01,
    };
    base + if with_schema { 0.001 } else { 0.0 }
}

pub fn research_cost(reasoning_depth: &str) -> f64 {
    match reasoning_depth {
        "S" => 0.25,
        "M" => 0.50,
        "XL" => 2.50,
        _ => 1.50, // L is the default
    }
}

/// Estimated cost of a request body sent to a given operation.
pub fn estimate(op: Op, body: &Value) -> f64 {
    let s = |k: &str, d: &str| body.get(k).and_then(Value::as_str).unwrap_or(d).to_string();
    match op {
        Op::Search => search_cost(&s("depth", "standard"), &s("outputType", "searchResults")),
        Op::Fetch => fetch_cost(
            &s("mode", "standard"),
            body.get("renderJs")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            body.get("schema").is_some(),
        ),
        Op::ResearchStart => research_cost(&s("reasoningDepth", "L")),
        Op::TasksCreate => body
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .map(|t| {
                        let input = t.get("input").cloned().unwrap_or(Value::Null);
                        match t.get("type").and_then(Value::as_str) {
                            Some("fetch") => estimate(Op::Fetch, &input),
                            Some("research") => estimate(Op::ResearchStart, &input),
                            Some("extract") => estimate(Op::ExtractStart, &input),
                            _ => estimate(Op::Search, &input),
                        }
                    })
                    .sum()
            })
            .unwrap_or(0.0),
        // Extract pricing is variable; use the documented lower-bound estimate so a
        // budget guard never silently treats this beta operation as free.
        Op::ExtractStart => 2.0,
        Op::RewindSearch | Op::RewindFetch => 0.001,
        _ => 0.0,
    }
}

#[derive(Debug, Default)]
pub struct Ledger {
    pub budget: Option<f64>,
    pub spent: f64,
    pub calls: usize,
}

// ------------------------------------------------------------------ operations

/// Every operation this client can call (also the whitelist of the API-explorer endpoint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Search,
    Fetch,
    ResearchStart,
    ResearchGet,
    ResearchList,
    TasksCreate,
    TaskGet,
    TasksList,
    ExtractStart,
    ExtractGet,
    ExtractList,
    RewindSearch,
    RewindFetch,
    Responses,
    Credits,
}

impl Op {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "search" => Op::Search,
            "fetch" => Op::Fetch,
            "research" => Op::ResearchStart,
            "research_get" => Op::ResearchGet,
            "research_list" => Op::ResearchList,
            "tasks" => Op::TasksCreate,
            "task_get" => Op::TaskGet,
            "tasks_list" => Op::TasksList,
            "extract" => Op::ExtractStart,
            "extract_get" => Op::ExtractGet,
            "extract_list" => Op::ExtractList,
            "rewind_search" => Op::RewindSearch,
            "rewind_fetch" => Op::RewindFetch,
            "responses" => Op::Responses,
            "credits" => Op::Credits,
            _ => return None,
        })
    }

    pub fn needs_id(self) -> bool {
        matches!(self, Op::ResearchGet | Op::TaskGet | Op::ExtractGet)
    }

    fn route(self, id: Option<&str>) -> (&'static str, String) {
        let id = id.unwrap_or("");
        match self {
            Op::Search => ("POST", "/search".into()),
            Op::Fetch => ("POST", "/fetch".into()),
            Op::ResearchStart => ("POST", "/research".into()),
            Op::ResearchGet => ("GET", format!("/research/{id}")),
            Op::ResearchList => ("GET", "/research".into()),
            Op::TasksCreate => ("POST", "/tasks".into()),
            Op::TaskGet => ("GET", format!("/tasks/{id}")),
            Op::TasksList => ("GET", "/tasks".into()),
            Op::ExtractStart => ("POST", "/extract".into()),
            Op::ExtractGet => ("GET", format!("/extract/{id}")),
            Op::ExtractList => ("GET", "/extract".into()),
            Op::RewindSearch => ("POST", "/rewind/search".into()),
            Op::RewindFetch => ("POST", "/rewind/fetch".into()),
            Op::Responses => ("POST", "/responses".into()),
            Op::Credits => ("GET", "/credits/balance".into()),
        }
    }
}

// ------------------------------------------------------------------ typed requests

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchRequest {
    pub q: String,
    /// flash | fast | standard | deep
    pub depth: String,
    /// searchResults | sourcedAnswer | structured
    pub output_type: String,
    /// A JSON *string* (root object), required for `structured`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_output_schema: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_images: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_inline_citations: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_sources: Option<bool>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub include_domains: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub exclude_domains: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_results: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens_per_snippet: Option<u32>,
}

fn is_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
        && valid_date_parts(
            s[0..4].parse::<u32>().unwrap_or(0),
            s[5..7].parse::<u32>().unwrap_or(0),
            s[8..10].parse::<u32>().unwrap_or(0),
        )
}

fn valid_date_parts(year: u32, month: u32, day: u32) -> bool {
    if year == 0 || !(1..=12).contains(&month) {
        return false;
    }
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    (1..=days).contains(&day)
}

fn date_after_linkup_lower_bound(value: &str) -> bool {
    value > "1970-01-01"
}

fn check_domains(label: &str, domains: &[String], max: Option<usize>) -> Result<(), LinkupError> {
    if max.is_some_and(|limit| domains.len() > limit) {
        return Err(LinkupError::client(format!("{label}: at most 100 domains")));
    }
    Ok(())
}

fn check_schema_string(schema: &str) -> Result<(), LinkupError> {
    match serde_json::from_str::<Value>(schema) {
        Ok(v) if v.is_object() => Ok(()),
        Ok(_) => Err(LinkupError::client(
            "structuredOutputSchema: the root must be a JSON object",
        )),
        Err(e) => Err(LinkupError::client(format!(
            "structuredOutputSchema must be a JSON string: {e}"
        ))),
    }
}

impl SearchRequest {
    pub fn validate(&self) -> Result<(), LinkupError> {
        if self.q.trim().is_empty() {
            return Err(LinkupError::client("q: required"));
        }
        if !["flash", "fast", "standard", "deep"].contains(&self.depth.as_str()) {
            return Err(LinkupError::client("depth: flash | fast | standard | deep"));
        }
        if !["searchResults", "sourcedAnswer", "structured"].contains(&self.output_type.as_str()) {
            return Err(LinkupError::client(
                "outputType: searchResults | sourcedAnswer | structured",
            ));
        }
        match (self.output_type.as_str(), &self.structured_output_schema) {
            ("structured", None) => {
                return Err(LinkupError::client(
                    "structuredOutputSchema: required when outputType is structured",
                ));
            }
            (_, Some(schema)) => check_schema_string(schema)?,
            _ => {}
        }
        if self.include_inline_citations == Some(true) && self.output_type != "sourcedAnswer" {
            return Err(LinkupError::client(
                "includeInlineCitations only applies to sourcedAnswer",
            ));
        }
        if self.include_sources == Some(true) && self.output_type != "structured" {
            return Err(LinkupError::client(
                "includeSources only applies to structured",
            ));
        }
        check_domains("includeDomains", &self.include_domains, Some(100))?;
        for (label, d) in [("fromDate", &self.from_date), ("toDate", &self.to_date)] {
            if let Some(d) = d
                && (!is_date(d) || !date_after_linkup_lower_bound(d))
            {
                return Err(LinkupError::client(format!("{label}: YYYY-MM-DD")));
            }
        }
        if let (Some(a), Some(b)) = (&self.from_date, &self.to_date)
            && a > b
        {
            return Err(LinkupError::client("fromDate must not be after toDate"));
        }
        if let Some(n) = self.max_results
            && !(1..=20).contains(&n)
        {
            return Err(LinkupError::client("maxResults: 1..=20"));
        }
        if self.max_tokens_per_snippet == Some(0) {
            return Err(LinkupError::client("maxTokensPerSnippet: must be positive"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FetchRequest {
    pub url: String,
    /// standard | pro
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub render_js: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_raw_html: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_raw_content: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extract_images: Option<bool>,
    /// A JSON Schema *object* (unlike search, not a string).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    /// <= 4000 chars, needs `schema`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

impl FetchRequest {
    pub fn validate(&self) -> Result<(), LinkupError> {
        if !(self.url.starts_with("http://") || self.url.starts_with("https://")) {
            return Err(LinkupError::client(
                "url: must start with http:// or https://",
            ));
        }
        if let Some(m) = &self.mode
            && m != "standard"
            && m != "pro"
        {
            return Err(LinkupError::client("mode: standard | pro"));
        }
        if let Some(i) = &self.instructions {
            if self.schema.is_none() {
                return Err(LinkupError::client("instructions require a schema"));
            }
            if i.chars().count() > 4000 {
                return Err(LinkupError::client("instructions: at most 4000 characters"));
            }
        }
        if let Some(s) = &self.schema
            && (!s.is_object() || s.get("type").and_then(Value::as_str) != Some("object"))
        {
            return Err(LinkupError::client(
                "schema: must be a JSON Schema object with type=object",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtractRequest {
    pub q: String,
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_urls: Option<bool>,
}

impl ExtractRequest {
    pub fn validate(&self) -> Result<(), LinkupError> {
        if self.q.trim().is_empty() {
            return Err(LinkupError::client("q: required"));
        }
        if !(self.url.starts_with("http://") || self.url.starts_with("https://")) {
            return Err(LinkupError::client(
                "url: must start with http:// or https://",
            ));
        }
        if let Some(schema) = &self.schema
            && (!schema.is_object() || schema.get("type").and_then(Value::as_str) != Some("object"))
        {
            return Err(LinkupError::client(
                "schema: must be a JSON Schema object with type=object",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RewindSearchRequest {
    pub q: String,
    pub as_of: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_results: Option<u32>,
}

impl RewindSearchRequest {
    pub fn validate(&self) -> Result<(), LinkupError> {
        if self.q.trim().is_empty() {
            return Err(LinkupError::client("q: required"));
        }
        if !is_date(&self.as_of) {
            return Err(LinkupError::client("asOf: YYYY-MM-DD"));
        }
        if let Some(n) = self.max_results
            && !(1..=100).contains(&n)
        {
            return Err(LinkupError::client("maxResults: 1..=100"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RewindFetchRequest {
    pub url: String,
    pub as_of: String,
}

impl RewindFetchRequest {
    pub fn validate(&self) -> Result<(), LinkupError> {
        if !(self.url.starts_with("http://") || self.url.starts_with("https://")) {
            return Err(LinkupError::client(
                "url: must start with http:// or https://",
            ));
        }
        if !is_date(&self.as_of) {
            return Err(LinkupError::client("asOf: YYYY-MM-DD"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResearchRequest {
    pub q: String,
    /// answer | investigate | research
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// S | M | L | XL (default L)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_depth: Option<String>,
    /// sourcedAnswer | structured
    pub output_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub structured_output_schema: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub include_domains: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub exclude_domains: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub to_date: Option<String>,
}

impl ResearchRequest {
    pub fn validate(&self) -> Result<(), LinkupError> {
        if self.q.trim().is_empty() {
            return Err(LinkupError::client("q: required"));
        }
        if let Some(m) = &self.mode
            && !["answer", "auto", "investigate", "research"].contains(&m.as_str())
        {
            return Err(LinkupError::client(
                "mode: answer | auto | investigate | research",
            ));
        }
        if let Some(d) = &self.reasoning_depth
            && !["S", "M", "L", "XL"].contains(&d.as_str())
        {
            return Err(LinkupError::client("reasoningDepth: S | M | L | XL"));
        }
        if !["sourcedAnswer", "structured"].contains(&self.output_type.as_str()) {
            return Err(LinkupError::client(
                "outputType: sourcedAnswer | structured",
            ));
        }
        match (self.output_type.as_str(), &self.structured_output_schema) {
            ("structured", None) => {
                return Err(LinkupError::client(
                    "structuredOutputSchema: required when outputType is structured",
                ));
            }
            (_, Some(schema)) => check_schema_string(schema)?,
            _ => {}
        }
        check_domains("includeDomains", &self.include_domains, Some(100))?;
        for (label, d) in [("fromDate", &self.from_date), ("toDate", &self.to_date)] {
            if let Some(d) = d
                && (!is_date(d) || !date_after_linkup_lower_bound(d))
            {
                return Err(LinkupError::client(format!("{label}: YYYY-MM-DD")));
            }
        }
        if let (Some(a), Some(b)) = (&self.from_date, &self.to_date)
            && a > b
        {
            return Err(LinkupError::client("fromDate must not be after toDate"));
        }
        Ok(())
    }
}

/// Validate a raw body for an operation (used by the API explorer, which takes arbitrary JSON).
pub fn validate_body(op: Op, body: &Value) -> Result<(), LinkupError> {
    fn typed<T: for<'de> Deserialize<'de>>(body: &Value) -> Result<T, LinkupError> {
        serde_json::from_value(body.clone()).map_err(|e| LinkupError::client(format!("body: {e}")))
    }
    match op {
        Op::Search => typed::<SearchRequest>(body)?.validate(),
        Op::Fetch => typed::<FetchRequest>(body)?.validate(),
        Op::ResearchStart => typed::<ResearchRequest>(body)?.validate(),
        Op::RewindSearch => typed::<RewindSearchRequest>(body)?.validate(),
        Op::RewindFetch => typed::<RewindFetchRequest>(body)?.validate(),
        Op::Responses => {
            if !body.is_object() {
                return Err(LinkupError::client("body: a JSON object is required"));
            }
            Ok(())
        }
        Op::TasksCreate => {
            let items = body
                .as_array()
                .ok_or_else(|| LinkupError::client("body: a JSON array of {type, input}"))?;
            if items.is_empty() || items.len() > 100 {
                return Err(LinkupError::client("tasks: between 1 and 100 items"));
            }
            for (i, t) in items.iter().enumerate() {
                let input = t.get("input").cloned().unwrap_or(Value::Null);
                let r = match t.get("type").and_then(Value::as_str) {
                    Some("search") => typed::<SearchRequest>(&input)?.validate(),
                    Some("fetch") => typed::<FetchRequest>(&input)?.validate(),
                    Some("research") => typed::<ResearchRequest>(&input)?.validate(),
                    Some("extract") => typed::<ExtractRequest>(&input)?.validate(),
                    _ => Err(LinkupError::client(
                        "type: search | fetch | research | extract",
                    )),
                };
                r.map_err(|mut e| {
                    e.message = format!("tasks[{i}]: {}", e.message);
                    e
                })?;
            }
            Ok(())
        }
        Op::ExtractStart => typed::<ExtractRequest>(body)?.validate(),
        _ => Ok(()),
    }
}

// ------------------------------------------------------------------ responses

/// Result of one HTTP call with its measurements.
#[derive(Debug, Clone, Serialize)]
pub struct Call {
    pub status: u16,
    pub body: Value,
    /// Wall time across all attempts, in ms.
    pub latency_ms: u128,
    pub attempts: u32,
    /// Estimated cost charged by the price table (0 for reads).
    pub est_cost_usd: f64,
}

/// URLs cited by a response, whatever the output type.
pub fn source_urls(body: &Value) -> Vec<String> {
    let mut urls = Vec::new();
    for key in ["results", "sources"] {
        if let Some(items) = body.get(key).and_then(Value::as_array) {
            urls.extend(
                items
                    .iter()
                    .filter_map(|i| i.get("url").and_then(Value::as_str))
                    .map(String::from),
            );
        }
    }
    // structured + includeSources => {data, sources}; research => output.{answer,sources}
    if let Some(out) = body.get("output").filter(|o| o.is_object()) {
        urls.extend(source_urls(out));
    }
    urls.dedup();
    urls
}

/// Best-effort text of an answer, for length metrics.
pub fn answer_text(body: &Value) -> String {
    let out = body.get("output").filter(|o| o.is_object()).unwrap_or(body);
    if let Some(a) = out.get("answer").and_then(Value::as_str) {
        return a.to_string();
    }
    if let Some(items) = out.get("results").and_then(Value::as_array) {
        return items
            .iter()
            .filter_map(|i| i.get("content").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
    }
    let data = out.get("data").unwrap_or(out);
    if data.is_object() || data.is_array() {
        data.to_string()
    } else {
        String::new()
    }
}

pub fn envelope_status(body: &Value) -> &str {
    body.get("status").and_then(Value::as_str).unwrap_or("")
}

// ------------------------------------------------------------------ client

struct Throttle {
    next: tokio::sync::Mutex<Instant>,
    interval: Duration,
}

impl Throttle {
    async fn wait(&self) {
        let mut next = self.next.lock().await;
        let now = Instant::now();
        if *next > now {
            tokio::time::sleep(*next - now).await;
        }
        *next = (*next).max(now) + self.interval;
    }
}

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    base: String,
    key: String,
    throttle: Arc<Throttle>,
    ledger: Arc<Mutex<Ledger>>,
    max_attempts: u32,
    backoff: Duration,
}

impl Client {
    pub fn new(api_key: &str, base_url: Option<&str>) -> anyhow::Result<Self> {
        let base = base_url
            .unwrap_or(DEFAULT_BASE_URL)
            .trim_end_matches('/')
            .to_string();
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(120))
                .build()?,
            base,
            key: api_key.trim().to_string(),
            // 5 requests/s: safe for the stricter Rewind limit (and below the
            // 10 QPS Search/Fetch organization limit).
            throttle: Arc::new(Throttle {
                next: tokio::sync::Mutex::new(Instant::now()),
                interval: Duration::from_millis(200),
            }),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            max_attempts: 3,
            backoff: Duration::from_millis(500),
        })
    }

    pub fn with_budget(self, usd: Option<f64>) -> Self {
        self.ledger.lock().expect("ledger").budget = usd;
        self
    }

    pub fn with_retry(mut self, max_attempts: u32, backoff: Duration) -> Self {
        self.max_attempts = max_attempts.max(1);
        self.backoff = backoff;
        self
    }

    pub fn base_url(&self) -> &str {
        &self.base
    }

    pub fn spent(&self) -> f64 {
        self.ledger.lock().expect("ledger").spent
    }

    pub fn calls(&self) -> usize {
        self.ledger.lock().expect("ledger").calls
    }

    fn reserve(&self, cost: f64) -> Result<(), LinkupError> {
        let mut l = self.ledger.lock().expect("ledger");
        if let Some(b) = l.budget
            && l.spent + cost > b + 1e-9
        {
            return Err(LinkupError {
                status: None,
                code: "BUDGET".into(),
                message: format!(
                    "budget guard: ${:.3} spent of ${b:.2}, this call would cost ~${cost:.3}",
                    l.spent
                ),
                details: vec![],
            });
        }
        l.spent += cost;
        l.calls += 1;
        Ok(())
    }

    fn refund(&self, cost: f64) {
        let mut l = self.ledger.lock().expect("ledger");
        l.spent = (l.spent - cost).max(0.0);
    }

    /// Call any operation. `id` is the path parameter of `*_get` operations.
    pub async fn call(
        &self,
        op: Op,
        id: Option<&str>,
        body: Option<&Value>,
    ) -> Result<Call, LinkupError> {
        self.call_with_query(op, id, body, &[]).await
    }

    /// Call an operation with query-string parameters. Array values can be
    /// represented by repeated `(name, value)` pairs (used by task filters).
    pub async fn call_with_query(
        &self,
        op: Op,
        id: Option<&str>,
        body: Option<&Value>,
        query: &[(String, String)],
    ) -> Result<Call, LinkupError> {
        if op.needs_id()
            && id.is_none_or(|i| {
                i.is_empty()
                    || !i
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            })
        {
            return Err(LinkupError::client(
                "id: required (letters, digits, - and _)",
            ));
        }
        if let Some(b) = body {
            validate_body(op, b)?;
        }
        let (method, path) = op.route(id);
        let mut parsed =
            reqwest::Url::parse(&format!("{}{}", self.base, path)).map_err(|e| LinkupError {
                status: None,
                code: "CLIENT_URL".into(),
                message: e.to_string(),
                details: vec![],
            })?;
        if !query.is_empty() {
            let mut pairs = parsed.query_pairs_mut();
            for (key, value) in query {
                pairs.append_pair(key, value);
            }
        }
        let url = parsed.to_string();
        let cost = body.map(|b| estimate(op, b)).unwrap_or(0.0);
        self.reserve(cost)?;
        let started = Instant::now();
        let mut last: Option<LinkupError> = None;

        for attempt in 1..=self.max_attempts {
            self.throttle.wait().await;
            let mut req = if method == "GET" {
                self.http.get(&url)
            } else {
                self.http.post(&url)
            };
            req = req.bearer_auth(&self.key);
            if let Some(b) = body {
                req = req.json(b);
            }
            let err = match req.send().await {
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let text = resp.text().await.unwrap_or_default();
                    let parsed =
                        serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text));
                    if (200..300).contains(&status) {
                        return Ok(Call {
                            status,
                            body: parsed,
                            latency_ms: started.elapsed().as_millis(),
                            attempts: attempt,
                            est_cost_usd: cost,
                        });
                    }
                    LinkupError::from_response(status, &parsed)
                }
                Err(e) => LinkupError {
                    status: None,
                    code: "NETWORK".into(),
                    message: e.without_url().to_string(),
                    details: vec![],
                },
            };
            if attempt < self.max_attempts && err.retryable() {
                tokio::time::sleep(self.backoff * 2u32.pow(attempt - 1)).await;
                last = Some(err);
                continue;
            }
            self.refund(cost);
            return Err(err);
        }
        self.refund(cost);
        Err(last.unwrap_or_else(|| LinkupError::client("no attempt made")))
    }

    // ---- convenience wrappers

    pub async fn search(&self, req: &SearchRequest) -> Result<Call, LinkupError> {
        req.validate()?;
        self.call(
            Op::Search,
            None,
            Some(&serde_json::to_value(req).expect("serializable")),
        )
        .await
    }

    pub async fn fetch(&self, req: &FetchRequest) -> Result<Call, LinkupError> {
        req.validate()?;
        self.call(
            Op::Fetch,
            None,
            Some(&serde_json::to_value(req).expect("serializable")),
        )
        .await
    }

    pub async fn research_start(&self, req: &ResearchRequest) -> Result<Call, LinkupError> {
        req.validate()?;
        self.call(
            Op::ResearchStart,
            None,
            Some(&serde_json::to_value(req).expect("serializable")),
        )
        .await
    }

    pub async fn research_get(&self, id: &str) -> Result<Call, LinkupError> {
        self.call(Op::ResearchGet, Some(id), None).await
    }

    pub async fn rewind_search(&self, req: &RewindSearchRequest) -> Result<Call, LinkupError> {
        req.validate()?;
        self.call(
            Op::RewindSearch,
            None,
            Some(&serde_json::to_value(req).expect("serializable")),
        )
        .await
    }

    pub async fn rewind_fetch(&self, req: &RewindFetchRequest) -> Result<Call, LinkupError> {
        req.validate()?;
        self.call(
            Op::RewindFetch,
            None,
            Some(&serde_json::to_value(req).expect("serializable")),
        )
        .await
    }

    /// Download the short-lived NDJSON result returned by a completed Extract
    /// task. The result URL is presigned, so the API key is deliberately not
    /// forwarded to that URL.
    pub async fn download_extract_rows(&self, result_url: &str) -> Result<Vec<Value>, LinkupError> {
        let parsed = reqwest::Url::parse(result_url).map_err(|e| LinkupError {
            status: None,
            code: "CLIENT_URL".into(),
            message: format!("invalid extract result URL: {e}"),
            details: vec![],
        })?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(LinkupError::client(
                "extract result URL must use http:// or https://",
            ));
        }
        let response = self
            .http
            .get(parsed)
            .send()
            .await
            .map_err(|e| LinkupError {
                status: None,
                code: "NETWORK".into(),
                message: e.without_url().to_string(),
                details: vec![],
            })?;
        let status = response.status().as_u16();
        let text = response.text().await.map_err(|e| LinkupError {
            status: Some(status),
            code: "NETWORK".into(),
            message: e.without_url().to_string(),
            details: vec![],
        })?;
        if !(200..300).contains(&status) {
            let body = serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text));
            return Err(LinkupError::from_response(status, &body));
        }
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                serde_json::from_str(line).map_err(|e| LinkupError {
                    status: None,
                    code: "INVALID_NDJSON".into(),
                    message: e.to_string(),
                    details: vec![],
                })
            })
            .collect()
    }

    pub async fn credits(&self) -> Result<f64, LinkupError> {
        let c = self.call(Op::Credits, None, None).await?;
        c.body
            .get("balance")
            .and_then(Value::as_f64)
            .ok_or_else(|| LinkupError::client("unexpected /credits/balance response"))
    }

    /// Poll an async job (`research_get` or `task_get`) until `completed`/`failed`.
    /// The docs ask for 5-10 s between polls and rate-limit beyond 1 req/s; default `poll` is 5 s.
    pub async fn wait(
        &self,
        op: Op,
        id: &str,
        poll: Duration,
        timeout: Duration,
    ) -> Result<Call, LinkupError> {
        let started = Instant::now();
        loop {
            let call = self.call(op, Some(id), None).await?;
            match envelope_status(&call.body) {
                "completed" | "failed" => return Ok(call),
                _ => {}
            }
            if started.elapsed() > timeout {
                return Err(LinkupError {
                    status: None,
                    code: "TIMEOUT".into(),
                    message: format!(
                        "job {id} still {:?} after {}s",
                        envelope_status(&call.body),
                        timeout.as_secs()
                    ),
                    details: vec![],
                });
            }
            tokio::time::sleep(poll).await;
        }
    }
}

/// Reject a query containing vault tokens or known originals before it leaves the machine.
pub fn guard_text(text: &str, vault: Option<&Vault>) -> anyhow::Result<()> {
    check_no_tokens(text)?;
    if let Some(v) = vault {
        v.egress_check(text)?;
    }
    Ok(())
}

/// Apply [`guard_text`] to every key and scalar in a JSON value (API explorer,
/// tasks batches). Numbers and booleans are checked in the textual form in which
/// query parameters and outbound JSON can carry them.
pub fn guard_json(value: &Value, vault: Option<&Vault>) -> anyhow::Result<()> {
    match value {
        Value::String(s) => guard_text(s, vault),
        Value::Number(n) => guard_text(&n.to_string(), vault),
        Value::Bool(b) => guard_text(&b.to_string(), vault),
        Value::Array(a) => a.iter().try_for_each(|v| guard_json(v, vault)),
        Value::Object(o) => o.iter().try_for_each(|(k, v)| {
            guard_text(k, vault)?;
            guard_json(v, vault)
        }),
        Value::Null => Ok(()),
    }
}

/// A search request with sensible legal defaults.
pub fn search_request(q: &str, depth: &str, output_type: &str) -> SearchRequest {
    SearchRequest {
        q: q.to_string(),
        depth: depth.to_string(),
        output_type: output_type.to_string(),
        ..Default::default()
    }
}

/// JSON schema (as the *string* Linkup wants) for a free-form legal answer with sources.
pub fn answer_schema() -> String {
    json!({
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "Concise answer, citing the authority"},
            "authorities": {"type": "array", "items": {"type": "string"}, "description": "Texts or decisions relied on"}
        },
        "required": ["answer"]
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_table_matches_the_documentation() {
        assert_eq!(search_cost("standard", "searchResults"), 0.005);
        assert_eq!(search_cost("fast", "sourcedAnswer"), 0.006);
        assert_eq!(search_cost("deep", "searchResults"), 0.05);
        assert_eq!(search_cost("deep", "structured"), 0.055);
        assert_eq!(fetch_cost("standard", false, false), 0.001);
        assert_eq!(fetch_cost("pro", true, true), 0.011);
        assert_eq!(research_cost("S"), 0.25);
        assert_eq!(research_cost("XL"), 2.5);
        let batch = json!([
            {"type": "search", "input": {"q": "x", "depth": "fast", "outputType": "searchResults"}},
            {"type": "fetch", "input": {"url": "https://a.example"}},
            {"type": "research", "input": {"q": "y", "reasoningDepth": "M", "outputType": "sourcedAnswer"}}
        ]);
        assert!(
            (estimate(Op::TasksCreate, &batch) - (0.005 + 0.001 + 0.5)).abs() < 1e-9,
            "no batch discount"
        );
    }

    #[test]
    fn search_validation_follows_documented_limits() {
        let ok = search_request("q", "standard", "sourcedAnswer");
        assert!(ok.validate().is_ok());
        let mut r = ok.clone();
        r.output_type = "structured".into();
        assert!(
            r.validate()
                .unwrap_err()
                .message
                .contains("structuredOutputSchema")
        );
        r.structured_output_schema = Some("[1]".into());
        assert!(r.validate().unwrap_err().message.contains("root"));
        r.structured_output_schema = Some(answer_schema());
        assert!(r.validate().is_ok());
        let mut r = ok.clone();
        r.max_results = Some(21);
        assert!(r.validate().is_err());
        r.max_results = Some(20);
        r.from_date = Some("2024-13-01".into());
        assert!(r.validate().is_err(), "month 13");
        r.from_date = Some("2024-05-01".into());
        r.to_date = Some("2024-01-01".into());
        assert!(r.validate().unwrap_err().message.contains("after"));
        let mut r = ok.clone();
        r.include_domains = vec!["a.fr".into(); 101];
        assert!(r.validate().is_err());
        let mut r = ok;
        r.include_sources = Some(true);
        assert!(
            r.validate().is_err(),
            "includeSources is a structured-only option"
        );
    }

    #[test]
    fn fetch_and_research_validation() {
        let f = FetchRequest {
            url: "ftp://x".into(),
            ..Default::default()
        };
        assert!(f.validate().is_err());
        let f = FetchRequest {
            url: "https://x.fr".into(),
            instructions: Some("get it".into()),
            ..Default::default()
        };
        assert!(f.validate().unwrap_err().message.contains("schema"));
        let f = FetchRequest {
            url: "https://x.fr".into(),
            schema: Some(json!({"type": "object"})),
            instructions: Some("a".repeat(4001)),
            ..Default::default()
        };
        assert!(f.validate().is_err());
        let r = ResearchRequest {
            q: "q".into(),
            reasoning_depth: Some("XXL".into()),
            output_type: "sourcedAnswer".into(),
            ..Default::default()
        };
        assert!(r.validate().is_err());
        let r = ResearchRequest {
            q: "q".into(),
            reasoning_depth: Some("S".into()),
            output_type: "sourcedAnswer".into(),
            ..Default::default()
        };
        assert!(r.validate().is_ok());

        let rewind = RewindSearchRequest {
            q: "article 1240".into(),
            as_of: "2026-03-12".into(),
            max_results: Some(100),
        };
        assert!(rewind.validate().is_ok());
        let mut too_many = rewind.clone();
        too_many.max_results = Some(101);
        assert!(too_many.validate().is_err());
        let rewind_fetch = RewindFetchRequest {
            url: "https://example.org/page".into(),
            as_of: "2026-03-12".into(),
        };
        assert!(rewind_fetch.validate().is_ok());
    }

    #[test]
    fn request_serialization_uses_documented_field_names() {
        let mut r = search_request("q", "deep", "structured");
        r.structured_output_schema = Some(answer_schema());
        r.include_domains = vec!["legifrance.gouv.fr".into()];
        r.max_results = Some(5);
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["outputType"], "structured");
        assert_eq!(v["includeDomains"][0], "legifrance.gouv.fr");
        assert_eq!(v["maxResults"], 5);
        assert!(
            v.get("includeImages").is_none(),
            "unset options are omitted"
        );
        assert!(v["structuredOutputSchema"].is_string());

        let rewind = serde_json::to_value(RewindSearchRequest {
            q: "q".into(),
            as_of: "2026-03-12".into(),
            max_results: Some(10),
        })
        .unwrap();
        assert_eq!(rewind["asOf"], "2026-03-12");
        assert_eq!(rewind["maxResults"], 10);
    }

    #[test]
    fn error_envelope_is_parsed_and_429_is_classified() {
        let body = json!({"statusCode": 400, "error": {"code": "VALIDATION_ERROR", "message": "bad", "details": [{"field": "q", "message": "required"}]}});
        let e = LinkupError::from_response(400, &body);
        assert_eq!(e.code, "VALIDATION_ERROR");
        assert!(e.to_string().contains("[q: required]"));
        assert!(!e.retryable());
        let credit = LinkupError::from_response(
            429,
            &json!({"error": {"code": "INSUFFICIENT_CREDIT", "message": "You are out of credit"}}),
        );
        assert!(!credit.retryable(), "never retry an empty wallet");
        let rate = LinkupError::from_response(
            429,
            &json!({"error": {"code": "TOO_MANY_REQUESTS", "message": "too many concurrent requests"}}),
        );
        assert!(rate.retryable());
        assert!(LinkupError::from_response(504, &Value::Null).retryable());
        assert!(!LinkupError::from_response(401, &Value::Null).retryable());
    }

    #[test]
    fn sources_and_answers_are_extracted_from_every_shape() {
        let results = json!({"results": [{"type": "text", "url": "https://a.fr/1", "content": "x"}, {"type": "image", "url": "https://a.fr/i.png"}]});
        assert_eq!(source_urls(&results).len(), 2);
        let sourced = json!({"answer": "yes", "sources": [{"url": "https://b.fr", "name": "b"}]});
        assert_eq!(source_urls(&sourced), vec!["https://b.fr"]);
        assert_eq!(answer_text(&sourced), "yes");
        let envelope = json!({"id": "1", "status": "completed", "output": {"answer": "a", "sources": [{"url": "https://c.fr"}]}});
        assert_eq!(source_urls(&envelope), vec!["https://c.fr"]);
        assert_eq!(answer_text(&envelope), "a");
        assert_eq!(envelope_status(&envelope), "completed");
    }

    #[test]
    fn egress_guard_covers_nested_json() {
        let mut v = Vault::new();
        v.register("PERSON", "Jean Dupont");
        let body = json!([{"type": "search", "input": {"q": "Contrat de Jean Dupont"}}]);
        assert!(guard_json(&body, Some(&v)).is_err());
        assert!(guard_json(&json!({"q": "article 1240 du Code civil"}), Some(&v)).is_ok());
        assert!(
            guard_json(&json!({"q": "voir [PERSON_1]"}), None).is_err(),
            "raw tokens never leave"
        );
        assert!(guard_json(&json!({"Jean Dupont": "x"}), Some(&v)).is_err());
        assert!(guard_json(&json!({"cursor": 123456789}), Some(&v)).is_ok());

        let mut numbers = Vault::new();
        numbers.register("IBAN", "123456789");
        assert!(guard_json(&json!({"cursor": 123456789}), Some(&numbers)).is_err());
        assert!(guard_json(&json!({"ok": true}), Some(&numbers)).is_ok());
        let mut booleans = Vault::new();
        booleans.register("FLAG", "true");
        assert!(guard_json(&json!({"ok": true}), Some(&booleans)).is_err());
    }

    #[tokio::test]
    async fn invalid_base_url_does_not_charge_the_budget() {
        let c = Client::new("k", Some("not-a-url")).unwrap();
        let err = c
            .call_with_query(
                Op::Search,
                None,
                Some(
                    &json!({"q": "article 1240", "depth": "flash", "outputType": "searchResults"}),
                ),
                &[("page".into(), "1".into())],
            )
            .await
            .unwrap_err();
        assert_eq!(err.code, "CLIENT_URL");
        assert_eq!(c.spent(), 0.0);
        assert_eq!(c.calls(), 0);
    }

    #[tokio::test]
    async fn budget_guard_refuses_before_any_network_call() {
        // Port 9 (discard) is never contacted: the guard trips first.
        let c = Client::new("k", Some("http://127.0.0.1:9"))
            .unwrap()
            .with_budget(Some(0.01));
        let deep = search_request("q", "deep", "searchResults");
        let err = c.search(&deep).await.unwrap_err();
        assert_eq!(err.code, "BUDGET");
        assert_eq!(c.spent(), 0.0);
        let err = c
            .call(Op::ResearchGet, Some("../x"), None)
            .await
            .unwrap_err();
        assert_eq!(
            err.code, "CLIENT_VALIDATION",
            "path parameters are validated"
        );
    }

    #[tokio::test]
    async fn extract_download_body_failure_keeps_http_status() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = tokio::io::AsyncReadExt::read(&mut socket, &mut buf).await;
            // Announce a body, then close before sending it so reading the body fails.
            let _ = tokio::io::AsyncWriteExt::write_all(
                &mut socket,
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 40\r\nConnection: close\r\n\r\nshort",
            )
            .await;
            drop(socket);
        });
        let c = Client::new("k", None).unwrap();
        let err = c
            .download_extract_rows(&format!("http://{addr}/rows"))
            .await
            .unwrap_err();
        assert_eq!(err.code, "NETWORK");
        assert_eq!(
            err.status,
            Some(503),
            "HTTP status survives a body-read error"
        );
    }
}
