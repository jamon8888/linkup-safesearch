//! Measuring detection quality against a gold file.
//!
//! Two numbers, because either one alone is easy to game:
//! - **leak**: planted PII values that still appear in the pseudonymized output (misses);
//! - **over-redaction**: terms that must survive ("keep" list: public references, places, section
//!   titles) but disappeared (false positives).
//!
//! Comparison ignores case and collapses whitespace, since extraction may re-flow text.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct Gold {
    /// Values that must NOT survive.
    pub pii: Vec<String>,
    /// Values that must survive in at least one document.
    #[serde(default)]
    pub keep: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EvalReport {
    pub pii_total: usize,
    pub leaked: Vec<String>,
    /// Share of planted PII that was removed (1.0 = nothing leaked).
    pub recall: f64,
    pub keep_total: usize,
    pub lost: Vec<String>,
    /// Share of must-keep terms that were wrongly removed (0.0 = nothing lost).
    pub over_redaction: f64,
}

fn norm(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

pub fn evaluate(gold: &Gold, sanitized_docs: &[&str]) -> EvalReport {
    let haystack: Vec<String> = sanitized_docs.iter().map(|d| norm(d)).collect();
    let present = |needle: &str| {
        let n = norm(needle);
        !n.is_empty() && haystack.iter().any(|h| h.contains(&n))
    };
    let leaked: Vec<String> = gold.pii.iter().filter(|v| present(v)).cloned().collect();
    let lost: Vec<String> = gold.keep.iter().filter(|v| !present(v)).cloned().collect();
    let ratio = |part: usize, total: usize| {
        if total == 0 {
            0.0
        } else {
            part as f64 / total as f64
        }
    };
    EvalReport {
        pii_total: gold.pii.len(),
        recall: 1.0 - ratio(leaked.len(), gold.pii.len()),
        leaked,
        keep_total: gold.keep.len(),
        over_redaction: ratio(lost.len(), gold.keep.len()),
        lost,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leak_and_over_redaction_are_measured_separately() {
        let gold = Gold {
            pii: vec![
                "Jean Dupont".into(),
                "FR76 3000".into(),
                "06 12 34 56 78".into(),
            ],
            keep: vec![
                "article 1240 du Code civil".into(),
                "Paris".into(),
                "SERVICES".into(),
            ],
        };
        let out = [
            "[PERSON_1] paie sur [IBAN_1]. Tel 06  12 34 56 78. Voir l'Article 1240 du code civil à Paris.",
        ];
        let r = evaluate(&gold, &out);
        assert_eq!(
            r.leaked,
            vec!["06 12 34 56 78".to_string()],
            "whitespace and case are normalised"
        );
        assert!((r.recall - 2.0 / 3.0).abs() < 1e-9);
        assert_eq!(r.lost, vec!["SERVICES".to_string()]);
        assert!((r.over_redaction - 1.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn empty_gold_is_neutral() {
        let r = evaluate(
            &Gold {
                pii: vec![],
                keep: vec![],
            },
            &["x"],
        );
        assert_eq!((r.recall, r.over_redaction), (1.0, 0.0));
    }
}
