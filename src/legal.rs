//! Detection configuration for French legal dossiers.
//!
//! Three detectors stack in one xberg redaction pass:
//! 1. xberg's built-in pattern engine (email, IBAN, card, IP, ...). SWIFT/BIC is left out on
//!    purpose: it matches any 8-letter capitalised word ("SERVICES") and identifies a bank, not a person;
//! 2. French-specific patterns below (phones, NIR, SIREN/SIRET, RG numbers, plates, birth dates);
//!    plus the *known parties* the lawyer supplies (`--term PERSON="Jean Dupont"`): 100% recall
//!    on the names that matter, whatever the model does;
//! 3. GLiNER zero-shot NER (person / organization / location + custom legal labels),
//!    compiled in with `--features gliner`.
//!
//! Public references (article numbers, pourvoi numbers, directive numbers) are deliberately
//! *not* redacted: the legal reasoning needs them, and `cite` verifies them.

use anyhow::{Result, bail};
use std::collections::{BTreeSet, HashSet};
use xberg::types::redaction::PiiCategory;
use xberg::{RedactionConfig, RedactionPattern, RedactionStrategy, RedactionTerm};

/// Zero-shot labels handed to GLiNER on top of person/organization/location.
/// Underscores on purpose: the label becomes the token (`[HOME_ADDRESS_1]`).
pub const GLINER_CUSTOM_LABELS: &[&str] = &[
    "home_address",
    "date_of_birth",
    "national_id_number",
    "bank_account_number",
    "license_plate",
];

fn pattern(label: &str, pattern: &str) -> RedactionPattern {
    RedactionPattern {
        label: label.to_string(),
        pattern: pattern.to_string(),
        case_sensitive: false,
    }
}

/// French identifiers the generic engine does not know.
pub fn french_patterns() -> Vec<RedactionPattern> {
    vec![
        // French phone numbers: 06 12 34 56 78, 06.12.34.56.78, +33 6 12 34 56 78, 0033 1 23 ...
        // (xberg's generic phone pattern does not catch the spaced national formats.)
        pattern(
            "PHONE_FR",
            r"(?:\+33|0033|\b0)\s?[1-9](?:[\s.-]?\d{2}){4}\b",
        ),
        // Birth date, only with its introducing phrase: "né le 07/11/1967", "née le 7-11-1967".
        pattern(
            "BIRTH_DATE",
            r"\bn[ée]e?\s+le\s+\d{1,2}[/.-]\d{1,2}[/.-]\d{4}\b",
        ),
        // NIR / numéro de sécurité sociale: sex, year, month, department (2A/2B), commune, order, key.
        pattern(
            "NIR",
            r"\b[12]\s?\d{2}\s?(?:0[1-9]|1[0-2]|[2-9]\d)\s?(?:\d{2}|2[AB])\s?\d{3}\s?\d{3}(?:\s?\d{2})?\b",
        ),
        // SIREN (9 digits) / SIRET (14 digits), only when introduced by the keyword.
        pattern(
            "SIREN_SIRET",
            r"\b(?:siren|siret)\s*:?\s*n?°?\s*\d(?:[\s.]?\d){8,13}\b",
        ),
        // Court docket numbers: "RG n° 21/01234", "RG 21/1234".
        pattern(
            "CASE_NUMBER",
            r"\bR\.?G\.?\s*(?:n°|no|num\.?)?\s*\d{2}/\d{3,6}\b",
        ),
        // French licence plates (SIV format).
        pattern("LICENSE_PLATE", r"\b[A-Z]{2}-\d{3}-[A-Z]{2}\b"),
    ]
}

/// xberg's deterministic, built-in regex detectors: `(label, description)`. The first six are on by
/// default. `swift_bic` is offered but off: it matches any 8-letter capital word ("SERVICES").
pub const XBERG_REGEX_CATEGORIES: &[(&str, &str)] = &[
    ("email", "e-mail addresses"),
    ("phone", "phone numbers (international formats)"),
    ("iban", "IBAN, checksum-validated"),
    ("credit_card", "payment card numbers, Luhn-validated"),
    ("ip_address", "IPv4 / IPv6"),
    ("date_of_birth", "dates of birth"),
    ("ssn", "US social security numbers"),
    ("postal_code", "postal codes"),
    ("swift_bic", "SWIFT/BIC (noisy: matches 8-letter capitals)"),
];

fn xberg_category(label: &str) -> Option<PiiCategory> {
    Some(match label {
        "email" => PiiCategory::Email,
        "phone" => PiiCategory::Phone,
        "iban" => PiiCategory::Iban,
        "credit_card" => PiiCategory::CreditCard,
        "ip_address" => PiiCategory::IpAddress,
        "date_of_birth" => PiiCategory::DateOfBirth,
        "ssn" => PiiCategory::Ssn,
        "postal_code" => PiiCategory::PostalCode,
        "swift_bic" => PiiCategory::SwiftBic,
        _ => return None,
    })
}

/// Which detection layers run. Each is independent so their contribution can be measured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layers {
    /// xberg's deterministic regex categories (labels from [`XBERG_REGEX_CATEGORIES`]).
    pub xberg_regex: BTreeSet<String>,
    /// French identifier patterns (phones, NIR, SIRET, RG numbers, plates, birth dates).
    pub french: bool,
    /// Known parties supplied by the lawyer (`--term`).
    pub parties: bool,
    /// ML detector (GLiNER / GLiNER2), when one is loaded.
    pub ml: bool,
    /// What the ML detector does with each of the model's labels (redact / observe / off).
    pub labels: crate::detector::LabelPolicy,
}

impl Default for Layers {
    fn default() -> Self {
        Self {
            xberg_regex: [
                "email",
                "phone",
                "iban",
                "credit_card",
                "ip_address",
                "date_of_birth",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            french: true,
            parties: true,
            ml: true,
            labels: crate::detector::LabelPolicy::default(),
        }
    }
}

impl Layers {
    pub fn none() -> Self {
        Self {
            xberg_regex: BTreeSet::new(),
            french: false,
            parties: false,
            ml: false,
            labels: crate::detector::LabelPolicy::default(),
        }
    }
}

/// Token labels (upper case) produced by an xberg regex category.
pub fn xberg_token_label(category_label: &str) -> String {
    category_label.to_uppercase()
}

/// A value the lawyer knows must be hidden (a party, a company, an address), with its token label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Term {
    pub label: String,
    pub value: String,
}

impl Term {
    /// Parse `LABEL=value`. Labels become tokens (`[PERSON_1]`), so they are `[A-Z0-9_]+`.
    pub fn parse(spec: &str) -> Result<Self> {
        let Some((label, value)) = spec.split_once('=') else {
            bail!("term {spec:?}: expected LABEL=value (e.g. PERSON=\"Jean Dupont\")");
        };
        let (label, value) = (label.trim().to_string(), value.trim().to_string());
        if label.is_empty()
            || !label
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        {
            bail!("term {spec:?}: label must be UPPER_SNAKE_CASE");
        }
        if value.chars().count() < 3 {
            bail!("term {spec:?}: value too short (min 3 characters)");
        }
        Ok(Self { label, value })
    }

    /// One `LABEL=value` per line; blank lines and `#` comments ignored.
    pub fn parse_file(content: &str) -> Result<Vec<Self>> {
        content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(Self::parse)
            .collect()
    }
}

/// Build the redaction configuration for the enabled `layers`. `gliner` plugs the ONNX NER backend in.
pub fn redaction_config(
    ner_model: Option<&str>,
    min_score: f32,
    terms: &[Term],
    layers: &Layers,
) -> RedactionConfig {
    let mut categories: HashSet<PiiCategory> = layers
        .xberg_regex
        .iter()
        .filter_map(|l| xberg_category(l))
        .collect();

    #[cfg(feature = "gliner")]
    if layers.ml {
        categories.insert(PiiCategory::Person);
        categories.insert(PiiCategory::Organization);
        categories.insert(PiiCategory::Location);
    }
    // xberg reads an EMPTY category set as "use the defaults" (email, phone, SSN, card, postal code,
    // IP, IBAN, SWIFT/BIC). To switch the regex layer really off we hand it a category that can only
    // match through NER, which is not configured here.
    if categories.is_empty() {
        categories.insert(PiiCategory::Person);
    }

    #[cfg(feature = "gliner")]
    let ner = layers.ml.then(|| xberg::NerConfig {
        backend: xberg::NerBackendKind::Onnx,
        categories: vec![
            xberg::EntityCategory::Person,
            xberg::EntityCategory::Organization,
            xberg::EntityCategory::Location,
        ],
        model: ner_model.map(str::to_string),
        custom_labels: GLINER_CUSTOM_LABELS.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    });
    #[cfg(not(feature = "gliner"))]
    let ner = {
        let _ = ner_model;
        None
    };

    RedactionConfig {
        categories,
        // TokenReplace is the only reversible strategy, and the same original always maps to the
        // same token inside one pass.
        strategy: RedactionStrategy::TokenReplace,
        ner,
        custom_patterns: if layers.french {
            french_patterns()
        } else {
            Vec::new()
        },
        custom_terms: if layers.parties {
            terms
                .iter()
                .map(|t| RedactionTerm {
                    label: t.label.clone(),
                    value: t.value.clone(),
                    case_sensitive: false,
                })
                .collect()
        } else {
            Vec::new()
        },
        min_score: Some(min_score),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::RegexBuilder;

    fn matches(label: &str, text: &str) -> bool {
        let p = french_patterns()
            .into_iter()
            .find(|p| p.label == label)
            .unwrap();
        RegexBuilder::new(&p.pattern)
            .case_insensitive(true)
            .build()
            .unwrap()
            .is_match(text)
    }

    #[test]
    fn french_patterns_compile_and_match() {
        assert!(matches("NIR", "NIR 1 85 05 78 006 084 36"));
        assert!(matches("SIREN_SIRET", "SIRET : 732 829 320 00074"));
        assert!(matches(
            "CASE_NUMBER",
            "dossier RG n° 21/01234 devant le tribunal"
        ));
        assert!(matches("LICENSE_PLATE", "véhicule AB-123-CD"));
        for phone in [
            "+33 6 12 34 56 78",
            "06 11 22 33 44",
            "06.11.22.33.44",
            "0033 1 23 45 67 89",
            "0611223344",
        ] {
            assert!(matches("PHONE_FR", phone), "{phone}");
        }
        assert!(matches("BIRTH_DATE", "née le 07/11/1967"));
    }

    #[test]
    fn dates_amounts_and_references_are_not_phones() {
        for text in [
            "le 12 mars 2020",
            "25 000 euros",
            "n° 18-12.345",
            "RG n° 21/01234",
            "1240 du Code civil",
        ] {
            assert!(!matches("PHONE_FR", text), "{text}");
        }
    }

    #[test]
    fn disabled_regex_layer_never_leaves_xberg_defaults_active() {
        let cfg = redaction_config(None, 0.5, &[], &Layers::none());
        // Not empty (empty would mean "defaults": email, phone, SSN, SWIFT/BIC ...), and no regex category.
        assert_eq!(cfg.categories.len(), 1);
        assert!(cfg.categories.contains(&PiiCategory::Person));
        assert!(cfg.custom_patterns.is_empty() && cfg.custom_terms.is_empty());

        let default = redaction_config(None, 0.5, &[], &Layers::default());
        assert!(
            default.categories.contains(&PiiCategory::Email)
                && default.categories.contains(&PiiCategory::Iban)
        );
        assert!(
            !default.categories.contains(&PiiCategory::SwiftBic),
            "BIC stays off by default"
        );
        assert!(!default.custom_patterns.is_empty());
    }

    #[test]
    fn terms_parse_and_validate() {
        let t = Term::parse("PERSON=Jean Dupont").unwrap();
        assert_eq!(
            (t.label.as_str(), t.value.as_str()),
            ("PERSON", "Jean Dupont")
        );
        assert!(Term::parse("person=Jean").is_err());
        assert!(Term::parse("PERSON=Jo").is_err());
        assert!(Term::parse("no equals sign").is_err());
        let list =
            Term::parse_file("# parties\nPERSON=Marie Curie\n\nORG=ACME Logistique\n").unwrap();
        assert_eq!(list.len(), 2);
    }

    #[test]
    fn public_references_are_not_matched() {
        for label in ["NIR", "SIREN_SIRET", "CASE_NUMBER", "LICENSE_PLATE"] {
            assert!(
                !matches(label, "Cass. com., 12 mars 2020, n° 18-12.345"),
                "{label}"
            );
            assert!(
                !matches(label, "article L. 442-1 du code de commerce"),
                "{label}"
            );
        }
    }
}
