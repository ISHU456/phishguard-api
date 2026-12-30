"""Custom feature extraction for phishing and scam message detection."""

from __future__ import annotations

import re
from typing import Iterable, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
MONEY_RE = re.compile(r"(\$|usd|inr|eur|£)\s?\d", re.IGNORECASE)
DIGITS_RE = re.compile(r"\d")
EXCLAIM_RE = re.compile(r"!")

URGENCY_TERMS = (
    "urgent",
    "immediately",
    "action required",
    "final notice",
    "suspended",
    "locked",
    "frozen",
    "within 24 hours",
    "expires",
    "verify",
    "confirm",
    "deactivate",
    "forfeited",
    "penalty",
    "unauthorized",
)

CREDENTIAL_TERMS = (
    "password",
    "pin",
    "cvv",
    "ssn",
    "seed phrase",
    "recovery code",
    "secret key",
    "routing number",
    "gift card",
    "bank login",
    "6-digit",
)

OBFUSCATED_BRAND_RE = re.compile(
    r"(paypa1|g00gle|amaz0n|micr0soft|app1e|bank-retry|pp-resolution|norton-cancel)",
    re.IGNORECASE,
)

SIGNAL_NAMES = [
    "has_url",
    "url_count",
    "has_ip_url",
    "has_money_amount",
    "urgency_hit_count",
    "credential_hit_count",
    "has_obfuscated_brand",
    "exclamation_count",
    "digit_ratio",
    "length_log",
]


def extract_signal_flags(text: str) -> dict[str, bool]:
    """Return human-readable heuristic flags for API explainability."""
    lower = text.lower()
    return {
        "contains_url": bool(URL_RE.search(text)),
        "contains_ip_url": bool(IP_URL_RE.search(text)),
        "contains_money_amount": bool(MONEY_RE.search(text)),
        "urgency_language": any(term in lower for term in URGENCY_TERMS),
        "requests_sensitive_credentials": any(term in lower for term in CREDENTIAL_TERMS),
        "obfuscated_brand_token": bool(OBFUSCATED_BRAND_RE.search(text)),
    }


class DomainSignalExtractor(BaseEstimator, TransformerMixin):
    """Extracts compact numeric security signals from raw message text."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows: List[List[float]] = []
        for raw in X:
            text = raw if isinstance(raw, str) else str(raw)
            lower = text.lower()
            urls = URL_RE.findall(text)
            text_len = max(len(text), 1)
            rows.append(
                [
                    float(len(urls) > 0),
                    float(len(urls)),
                    float(bool(IP_URL_RE.search(text))),
                    float(bool(MONEY_RE.search(text))),
                    float(sum(term in lower for term in URGENCY_TERMS)),
                    float(sum(term in lower for term in CREDENTIAL_TERMS)),
                    float(bool(OBFUSCATED_BRAND_RE.search(text))),
                    float(len(EXCLAIM_RE.findall(text))),
                    float(len(DIGITS_RE.findall(text))) / float(text_len),
                    float(np.log1p(len(text))),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(SIGNAL_NAMES, dtype=object)


def build_feature_union() -> FeatureUnion:
    """Combine word n-grams, char n-grams (typo/domain resilience), and security signals."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("domain_signals", DomainSignalExtractor()),
        ]
    )
