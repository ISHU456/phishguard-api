"""Automated tests for PhishGuard API and feature engineering."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.app import app, load_artifact
from src.features import extract_signal_flags
from src.train import train_and_evaluate

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class TestPhishGuardAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (ARTIFACT_DIR / "pipeline.joblib").exists():
            train_and_evaluate(artifact_dir=ARTIFACT_DIR)
        load_artifact(ARTIFACT_DIR / "pipeline.joblib")
        cls.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])

    def test_model_info_contains_metrics(self) -> None:
        resp = self.client.get("/model-info")
        self.assertEqual(resp.status_code, 200)
        metrics = resp.json()["metrics"]
        self.assertIn("pr_auc", metrics["test_metrics"])
        self.assertIn("false_positive_rate", metrics["test_metrics"])

    def test_detects_phishing_message(self) -> None:
        msg = "URGENT: Your account is suspended! Verify password at http://paypa1-secure.com/login immediately."
        resp = self.client.post("/predict", json={"text": msg})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["label"], "phishing")
        self.assertGreaterEqual(data["phishing_probability"], data["threshold"])
        self.assertIn("obfuscated_brand_token", data["triggered_flags"])
        self.assertTrue(len(data["top_trigger_terms"]) > 0)

    def test_classifies_legitimate_message(self) -> None:
        msg = "Hi team, the sprint planning meeting is moved to 2:30 PM tomorrow in Room B."
        resp = self.client.post("/predict", json={"text": msg})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["label"], "legitimate")
        self.assertLess(data["phishing_probability"], data["threshold"])

    def test_batch_predict(self) -> None:
        payload = {
            "texts": [
                "Claim your $500 reward immediately at http://reward-claim-now.biz",
                "Thanks for reviewing my pull request this afternoon.",
            ]
        }
        resp = self.client.post("/batch-predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["results"][0]["label"], "phishing")
        self.assertEqual(data["results"][1]["label"], "legitimate")

    def test_blank_input_returns_422(self) -> None:
        resp = self.client.post("/predict", json={"text": "   "})
        self.assertEqual(resp.status_code, 422)

    def test_signal_flags(self) -> None:
        flags = extract_signal_flags("Verify $100 transfer at http://192.168.1.5/auth urgently")
        self.assertTrue(flags["contains_url"])
        self.assertTrue(flags["contains_ip_url"])
        self.assertTrue(flags["contains_money_amount"])
        self.assertTrue(flags["urgency_language"])


if __name__ == "__main__":
    unittest.main()
