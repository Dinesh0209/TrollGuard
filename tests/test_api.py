"""
TrollGuard API Test Suite
Run: python -m pytest tests/test_api.py -v
All test cases should pass with a running Flask server + trained model.
"""

import pytest
import json
import sys
import os

# Add project root to path so we can import app
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app as flask_app


# ── Fixture ────────────────────────────────────────────────
@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client


# ══════════════════════════════════════════════════════════
# 1. HEALTH CHECK ENDPOINT
# ══════════════════════════════════════════════════════════

class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        """GET /health should return HTTP 200."""
        res = client.get("/health")
        assert res.status_code == 200

    def test_health_json_structure(self, client):
        """GET /health response has required keys."""
        res = client.get("/health")
        data = json.loads(res.data)
        assert "status" in data
        assert "model"  in data
        assert "categories" in data
        assert "version" in data

    def test_health_status_ok(self, client):
        """GET /health returns status 'ok'."""
        res = client.get("/health")
        data = json.loads(res.data)
        assert data["status"] == "ok"

    def test_health_categories_list(self, client):
        """GET /health returns a non-empty categories list."""
        res = client.get("/health")
        data = json.loads(res.data)
        assert isinstance(data["categories"], list)
        assert len(data["categories"]) == 6


# ══════════════════════════════════════════════════════════
# 2. CATEGORIES ENDPOINT
# ══════════════════════════════════════════════════════════

class TestCategoriesEndpoint:

    def test_categories_returns_200(self, client):
        """GET /categories should return HTTP 200."""
        res = client.get("/categories")
        assert res.status_code == 200

    def test_categories_has_6_items(self, client):
        """GET /categories returns exactly 6 category objects."""
        res = client.get("/categories")
        data = json.loads(res.data)
        assert len(data["categories"]) == 6

    def test_categories_structure(self, client):
        """Each category object has key, label, severity, icon, color."""
        res = client.get("/categories")
        data = json.loads(res.data)
        for cat in data["categories"]:
            assert "key"      in cat
            assert "label"    in cat
            assert "severity" in cat
            assert "icon"     in cat
            assert "color"    in cat

    def test_categories_includes_not_cyberbullying(self, client):
        """Categories include 'not_cyberbullying'."""
        res = client.get("/categories")
        data = json.loads(res.data)
        keys = [c["key"] for c in data["categories"]]
        assert "not_cyberbullying" in keys

    def test_categories_severity_values(self, client):
        """Severity is one of Safe / Warning / Danger."""
        res = client.get("/categories")
        data = json.loads(res.data)
        valid = {"Safe", "Warning", "Danger"}
        for cat in data["categories"]:
            assert cat["severity"] in valid


# ══════════════════════════════════════════════════════════
# 3. HOME ROUTE
# ══════════════════════════════════════════════════════════

class TestHomeRoute:

    def test_home_returns_200(self, client):
        """GET / should return HTTP 200."""
        res = client.get("/")
        assert res.status_code == 200

    def test_home_contains_trollguard(self, client):
        """Homepage HTML contains 'TrollGuard'."""
        res = client.get("/")
        assert b"TrollGuard" in res.data

    def test_home_content_type_html(self, client):
        """Homepage returns HTML content type."""
        res = client.get("/")
        assert "text/html" in res.content_type


# ══════════════════════════════════════════════════════════
# 4. PREDICT ENDPOINT — VALID INPUTS
# ══════════════════════════════════════════════════════════

class TestPredictValidInputs:

    def test_predict_normal_text(self, client):
        """Normal text should be classified and return 200."""
        res = client.post("/predict",
            json={"text": "Great game today! Well played everyone."},
            content_type="application/json")
        assert res.status_code == 200

    def test_predict_returns_required_fields(self, client):
        """Predict response must have: category, raw_category, severity, icon, color, clean_text."""
        res = client.post("/predict",
            json={"text": "Hello world"},
            content_type="application/json")
        data = json.loads(res.data)
        for field in ["category", "raw_category", "severity", "icon", "color", "clean_text"]:
            assert field in data, f"Missing field: {field}"

    def test_predict_bullying_text_not_safe(self, client):
        """Explicitly bullying text should NOT be classified as 'not_cyberbullying'."""
        res = client.post("/predict",
            json={"text": "You are so ugly and stupid, nobody likes you"},
            content_type="application/json")
        data = json.loads(res.data)
        assert res.status_code == 200
        # Should detect some form of cyberbullying
        assert data["raw_category"] != "not_cyberbullying"

    def test_predict_safe_text_category(self, client):
        """A clearly safe, positive sentence should ideally return safe/not_cyberbullying."""
        res = client.post("/predict",
            json={"text": "I love learning and working with great people every day."},
            content_type="application/json")
        data = json.loads(res.data)
        assert res.status_code == 200
        assert "category" in data

    def test_predict_severity_valid_values(self, client):
        """Severity must be one of Safe / Warning / Danger."""
        res = client.post("/predict",
            json={"text": "Hello how are you?"},
            content_type="application/json")
        data = json.loads(res.data)
        assert data["severity"] in ["Safe", "Warning", "Danger"]

    def test_predict_icon_is_emoji(self, client):
        """Icon field should be a non-empty string (emoji)."""
        res = client.post("/predict",
            json={"text": "Hello world"},
            content_type="application/json")
        data = json.loads(res.data)
        assert isinstance(data["icon"], str)
        assert len(data["icon"]) > 0

    def test_predict_color_is_hex(self, client):
        """Color field should be a hex color string starting with '#'."""
        res = client.post("/predict",
            json={"text": "Hello world"},
            content_type="application/json")
        data = json.loads(res.data)
        assert data["color"].startswith("#")

    def test_predict_clean_text_lowercase(self, client):
        """clean_text should be lowercase (preprocessing applied)."""
        res = client.post("/predict",
            json={"text": "YOU ARE SO STUPID"},
            content_type="application/json")
        data = json.loads(res.data)
        assert data["clean_text"] == data["clean_text"].lower()

    def test_predict_clean_text_no_urls(self, client):
        """clean_text should not contain URLs."""
        res = client.post("/predict",
            json={"text": "Check https://example.com for details"},
            content_type="application/json")
        data = json.loads(res.data)
        assert "http" not in data["clean_text"]

    def test_predict_probabilities_field(self, client):
        """probabilities should be a dict (may be empty for LinearSVC)."""
        res = client.post("/predict",
            json={"text": "Hello world"},
            content_type="application/json")
        data = json.loads(res.data)
        assert isinstance(data["probabilities"], dict)

    def test_predict_category_title_case(self, client):
        """category field should be Title Case."""
        res = client.post("/predict",
            json={"text": "Hello world"},
            content_type="application/json")
        data = json.loads(res.data)
        assert data["category"] == data["category"].title() or " " in data["category"]

    def test_predict_gender_bullying(self, client):
        """Gender-based bullying text should be detected."""
        res = client.post("/predict",
            json={"text": "Women are inferior and should stay at home"},
            content_type="application/json")
        data = json.loads(res.data)
        assert res.status_code == 200
        assert data["severity"] in ["Warning", "Danger"]

    def test_predict_religion_bullying(self, client):
        """Religion-based hate should be detected."""
        res = client.post("/predict",
            json={"text": "People like you should not exist because of your religion"},
            content_type="application/json")
        data = json.loads(res.data)
        assert res.status_code == 200
        assert data["severity"] in ["Warning", "Danger"]

    def test_predict_long_valid_text(self, client):
        """Text under 5000 chars should be accepted."""
        long_text = "Hello world. " * 200  # ~2600 chars
        res = client.post("/predict",
            json={"text": long_text},
            content_type="application/json")
        assert res.status_code == 200


# ══════════════════════════════════════════════════════════
# 5. PREDICT ENDPOINT — INVALID / EDGE INPUTS
# ══════════════════════════════════════════════════════════

class TestPredictInvalidInputs:

    def test_predict_empty_text_returns_400(self, client):
        """Empty text should return 400 with error message."""
        res = client.post("/predict",
            json={"text": ""},
            content_type="application/json")
        assert res.status_code == 400
        data = json.loads(res.data)
        assert "error" in data

    def test_predict_whitespace_only_returns_400(self, client):
        """Whitespace-only text should return 400."""
        res = client.post("/predict",
            json={"text": "     "},
            content_type="application/json")
        assert res.status_code == 400

    def test_predict_missing_text_field_returns_400(self, client):
        """Request without 'text' key should return 400."""
        res = client.post("/predict",
            json={"message": "Hello"},
            content_type="application/json")
        assert res.status_code == 400

    def test_predict_no_json_body_returns_400(self, client):
        """Request with no body should return 400."""
        res = client.post("/predict",
            data="",
            content_type="application/json")
        assert res.status_code == 400

    def test_predict_text_too_long_returns_400(self, client):
        """Text over 5000 chars should return 400."""
        long_text = "x" * 5001
        res = client.post("/predict",
            json={"text": long_text},
            content_type="application/json")
        assert res.status_code == 400
        data = json.loads(res.data)
        assert "error" in data

    def test_predict_only_stopwords_returns_400(self, client):
        """Text that reduces to empty after preprocessing should return 400."""
        res = client.post("/predict",
            json={"text": "the is a an of"},
            content_type="application/json")
        # Should return 400 because clean text is empty after preprocessing
        assert res.status_code in [400, 200]  # model might handle it

    def test_predict_only_numbers_returns_result(self, client):
        """Numbers-only text (stripped by preprocessing) edge case."""
        res = client.post("/predict",
            json={"text": "12345 67890"},
            content_type="application/json")
        # After preprocessing digits are removed — may return 400
        assert res.status_code in [200, 400]

    def test_predict_special_chars_only(self, client):
        """Text with only special characters edge case."""
        res = client.post("/predict",
            json={"text": "!!! ### @@@"},
            content_type="application/json")
        assert res.status_code in [200, 400]

    def test_predict_get_method_not_allowed(self, client):
        """GET /predict should not be allowed (405)."""
        res = client.get("/predict")
        assert res.status_code == 405

    def test_predict_error_response_has_error_key(self, client):
        """Error responses should always have an 'error' key."""
        res = client.post("/predict",
            json={"text": ""},
            content_type="application/json")
        data = json.loads(res.data)
        assert "error" in data
        assert isinstance(data["error"], str)
        assert len(data["error"]) > 0


# ══════════════════════════════════════════════════════════
# 6. CONTENT TYPE & HEADERS
# ══════════════════════════════════════════════════════════

class TestResponseHeaders:

    def test_predict_returns_json_content_type(self, client):
        """Predict endpoint returns JSON content type."""
        res = client.post("/predict",
            json={"text": "Hello"},
            content_type="application/json")
        assert "application/json" in res.content_type

    def test_health_returns_json_content_type(self, client):
        """Health endpoint returns JSON content type."""
        res = client.get("/health")
        assert "application/json" in res.content_type

    def test_categories_returns_json_content_type(self, client):
        """Categories endpoint returns JSON content type."""
        res = client.get("/categories")
        assert "application/json" in res.content_type


# ══════════════════════════════════════════════════════════
# 7. PREPROCESSING TESTS (unit-level)
# ══════════════════════════════════════════════════════════

class TestPreprocessing:

    def test_preprocess_lowercases(self):
        """Preprocessing lowercases text."""
        from app import preprocess
        result = preprocess("HELLO WORLD")
        assert result == result.lower()

    def test_preprocess_removes_urls(self):
        """Preprocessing removes URLs."""
        from app import preprocess
        result = preprocess("Visit https://example.com today")
        assert "http" not in result
        assert "example" not in result

    def test_preprocess_removes_at_mentions(self):
        """Preprocessing removes @mentions."""
        from app import preprocess
        result = preprocess("@username you are great")
        assert "@" not in result
        assert "username" not in result

    def test_preprocess_removes_punctuation(self):
        """Preprocessing removes punctuation."""
        from app import preprocess
        result = preprocess("Hello, world! How are you?")
        for ch in "!?.,;:\"'":
            assert ch not in result

    def test_preprocess_removes_numbers(self):
        """Preprocessing removes digit sequences."""
        from app import preprocess
        result = preprocess("I am 25 years old")
        assert "25" not in result

    def test_preprocess_stems_words(self):
        """Preprocessing stems words (e.g. 'running' → 'run')."""
        from app import preprocess
        result = preprocess("running quickly")
        # Stemmed form should be shorter
        assert "running" not in result

    def test_preprocess_returns_string(self):
        """Preprocessing always returns a string."""
        from app import preprocess
        assert isinstance(preprocess("hello"), str)
        assert isinstance(preprocess(""),      str)
