# 🛡️ TrollGuard — AI-Powered Cyberbullying Detector

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0.3-black?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.0-orange?logo=scikit-learn)
![NLTK](https://img.shields.io/badge/NLTK-3.8.1-green)
![License](https://img.shields.io/badge/License-MIT-purple)
![Tests](https://img.shields.io/badge/Tests-Passing-brightgreen)

**Detect cyberbullying in real-time using machine learning.**  
Supports typed text and 🎤 voice input. Six detection categories. Four ML algorithms compared automatically.

[Features](#features) · [Quick Start](#quick-start) · [API Docs](#api-reference) · [Testing](#testing) · [Project Structure](#project-structure)

</div>

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎤 **Voice Input** | Speak directly into the search bar using Web Speech API |
| 🤖 **ML Detection** | 4 algorithms trained & compared — best one auto-deployed |
| 📊 **6 Categories** | Not Cyberbullying · Gender · Religion · Age · Ethnicity · Other |
| 🔴 **Severity Levels** | Safe / Warning / Danger with confidence probabilities |
| 📈 **EDA Charts** | Dataset distribution, accuracy comparison, tweet length, top words |
| 🧪 **Full Test Suite** | 40+ pytest test cases covering all API endpoints |
| ⚡ **Auto-Train** | Model trains automatically on first run if `.pkl` files are missing |

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/trollguard.git
cd trollguard
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the Kaggle dataset:  
🔗 [Cyberbullying Classification — andrewmvd](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

Place the file inside the `dataset/` folder:

```
trollguard/
└── dataset/
    └── cyberbullying_tweets.csv
```

### 5. Train the Model (First Time Only)

```bash
python train_model.py
```

This generates:
- `model.pkl` — Best trained classifier
- `tfidf.pkl` — TF-IDF vectorizer
- `encoder.pkl` — Label encoder
- `static/model_info.json` — Accuracy results
- `static/charts/*.png` — EDA visualizations

> ⚡ **Auto-train**: If you skip this step, `app.py` will train the model automatically on first launch.

### 6. Run the App

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 🎤 Voice Search

TrollGuard includes built-in voice input powered by the **Web Speech API** (no API key needed).

1. Click the **🎤 Speak** button in the text input
2. Allow microphone access when prompted
3. Speak your message clearly
4. The app automatically transcribes and analyzes it

> **Browser Support:** Chrome, Edge, Safari 14.1+. Firefox requires a flag.

---

## 🧠 How It Works

### NLP Pipeline

```
Raw Text
  ↓  Lowercase
  ↓  Remove URLs & @mentions
  ↓  Remove punctuation & numbers
  ↓  Remove stopwords (NLTK)
  ↓  Stemming (Porter Stemmer)
  ↓  TF-IDF Vectorization
  ↓  ML Classification
  → Predicted Category + Severity
```

### Detection Categories

| Category | Severity | Description |
|---|---|---|
| `not_cyberbullying` | 🟢 Safe | Normal, safe conversation |
| `gender` | 🟡 Warning | Gender-based discrimination |
| `religion` | 🟡 Warning | Religious hate content |
| `age` | 🟡 Warning | Age-based discrimination |
| `ethnicity` | 🔴 Danger | Ethnicity-based hate speech |
| `other_cyberbullying` | 🔴 Danger | Direct harassment / bullying |

### ML Algorithms Compared

| Algorithm | Type | Notes |
|---|---|---|
| **Naive Bayes** | MultinomialNB | Fast probabilistic baseline |
| **Logistic Regression** | Linear | Interpretable, efficient |
| **SVM** | LinearSVC | Best for high-dim text vectors |
| **KNN** | K=5, cosine | Similarity-based |

The algorithm with the **highest accuracy** is automatically selected and deployed.

---

## 📡 API Reference

### `GET /health`

Health check. Returns model status and available categories.

```bash
curl http://127.0.0.1:5000/health
```

**Response:**
```json
{
  "status": "ok",
  "model": "LinearSVC",
  "categories": ["not_cyberbullying", "gender", "religion", "age", "ethnicity", "other_cyberbullying"],
  "version": "1.0.0"
}
```

---

### `GET /categories`

Returns all 6 detection categories with metadata.

```bash
curl http://127.0.0.1:5000/categories
```

**Response:**
```json
{
  "categories": [
    {
      "key": "not_cyberbullying",
      "label": "Not Cyberbullying",
      "severity": "Safe",
      "icon": "🟢",
      "color": "#1aad6f"
    },
    ...
  ]
}
```

---

### `POST /predict`

Analyze text for cyberbullying.

**Request:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "You are so stupid and no one likes you"}'
```

**Success Response (200):**
```json
{
  "category": "Other Cyberbullying",
  "raw_category": "other_cyberbullying",
  "severity": "Danger",
  "icon": "🔴",
  "color": "#e04545",
  "clean_text": "stupid one like",
  "probabilities": {
    "not_cyberbullying": 2.1,
    "gender": 3.4,
    "religion": 1.8,
    "age": 4.2,
    "ethnicity": 8.3,
    "other_cyberbullying": 80.2
  }
}
```

**Error Response (400):**
```json
{
  "error": "Please enter some text."
}
```

#### Error Cases

| Condition | Status | Error Message |
|---|---|---|
| Empty text | 400 | `"Please enter some text."` |
| Whitespace only | 400 | `"Please enter some text."` |
| Missing `text` key | 400 | `"Please enter some text."` |
| No JSON body | 400 | `"Invalid JSON body."` |
| Text > 5000 chars | 400 | `"Text is too long. Maximum 5000 characters."` |
| Empty after preprocessing | 400 | `"Text has no meaningful content after preprocessing."` |

---

## 🧪 Testing

### Run All Tests

```bash
pytest tests/test_api.py -v
```

### Run a Specific Test Class

```bash
# Health endpoint tests only
pytest tests/test_api.py::TestHealthEndpoint -v

# Invalid input tests only
pytest tests/test_api.py::TestPredictInvalidInputs -v
```

### Expected Output

```
tests/test_api.py::TestHealthEndpoint::test_health_returns_200             PASSED
tests/test_api.py::TestHealthEndpoint::test_health_json_structure          PASSED
tests/test_api.py::TestHealthEndpoint::test_health_status_ok               PASSED
tests/test_api.py::TestHealthEndpoint::test_health_categories_list         PASSED
tests/test_api.py::TestCategoriesEndpoint::test_categories_returns_200     PASSED
tests/test_api.py::TestCategoriesEndpoint::test_categories_has_6_items     PASSED
tests/test_api.py::TestCategoriesEndpoint::test_categories_structure       PASSED
...
tests/test_api.py::TestPreprocessing::test_preprocess_returns_string       PASSED

========== 40 passed in X.XXs ==========
```

### Test Coverage

| Class | Tests | What's Covered |
|---|---|---|
| `TestHealthEndpoint` | 4 | Status, structure, values |
| `TestCategoriesEndpoint` | 5 | Count, structure, severity values |
| `TestHomeRoute` | 3 | 200 OK, HTML content, content-type |
| `TestPredictValidInputs` | 14 | Normal text, bullying text, fields, types |
| `TestPredictInvalidInputs` | 10 | Empty, too long, missing keys, wrong method |
| `TestResponseHeaders` | 3 | JSON content-type on all endpoints |
| `TestPreprocessing` | 7 | Lowercase, URLs, mentions, punctuation, stemming |

---

## 📁 Project Structure

```
trollguard/
│
├── app.py                     # Flask application (routes + prediction logic)
├── train_model.py             # ML training: 4 algorithms + EDA charts
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── dataset/
│   └── cyberbullying_tweets.csv   # Kaggle dataset (download separately)
│
├── templates/
│   └── index.html             # Main webpage (Jinja2 template)
│
├── static/
│   ├── css/
│   │   └── style.css          # All styles (dark theme, voice UI)
│   ├── js/
│   │   └── main.js            # Frontend logic + Web Speech API voice input
│   ├── charts/                # Auto-generated EDA chart PNGs
│   │   ├── class_dist.png
│   │   ├── algo_compare.png
│   │   ├── tweet_length.png
│   │   └── top_words.png
│   └── model_info.json        # Auto-generated model accuracy results
│
├── tests/
│   ├── __init__.py
│   └── test_api.py            # 40+ pytest test cases
│
├── model.pkl                  # Trained classifier (auto-generated)
├── tfidf.pkl                  # TF-IDF vectorizer (auto-generated)
└── encoder.pkl                # Label encoder (auto-generated)
```

> **Note:** `model.pkl`, `tfidf.pkl`, `encoder.pkl`, `static/charts/`, and `static/model_info.json` are auto-generated. Add them to `.gitignore`.

---

## 📄 .gitignore

```gitignore
# Virtual environment
venv/
.env

# Model artifacts (auto-generated — do not commit large binary files)
model.pkl
tfidf.pkl
encoder.pkl
static/model_info.json
static/charts/

# Dataset (too large for GitHub)
dataset/

# Python cache
__pycache__/
*.pyc
*.pyo
.pytest_cache/

# OS files
.DS_Store
Thumbs.db
```

---

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `debug` | `True` | Flask debug mode |
| `MAX_TEXT_LENGTH` | `5000` | Max characters per request |
| `TFIDF_MAX_FEATURES` | `50000` | Vocabulary size |
| `TEST_SIZE` | `0.2` | Train/test split ratio |

---

## 📦 Dependencies

```
flask==3.0.3          # Web framework
scikit-learn==1.5.0   # ML algorithms + TF-IDF
nltk==3.8.1           # Stopwords + Porter Stemmer
numpy==1.26.4         # Numerical operations
pandas==2.2.2         # Data handling
matplotlib==3.9.0     # Chart generation
seaborn==0.13.2       # Statistical visualizations
pytest==8.2.0         # Test framework
pytest-flask==1.3.0   # Flask test client helpers
```

---

## 📊 Dataset

**Source:** [Cyberbullying Classification — Kaggle (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

| Property | Value |
|---|---|
| Rows | ~47,000 tweets |
| Columns | `tweet_text`, `cyberbullying_type` |
| Labels | 6 categories |
| Language | English |

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -m "Add your feature"`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built with ❤️ using Flask · scikit-learn · NLTK · Web Speech API
</div>

---


