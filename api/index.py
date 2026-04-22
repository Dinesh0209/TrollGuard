# =============================================================
# api/index.py  —  Vercel entry point for TrollGuard
#
# WHY THIS FILE EXISTS:
#   Vercel requires the Flask app to be exposed as `app` inside
#   a file located at api/index.py.  All routes, static files,
#   and template rendering are handled here.
#
# KEY DIFFERENCES FROM LOCAL app.py:
#   1. Paths use os.path relative to THIS file (not cwd)
#   2. Model .pkl files must be committed to the repo and are
#      loaded from the project root (read-only on Vercel)
#   3. Auto-training is DISABLED — Vercel's filesystem is
#      ephemeral and read-only; train locally then commit pkls
#   4. Static files are served via Flask's send_from_directory
#      because Vercel routes everything through this function
# =============================================================

import os, sys, json, re, string, pickle

# ── Resolve absolute paths so imports work from any cwd ──────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from flask import Flask, render_template, request, jsonify, send_from_directory
import nltk
from nltk.corpus import stopwords
from nltk.stem   import PorterStemmer

# ── NLTK data path: use /tmp on Vercel (only writable dir) ───
NLTK_DATA_DIR = "/tmp/nltk_data"
os.makedirs(NLTK_DATA_DIR, exist_ok=True)
nltk.data.path.insert(0, NLTK_DATA_DIR)
nltk.download("stopwords", download_dir=NLTK_DATA_DIR, quiet=True)

stemmer    = PorterStemmer()
stop_words = set(stopwords.words("english"))

# ── Flask app — point templates/static to project root ───────
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

# ── Load model artifacts from project root ───────────────────
def load_artifacts():
    """Load pre-trained model files. Must exist in the repo."""
    paths = {
        "model":   os.path.join(BASE_DIR, "model.pkl"),
        "tfidf":   os.path.join(BASE_DIR, "tfidf.pkl"),
        "encoder": os.path.join(BASE_DIR, "encoder.pkl"),
    }
    missing = [k for k, v in paths.items() if not os.path.exists(v)]
    if missing:
        raise FileNotFoundError(
            f"Missing model files: {missing}. "
            "Run `python train_model.py` locally and commit the .pkl files."
        )
    model   = pickle.load(open(paths["model"],   "rb"))
    tfidf   = pickle.load(open(paths["tfidf"],   "rb"))
    encoder = pickle.load(open(paths["encoder"], "rb"))
    return model, tfidf, encoder

model, tfidf, le = load_artifacts()

# ── Load model_info.json ──────────────────────────────────────
model_info_path = os.path.join(BASE_DIR, "static", "model_info.json")
try:
    with open(model_info_path) as f:
        model_info = json.load(f)
except Exception:
    model_info = {"best": "ML Model", "results": {}}

# ── Severity map ──────────────────────────────────────────────
SEVERITY_MAP = {
    "not_cyberbullying":   ("Safe",    "🟢", "#1aad6f"),
    "gender":              ("Warning", "🟡", "#f5a623"),
    "religion":            ("Warning", "🟡", "#f5a623"),
    "age":                 ("Warning", "🟡", "#f5a623"),
    "ethnicity":           ("Danger",  "🔴", "#e04545"),
    "other_cyberbullying": ("Danger",  "🔴", "#e04545"),
}

# ── Text preprocessing ────────────────────────────────────────
def preprocess(text):
    text  = text.lower()
    text  = re.sub(r"http\S+|www\S+", "", text)
    text  = re.sub(r"@\w+", "", text)
    text  = re.sub(r"#", "", text)
    text  = re.sub(r"\d+", "", text)
    text  = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)


# ════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "Invalid JSON body."}), 400

        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "Please enter some text."}), 400
        if len(text) > 5000:
            return jsonify({"error": "Text is too long. Maximum 5000 characters."}), 400

        clean = preprocess(text)
        if not clean:
            return jsonify({"error": "Text has no meaningful content after preprocessing."}), 400

        vector     = tfidf.transform([clean])
        pred_label = model.predict(vector)[0]

        try:
            proba      = model.predict_proba(vector)[0]
            proba_dict = {
                le.classes_[i]: round(float(p) * 100, 1)
                for i, p in enumerate(proba)
            }
        except AttributeError:
            proba_dict = {}

        category = le.inverse_transform([pred_label])[0]
        severity, icon, color = SEVERITY_MAP.get(category, ("Unknown", "⚪", "#888"))

        return jsonify({
            "category"     : category.replace("_", " ").title(),
            "raw_category" : category,
            "severity"     : severity,
            "icon"         : icon,
            "color"        : color,
            "clean_text"   : clean,
            "probabilities": proba_dict,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status"    : "ok",
        "model"     : model_info.get("best", "Unknown"),
        "categories": list(SEVERITY_MAP.keys()),
        "version"   : "1.0.0",
    })


@app.route("/categories", methods=["GET"])
def categories():
    return jsonify({
        "categories": [
            {
                "key"     : k,
                "label"   : k.replace("_", " ").title(),
                "severity": v[0],
                "icon"    : v[1],
                "color"   : v[2],
            }
            for k, v in SEVERITY_MAP.items()
        ]
    })


# ── Local dev only — Vercel uses vercel.json routing ─────────
if __name__ == "__main__":
    app.run(debug=True)
