# =============================================================
# TrollGuard: Cyberbullying Detector — Flask Web App
# Run: python app.py → http://127.0.0.1:5000
# =============================================================

from flask import Flask, render_template, request, jsonify
import pickle, os, json, re, string
import nltk
from nltk.corpus import stopwords
from nltk.stem   import PorterStemmer

app     = Flask(__name__)
stemmer = PorterStemmer()

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


# ── Auto-train if model files don't exist ─────────────────────
def ensure_model():
    needed = ["model.pkl", "tfidf.pkl", "encoder.pkl"]
    if not all(os.path.exists(f) for f in needed):
        print("\n⚙️  Model not found. Training now (may take 1-2 min)...")
        from train_model import train_and_save
        train_and_save()
        print("✅ Training complete!\n")

ensure_model()

# ── Load saved artifacts ──────────────────────────────────────
model   = pickle.load(open("model.pkl",   "rb"))
tfidf   = pickle.load(open("tfidf.pkl",   "rb"))
le      = pickle.load(open("encoder.pkl", "rb"))

# Load model performance info for dashboard
try:
    with open("static/model_info.json") as f:
        model_info = json.load(f)
except:
    model_info = {"best": "Unknown", "results": {}}


# ── Preprocessing ─────────────────────────────────────────────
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


# ── Severity map ──────────────────────────────────────────────
SEVERITY_MAP = {
    "not_cyberbullying":   ("Safe",    "🟢", "#1aad6f"),
    "gender":              ("Warning", "🟡", "#f5a623"),
    "religion":            ("Warning", "🟡", "#f5a623"),
    "age":                 ("Warning", "🟡", "#f5a623"),
    "ethnicity":           ("Danger",  "🔴", "#e04545"),
    "other_cyberbullying": ("Danger",  "🔴", "#e04545"),
}


# ── Routes ────────────────────────────────────────────────────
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

        # Step 1: Preprocess
        clean = preprocess(text)

        if not clean:
            return jsonify({"error": "Text has no meaningful content after preprocessing."}), 400

        # Step 2: TF-IDF vector
        vector = tfidf.transform([clean])

        # Step 3: Predict
        pred_label = model.predict(vector)[0]

        # Step 4: Probabilities
        try:
            proba   = model.predict_proba(vector)[0]
            proba_dict = {
                le.classes_[i]: round(float(p) * 100, 1)
                for i, p in enumerate(proba)
            }
        except AttributeError:
            proba_dict = {}

        # Step 5: Decode label
        category = le.inverse_transform([pred_label])[0]

        # Step 6: Severity
        severity, icon, color = SEVERITY_MAP.get(
            category, ("Unknown", "⚪", "#888")
        )

        return jsonify({
            "category"    : category.replace("_", " ").title(),
            "raw_category": category,
            "severity"    : severity,
            "icon"        : icon,
            "color"       : color,
            "clean_text"  : clean,
            "probabilities": proba_dict,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for API testing."""
    return jsonify({
        "status": "ok",
        "model" : model_info.get("best", "Unknown"),
        "categories": list(SEVERITY_MAP.keys()),
        "version": "1.0.0"
    })


@app.route("/categories", methods=["GET"])
def categories():
    """Return all detection categories with severity info."""
    return jsonify({
        "categories": [
            {
                "key":      k,
                "label":    k.replace("_", " ").title(),
                "severity": v[0],
                "icon":     v[1],
                "color":    v[2],
            }
            for k, v in SEVERITY_MAP.items()
        ]
    })


if __name__ == "__main__":
    app.run(debug=True)
