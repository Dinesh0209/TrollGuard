# =============================================================
# TrollGuard: Cyberbullying Detector - train_model.py
# =============================================================
# DATASET : Cyberbullying Classification (Kaggle - andrewmvd)
#           https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
#           File: cyberbullying_tweets.csv
#           Columns: tweet_text, cyberbullying_type
#           Labels : not_cyberbullying, gender, religion,
#                    age, ethnicity, other_cyberbullying
#
# ALGORITHMS USED:
#   1. Naive Bayes        (MultinomialNB)
#   2. Logistic Regression
#   3. Support Vector Machine (LinearSVC)
#   4. K-Nearest Neighbors (KNN)
#
# NLP PIPELINE:
#   Raw Text → Clean → TF-IDF Vectorizer → ML Model → Predict
# =============================================================

# ── Standard libraries ────────────────────────────────────────
import numpy as np          # Numerical operations, array math
import pandas as pd         # DataFrame, data manipulation
import matplotlib           # Plotting library (base)
matplotlib.use("Agg")       # Non-interactive backend (safe for Flask server)
import matplotlib.pyplot as plt
import seaborn as sns       # Statistical visualizations on top of matplotlib

# ── Text preprocessing ────────────────────────────────────────
import re                   # Regular expressions for cleaning text
import string               # String constants (punctuation list)
import nltk                 # Natural Language Toolkit
from nltk.corpus   import stopwords   # Common words to remove: "the", "is", etc.
from nltk.stem     import PorterStemmer  # Reduces words to root: "running" → "run"

# ── Feature extraction ────────────────────────────────────────
from sklearn.feature_extraction.text import TfidfVectorizer
# TF-IDF = Term Frequency × Inverse Document Frequency
# Converts raw text into numerical feature matrix
# Words that appear often in ONE doc but rarely in ALL docs get high score

# ── Preprocessing (from previous project, reused here) ────────
from sklearn.preprocessing import LabelEncoder   # Encodes labels: "gender" → 0, etc.

# ── Train-Test Split ──────────────────────────────────────────
from sklearn.model_selection import train_test_split

# ── The 4 ML Algorithms ───────────────────────────────────────
from sklearn.naive_bayes    import MultinomialNB
# NAIVE BAYES: Based on Bayes' theorem with "naive" assumption that
# each word is independent. Works extremely well for text classification.
# Formula: P(class|words) ∝ P(class) × P(w1|class) × P(w2|class) × ...

from sklearn.linear_model   import LogisticRegression
# LOGISTIC REGRESSION: Despite the name, it's a classifier.
# Outputs probability between 0 and 1 using sigmoid function.
# σ(z) = 1 / (1 + e^(-z))

from sklearn.svm            import LinearSVC
# SUPPORT VECTOR MACHINE (SVM): Finds the best hyperplane that
# separates classes with maximum margin. LinearSVC is fastest for text.
# Best for high-dimensional data like TF-IDF vectors.

from sklearn.neighbors      import KNeighborsClassifier
# K-NEAREST NEIGHBORS (KNN): Predicts by looking at K closest
# training examples. "You are what your neighbors are."
# Slower but intuitive. K=5 means look at 5 nearest tweets.

# ── Evaluation metrics ────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score,           # Correct predictions / Total predictions
    classification_report,    # Precision, Recall, F1-score per class
    confusion_matrix          # Matrix showing correct vs wrong predictions
)

# ── Model saving ──────────────────────────────────────────────
import pickle    # Serialize Python objects to disk
import os        # File path operations
import warnings
warnings.filterwarnings("ignore")

# ── Download NLTK data (first run only) ───────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)


# =============================================================
# STEP 1 — LOAD & INSPECT DATASET
# =============================================================
def load_data():
    """
    Loads the Cyberbullying Classification dataset.
    Download from Kaggle:
    https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
    Place file at: dataset/cyberbullying_tweets.csv
    """
    path = os.path.join("dataset", "cyberbullying_tweets.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(
            "\n\n❌ Dataset not found!\n"
            "Please download from Kaggle:\n"
            "https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification\n"
            "Save the file as: dataset/cyberbullying_tweets.csv\n"
        )

    print("\n── STEP 1: Loading Dataset ──────────────────────────")
    df = pd.read_csv(path)

    print(f"  Shape       : {df.shape}")          # (rows, columns)
    print(f"  Columns     : {list(df.columns)}")
    print(f"\n  First 3 rows:\n{df.head(3)}")
    print(f"\n  Data Types:\n{df.dtypes}")

    # Check class distribution
    print(f"\n  Label Distribution:")
    print(df["cyberbullying_type"].value_counts())

    return df


# =============================================================
# STEP 2 — DATA CLEANING / IMPUTATION
# =============================================================
def clean_data(df):
    """
    Handles missing values (imputation) and removes bad rows.
    Even though this dataset is fairly clean, we apply all checks.
    """
    print("\n── STEP 2: Data Cleaning & Imputation ──────────────")

    print(f"  Missing values before:\n{df.isnull().sum()}")

    # --- IMPUTATION: Fill missing tweet_text with empty string ---
    # Imputation = filling in missing values instead of dropping rows
    # For text data, we use empty string; for numbers we'd use mean/median
    df["tweet_text"] = df["tweet_text"].fillna("")

    # --- IMPUTATION: Fill missing labels with most frequent label ---
    # Mode imputation = replace missing category with most common value
    if df["cyberbullying_type"].isnull().sum() > 0:
        mode_label = df["cyberbullying_type"].mode()[0]   # Most frequent
        df["cyberbullying_type"] = df["cyberbullying_type"].fillna(mode_label)
        print(f"  Filled missing labels with mode: '{mode_label}'")

    # Remove rows where tweet text is completely empty
    df = df[df["tweet_text"].str.strip() != ""]

    # Remove duplicate tweets
    before = len(df)
    df = df.drop_duplicates(subset=["tweet_text"])
    print(f"  Removed {before - len(df)} duplicate rows")

    print(f"  Missing values after:\n{df.isnull().sum()}")
    print(f"  Clean dataset shape: {df.shape}")

    return df


# =============================================================
# STEP 3 — TEXT PREPROCESSING (NLP Pipeline)
# =============================================================
stemmer   = PorterStemmer()                         # Word stemmer
stop_words = set(stopwords.words("english"))        # English stopwords set

def preprocess_text(text):
    """
    Full NLP preprocessing pipeline for each tweet.
    Steps: lowercase → remove URLs → remove @mentions → remove numbers
           → remove punctuation → remove stopwords → stemming
    """
    # Step 1: Convert to lowercase
    text = text.lower()

    # Step 2: Remove URLs (http://... or https://...)
    text = re.sub(r"http\S+|www\S+", "", text)

    # Step 3: Remove @mentions (Twitter usernames)
    text = re.sub(r"@\w+", "", text)

    # Step 4: Remove hashtags symbol (keep the word)
    text = re.sub(r"#", "", text)

    # Step 5: Remove numbers
    text = re.sub(r"\d+", "", text)

    # Step 6: Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 7: Split into words (tokenize)
    words = text.split()

    # Step 8: Remove stopwords AND apply stemming
    # Stopwords: "the", "is", "at", "which" — don't add meaning
    # Stemming: "bullying" → "bully", "hating" → "hate"
    words = [stemmer.stem(w) for w in words if w not in stop_words]

    # Step 9: Join back into a string
    return " ".join(words)


def preprocess_dataset(df):
    print("\n── STEP 3: Text Preprocessing ───────────────────────")
    print("  Applying: lowercase → remove URLs/mentions → remove stopwords → stemming")

    # Apply preprocessing to every tweet
    df["clean_text"] = df["tweet_text"].apply(preprocess_text)

    # Show before / after example
    print(f"\n  Example BEFORE: {df['tweet_text'].iloc[0][:80]}")
    print(f"  Example AFTER : {df['clean_text'].iloc[0][:80]}")

    return df


# =============================================================
# STEP 4 — LABEL ENCODING
# =============================================================
def encode_labels(df):
    """
    Label Encoding converts text class names to numbers.
    'not_cyberbullying' → 0
    'gender'            → 1
    'religion'          → 2
    ... etc.
    """
    print("\n── STEP 4: Label Encoding ───────────────────────────")

    le = LabelEncoder()
    df["label"] = le.fit_transform(df["cyberbullying_type"])

    print("  Encoding map:")
    for cls, idx in zip(le.classes_, le.transform(le.classes_)):
        print(f"    {cls:25s} → {idx}")

    return df, le


# =============================================================
# STEP 5 — TF-IDF VECTORIZATION
# =============================================================
def vectorize(df):
    """
    TF-IDF converts text into a numeric matrix.

    TF  (Term Frequency)         = How often a word appears in THIS tweet
    IDF (Inverse Doc Frequency)  = How rare the word is across ALL tweets
    TF-IDF = TF × IDF

    Words like "the", "is" appear everywhere → low TF-IDF (already removed by stopwords)
    Words like "bully", "hate", "ugly" appear in few tweets → high TF-IDF

    max_features=10000 → Keep only 10,000 most important words
    ngram_range=(1,2)  → Use single words AND word pairs ("cyber bully", "hate you")
    """
    print("\n── STEP 5: TF-IDF Vectorization ────────────────────")

    tfidf = TfidfVectorizer(
        max_features = 10000,      # Top 10,000 unique terms
        ngram_range  = (1, 2),     # Unigrams + Bigrams
        sublinear_tf = True        # Apply log(TF) to dampen extreme frequencies
    )

    X = tfidf.fit_transform(df["clean_text"])
    y = df["label"].values

    print(f"  TF-IDF matrix shape : {X.shape}")   # (tweets, 10000 features)
    print(f"  Sample features     : {tfidf.get_feature_names_out()[:10]}")

    return X, y, tfidf


# =============================================================
# STEP 6 — TRAIN-TEST SPLIT
# =============================================================
def split_data(X, y):
    """
    Split into 80% training and 20% testing.
    stratify=y ensures every class is proportionally represented.
    """
    print("\n── STEP 6: Train-Test Split ─────────────────────────")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.20,    # 20% reserved for testing
        random_state = 42,      # Same split every run
        stratify     = y        # Keep class ratios equal in both sets
    )

    print(f"  Training samples : {X_train.shape[0]}")
    print(f"  Testing  samples : {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test


# =============================================================
# STEP 7 — TRAIN ALL 4 ALGORITHMS & COMPARE
# =============================================================
def train_all_models(X_train, X_test, y_train, y_test):
    """
    Trains 4 different classifiers and compares their accuracy.

    ALGORITHM EXPLANATIONS:
    ─────────────────────────────────────────────────────────
    1. NAIVE BAYES (MultinomialNB):
       - Works on word count probabilities
       - "Naive" = assumes words are independent of each other
       - Very fast, great baseline for text
       - Best for: small datasets, quick results

    2. LOGISTIC REGRESSION:
       - Uses sigmoid function to output probability (0 to 1)
       - Learns a weight for each TF-IDF feature (word)
       - Interprets which words push toward each class
       - Best for: linearly separable problems

    3. SUPPORT VECTOR MACHINE (LinearSVC):
       - Finds the maximum-margin hyperplane between classes
       - LinearSVC is optimized for text (high-dimensional sparse data)
       - Very accurate, handles many features well
       - Best for: text classification tasks like this

    4. K-NEAREST NEIGHBORS (KNN):
       - Predicts based on K=5 most similar training tweets
       - No "training" — just memorizes all examples
       - Distance metric: cosine similarity on TF-IDF vectors
       - Slower at prediction time, but intuitive
    ─────────────────────────────────────────────────────────
    """
    print("\n── STEP 7: Training All 4 Algorithms ───────────────")

    # Define all 4 models with their hyperparameters
    models = {
        "Naive Bayes": MultinomialNB(
            alpha=1.0     # Laplace smoothing — avoids zero probabilities
        ),
        "Logistic Regression": LogisticRegression(
            max_iter  = 1000,    # Maximum optimization iterations
            C         = 1.0,     # Regularization strength (lower = stronger)
            solver    = "lbfgs", # Optimization algorithm
            multi_class = "multinomial",
            random_state = 42
        ),
        "Support Vector Machine": LinearSVC(
            C            = 1.0,  # Penalty for misclassification
            max_iter     = 2000,
            random_state = 42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors = 5,       # Look at 5 nearest tweets
            metric      = "cosine" # Similarity by angle, not distance
        ),
    }

    results  = {}    # Store accuracy of each model
    trained  = {}    # Store trained model objects

    for name, model in models.items():
        print(f"\n  Training: {name} ...")
        model.fit(X_train, y_train)             # TRAIN on training data
        y_pred = model.predict(X_test)          # PREDICT on unseen test data
        acc    = accuracy_score(y_test, y_pred) # Compare predictions vs truth

        results[name] = round(acc * 100, 2)
        trained[name] = model

        print(f"  ✓ {name}: {acc*100:.2f}% accuracy")
        print(classification_report(y_test, y_pred, zero_division=0))

    # Find the best model
    best_name  = max(results, key=results.get)
    best_model = trained[best_name]
    best_acc   = results[best_name]

    print(f"\n  🏆 Best Model: {best_name} ({best_acc}% accuracy)")
    print(f"\n  All Results:")
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        bar = "█" * int(acc / 2)
        print(f"    {name:30s}: {acc:5.2f}% {bar}")

    return trained, results, best_name, best_model


# =============================================================
# STEP 8 — EDA CHARTS (seaborn + matplotlib)
# =============================================================
def plot_eda(df, results):
    print("\n── STEP 8: Generating EDA Charts ────────────────────")
    os.makedirs("static/charts", exist_ok=True)

    # Color palette for cyberbullying types
    palette = ["#5c6ef8","#e8673c","#1aad6f","#e04545","#f5a623","#9b59b6"]

    # ── Chart 1: Class Distribution ───────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    counts  = df["cyberbullying_type"].value_counts()
    bars    = ax.bar(counts.index, counts.values, color=palette, edgecolor="white", linewidth=0.8)
    ax.set_title("Dataset: Cyberbullying Type Distribution", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Cyberbullying Type")
    ax.set_ylabel("Number of Tweets")
    ax.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 80,
                str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig("static/charts/class_dist.png", dpi=130, bbox_inches="tight")
    plt.close()

    # ── Chart 2: Algorithm Accuracy Comparison ─────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    names   = list(results.keys())
    accs    = list(results.values())
    colors  = ["#5c6ef8","#1aad6f","#e8673c","#f5a623"]
    bars    = ax.barh(names, accs, color=colors, edgecolor="white")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Algorithm Comparison — Accuracy on Test Set", fontsize=13, fontweight="bold")
    for bar, val in zip(bars, accs):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}%", va="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig("static/charts/algo_compare.png", dpi=130, bbox_inches="tight")
    plt.close()

    # ── Chart 3: Tweet Length Distribution ────────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    df["tweet_length"] = df["tweet_text"].apply(len)
    for btype, color in zip(df["cyberbullying_type"].unique(), palette):
        subset = df[df["cyberbullying_type"] == btype]["tweet_length"]
        sns.kdeplot(subset, ax=ax, label=btype, color=color, linewidth=1.8, fill=True, alpha=0.12)
    ax.set_title("Tweet Length Distribution by Cyberbullying Type", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tweet Character Length")
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig("static/charts/tweet_length.png", dpi=130, bbox_inches="tight")
    plt.close()

    # ── Chart 4: Top 15 words per type (all combined) ─────────
    from sklearn.feature_extraction.text import CountVectorizer
    fig, ax = plt.subplots(figsize=(9, 5))
    cv      = CountVectorizer(max_features=15, stop_words="english")
    cv.fit_transform(df["clean_text"])
    word_freq = pd.Series(
        cv.transform(df["clean_text"]).toarray().sum(axis=0),
        index=cv.get_feature_names_out()
    ).sort_values(ascending=True)
    word_freq.plot(kind="barh", ax=ax, color="#5c6ef8", edgecolor="white")
    ax.set_title("Top 15 Most Frequent Words (after cleaning)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Frequency")
    plt.tight_layout()
    plt.savefig("static/charts/top_words.png", dpi=130, bbox_inches="tight")
    plt.close()

    print("  Charts saved to static/charts/")


# =============================================================
# STEP 9 — SAVE BEST MODEL + VECTORIZER
# =============================================================
def save_model(best_model, best_name, tfidf, le, results):
    print("\n── STEP 9: Saving Best Model ────────────────────────")

    pickle.dump(best_model, open("model.pkl",   "wb"))  # Best ML model
    pickle.dump(tfidf,      open("tfidf.pkl",   "wb"))  # TF-IDF vectorizer
    pickle.dump(le,         open("encoder.pkl", "wb"))  # Label encoder

    # Save results summary for Flask to display
    import json
    with open("static/model_info.json", "w") as f:
        json.dump({"best": best_name, "results": results}, f)

    print(f"  model.pkl   → Best model ({best_name})")
    print(f"  tfidf.pkl   → TF-IDF vectorizer")
    print(f"  encoder.pkl → Label encoder (maps numbers back to labels)")
    print(f"  model_info.json → Results for dashboard")


# =============================================================
# MAIN — runs all steps in order
# =============================================================
def train_and_save():
    df                              = load_data()
    df                              = clean_data(df)
    df                              = preprocess_dataset(df)
    df, le                          = encode_labels(df)
    X, y, tfidf                     = vectorize(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    trained, results, best_name, best_model = train_all_models(X_train, X_test, y_train, y_test)
    plot_eda(df, results)
    save_model(best_model, best_name, tfidf, le, results)

    print("\n✅ All done! Run: python app.py → open http://127.0.0.1:5000\n")
    return best_name, results


if __name__ == "__main__":
    train_and_save()
