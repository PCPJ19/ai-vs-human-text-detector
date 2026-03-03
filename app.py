# ==============================
# AI vs Human Text Classifier
# Streamlit App
# ==============================

from pathlib import Path
import re
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ------------------------------
# Config
# ------------------------------
SEED = 42

# Project root = folder where app.py is located
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai_human_text.csv"

# ------------------------------
# Text cleaning (same as notebook)
# ------------------------------
def clean_text_basic(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    return text

# ------------------------------
# Train model (cached)
# ------------------------------
@st.cache_resource
def train_pipeline() -> Pipeline:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Minimal validation
    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns {required_cols}. Found: {list(df.columns)}"
        )

    X = df["text"].astype(str).apply(clean_text_basic).tolist()
    y = df["label"].astype(str).tolist()

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.90,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )

    pipeline.fit(X, y)
    return pipeline

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(
    page_title="AI vs Human Text Detector",
    layout="centered",
)

st.title("🧠 AI vs Human Text Detector")
st.write(
    "This tool classifies short English texts as **AI-generated** or **Human-written** "
    "using a TF-IDF + Logistic Regression model."
)

# Debug info (optional but useful)
with st.expander("ℹ️ Debug info"):
    st.write("Project root:", PROJECT_ROOT)
    st.write("Dataset path:", DATA_PATH)
    st.write("Dataset exists:", DATA_PATH.exists())

# Load model
model = train_pipeline()

# ------------------------------
# User input
# ------------------------------
user_text = st.text_area(
    "✍️ Enter a text to classify:",
    height=180,
    placeholder="Paste or write a short English text here...",
)

if st.button("Classify text"):
    if not user_text.strip():
        st.warning("Please enter some text before classifying.")
    else:
        cleaned = clean_text_basic(user_text)
        pred = model.predict([cleaned])[0]

        st.subheader("Prediction")
        if pred.lower() == "ai":
            st.error("🤖 This text is likely **AI-generated**.")
        else:
            st.success("🧑 This text is likely **Human-written**.")

        # Show confidence if available
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([cleaned])[0]
            labels = model.classes_

            st.subheader("Confidence")
            conf_dict = {labels[i]: float(proba[i]) for i in range(len(labels))}
            st.write(conf_dict)
            st.progress(float(max(proba)))

        st.info(
            "⚠️ **Note:** Perfect accuracy on the training dataset may indicate dataset "
            "artifacts. This tool should be used as **decision support**, not as final proof."
        )

st.divider()

st.caption(
    "Academic demo project — Model trained on English text only. "
    "Predictions may not generalize to other languages or writing styles."
)
