# AI vs Human Text Classifier (Streamlit)

This Streamlit app classifies short English texts as AI-generated or human-written using a TF-IDF + Logistic Regression pipeline.

## Features
- Text cleaning (basic whitespace normalization)
- TF-IDF vectorization with unigrams + bigrams
- Logistic Regression classifier
- Prediction confidence display when probabilities are available
- Simple Streamlit UI with debug info

## Project Structure
- `app.py`: Streamlit application
- `data/raw/ai_human_text.csv`: Training dataset (must contain `text` and `label` columns)

## Requirements
- Python 3.9+ (recommended)
- Dependencies:
  - `streamlit`
  - `pandas`
  - `scikit-learn`

## Setup
1. Ensure the dataset exists at `data/raw/ai_human_text.csv`.
2. Install dependencies.

Example:
```bash
pip install streamlit pandas scikit-learn
```

## Run the App
```bash
streamlit run app.py
```

## Usage
1. Paste or type a short English text into the input box.
2. Click **Classify text**.
3. Review the prediction and confidence scores.

## Notes
- The model is trained on startup and cached via Streamlit.
- Perfect accuracy on the training dataset may indicate dataset artifacts.
- This is an academic demo; use predictions as decision support, not proof.

## Troubleshooting
- If you see `Dataset not found`, confirm the file path:
  - `data/raw/ai_human_text.csv`
- If the dataset lacks required columns, ensure it includes `text` and `label`.
