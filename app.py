import os
import joblib
import streamlit as st
from src.preprocess import clean_text

MODEL_PATH = "models/sentiment_model.joblib"

@st.cache_resource
def load_model(last_modified: float):
    return joblib.load(MODEL_PATH)

st.set_page_config(page_title="Customer Review Sentiment Analyzer", page_icon="💬")
st.title("Customer Review Sentiment Analysis")
st.write("Enter a customer review below to classify its sentiment using NLP.")

review = st.text_area("Customer Review", placeholder="e.g., Fast delivery and amazing build quality, totally worth the price!")

if st.button("Analyze Sentiment"):
    if not review.strip():
        st.warning("Please enter a review first.")
    elif not os.path.exists(MODEL_PATH):
        st.error("Model file not found. Run `python -m src.train` first.")
    else:
        model = load_model(os.path.getmtime(MODEL_PATH))
        cleaned = clean_text(review)
        vocab = model.named_steps["tfidf"].vocabulary_
        matched_words = [w for w in cleaned.split() if w in vocab]

        st.caption(f"**Preprocessed text:** `{cleaned}` | **Matched keywords:** `{len(matched_words)}`")

        if not matched_words:
            st.warning("None of these words were in the training vocabulary—prediction will be uncertain. Train on a larger Kaggle dataset for broader coverage.")

        pred = model.predict([cleaned])[0]
        proba = model.predict_proba([cleaned])[0]
        confidence = max(proba) * 100

        if pred == 1:
            st.success(f"**Positive** (Confidence: {confidence:.1f}%)")
        else:
            st.error(f"**Negative** (Confidence: {confidence:.1f}%)")