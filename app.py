import streamlit as st
import pandas as pd
import re
from urllib.parse import quote_plus
from datetime import datetime
import requests

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
h1, h2, h3 {
    color: #60A5FA !important;
}
.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    width: 100%;
    padding: 12px;
    font-weight: bold;
}
.result-card {
    background: #1E293B;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.title("📰 AI Fake News Detection System")

st.subheader("Class 12 Artificial Intelligence Capstone Project")

st.write(
    "An AI-powered system that analyses news articles "
    "using Machine Learning."
)

st.divider()

# ---------------- TRAIN AI MODEL ----------------
def google_fact_check(news):

    api_key = st.secrets.get(
        "GOOGLE_FACTCHECK_API_KEY", ""
    )

    if not api_key:
        return None, "Google API key is missing."

    url = (
        "https://factchecktools.googleapis.com/"
        "v1alpha1/claims:search"
    )

    params = {
        "query": news[:500],
        "languageCode": "en",
        "pageSize": 5,
        "key": api_key
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        claims = data.get("claims", [])

        results = []

        for claim in claims:
            for review in claim.get("claimReview", []):

                results.append({
                    "claim": claim.get("text", ""),
                    "rating": review.get(
                        "textualRating", "Not specified"
                    ),
                    "publisher": review.get(
                        "publisher", {}
                    ).get("name", "Unknown"),
                    "url": review.get("url", "")
                })

        return results, None

    except requests.RequestException as error:
        return None, str(error)

@st.cache_resource
def train_model():

    fake = pd.read_csv("Fake.csv")
    true = pd.read_csv("True.csv")

    fake["label"] = 0
    true["label"] = 1

    data = pd.concat(
        [fake, true],
        ignore_index=True
    )

    # Prepare article text
    title = (
        data["title"].fillna("").astype(str)
        if "title" in data.columns
        else pd.Series("", index=data.index)
    )

    article = (
        data["text"].fillna("").astype(str)
        if "text" in data.columns
        else pd.Series("", index=data.index)
    )

    data["combined_text"] = title + " " + article

    data = data[
        data["combined_text"].str.strip().ne("")
    ]

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=5000
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    model.fit(
        data["combined_text"],
        data["label"]
    )

    return model, len(data)


# ---------------- MODEL STATUS ----------------

try:

    model, total_articles = train_model()

    st.success("✅ AI Model Successfully Loaded!")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Articles", f"{total_articles:,}")
    col2.metric("Algorithm", "Logistic Regression")
    col3.metric("Text Processing", "TF-IDF")

    # ---------------- HISTORY STORAGE ----------------

    if "history" not in st.session_state:
        st.session_state.history = []

    # ---------------- NEWS INPUT ----------------

    st.divider()

    st.header("🔍 Check Your News")

    news = st.text_area(
        "Enter News Article Here:",
        height=200,
        placeholder="Paste a complete news article here..."
    )

    if st.button("🚀 PREDICT NEWS"):

        if len(news.strip()) < 30:

            st.warning(
                "Please enter a complete news article "
                "with at least 30 characters."
            )

        else:

            prediction = model.predict([news])[0]

            probabilities = model.predict_proba([news])[0]

            confidence = max(probabilities) * 100

            if prediction == 1:

                result = "REAL NEWS"
                st.success("✅ Prediction: REAL NEWS")

            else:

                result = "FAKE NEWS"
                st.error("⚠️ Prediction: FAKE NEWS")

            # ---------------- CONFIDENCE SCORE ----------------

            st.subheader("📊 Prediction Confidence")

            st.progress(float(confidence / 100))

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.caption(
                "This is the model's confidence score, "
                "not a verified probability that the news is true."
            )

            # ---------------- FACT CHECKING ----------------

            st.divider()

            st.subheader("🌐 Verify This News")

            search_url = (
                "https://www.google.com/search?q="
                + quote_plus(news[:300] + " fact check")
            )

            st.markdown(
                f"[🔎 Search for fact checks on Google]({search_url})"
            )

            st.markdown(
                "[Visit Google Fact Check Explorer]"
                "(https://toolbox.google.com/factcheck/explorer)"
            )

            st.info(
                "Always verify important news using reliable "
                "news sources and independent fact-checkers."
            )

            # ---------------- SAVE HISTORY ----------------

            st.session_state.history.append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "News": news[:100],
                "Prediction": result,
                "Confidence": f"{confidence:.2f}%"
            })

    # ---------------- NEWS HISTORY ----------------

    st.divider()

    st.header("📚 News Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=csv,
            file_name="news_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

    else:

        st.info("No prediction history available yet.")

    # ---------------- FOOTER ----------------

    st.divider()

    st.markdown("""
    ### About This Project

    **Project:** AI Fake News Detection System

    **Class:** 12 Artificial Intelligence

    **Technology:** Python, Streamlit, Pandas, Scikit-learn

    **Machine Learning:** TF-IDF + Logistic Regression

    **Purpose:** Educational news classification.

    ⚠️ This model can make mistakes. Its predictions
    should not be treated as proof that a news article
    is true or false.
    """)

except FileNotFoundError:

    st.error(
        "Dataset files not found. Please upload "
        "Fake.csv and True.csv to your GitHub repository."
    )

except Exception as e:

    st.error(f"An error occurred: {e}")
