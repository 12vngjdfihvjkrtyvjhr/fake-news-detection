import streamlit as st
import pandas as pd
import numpy as np
import requests
import re
import hashlib
from urllib.parse import quote_plus
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Fake News Detector 2.0",
    page_icon="📰",
    layout="wide"
)

# =====================================================
# DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #101827;
    color: #ffffff;
}
.main-title {
    text-align: center;
    color: #60A5FA;
    font-size: 42px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #CBD5E1;
    font-size: 16px;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    font-size: 23px;
    font-weight: bold;
    text-align: center;
}
.real-box {
    background: #064E3B;
    color: #A7F3D0;
}
.fake-box {
    background: #7F1D1D;
    color: #FECACA;
}
.unknown-box {
    background: #713F12;
    color: #FDE68A;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">📰 AI FAKE NEWS DETECTOR 2.0</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning + Google Fact Checking</div>',
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# TEXT CLEANING
# =====================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =====================================================
# DATASET LOADING
# =====================================================

def normalize_label(value):
    value = str(value).strip().lower()

    if value in ["fake", "false", "0", "untrue"]:
        return 0

    if value in ["real", "true", "1", "genuine"]:
        return 1

    return None


def read_news_file(file, filename):
    df = pd.read_csv(file)

    df.columns = [
        str(c).strip().lower()
        for c in df.columns
    ]

    # Existing ISOT dataset:
    # Fake.csv = FAKE
    # True.csv = REAL

    name = filename.lower()

    if "fake" in name:
        df["label"] = 0

    elif "true" in name or "real" in name:
        df["label"] = 1

    else:
        label_column = next(
            (
                c for c in ["label", "class", "target"]
                if c in df.columns
            ),
            None
        )

        if label_column is None:
            return pd.DataFrame()

        df["label"] = df[label_column].apply(
            normalize_label
        )

    if "title" not in df.columns:
        df["title"] = ""

    if "text" not in df.columns:
        possible = [
            c for c in df.columns
            if c in ["article", "content", "news", "body"]
        ]

        df["text"] = (
            df[possible[0]]
            if possible else ""
        )

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    # Do not use subject/date as model features.
    # They can create dataset shortcuts.

    df["content"] = (
        df["title"] + " " + df["text"]
    ).apply(clean_text)

    df = df[
        df["label"].isin([0, 1])
    ].copy()

    df = df[
        df["content"].str.split().str.len() >= 10
    ]

    return df[["content", "label"]]


    @st.cache_data(show_spinner=False)
def load_dataset(uploaded_data):

    from pathlib import Path
    from io import BytesIO

    frames = []

    # Load repository datasets
    base_dir = Path(__file__).resolve().parent

    for filename in ["Fake.csv", "True.csv"]:
        file_path = base_dir / filename

        if file_path.exists():
            try:
                df = pd.read_csv(file_path)
                frames.append(read_news_file(df, filename))
            except Exception as e:
                st.warning(f"Error reading {filename}: {e}")

        else:
            st.warning(f"{filename} not found in repository.")

    # Load uploaded datasets
    for filename, file_bytes in (uploaded_data or []):
        try:
            df = pd.read_csv(BytesIO(file_bytes))
            frames.append(read_news_file(df, filename))
        except Exception as e:
            st.warning(f"Could not read dataset: {filename}: {e}")

    # Check whether datasets were loaded
    if not frames:
        return pd.DataFrame(
            columns=["content", "label"]
        )

    data = pd.concat(
        frames,
        ignore_index=True
    )

    data = data.dropna(
        subset=["content", "label"]
    )

    data = data.drop_duplicates(
        subset=["content"]
    )

    data["label"] = data["label"].astype(int)

    return data.reset_index(drop=True)

    frames = []

    # Load existing repository files
from pathlib import Path

base_dir = Path(__file__).resolve().parent
st.write("DEBUG - App directory:", str(base_dir))
st.write("DEBUG - Files found:", [p.name for p in base_dir.iterdir()])
for filename in ["Fake.csv", "True.csv"]:
    file_path = base_dir / filename

    if file_path.exists():
        try:
            df = pd.read_csv(file_path)
            frames.append(read_news_file(df, filename))
        except Exception as e:
            st.warning(f"Error reading {filename}: {e}")
    else:
        st.warning(f"{filename} not found in repository.")

    # Load additional uploaded datasets
    for filename, file_bytes in uploaded_data:

        try:
            from io import BytesIO

            df = pd.read_csv(BytesIO(file_bytes))

            frames.append(
                read_news_file(df, filename)
            )

        except Exception:
            st.warning(
                f"Could not read dataset: {filename}"
            )

    if not frames:
        return pd.DataFrame(
            columns=["content", "label"]
        )

    data = pd.concat(
        frames,
        ignore_index=True
    )

    data = data.dropna(
        subset=["content", "label"]
    )

    # Remove exact duplicate articles
    data = data.drop_duplicates(
        subset=["content"]
    )

    data["label"] = data["label"].astype(int)

    return data.reset_index(drop=True)


# =====================================================
# MACHINE LEARNING TRAINING
# =====================================================

@st.cache_resource(show_spinner="Training AI model...")
def train_model(data):

    X = data["content"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.98,
                max_features=150000,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                C=2.0
            )
        )
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions,
            zero_division=0
        ),
        "confusion": confusion_matrix(
            y_test, predictions
        ),
        "report": classification_report(
            y_test,
            predictions,
            target_names=["FAKE", "REAL"],
            zero_division=0
        ),
        "test_size": len(X_test)
    }

    return model, metrics


# =====================================================
# GOOGLE FACT CHECK API
# =====================================================

def get_api_key():

    try:
        return st.secrets.get(
            "GOOGLE_FACT_CHECK_API_KEY", ""
        )
    except Exception:
        return ""


def google_fact_check(query, api_key):

    if not api_key:
        return None, "API key not configured."

    url = (
        "https://factchecktools.googleapis.com/"
        "v1alpha1/claims:search"
    )

    params = {
        "query": query[:250],
        "languageCode": "en",
        "pageSize": 10,
        "key": api_key
    }

    try:

        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        if response.status_code != 200:
            return None, (
                f"Google API error: {response.status_code}. "
                "Check your API key and API settings."
            )

        return response.json(), None

    except requests.exceptions.RequestException:
        return None, "Could not connect to Google Fact Check."


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("⚙️ Project Settings")

st.sidebar.info(
    "AI Fake News Detector 2.0"
)

st.sidebar.markdown("### Dataset")

uploaded_files = st.sidebar.file_uploader(
    "Upload more news CSV datasets",
    type=["csv"],
    accept_multiple_files=True
)

uploaded_data = []

for file in uploaded_files or []:
    uploaded_data.append(
        (file.name, file.getvalue())
    )

st.sidebar.markdown("---")

st.sidebar.markdown("### Google Fact Check")

api_key = get_api_key()

if not api_key:
    api_key = st.sidebar.text_input(
        "Google API Key",
        type="password",
        help="You can also save this key in Streamlit Secrets."
    )

st.sidebar.markdown("---")

st.sidebar.caption(
    "Educational AI project | Class 12"
)

# =====================================================
# LOAD DATA
# =====================================================

data = load_dataset(uploaded_data)

if data.empty:
    st.error(
        "No valid dataset found. "
        "Add Fake.csv and True.csv to your repository "
        "or upload labelled CSV files."
    )
    st.stop()

if data["label"].nunique() < 2:
    st.error(
        "Your dataset must contain both REAL and FAKE articles."
    )
    st.stop()

# Dataset fingerprint for cache invalidation
dataset_hash = hashlib.md5(
    pd.util.hash_pandas_object(
        data, index=True
    ).values.tobytes()
).hexdigest()

# =====================================================
# TRAIN MODEL
# =====================================================

with st.spinner("Preparing and training AI model..."):

    model, metrics = train_model(
        data
    )

st.success("AI model trained successfully!")

# =====================================================
# DASHBOARD
# =====================================================

st.subheader("📊 AI Model Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Articles",
    f"{len(data):,}"
)

c2.metric(
    "Fake Articles",
    f"{(data['label'] == 0).sum():,}"
)

c3.metric(
    "Real Articles",
    f"{(data['label'] == 1).sum():,}"
)

c4.metric(
    "Test Accuracy",
    f"{metrics['accuracy'] * 100:.2f}%"
)

with st.expander("View complete model evaluation"):

    a, b, c = st.columns(3)

    a.metric(
        "Precision",
        f"{metrics['precision'] * 100:.2f}%"
    )

    b.metric(
        "Recall",
        f"{metrics['recall'] * 100:.2f}%"
    )

    c.metric(
        "F1 Score",
        f"{metrics['f1'] * 100:.2f}%"
    )

    st.write("Confusion Matrix")

    st.dataframe(
        pd.DataFrame(
            metrics["confusion"],
            index=["Actual FAKE", "Actual REAL"],
            columns=["Predicted FAKE", "Predicted REAL"]
        )
    )

    st.text("Classification Report")
    st.code(metrics["report"])


# =====================================================
# NEWS PREDICTION
# =====================================================

st.divider()

st.markdown(
    '<div class="main-title">🔎 CHECK YOUR NEWS</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a headline and the full news article."
)

with st.form("news_form"):

    headline = st.text_input(
        "News Headline",
        placeholder="Enter news headline..."
    )

    article = st.text_area(
        "Enter News Article Here",
        height=220,
        placeholder="Paste the complete news article here..."
    )

    submitted = st.form_submit_button(
        "🚀 PREDICT NEWS",
        use_container_width=True
    )


if submitted:

    full_news = clean_text(
        headline + " " + article
    )

    if len(full_news.split()) < 5:

        st.warning(
            "Please enter a complete news headline or article."
        )

    else:

        prediction = int(
            model.predict([full_news])[0]
        )

        probabilities = model.predict_proba(
            [full_news]
        )[0]

        confidence = float(
            max(probabilities)
        )

        if prediction == 1:
            prediction_text = "REAL NEWS"
            css_class = "real-box"
        else:
            prediction_text = "FAKE NEWS"
            css_class = "fake-box"

        st.markdown(
            f'<div class="result-box {css_class}">'
            f'AI Prediction: {prediction_text}'
            f'</div>',
            unsafe_allow_html=True
        )

        st.subheader("📊 Prediction Confidence")

        st.progress(confidence)

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        if confidence < 0.60:

            st.warning(
                "The model is uncertain. "
                "Do not treat this prediction as a verified fact."
            )

        st.info(
            "This score represents the model's estimated "
            "class probability, not the probability that "
            "the article is factually true."
        )

        # Save history
        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.insert(
            0,
            {
                "Date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Headline": headline,
                "Prediction": prediction_text,
                "Confidence": round(
                    confidence * 100, 2
                )
            }
        )

        # =================================================
        # GOOGLE FACT CHECK SEARCH
        # =================================================

        st.divider()

        st.subheader(
            "🌐 GOOGLE FACT CHECK RESULTS"
        )

        # Headline usually provides a better search query
        search_query = (
            headline.strip()
            if headline.strip()
            else " ".join(article.split()[:30])
        )

        if api_key:

            with st.spinner(
                "Searching Google's published fact-checks..."
            ):

                result, error = google_fact_check(
                    search_query,
                    api_key
                )

            if error:

                st.warning(error)

            elif result:

                claims = result.get("claims", [])

                if claims:

                    st.success(
                        f"Found {len(claims)} matching fact-check result(s)."
                    )

                    for claim in claims:

                        claim_data = claim.get(
                            "claim", {}
                        )

                        st.markdown("---")

                        st.write(
                            "**Claim:**",
                            claim_data.get(
                                "text", "Not available"
                            )
                        )

                        st.write(
                            "**Claimant:**",
                            claim_data.get(
                                "claimant", "Not available"
                            )
                        )

                        reviews = claim.get(
                            "claimReview", []
                        )

                        for review in reviews:

                            publisher = review.get(
                                "publisher", {}
                            )

                            st.write(
                                "**Fact-check publisher:**",
                                publisher.get(
                                    "name", "Unknown"
                                )
                            )

                            st.write(
                                "**Rating:**",
                                review.get(
                                    "textualRating",
                                    "Not available"
                                )
                            )

                            st.write(
                                "**Review date:**",
                                review.get(
                                    "reviewDate",
                                    "Not available"
                                )
                            )

                            review_url = review.get("url")

                            if review_url:
                                st.link_button(
                                    "Read Original Fact Check",
                                    review_url
                                )

                else:

                    st.info(
                        "No matching published fact-check "
                        "was found. This does NOT mean the "
                        "news is real."
                    )

        else:

            st.warning(
                "Add your Google Fact Check API key "
                "to enable automatic fact-check results."
            )

        # Google Fact Check Explorer link
        explorer_url = (
            "https://toolbox.google.com/factcheck/explorer/search/"
            + quote_plus(search_query)
        )

        st.link_button(
            "🔍 Search Google Fact Check Explorer",
            explorer_url
        )


# =====================================================
# PREDICTION HISTORY
# =====================================================

st.divider()

st.subheader("📚 NEWS PREDICTION HISTORY")

history = st.session_state.get(
    "history", []
)

if history:

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Prediction History",
        data=history_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="news_prediction_history.csv",
        mime="text/csv"
    )

    if st.button("Clear History"):
        st.session_state.history = []
        st.rerun()

else:

    st.info(
        "Your prediction history will appear here."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Fake News Detector 2.0 | "
    "Machine Learning + Google Fact Check Tools API"
)

st.caption(
    "Educational project. AI predictions are not "
    "a substitute for independent fact-checking."
)
