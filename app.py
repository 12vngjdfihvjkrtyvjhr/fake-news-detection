import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰"
)

st.title("📰 AI Fake News Detection System")
st.write("Class 12 Artificial Intelligence Capstone Project")

@st.cache_resource
def train_model():
    fake = pd.read_csv("Fake.csv")
    true = pd.read_csv("True.csv")

    fake["label"] = 0
    true["label"] = 1

    data = pd.concat([fake, true], ignore_index=True)

    data["text"] = data["title"].fillna("") + " " + data["text"].fillna("")
    data = data.dropna(subset=["label"])

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(data["text"], data["label"])

    return model

try:
    model = train_model()

    st.success("AI Model is ready!")

    news = st.text_area(
        "Enter News Article Here:",
        height=200
    )

    if st.button("Predict News"):
        if news.strip():
            prediction = model.predict([news])[0]

            if prediction == 1:
                st.success("Prediction: REAL NEWS")
            else:
                st.error("Prediction: FAKE NEWS")
        else:
            st.warning("Please enter a news article.")

except FileNotFoundError:
    st.warning(
        "Please upload Fake.csv and True.csv "
        "to your GitHub repository."
    )
except Exception as e:
    st.error(f"Error: {e}")
