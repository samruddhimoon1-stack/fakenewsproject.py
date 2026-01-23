import streamlit as st
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ----------------------------
# Load data
# ----------------------------
true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

true_df["label"] = "REAL"
fake_df["label"] = "FAKE"

df = pd.concat([true_df, fake_df])

# ----------------------------
# Clean text
# ----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df["title"] = df["title"].fillna("").apply(clean_text)

# ----------------------------
# Train model
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["title"], df["label"], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Fake News Detection App")

st.title("📰 Fake News Detection App")
st.write("Enter a news title to check whether it is REAL or FAKE")

news_input = st.text_input("News Title")

if st.button("Predict"):
    if news_input.strip() == "":
        st.warning("Please enter a news title")
    else:
        cleaned = clean_text(news_input)
        vec = vectorizer.transform([cleaned])
        prediction = model.predict(vec)[0]

        if prediction == "REAL":
            st.success("✅ This news looks REAL")
        else:
            st.error("🚨 This news looks FAKE")
