# ============================================
# Step 1: Import libraries
# ============================================
import pandas as pd
import re
import requests
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ============================================
# Step 2: Load CSVs
# ============================================
true_df = pd.read_csv("True.csv")   # Real news
fake_df = pd.read_csv("Fake.csv")   # Fake news


# ============================================
# Step 3: Assign labels
# ============================================
true_df = true_df.assign(label="REAL")
fake_df = fake_df.assign(label="FAKE")


# ============================================
# Step 4: Combine both into one DataFrame
# ============================================
df = pd.concat([true_df, fake_df], ignore_index=True)


# ============================================
# Step 5: Clean text function
# ============================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip() or "emptytext"


# Use titles instead of full text
df["title"] = df["title"].fillna("").apply(clean_text)


# ============================================
# Step 6: Save merged dataset
# ============================================
df.to_csv("merged_titles.csv", index=False)
print("📁 Merged dataset saved as 'merged_titles.csv' using titles only.")


# ============================================
# Step 7: Train-test split
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    df["title"], df["label"], test_size=0.2, random_state=42
)


# ============================================
# Step 8: TF-IDF Vectorization
# ============================================
tfidf_vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = tfidf_vectorizer.fit_transform(X_train)
X_test_vec = tfidf_vectorizer.transform(X_test)


# ============================================
# Step 9: Train model
# ============================================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)


# ============================================
# Step 10: Evaluate model
# ============================================
y_pred = model.predict(X_test_vec)
print("\n✅ Model training complete!")
print("🎯 Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")


# ============================================
# Step 11: Basic prediction (model only)
# ============================================
def predict_title(title):
    cleaned = clean_text(title)
    vec = tfidf_vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]

    print("\n📰 Input Title:", title)
    print("🤖 Predicted Label:", "✅ REAL" if prediction == "REAL" else "🚨 FAKE")


# ============================================
# Step 12: Prediction + Fact Checking
# ============================================

FACTCHECK_API = "AIzaSyC0kV_RNwYEvUV0cDvWS1tLoxkOY97V4B0"
NEWS_API_KEY = "f540c10b05e4450e93ca7108c91cc074"

def predict_and_fact_check(news):
    # Step A: Model prediction
    cleaned = clean_text(news)
    vec = tfidf_vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]

    print("\n📰 Input News:", news)
    print("🤖 Predicted by Model:", "REAL" if prediction == "REAL" else "FAKE")

    # Step B: Google Fact Check
    fc_url = f"https://factchecktools.googleapis.com/v1alpha1/claims:search?query={news}&key={FACTCHECK_API}"
    response = requests.get(fc_url).json()

    if "claims" in response:
        print("\n✅ Google Fact-Check Results Found:")
        for c in response["claims"]:
            print("Claim:", c.get("text", "N/A"))
            if "claimReview" in c:
                print("Rating:", c["claimReview"][0].get("textualRating", "N/A"))
                print("Source:", c["claimReview"][0]["publisher"].get("name", "N/A"))
        return

    # Step C: NewsAPI fallback
    print("\n⚠️ No direct fact-check found. Searching NewsAPI...")
    news_url = (
    f"https://newsapi.org/v2/everything?"
    f"q={news}&from=2025-11-23&sortBy=publishedAt&apiKey={NEWS_API_KEY}"
)
    articles = requests.get(news_url).json().get("articles", [])

    if articles:
        print("\n📰 Related News Articles Found:")
        for a in articles[:5]:
            print("Title:", a["title"])
            print("Source:", a["source"]["name"])
            print("URL:", a["url"])
    else:
        print("\n❌ No related articles found on NewsAPI.")


# ============================================
# Step 13: Example predictions
# ============================================
print("\n=========== MODEL PREDICTIONS ===========")
n = input("Enter a news to predict")
predict_title(n)
# predict_title("The Indian government announced a new education policy for rural schools.")

# predict_title("You won’t believe what this celebrity did!")

print("\n=========== FACT CHECK TEST ===========")
# predict_and_fact_check("christian bale is an actor")
predict_and_fact_check(n)


input("\nPress Enter to exit...")