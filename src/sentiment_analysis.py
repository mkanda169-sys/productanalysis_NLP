import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Load dataset
df = pd.read_csv("data/Reviews.csv")

# Create sentiment
def get_sentiment(score):
    if score <= 2:
        return "Negative"
    elif score == 3:
        return "Neutral"
    else:
        return "Positive"

df["Sentiment"] = df["Score"].apply(get_sentiment)


# Clean text
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["Cleaned_Text"] = df["Text"].apply(clean_text)

# Keep required columns
df = df[["Cleaned_Text", "Sentiment"]]

# Remove empty reviews
df = df[df["Cleaned_Text"].str.len() > 0]

# Use 100,000 reviews
df = df.sample(n=100000, random_state=42)


# Split data
X = df["Cleaned_Text"]
y = df["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# Train model
print("Training model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("Training completed!")


# Test model
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")


# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Save model
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

# Save actual accuracy
with open("accuracy.txt", "w") as file:
    file.write(str(accuracy))

print("\nModel saved successfully!")
print("Accuracy saved successfully!")