import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("models", exist_ok=True)

# Load kaggle cleaned dataset
df = pd.read_csv("data/kaggle_clean.csv")

# Use subject as domain label
df = df.dropna(subset=["subject", "clean_content"])
df = df[df["clean_content"].str.strip() != ""]

X = df["clean_content"].astype(str)
y = df["subject"].astype(str)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# TF-IDF
tfidf_domain = TfidfVectorizer(max_features=7000, ngram_range=(1,2))
X_train_vec = tfidf_domain.fit_transform(X_train)
X_test_vec = tfidf_domain.transform(X_test)

# Model
domain_model = LogisticRegression(max_iter=300)
domain_model.fit(X_train_vec, y_train)

# Evaluate
y_pred = domain_model.predict(X_test_vec)

print("✅ Domain Model Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save
joblib.dump(tfidf_domain, "models/tfidf_domain.pkl")
joblib.dump(domain_model, "models/domain_model.pkl")

print("✅ Saved domain classifier models.")
