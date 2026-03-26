import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


# ---------------- Ensure models folder exists ----------------
os.makedirs("models", exist_ok=True)

# ---------------- Load cleaned datasets ----------------
kaggle_df = pd.read_csv("data/kaggle_clean.csv")
liar_df = pd.read_csv("data/liar_binary_clean.csv")

# ✅ Fix NaN issues (important)
kaggle_df["clean_content"] = kaggle_df["clean_content"].fillna("")
liar_df["clean_statement"] = liar_df["clean_statement"].fillna("")

# ✅ Remove empty cleaned text rows (optional but improves quality)
kaggle_df = kaggle_df[kaggle_df["clean_content"].str.strip() != ""].copy()
liar_df = liar_df[liar_df["clean_statement"].str.strip() != ""].copy()


# ============================================================
#                     MODEL 1: KAGGLE
# ============================================================
print("\n================ KAGGLE MODEL TRAINING ================")

Xk = kaggle_df["clean_content"].astype(str)
yk = kaggle_df["label"]

Xk_train, Xk_test, yk_train, yk_test = train_test_split(
    Xk, yk,
    test_size=0.2,
    random_state=42,
    stratify=yk
)

tfidf_kaggle = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
Xk_train_vec = tfidf_kaggle.fit_transform(Xk_train)
Xk_test_vec = tfidf_kaggle.transform(Xk_test)

model_kaggle = LogisticRegression(max_iter=200)
model_kaggle.fit(Xk_train_vec, yk_train)

yk_pred = model_kaggle.predict(Xk_test_vec)

print("\n✅ Kaggle Model Results (Logistic Regression)")
print("Accuracy:", accuracy_score(yk_test, yk_pred))
print(classification_report(yk_test, yk_pred))


# ============================================================
#                       MODEL 2: LIAR
# ============================================================
print("\n================ LIAR MODEL TRAINING ================")

Xl = liar_df["clean_statement"].astype(str)
yl = liar_df["label_bin"]

Xl_train, Xl_test, yl_train, yl_test = train_test_split(
    Xl, yl,
    test_size=0.2,
    random_state=42,
    stratify=yl
)

tfidf_liar = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
Xl_train_vec = tfidf_liar.fit_transform(Xl_train)
Xl_test_vec = tfidf_liar.transform(Xl_test)

model_liar = MultinomialNB()
model_liar.fit(Xl_train_vec, yl_train)

yl_pred = model_liar.predict(Xl_test_vec)

print("\n✅ LIAR Model Results (Naive Bayes)")
print("Accuracy:", accuracy_score(yl_test, yl_pred))
print(classification_report(yl_test, yl_pred))


# ============================================================
#                     SAVE TRAINED MODELS
# ============================================================
joblib.dump(tfidf_kaggle, "models/tfidf_kaggle.pkl")
joblib.dump(model_kaggle, "models/model_kaggle.pkl")

joblib.dump(tfidf_liar, "models/tfidf_liar.pkl")
joblib.dump(model_liar, "models/model_liar.pkl")

print("\n✅ Models saved successfully in /models folder")
print("Saved Files:")
print(" - models/tfidf_kaggle.pkl")
print(" - models/model_kaggle.pkl")
print(" - models/tfidf_liar.pkl")
print(" - models/model_liar.pkl")
