import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

# -------- Load Kaggle dataset --------
fake_path = "data/Fake.csv"
true_path = "data/True.csv"

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

fake_df["label"] = 0
true_df["label"] = 1

kaggle_df = pd.concat([fake_df, true_df], axis=0).reset_index(drop=True)

print("✅ Original Kaggle shape:", kaggle_df.shape)
print("Label counts:\n", kaggle_df["label"].value_counts())

# -------- Combine title + text --------
kaggle_df["content"] = kaggle_df["title"].fillna("") + " " + kaggle_df["text"].fillna("")

# -------- Text cleaning --------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)               # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

kaggle_df["clean_content"] = kaggle_df["content"].apply(clean_text)

print("\n✅ Sample cleaned Kaggle rows:")
print(kaggle_df[["content", "clean_content", "label"]].head())

# -------- Save cleaned dataset --------
kaggle_df.to_csv("data/kaggle_clean.csv", index=False)
print("\n✅ Saved: data/kaggle_clean.csv")
