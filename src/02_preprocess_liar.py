import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")

# -------- Load LIAR dataset --------
liar_train_path = "data/train.tsv"
liar_valid_path = "data/valid.tsv"
liar_test_path  = "data/test.tsv"

liar_columns = [
    "id", "label", "statement", "subject", "speaker", "job_title",
    "state_info", "party_affiliation",
    "barely_true_counts", "false_counts", "half_true_counts",
    "mostly_true_counts", "pants_on_fire_counts",
    "context"
]

liar_train = pd.read_csv(liar_train_path, sep="\t", header=None, names=liar_columns)
liar_valid = pd.read_csv(liar_valid_path, sep="\t", header=None, names=liar_columns)
liar_test = pd.read_csv(liar_test_path, sep="\t", header=None, names=liar_columns)

liar_df = pd.concat([liar_train, liar_valid, liar_test], axis=0).reset_index(drop=True)

print("✅ Original LIAR shape:", liar_df.shape)
print("Original LIAR labels:\n", liar_df["label"].value_counts())


# -------- Map labels to binary --------
label_map = {
    "true": 1,
    "mostly-true": 1,
    "false": 0,
    "pants-fire": 0
}

liar_df = liar_df[liar_df["label"].isin(label_map.keys())].copy()
liar_df["label_bin"] = liar_df["label"].map(label_map)

print("\n✅ After filtering (keeping strong labels only):", liar_df.shape)
print("Binary label counts:\n", liar_df["label_bin"].value_counts())


# -------- Text cleaning function --------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)            # remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)                 # keep only letters
    text = re.sub(r"\s+", " ", text).strip()              # remove extra spaces
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

liar_df["clean_statement"] = liar_df["statement"].apply(clean_text)

print("\n✅ Sample cleaned statements:")
print(liar_df[["statement", "clean_statement", "label", "label_bin"]].head())


# -------- Save cleaned LIAR dataset --------
liar_df.to_csv("data/liar_binary_clean.csv", index=False)
print("\n✅ Saved: data/liar_binary_clean.csv")
