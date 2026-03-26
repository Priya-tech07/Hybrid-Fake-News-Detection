import pandas as pd

# ---------- Load Kaggle Fake & Real News Dataset ----------
fake_path = "data/Fake.csv"
true_path = "data/True.csv"

fake_df = pd.read_csv(fake_path)
true_df = pd.read_csv(true_path)

fake_df["label"] = 0   # Fake
true_df["label"] = 1   # Real

kaggle_df = pd.concat([fake_df, true_df], axis=0).reset_index(drop=True)

print("✅ Kaggle Dataset Loaded Successfully!")
print("Kaggle Shape:", kaggle_df.shape)
print("Kaggle Columns:", kaggle_df.columns.tolist())
print(kaggle_df.head())


# ---------- Load LIAR Dataset ----------
liar_train_path = "data/train.tsv"
liar_valid_path = "data/valid.tsv"
liar_test_path  = "data/test.tsv"

# LIAR dataset columns (official)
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

print("\n✅ LIAR Dataset Loaded Successfully!")
print("LIAR Shape:", liar_df.shape)
print("LIAR Columns:", liar_df.columns.tolist())
print(liar_df[["label", "statement"]].head())
