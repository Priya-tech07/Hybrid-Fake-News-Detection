import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("models", exist_ok=True)

# ============================================================
# 1) LOAD BBC DATASET
# ============================================================
def load_bbc_dataset(path):
    df = pd.read_csv(path, sep="\t", encoding="latin1")

    df.columns = [c.strip().lower() for c in df.columns]

    # dataset must contain category + text/content
    if "category" not in df.columns:
        raise ValueError(f"'category' column not found. Found: {df.columns}")

    if "text" in df.columns:
        text_col = "text"
    elif "content" in df.columns:
        text_col = "content"
    else:
        raise ValueError(f"Text/content column not found. Found: {df.columns}")

    df = df[["category", text_col]].dropna()
    df.rename(columns={text_col: "text"}, inplace=True)

    df["category"] = df["category"].astype(str).str.lower().str.strip()
    df["text"] = df["text"].astype(str)

    mapping = {
        "business": "Business/Finance",
        "politics": "Politics",
        "sport": "Sports",
        "tech": "Technology/Science",
        "entertainment": "Entertainment"
    }

    df = df[df["category"].isin(mapping.keys())].copy()
    df["global_domain"] = df["category"].map(mapping)

    df = df[["text", "global_domain"]]
    df["source"] = "BBC"
    return df



# ============================================================
# 2) LOAD AG NEWS DATASET
# ============================================================
def load_ag_news_dataset(train_path="data/ag/train.csv", test_path="data/ag/test.csv"):
    """
    AG News dataset may come with header OR without header.
    Expected columns:
    - Class Index / label
    - Title
    - Description
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # ✅ If header doesn't exist, rename columns
    if train_df.shape[1] == 3 and ("Class Index" not in train_df.columns):
        # no header version, fallback
        train_df = pd.read_csv(train_path, header=None)
        test_df = pd.read_csv(test_path, header=None)
        train_df.columns = ["label", "title", "description"]
        test_df.columns = ["label", "title", "description"]

    else:
        # header exists
        # normalize col names
        train_df.columns = [c.strip().lower() for c in train_df.columns]
        test_df.columns = [c.strip().lower() for c in test_df.columns]

        # handle common names
        if "class index" in train_df.columns:
            train_df.rename(columns={"class index": "label"}, inplace=True)
            test_df.rename(columns={"class index": "label"}, inplace=True)

        if "title" not in train_df.columns:
            # sometimes title col is "Title"
            for c in train_df.columns:
                if "title" in c:
                    train_df.rename(columns={c: "title"}, inplace=True)
                    test_df.rename(columns={c: "title"}, inplace=True)

        if "description" not in train_df.columns:
            for c in train_df.columns:
                if "description" in c:
                    train_df.rename(columns={c: "description"}, inplace=True)
                    test_df.rename(columns={c: "description"}, inplace=True)

    df = pd.concat([train_df, test_df], axis=0).reset_index(drop=True)

    # ✅ convert label safely
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df["text"] = df["title"].fillna("").astype(str) + " " + df["description"].fillna("").astype(str)

    label_map = {
        1: "World/General",
        2: "Sports",
        3: "Business/Finance",
        4: "Technology/Science"
    }

    df["global_domain"] = df["label"].map(label_map)
    df = df[["text", "global_domain"]].dropna()
    df["source"] = "AG_NEWS"
    return df


# ============================================================
# 3) LOAD HUFFPOST DATASET
# ============================================================
def load_huffpost_health_dataset(path="data/huffpost/News_Category_Dataset_v3.json", max_rows=60000):
    """
    Huffpost dataset is JSON lines (each line is a json object)
    We will keep only HEALTH-like categories.
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            records.append(json.loads(line))

    df = pd.DataFrame(records)

    # Typical columns:
    # category, headline, short_description
    df = df.dropna(subset=["category", "headline"])
    df["category"] = df["category"].astype(str).str.upper()

    health_categories = {
        "HEALTHY LIVING",
        "WELLNESS",
        "HEALTH"
    }

    df = df[df["category"].isin(health_categories)].copy()

    df["text"] = df["headline"].fillna("").astype(str) + " " + df["short_description"].fillna("").astype(str)
    df["global_domain"] = "Health/Medical"

    df = df[["text", "global_domain"]]
    df["source"] = "HUFFPOST"
    return df


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================
def train_global_domain_model():
    print("✅ Loading datasets...")

    # IMPORTANT:
    # Update BBC path based on your actual file name inside folder
    # Example:
    # data/bbc/bbc-news-data.csv  OR data/bbc/bbc-text.csv
    bbc_path_guess_1 = "data/bbc/bbc-news-data.csv"
    bbc_path_guess_2 = "data/bbc/bbc-text.csv"
    bbc_path_guess_3 = "data/bbc-news-data.csv"

    if os.path.exists(bbc_path_guess_1):
        bbc_path = bbc_path_guess_1
    elif os.path.exists(bbc_path_guess_2):
        bbc_path = bbc_path_guess_2
    elif os.path.exists(bbc_path_guess_3):
        bbc_path = bbc_path_guess_3
    else:
        # If your file is different name, edit here:
        bbc_path = input("Enter BBC dataset CSV path: ").strip()

    bbc_df = load_bbc_dataset(bbc_path)
    ag_df = load_ag_news_dataset("data/ag/train.csv", "data/ag/test.csv")
    huff_df = load_huffpost_health_dataset("data/huffpost/News_Category_Dataset_v3.json")

    print("BBC rows:", bbc_df.shape[0])
    print("AG rows:", ag_df.shape[0])
    print("Huffpost Health rows:", huff_df.shape[0])

    # Merge all
    domain_df = pd.concat([bbc_df, ag_df, huff_df], axis=0).reset_index(drop=True)

    # Cleanup
    domain_df["text"] = domain_df["text"].astype(str)
    domain_df = domain_df[domain_df["text"].str.strip() != ""].copy()

    # Balance (optional): take max 50k per class for stable training
    domain_df = domain_df.groupby("global_domain").apply(lambda x: x.sample(min(len(x), 50000), random_state=42))
    domain_df = domain_df.reset_index(drop=True)

    print("\n✅ Final Global Domain Dataset:")
    print(domain_df["global_domain"].value_counts())

    # Split
    X = domain_df["text"]
    y = domain_df["global_domain"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Vectorizer
    tfidf = TfidfVectorizer(max_features=12000, ngram_range=(1, 2))
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # Model
    clf = LogisticRegression(max_iter=400)
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)

    print("\n✅ Global Domain Model Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # Save
    joblib.dump(tfidf, "models/tfidf_global_domain.pkl")
    joblib.dump(clf, "models/global_domain_model.pkl")
    domain_df.to_csv("data/global_domain_dataset.csv", index=False)

    print("\n✅ Saved models:")
    print(" - models/tfidf_global_domain.pkl")
    print(" - models/global_domain_model.pkl")
    print("✅ Saved training dataset:")
    print(" - data/global_domain_dataset.csv")


if __name__ == "__main__":
    train_global_domain_model()
