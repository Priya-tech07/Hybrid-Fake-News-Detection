import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_truth_log(path="data/truth_log.csv"):
    df = pd.read_csv(path)
    df["topic"] = df["topic"].astype(str)
    df["verified_summary"] = df["verified_summary"].astype(str)
    df["combined"] = df["topic"] + " " + df["verified_summary"]
    return df

def temporal_truth_drift_analysis(input_text, truth_df, top_k=3):
    """
    Finds most similar past topics and detects truth drift.
    """

    corpus = truth_df["combined"].tolist() + [input_text]

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    X = tfidf.fit_transform(corpus)

    # last vector = input text
    sim_scores = cosine_similarity(X[-1], X[:-1])[0]
    truth_df = truth_df.copy()
    truth_df["similarity"] = sim_scores

    top_matches = truth_df.sort_values("similarity", ascending=False).head(top_k)

    # Determine drift
    # If top match is strong enough similarity then compare label trends
    drift_detected = False
    contradiction_detected = False

    if top_matches.iloc[0]["similarity"] >= 0.25:  # threshold
        labels = top_matches["verified_label"].tolist()
        if len(set(labels)) > 1:
            drift_detected = True

        # contradiction: if majority says false but hybrid predicts real (handled in app)
        # Here we just flag if multiple labels exist
        if drift_detected:
            contradiction_detected = True

    return {
        "top_matches": top_matches[["date","topic","verified_label","verified_summary","source","similarity"]],
        "drift_detected": drift_detected,
        "contradiction_detected": contradiction_detected
    }
