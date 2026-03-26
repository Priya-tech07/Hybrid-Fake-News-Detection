import streamlit as st
import re
import joblib
import numpy as np
import nltk
import pandas as pd
from nltk.corpus import stopwords
import plotly.graph_objects as go

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------- Page Config -----------------
st.set_page_config(
    page_title="Hybrid Fake News Detector (High-Tech)",
    page_icon="🧠",
    layout="wide"
)

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


# ----------------- Load models -----------------
@st.cache_resource
def load_models():
    tfidf_kaggle = joblib.load("models/tfidf_kaggle.pkl")
    model_kaggle = joblib.load("models/model_kaggle.pkl")

    tfidf_liar = joblib.load("models/tfidf_liar.pkl")
    model_liar = joblib.load("models/model_liar.pkl")

    # ✅ Global domain classifier (ALL categories)
    tfidf_global_domain = joblib.load("models/tfidf_global_domain.pkl")
    global_domain_model = joblib.load("models/global_domain_model.pkl")

    return (
        tfidf_kaggle, model_kaggle,
        tfidf_liar, model_liar,
        tfidf_global_domain, global_domain_model
    )


(
    tfidf_kaggle, model_kaggle,
    tfidf_liar, model_liar,
    tfidf_global_domain, global_domain_model
) = load_models()


# ----------------- Utility -----------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def word_count(text):
    return len(str(text).split())


# ============================================================
# BASIC MODULES (Explainability + Emotion)
# ============================================================
SENSATIONAL_WORDS = [
    "shocking", "unbelievable", "secret", "breaking", "exposed",
    "must", "warning", "scam", "miracle", "truth", "hoax",
    "horrific", "explosive", "viral", "urgent", "panic", "fear"
]

def sensational_score(cleaned_text):
    words = cleaned_text.split()
    return sum(1 for w in words if w in SENSATIONAL_WORDS)

def top_keywords_from_tfidf(vectorizer, model, cleaned_text, top_n=12):
    feature_names = np.array(vectorizer.get_feature_names_out())
    vec = vectorizer.transform([cleaned_text])

    if hasattr(model, "coef_"):
        coef = model.coef_[0]
        nz = vec.nonzero()[1]
        scores = vec[0, nz].toarray()[0] * coef[nz]
        sorted_idx = nz[np.argsort(np.abs(scores))[::-1]]
        return feature_names[sorted_idx][:top_n].tolist()

    return []


# ============================================================
# ✅ GLOBAL DOMAIN CHECKER (ALL CATEGORIES)
# ============================================================
def predict_global_domain(text):
    cleaned = clean_text(text)
    X = tfidf_global_domain.transform([cleaned])
    pred = global_domain_model.predict(X)[0]
    conf = float(np.max(global_domain_model.predict_proba(X)[0]))
    return pred, round(conf * 100, 2)

def domain_consistency_check(text):
    domain, conf = predict_global_domain(text)

    gossip_style = ["omg", "you won’t believe", "secretly", "crazy", "shocking", "exposed"]
    gossip_hits = sum(1 for g in gossip_style if g in text.lower())

    if domain in ["Health/Medical", "Business/Finance", "Politics"] and gossip_hits >= 1:
        return domain, conf, "⚠️ Suspicious: Formal domain but sensational/gossip language found"

    if conf < 55:
        return domain, conf, "⚠️ Low confidence domain detection (text may be too short or unclear)"

    return domain, conf, "✅ Domain language looks consistent"


# ============================================================
# ✅ Cognitive Bias Detection Engine (word boundary fix)
# ============================================================
BIAS_PATTERNS = {
    "Fear Bias": ["danger", "threat", "kill", "dead", "terror", "panic", "fear"],
    "Confirmation Bias": ["everyone knows", "clearly", "obviously", "proven", "always true"],
    "Urgency Bias": ["urgent", "now", "immediately", "last chance", "act fast", "before it is too late"],
    "Authority Bias": ["experts say", "scientists say", "government confirms", "officials say", "doctor says"]
}

def bias_word_match(text, phrase):
    pattern = r"\b" + re.escape(phrase.lower()) + r"\b"
    return re.search(pattern, text.lower()) is not None

def detect_cognitive_bias(text):
    t = text.lower()
    bias_hits = {}
    for bias, patterns in BIAS_PATTERNS.items():
        hits = []
        for p in patterns:
            if " " in p:
                if p in t:
                    hits.append(p)
            else:
                if bias_word_match(t, p):
                    hits.append(p)

        if hits:
            bias_hits[bias] = hits
    return bias_hits


# ============================================================
# ✅ Semantic Contradiction Detector
# ============================================================
def contradiction_detector(title, body):
    if title.strip() == "" or body.strip() == "":
        return "⚠️ Provide headline + body to detect contradiction."

    title_clean = clean_text(title)
    body_clean = clean_text(body)

    title_sens = sensational_score(title_clean)
    body_sens = sensational_score(body_clean)

    negation_terms = ["no evidence", "false", "not true", "hoax", "denied"]
    neg_hit = any(n in body.lower() for n in negation_terms)

    if title_sens >= 2 and (body_sens == 0 or neg_hit):
        return "⚠️ Possible Contradiction: Headline vs body mismatch detected"

    return "✅ No strong contradiction found"


# ============================================================
# ✅ AI-generated misinformation detector (stylometry)
# ============================================================
def ai_generated_detector(raw_text):
    text = raw_text.strip()
    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if len(sentences) < 3:
        return "LOW ✅", "Short text: insufficient evidence"

    lengths = [len(s.split()) for s in sentences]
    std = np.std(lengths)

    punctuation_count = len(re.findall(r"[,:;]", text))
    repetition = text.lower().count("moreover") + text.lower().count("furthermore")

    score = 0
    if std < 3:
        score += 2
    if punctuation_count < 2:
        score += 1
    if repetition >= 2:
        score += 1

    if score >= 3:
        return "HIGH ⚠️", "AI-like stylometry detected (uniform structure / repetition)"
    elif score == 2:
        return "MEDIUM ⚠️", "Some AI-like writing cues detected"
    return "LOW ✅", "No strong AI-generated signals found"


# ============================================================
# ✅ Source Credibility Memory Graph (Prototype)
# ============================================================
SOURCE_TRUST = {
    "reuters.com": 0.95,
    "bbc.com": 0.92,
    "thehindu.com": 0.90,
    "cnn.com": 0.70,
    "unknown": 0.50
}

def extract_source(text):
    m = re.findall(r"(https?://[^\s]+)", text)
    if not m:
        return "unknown"
    url = m[0]
    domain = re.sub(r"^https?://", "", url).split("/")[0]
    return domain

def source_credibility_score(text):
    domain = extract_source(text)
    trust = SOURCE_TRUST.get(domain, 0.55)
    return domain, trust


# ============================================================
# ✅ Temporal Truth Drift Analysis (FULL IMPLEMENTATION)
# ============================================================
@st.cache_data
def load_truth_log(path="data/truth_log.csv"):
    df = pd.read_csv(path)
    df["topic"] = df["topic"].astype(str)
    df["verified_summary"] = df["verified_summary"].astype(str)
    df["verified_label"] = df["verified_label"].astype(str).str.lower()
    df["date"] = df["date"].astype(str)
    df["combined"] = df["topic"] + " " + df["verified_summary"]
    return df

def temporal_truth_drift_analysis(input_text, truth_df, top_k=3):
    corpus = truth_df["combined"].tolist() + [input_text]

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X = tfidf.fit_transform(corpus)

    sim_scores = cosine_similarity(X[-1], X[:-1])[0]
    temp = truth_df.copy()
    temp["similarity"] = sim_scores

    top_matches = temp.sort_values("similarity", ascending=False).head(top_k)

    drift_detected = False
    if top_matches.iloc[0]["similarity"] >= 0.25:
        labels = top_matches["verified_label"].tolist()
        if len(set(labels)) > 1:
            drift_detected = True

    return top_matches, drift_detected


# ============================================================
# HYBRID Fake News Prediction
# ============================================================
def hybrid_predict(full_text):
    cleaned = clean_text(full_text)

    # Kaggle
    Xk = tfidf_kaggle.transform([cleaned])
    kaggle_prob = model_kaggle.predict_proba(Xk)[0]
    kaggle_pred = int(np.argmax(kaggle_prob))

    # LIAR
    Xl = tfidf_liar.transform([cleaned])
    liar_prob = model_liar.predict_proba(Xl)[0]
    liar_pred = int(np.argmax(liar_prob))

    # Weighted Hybrid
    w_kaggle, w_liar = 0.75, 0.25
    final_prob_real = (w_kaggle * kaggle_prob[1]) + (w_liar * liar_prob[1])
    final_prob_fake = 1 - final_prob_real

    final_pred = 1 if final_prob_real >= 0.5 else 0
    confidence = max(final_prob_real, final_prob_fake)

    keywords = top_keywords_from_tfidf(tfidf_kaggle, model_kaggle, cleaned, top_n=12)

    sens = sensational_score(cleaned)
    if sens >= 4:
        emotion_level = "HIGH 🔥 (Highly Sensational)"
    elif sens >= 2:
        emotion_level = "MEDIUM ⚠️ (Moderately Sensational)"
    else:
        emotion_level = "LOW ✅ (Normal Tone)"

    return {
        "cleaned_text": cleaned,
        "final_pred": final_pred,
        "final_prob_real": final_prob_real,
        "final_prob_fake": final_prob_fake,
        "confidence": confidence,
        "keywords": keywords,
        "emotion_level": emotion_level,
        "sensational_count": sens,
        "kaggle_pred": kaggle_pred,
        "liar_pred": liar_pred
    }


# ============================================================
# STREAMLIT UI
# ============================================================
st.markdown(
    """
    <h1 style='text-align:center;'>🧠 Hybrid Fake News Detection System (High-Tech)</h1>
    <p style='text-align:center; font-size:17px;'>
    Hybrid Ensemble + Explainable AI + Cognitive Bias + Domain + Credibility + Contradictions + Temporal Drift
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

colA, colB = st.columns([2, 1])

with colA:
    st.subheader("📰 Input News Content")
    title = st.text_input("Headline (optional):", "")
    body = st.text_area("News Body / Statement:", height=220, placeholder="Paste full news article here...")

with colB:
    st.subheader("⚙️ Hybrid Settings")
    st.info(
        "✅ Kaggle Weight = 0.75\n\n"
        "✅ LIAR Weight = 0.25\n\n"
        "✅ High-Tech Modules Enabled"
    )
    analyze_btn = st.button("🚀 Analyze", use_container_width=True)


if analyze_btn:
    if body.strip() == "":
        st.warning("Please paste news body text.")
    else:
        full_text = (title + " " + body).strip()

        wc = word_count(full_text)
        if wc < 25:
            st.warning("⚠️ Text is very short. Domain/Bias/AI/Temporal drift analysis may be unreliable.")

        # MAIN HYBRID OUTPUT
        out = hybrid_predict(full_text)
        final_label = "REAL ✅" if out["final_pred"] == 1 else "FAKE ❌"
        conf_pct = round(out["confidence"] * 100, 2)

        st.divider()

        c1, c2 = st.columns([1.3, 1])

        with c1:
            st.subheader("✅ Final Hybrid Output")
            if out["final_pred"] == 1:
                st.success(final_label)
            else:
                st.error(final_label)

            st.metric("Confidence Score", f"{conf_pct}%")
            st.write(f"**Emotion & Sensationalism:** {out['emotion_level']}")
            st.write(f"**Sensational Word Count:** {out['sensational_count']}")

            st.subheader("🔍 Explainable Keyword Highlighting")
            st.write(" • " + "\n • ".join(out["keywords"]) if out["keywords"] else "No keywords extracted.")

        with c2:
            st.subheader("📊 Probability Gauge")

            real_prob = round(out["final_prob_real"] * 100, 2)
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=real_prob,
                title={'text': "REAL Probability (%)"},
                gauge={'axis': {'range': [0, 100]}}
            ))
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("🧠 Internal Model Decisions")
            st.write("Kaggle:", "REAL ✅" if out["kaggle_pred"] == 1 else "FAKE ❌")
            st.write("LIAR:", "REAL ✅" if out["liar_pred"] == 1 else "FAKE ❌")

        st.divider()

        # HIGH TECH FEATURES
        st.subheader("🚀 High-Tech Novelty Modules (Frozen Features)")

        bias_hits = detect_cognitive_bias(full_text)
        domain, domain_conf, domain_msg = domain_consistency_check(full_text)
        ai_risk, ai_reason = ai_generated_detector(full_text)
        contradiction_msg = contradiction_detector(title, body)

        domain_src, trust = source_credibility_score(full_text)

        # ✅ Temporal drift analysis
        truth_df = load_truth_log("data/truth_log.csv")
        top_matches, drift_detected = temporal_truth_drift_analysis(full_text, truth_df, top_k=3)

        hc1, hc2, hc3 = st.columns(3)

        with hc1:
            st.markdown("### 🧠 Cognitive Bias Detection Engine")
            if bias_hits:
                for b, hits in bias_hits.items():
                    st.write(f"**{b}** → {', '.join(hits)}")
            else:
                st.write("✅ No strong cognitive bias patterns detected.")

            st.markdown("### 🏷️ Global Domain Checker")
            st.write(f"Detected Domain: **{domain}**")
            st.write(f"Domain Confidence: **{domain_conf}%**")
            st.write(domain_msg)

        with hc2:
            st.markdown("### 🔄 Temporal Truth Drift Analysis (Working)")
            if drift_detected:
                st.error("⚠️ Drift Detected: Truth labels vary in past records!")
            else:
                st.success("✅ No Drift Detected: Past records consistent.")

            st.caption("Top historical matches (from truth archive):")
            st.dataframe(top_matches[["date", "topic", "verified_label", "source", "similarity"]])

            st.markdown("### 🧩 Semantic Contradiction Detector")
            st.write(contradiction_msg)

        with hc3:
            st.markdown("### 🤖 AI-Generated Misinformation Detector")
            st.write(f"Risk Level: **{ai_risk}**")
            st.caption(ai_reason)

            st.markdown("### 🔗 Source Credibility Memory Graph")
            st.write(f"Detected Source: **{domain_src}**")
            st.progress(min(max(trust, 0.0), 1.0))
            st.write(f"Trust Score: **{round(trust*100,2)}%**")

        st.divider()

        # Explanation panel
        st.subheader("📌 User-Friendly Explanation Panel")
        st.markdown(
            f"""
            ✅ **Final Prediction:** {final_label}  
            ✅ **Confidence:** {conf_pct}%  
            ✅ **Emotion/Sensational Level:** {out["emotion_level"]}  
            ✅ **Top Keywords:** {", ".join(out["keywords"][:8]) if out["keywords"] else "N/A"}  
            ✅ **Detected Domain:** {domain} ({domain_conf}%)  
            ✅ **AI-generated Risk:** {ai_risk}  
            """
        )

        with st.expander("🔎 View Cleaned Text Used by Model"):
            st.write(out["cleaned_text"])

        with st.expander("📡 Multimodal Expansion-Ready Architecture"):
            st.markdown(
                """
                ✅ The system is designed to be **multimodal-ready**.  
                Future enhancements can integrate:
                - 🖼️ Image verification (fake image/deepfake detection)
                - 🎥 Video credibility analysis
                - 📈 Social engagement anomaly detection
                - 🔗 Cross-platform misinformation propagation tracking
                """
            )

st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>Made by Harsha Priya | Hybrid High-Tech Fake News Detector 🚀</p>",
    unsafe_allow_html=True
)
