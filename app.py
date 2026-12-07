import csv
import string
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "train.txt"
EMOTION_COLORS = {
    "anger": "#fb7185",
    "fear": "#a78bfa",
    "joy": "#fbbf24",
    "love": "#f472b6",
    "sadness": "#60a5fa",
    "surprise": "#34d399",
}
EMOTION_ICONS = {
    "anger": "🔥",
    "fear": "🌙",
    "joy": "☀️",
    "love": "💗",
    "sadness": "🌧️",
    "surprise": "✨",
}
EXAMPLES = {
    "A bright moment": "I finally finished the project I've been working on and I feel proud of myself.",
    "A little overwhelmed": "Everything is happening at once and I don't know where to start.",
    "Missing someone": "I keep thinking about the people who made that place feel like home.",
}

st.set_page_config(
    page_title="Moodboard · Emotion Studio",
    page_icon="✳️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def clean_text(text):
    text = "".join(character for character in str(text).lower() if character.isascii())
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = "".join(character for character in text if not character.isdigit())
    return " ".join(word for word in text.split() if word not in ENGLISH_STOP_WORDS)


def read_training_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH.name}. Keep train.txt beside app.py."
        )

    texts = []
    labels = []
    with DATA_PATH.open(encoding="utf-8", newline="") as dataset:
        for row in csv.reader(dataset, delimiter=";"):
            if len(row) < 2:
                continue
            text = ";".join(row[:-1]).strip()
            label = row[-1].strip().lower()
            if text and label:
                texts.append(text)
                labels.append(label)

    if not texts:
        raise ValueError(f"No valid text/emotion rows found in {DATA_PATH.name}.")

    return pd.DataFrame({"text": texts, "emotion": labels})


@st.cache_resource(show_spinner="Tuning into the emotion dataset…")
def train_model():
    data = read_training_data()
    cleaned = data["text"].map(clean_text)
    if cleaned.str.strip().eq("").any():
        valid = cleaned.str.strip().ne("")
        data = data.loc[valid].reset_index(drop=True)
        cleaned = cleaned.loc[valid].reset_index(drop=True)

    x_train, x_test, y_train, y_test = train_test_split(
        cleaned, data["emotion"], test_size=0.20, random_state=42
    )
    vectorizer = TfidfVectorizer()
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(x_train_tfidf, y_train)
    accuracy = model.score(x_test_tfidf, y_test)
    return data, vectorizer, model, accuracy


def predict_texts(texts, vectorizer, model):
    cleaned = [clean_text(text) for text in texts]
    vectors = vectorizer.transform(cleaned)
    probabilities = model.predict_proba(vectors)
    classes = model.classes_
    predictions = []
    for text, scores in zip(texts, probabilities):
        order = scores.argsort()[::-1]
        best_index = order[0]
        predictions.append(
            {
                "Text": text,
                "Emotion": classes[best_index],
                "Confidence": float(scores[best_index]),
                "Runner-up": classes[order[1]] if len(order) > 1 else "—",
                "Runner-up score": float(scores[order[1]]) if len(order) > 1 else 0.0,
            }
        )
    return predictions


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { --ink: #e9e9f4; --muted: #898ba6; --panel: #151622; --line: #282a3a; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: radial-gradient(ellipse at 82% 0%, #27203a 0%, #11121c 42%, #101119 75%); color: var(--ink); }
    [data-testid="stSidebar"] { background: #13141f; border-right: 1px solid #252635; }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.8rem; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; letter-spacing: -0.035em; }
    .brand { color: #eeeafa; font: 800 1.2rem 'Manrope', sans-serif; letter-spacing: -.05em; }
    .brand span { color: #a78bfa; }
    .eyebrow { color: #b7a4ff; text-transform: uppercase; letter-spacing: .16em; font-weight: 700; font-size: .71rem; }
    .hero-title { font: 800 clamp(2.1rem, 5vw, 3.65rem)/1.07 'Manrope', sans-serif; letter-spacing: -.06em; margin: .55rem 0 .65rem; }
    .hero-title span { color: #b7a4ff; }
    .subtle { color: var(--muted); line-height: 1.65; }
    .surface { background: linear-gradient(145deg, rgba(28,29,44,.96), rgba(20,21,32,.96)); border: 1px solid #2b2c40; border-radius: 20px; padding: 1.25rem 1.4rem; }
    .result-emoji { font-size: 2rem; }
    .result-name { font: 800 1.8rem 'Manrope', sans-serif; text-transform: capitalize; letter-spacing: -.04em; }
    .tiny-label { color: #9294ac; font-size: .75rem; text-transform: uppercase; letter-spacing: .1em; }
    .confidence { font: 700 1.7rem 'Manrope', sans-serif; color: #d3c4ff; }
    .stButton > button { border-radius: 12px; border: 1px solid #ab91ff; color: #171322; background: linear-gradient(110deg, #c2aaff, #9e86f5); font-weight: 700; min-height: 2.85rem; transition: .2s ease; }
    .stButton > button:hover { border-color: #e0d4ff; color: #111; box-shadow: 0 0 24px #a78bfa44; transform: translateY(-1px); }
    .stTextArea textarea, .stTextInput input { background: #171824 !important; border: 1px solid #35364a !important; border-radius: 12px !important; color: #f0effa !important; }
    div[data-testid="stMetric"] { background: #191a27; border: 1px solid #2c2d40; border-radius: 15px; padding: 1rem 1.1rem; }
    div[data-testid="stMetricLabel"] { color: #999bb3; }
    div[data-testid="stMetricValue"] { font-family: 'Manrope', sans-serif; }
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom-color: #2b2c40; }
    .stTabs [data-baseweb="tab"] { border-radius: 9px 9px 0 0; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="brand">✳ <span>mood</span>board</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    page = st.radio("YOUR STUDIO", ["Analyze", "Explore the data"], label_visibility="visible")
    st.markdown("---")
    st.markdown("**A little more insight.**")
    st.caption("A text emotion classifier, trained on the included 16k-sentence dataset.")
    st.markdown("---")
    st.caption("TF–IDF · Logistic Regression · six emotion classes")

try:
    dataset, vectorizer, model, holdout_accuracy = train_model()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

if page == "Analyze":
    st.markdown('<div class="eyebrow">YOUR EMOTION STUDIO&nbsp; · &nbsp;01</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">Read between<br>the <span>feelings.</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="subtle">Drop in a thought, a message, or a moment. See which emotion comes through strongest.</p>',
        unsafe_allow_html=True,
    )
    st.write("")

    left, right = st.columns([1.13, 0.87], gap="large")
    with left:
        st.markdown('<div class="eyebrow">01 &nbsp; WRITE A THOUGHT</div>', unsafe_allow_html=True)
        example = st.selectbox("Need a starting point?", ["Write your own"] + list(EXAMPLES.keys()))
        starter_text = EXAMPLES.get(example, "")
        with st.form("analyze_form"):
            text = st.text_area(
                "Your text",
                value=starter_text,
                placeholder="Something on your mind? Start typing here…",
                height=170,
                label_visibility="collapsed",
                max_chars=5000,
            )
            analyze = st.form_submit_button("✳  Find the feeling", use_container_width=True)
        st.caption("Your text is analyzed in this app and is not saved.")

        if analyze:
            if not text.strip():
                st.warning("Add a little text first, then try again.")
            elif not clean_text(text):
                st.warning("Add a few words with letters so the model has something to read.")
            else:
                result = predict_texts([text], vectorizer, model)[0]
                st.session_state["last_result"] = result

        result = st.session_state.get("last_result")
        if result:
            emotion = result["Emotion"]
            st.markdown(
                f"""
                <div class="surface" style="margin-top:1.2rem">
                    <div class="tiny-label">THE STRONGEST SIGNAL</div>
                    <div style="display:flex;align-items:center;gap:14px;margin-top:12px">
                        <div class="result-emoji">{EMOTION_ICONS.get(emotion, "✳️")}</div>
                        <div class="result-name">{emotion}</div>
                        <div style="margin-left:auto;text-align:right">
                            <div class="tiny-label">MODEL SCORE</div>
                            <div class="confidence">{result["Confidence"]:.0%}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(result["Confidence"], text=f"Next closest: {result['Runner-up'].title()}")
            st.caption("Scores are model estimates, not clinical or objective measures of emotion.")

    with right:
        st.markdown('<div class="eyebrow">02 &nbsp; THE MODEL AT A GLANCE</div>', unsafe_allow_html=True)
        st.markdown("")
        metric_a, metric_b = st.columns(2)
        metric_a.metric("Dataset examples", f"{len(dataset):,}")
        metric_b.metric("Holdout accuracy", f"{holdout_accuracy:.1%}")
        st.markdown("")
        emotion_rows = "".join(
            f'<div style="padding:.3rem 0">{EMOTION_ICONS.get(label, "✳️")}'
            f'&nbsp; <strong>{label.title()}</strong></div>'
            for label in model.classes_
        )
        st.markdown(
            '<div class="surface"><strong>Six shades of feeling</strong>'
            '<div class="subtle" style="margin:.45rem 0 .7rem">The model learns patterns across these labels:</div>'
            f"{emotion_rows}</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### A whole conversation?")
    st.markdown(
        '<p class="subtle">Upload a CSV with a <code>text</code> column, or a plain text file with one message per line. '
        "We'll label each row and make the results downloadable.</p>",
        unsafe_allow_html=True,
    )
    upload = st.file_uploader("Upload messages", type=["csv", "txt"], key="batch_upload")
    if upload is not None:
        if upload.name.lower().endswith(".csv"):
            try:
                batch_data = pd.read_csv(upload)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
                st.error(f"Couldn't read this CSV: {error}")
                batch_data = None
            if batch_data is not None and "text" not in batch_data.columns:
                st.error("This CSV needs a column named `text`.")
            elif batch_data is not None:
                batch_texts = batch_data["text"].fillna("").astype(str).tolist()
                valid_indices = [i for i, value in enumerate(batch_texts) if clean_text(value)]
                if valid_indices:
                    batch_predictions = predict_texts(
                        [batch_texts[i] for i in valid_indices], vectorizer, model
                    )
                    st.session_state["batch_results"] = pd.DataFrame(batch_predictions)
                    skipped = len(batch_texts) - len(valid_indices)
                    if skipped:
                        st.info(f"Skipped {skipped} row(s) without usable words.")
                else:
                    st.warning("No messages with usable words found in this file.")
        else:
            try:
                batch_texts = upload.getvalue().decode("utf-8-sig").splitlines()
            except UnicodeDecodeError as error:
                st.error(f"Couldn't read this text file as UTF-8: {error}")
                batch_texts = []
            batch_texts = [value.strip() for value in batch_texts if clean_text(value)]
            if batch_texts:
                st.session_state["batch_results"] = pd.DataFrame(
                    predict_texts(batch_texts, vectorizer, model)
                )
            else:
                st.warning("No messages with usable words found in this file.")

    batch_results = st.session_state.get("batch_results")
    if batch_results is not None:
        st.dataframe(
            batch_results.style.format(
                {"Confidence": "{:.1%}", "Runner-up score": "{:.1%}"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download results as CSV",
            batch_results.to_csv(index=False).encode("utf-8"),
            file_name="moodboard-results.csv",
            mime="text/csv",
        )

else:
    st.markdown('<div class="eyebrow">YOUR EMOTION STUDIO&nbsp; · &nbsp;02</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Get to know<br>the <span>dataset.</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">A closer look at the examples behind the model. '
        "Explore the balance of labels and browse the original text.</p>",
        unsafe_allow_html=True,
    )
    counts = dataset["emotion"].value_counts().rename_axis("Emotion").reset_index(name="Examples")
    total, classes, score = st.columns(3)
    total.metric("Text examples", f"{len(dataset):,}")
    classes.metric("Emotion labels", dataset["emotion"].nunique())
    score.metric("Holdout accuracy", f"{holdout_accuracy:.1%}")

    chart_col, detail_col = st.columns([1, 1], gap="large")
    with chart_col:
        st.markdown("### Label landscape")
        chart = px.pie(
            counts,
            names="Emotion",
            values="Examples",
            hole=0.68,
            color="Emotion",
            color_discrete_map=EMOTION_COLORS,
        )
        chart.update_traces(
            textposition="outside",
            textinfo="label+percent",
            marker_line_color="#151622",
            marker_line_width=3,
        )
        chart.update_layout(
            showlegend=False,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e9e9f4",
            height=390,
        )
        st.plotly_chart(chart, width="stretch")
    with detail_col:
        st.markdown("### Browse a feeling")
        selected_emotion = st.selectbox(
            "Filter examples by emotion",
            sorted(dataset["emotion"].unique()),
            format_func=lambda label: f"{EMOTION_ICONS.get(label, '✳️')}  {label.title()}",
        )
        examples = dataset.loc[dataset["emotion"].eq(selected_emotion), "text"]
        st.caption(f"{len(examples):,} examples · showing a random sample")
        for sample in examples.sample(min(5, len(examples)), random_state=42):
            with st.container(border=True):
                st.write(sample)
    st.caption(
        "Accuracy is measured on a fixed 20% holdout split (random_state=42). "
        "It is a dataset benchmark, not a guarantee of performance on new writing."
    )
