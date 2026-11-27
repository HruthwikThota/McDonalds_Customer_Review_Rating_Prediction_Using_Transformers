import html
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ----------------------------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="McDonald's Review Intelligence",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "funny007/mcdonalds-review-rating-bert"

SENTIMENT_COLORS = {
    "Negative": "#ff5a4d",
    "Neutral": "#ffbc00",
    "Positive": "#3ddc84",
}
STAR_COLORS = ["#ff5a4d", "#ff8a4d", "#ffbc00", "#a6d94a", "#3ddc84"]

SAMPLE_REVIEWS = {
    "😍 Great visit": "The fries were hot and crispy, the staff were friendly and my order "
                      "came out in under five minutes. Really enjoyed it!",
    "😐 Average": "The food was okay. Nothing special, but nothing terrible either. "
                  "The place was a bit crowded.",
    "😡 Bad visit": "Terrible service. We waited 30 minutes, the burger was cold and "
                    "the table was dirty. Never coming back.",
}

# ----------------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

:root {
    --red: #da291c;
    --red-2: #f04427;
    --gold: #ffbc00;
    --card: rgba(255,255,255,.06);
    --line: rgba(255,255,255,.13);
    --muted: #c5b9b5;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, rgba(255,188,0,.13), transparent 30%),
        radial-gradient(circle at 90% 20%, rgba(218,41,28,.18), transparent 30%),
        linear-gradient(135deg,#100d0d,#211211,#100d0d);
    color: white;
    font-family: 'DM Sans', sans-serif;
}
.block-container { max-width: 1180px; padding-top: 2rem; }
#MainMenu, footer { visibility: hidden; }

/* ---------- HERO ---------- */
.hero {
    position: relative;
    padding: 48px;
    border-radius: 26px;
    background: linear-gradient(120deg,rgba(218,41,28,.28),rgba(255,188,0,.12));
    border: 1px solid rgba(255,255,255,.15);
    animation: fadeUp 1s ease;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute; inset: 0;
    background: linear-gradient(110deg, transparent 35%, rgba(255,255,255,.07) 50%, transparent 65%);
    background-size: 250% 100%;
    animation: shimmer 6s linear infinite;
    pointer-events: none;
}
.hero-emoji {
    position: absolute; right: 60px; top: 50%;
    font-size: clamp(80px, 12vw, 170px);
    transform: translateY(-50%);
    animation: float 4s ease-in-out infinite;
    filter: drop-shadow(0 18px 30px rgba(0,0,0,.45));
}
.eyebrow { color: var(--gold); letter-spacing: 3px; font-weight: 800; font-size: 13px; }
.hero h1 {
    font-family: 'Space Grotesk',sans-serif;
    font-size: clamp(38px,6vw,65px);
    line-height: 1.1; color: white; margin: 10px 0;
}
.hero h1 span { color: var(--gold); }
.hero p { color: #ded5d2; font-size: 17px; max-width: 600px; }

/* ---------- GENERIC ---------- */
.section-title {
    font-family: 'Space Grotesk',sans-serif;
    font-size: 25px; font-weight: 700; margin: 18px 0 12px;
}
.metric-card, .panel {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 22px;
    transition: .3s ease;
    animation: fadeUp .8s ease;
}
.metric-card:hover, .panel:hover { transform: translateY(-4px); border-color: var(--gold); }
.metric-label { color: var(--muted); font-size: 13px; }
.metric-value {
    color: var(--gold);
    font-family: 'Space Grotesk',sans-serif;
    font-size: 30px; font-weight: 700;
}
.step { display:flex; gap:14px; margin-bottom:16px; }
.step:last-child { margin-bottom:0; }
.step-num {
    min-width:38px; height:38px; border-radius:50%;
    background: linear-gradient(135deg,var(--red),var(--red-2));
    display:flex; align-items:center; justify-content:center;
    font-weight:800; font-family:'Space Grotesk',sans-serif;
}
.step h4 { margin:0; color: var(--gold); font-size:16px; }
.step p { margin:2px 0 0; color: var(--muted); font-size:14px; }

/* ---------- INPUTS ---------- */
.stTextArea textarea {
    background: rgba(255,255,255,.07) !important;
    color: white !important;
    border-radius: 13px !important;
    border: 1px solid rgba(255,255,255,.2) !important;
}
.stTextArea textarea:focus { border-color: var(--gold) !important; box-shadow: 0 0 0 1px var(--gold) !important; }
.stButton button, .stFormSubmitButton button {
    width: 100%;
    background: linear-gradient(90deg,var(--red),var(--red-2)) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 800 !important;
    transition: .25s ease !important;
}
.stButton button:hover, .stFormSubmitButton button:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(218,41,28,.4);
}
.sample-label { color: var(--muted); font-size: 13px; margin-bottom: 4px; }

/* ---------- TABS ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: var(--card); border-radius: 12px 12px 0 0;
    padding: 10px 22px; color: var(--muted); font-weight: 700;
}
.stTabs [aria-selected="true"] { color: var(--gold) !important; background: rgba(255,188,0,.1); }

/* ---------- RESULT ---------- */
.result-card {
    text-align: center; padding: 30px; border-radius: 22px;
    background: linear-gradient(145deg,rgba(255,188,0,.15),rgba(218,41,28,.15));
    border: 1px solid rgba(255,188,0,.4);
    animation: popIn .6s ease;
}
.result-kicker { color: var(--gold); letter-spacing: 2px; font-size: 13px; font-weight: 700; }
.stars { color: var(--gold); font-size: 38px; letter-spacing: 5px; }
.rating { font-size: 40px; font-weight: 800; color: white; }
.badge {
    display:inline-block; padding: 6px 18px; border-radius: 999px;
    font-weight: 800; font-size: 15px; margin-top: 8px;
}

/* ---------- BARS ---------- */
.bar-row { display:flex; align-items:center; gap:12px; margin: 9px 0; }
.bar-label { width: 74px; font-size: 14px; color: #ded5d2; }
.bar-track { flex:1; height: 14px; background: rgba(255,255,255,.09); border-radius: 99px; overflow:hidden; }
.bar-fill { height:100%; border-radius: 99px; animation: grow 1s ease; }
.bar-value { width: 58px; text-align:right; font-size: 14px; font-weight: 700; }
.stack { display:flex; height: 18px; border-radius: 99px; overflow:hidden; margin: 10px 0 6px; }
.stack div { height:100%; animation: grow 1s ease; }
.legend { display:flex; justify-content:space-between; font-size:13px; color: var(--muted); }
.review-echo {
    background: rgba(0,0,0,.25); border-left: 3px solid var(--gold);
    padding: 12px 16px; border-radius: 8px; color: #ece4e1; font-size: 15px;
}
.hist-row {
    display:flex; justify-content:space-between; align-items:center; gap:14px;
    padding: 10px 14px; margin-bottom: 8px; border-radius: 12px;
    background: var(--card); border: 1px solid var(--line); font-size: 14px;
}
.hist-text { color:#ded5d2; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.note { color: var(--muted); font-size: 13px; margin-top: 10px; }

.footer { text-align:center; color:#9d918d; padding:30px 0; font-size:13px; }

@keyframes fadeUp { from {opacity:0; transform:translateY(20px);} to {opacity:1; transform:translateY(0);} }
@keyframes popIn { from {opacity:0; transform:scale(.9);} to {opacity:1; transform:scale(1);} }
@keyframes float { 0%,100% {transform:translateY(-50%);} 50% {transform:translateY(calc(-50% - 14px));} }
@keyframes shimmer { 0% {background-position: 150% 0;} 100% {background-position: -100% 0;} }
@keyframes grow { from {width: 0;} }

@media (max-width: 760px) {
    .hero { padding: 28px; }
    .hero-emoji { display: none; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


try:
    tokenizer, model = load_model()
except Exception as error:
    st.error("Unable to load the BERT model from Hugging Face. Check the model repository and its files.")
    st.exception(error)
    st.stop()


def predict_rating(review: str) -> dict:
    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)[0].cpu().tolist()
    predicted_class = max(range(len(probs)), key=lambda i: probs[i])
    rating = predicted_class + 1

    if rating <= 2:
        sentiment = "Negative"
    elif rating == 3:
        sentiment = "Neutral"
    else:
        sentiment = "Positive"

    return {
        "rating": rating,
        "confidence": probs[predicted_class],
        "sentiment": sentiment,
        "probs": probs,
        "truncated": len(tokenizer.tokenize(review)) > 126,
    }


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------
def bar_row(label, pct, color, value=None):
    value = value if value is not None else f"{pct:.1f}%"
    return (
        f'<div class="bar-row"><div class="bar-label">{label}</div>'
        f'<div class="bar-track"><div class="bar-fill" '
        f'style="width:{max(pct, 0.5):.1f}%;background:{color}"></div></div>'
        f'<div class="bar-value">{value}</div></div>'
    )


def set_sample(text):
    st.session_state["review_text"] = text


if "history" not in st.session_state:
    st.session_state["history"] = []
if "result" not in st.session_state:
    st.session_state["result"] = None

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
    <div class="hero-emoji">🍔</div>
    <div class="eyebrow">AI POWERED CUSTOMER EXPERIENCE ANALYSIS</div>
    <h1>Every Review<br>Has a <span>Story.</span></h1>
    <p>Explore customer feedback using a fine-tuned BERT model.
       Enter a McDonald's review and receive an instant star rating prediction.</p>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# METRICS
# ----------------------------------------------------------------------------
st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)

metrics = [
    ("Test Accuracy", "69.78%"),
    ("Macro F1", "0.62"),
    ("Weighted F1", "0.69"),
    ("Rating Classes", "5 Stars"),
]
for col, (label, value) in zip(st.columns(4), metrics):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")

# ----------------------------------------------------------------------------
# TABS
# ----------------------------------------------------------------------------
tab_analyze, tab_insights, tab_about = st.tabs(
    ["🔍  Analyze a Review", "📊  Model Insights", "ℹ️  About"]
)

# ============================== ANALYZE TAB =================================
with tab_analyze:
    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.markdown('<div class="section-title">Analyze a Customer Review</div>', unsafe_allow_html=True)

        st.markdown('<div class="sample-label">Try a sample:</div>', unsafe_allow_html=True)
        sample_cols = st.columns(len(SAMPLE_REVIEWS))
        for col, (name, text) in zip(sample_cols, SAMPLE_REVIEWS.items()):
            with col:
                st.button(name, key=f"sample_{name}", on_click=set_sample, args=(text,))

        with st.form("review_form"):
            review = st.text_area(
                "Enter your review",
                key="review_text",
                placeholder="Example: The food was delicious and the staff were friendly...",
                height=170,
                max_chars=3000,
            )
            submitted = st.form_submit_button("✦ Predict Customer Rating")

    with right:
        st.markdown('<div class="section-title">How It Works</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="panel">
    <div class="step"><div class="step-num">1</div><div>
        <h4>Enter a review</h4><p>Type, paste, or pick a sample review.</p></div></div>
    <div class="step"><div class="step-num">2</div><div>
        <h4>BERT understands context</h4><p>The fine-tuned model reads the whole sentence, not just keywords.</p></div></div>
    <div class="step"><div class="step-num">3</div><div>
        <h4>View your prediction</h4><p>See the star rating, sentiment and score for every star level.</p></div></div>
</div>
""",
            unsafe_allow_html=True,
        )

    # ---------- run prediction ----------
    if submitted:
        text = (review or "").strip()
        if not text:
            st.warning("Please enter a customer review.")
        else:
            with st.spinner("BERT is analyzing your review..."):
                res = predict_rating(text)
            res["text"] = text
            st.session_state["result"] = res
            st.session_state["history"].insert(0, res)
            st.session_state["history"] = st.session_state["history"][:5]

    # ---------- show result ----------
    res = st.session_state["result"]
    if res:
        rating, conf, sentiment, probs = res["rating"], res["confidence"], res["sentiment"], res["probs"]
        color = SENTIMENT_COLORS[sentiment]
        stars = "★" * rating + "☆" * (5 - rating)

        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
        result_col, details_col = st.columns(2, gap="large")

        with result_col:
            st.markdown(
                f"""
<div class="result-card">
    <div class="result-kicker">PREDICTED CUSTOMER RATING</div>
    <div class="stars">{stars}</div>
    <div class="rating">{rating} / 5 Stars</div>
    <span class="badge" style="background:{color}22;color:{color};border:1px solid {color}">
        {sentiment} Sentiment
    </span>
    <p class="note">Top score: <b>{conf * 100:.1f}%</b></p>
</div>
""",
                unsafe_allow_html=True,
            )

        with details_col:
            neg = (probs[0] + probs[1]) * 100
            neu = probs[2] * 100
            pos = (probs[3] + probs[4]) * 100

            dist_rows = "".join(
                bar_row(f"{i + 1} ★", p * 100, STAR_COLORS[i]) for i, p in enumerate(probs)
            )
            st.markdown(
                f"""
<div class="panel">
    <h4 style="margin:0 0 6px">Score for every star level</h4>
    {dist_rows}
    <h4 style="margin:18px 0 0">Overall sentiment mix</h4>
    <div class="stack">
        <div style="width:{neg:.1f}%;background:{SENTIMENT_COLORS['Negative']}"></div>
        <div style="width:{neu:.1f}%;background:{SENTIMENT_COLORS['Neutral']}"></div>
        <div style="width:{pos:.1f}%;background:{SENTIMENT_COLORS['Positive']}"></div>
    </div>
    <div class="legend">
        <span style="color:{SENTIMENT_COLORS['Negative']}">Negative {neg:.0f}%</span>
        <span style="color:{SENTIMENT_COLORS['Neutral']}">Neutral {neu:.0f}%</span>
        <span style="color:{SENTIMENT_COLORS['Positive']}">Positive {pos:.0f}%</span>
    </div>
    <p class="note">Softmax scores, not calibrated probabilities. Neighbouring stars
    (e.g. 4 vs 5) are naturally hard to separate.</p>
</div>
""",
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("##### Your Review")
        st.markdown(
            f'<div class="review-echo">{html.escape(res["text"])}</div>',
            unsafe_allow_html=True,
        )
        if res["truncated"]:
            st.caption("This review is longer than 128 tokens, so the model only read the first part.")

    # ---------- history ----------
    if st.session_state["history"]:
        st.markdown('<div class="section-title">Recent Predictions</div>', unsafe_allow_html=True)
        rows = ""
        for h in st.session_state["history"]:
            c = SENTIMENT_COLORS[h["sentiment"]]
            snippet = html.escape(h["text"][:90] + ("…" if len(h["text"]) > 90 else ""))
            rows += (
                f'<div class="hist-row"><div class="hist-text">{snippet}</div>'
                f'<div style="color:#ffbc00;font-weight:800">{"★" * h["rating"]}</div>'
                f'<div style="color:{c};font-weight:700;width:80px;text-align:right">{h["sentiment"]}</div></div>'
            )
        st.markdown(rows, unsafe_allow_html=True)
        st.button("Clear history", key="clear_history",
                  on_click=lambda: st.session_state.update(history=[], result=None))

# ============================ INSIGHTS TAB ==================================
with tab_insights:
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="section-title">Model Comparison</div>', unsafe_allow_html=True)
        comparison = [
            ("TF-IDF + ANN", 68.40, "#8f8480"),
            ("Word2Vec + ANN", 64.83, "#8f8480"),
            ("Word2Vec + LSTM", 65.23, "#8f8480"),
            ("Tuned Word2Vec + LSTM", 65.92, "#8f8480"),
            ("BERT (this app)", 69.78, "#ffbc00"),
        ]
        rows = "".join(
            f'<div class="bar-row"><div class="bar-label" style="width:150px">{n}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{v}%;background:{c}"></div></div>'
            f'<div class="bar-value">{v:.2f}%</div></div>'
            for n, v, c in comparison
        )
        st.markdown(f'<div class="panel">{rows}<p class="note">Test accuracy, 5-class rating prediction.</p></div>',
                    unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-title">Training Data Balance</div>', unsafe_allow_html=True)
        counts = [(1, 9431), (2, 3086), (3, 4818), (4, 5787), (5, 10274)]
        total = sum(c for _, c in counts)
        rows = "".join(
            bar_row(f"{s} ★", c / total * 100, STAR_COLORS[s - 1], f"{c:,}") for s, c in counts
        )
        st.markdown(
            f'<div class="panel">{rows}<p class="note">{total:,} reviews. 1★ and 5★ dominate, '
            f'which makes the 2★ and 3★ classes harder to learn.</p></div>',
            unsafe_allow_html=True,
        )

# ============================== ABOUT TAB ===================================
with tab_about:
    st.markdown('<div class="section-title">About This Project</div>', unsafe_allow_html=True)
    st.markdown(
        """
<div class="panel">
    <p>This app predicts the star rating (1 to 5) of a McDonald's customer review using a
    <b>BERT</b> model fine-tuned on about 33,000 reviews.</p>
    <p><b>Why 5-class is hard:</b> the same sentence ("The food was good, but the service was slow")
    can reasonably earn 3, 4 or 5 stars from different customers, so the text alone cannot always
    reveal the exact rating. Predictions are usually close to the true rating even when not exact.</p>
    <p><b>Stack:</b> Python · PyTorch · Hugging Face Transformers · Streamlit</p>
</div>
""",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# FOOTER
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="footer">
    Built with Python · PyTorch · Hugging Face Transformers · Streamlit<br>
    McDonald's Customer Review Rating Prediction | BERT Classification
</div>
""",
    unsafe_allow_html=True,
)