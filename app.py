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
        radial-gradient(circle at 8% 12%, rgba(255,188,0,.13), transparent 30%),
        radial-gradient(circle at 92% 18%, rgba(218,41,28,.2), transparent 30%),
        linear-gradient(135deg,#100d0d,#211211,#100d0d);
    color: white;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"], #MainMenu, footer { display: none !important; }
.block-container { max-width: 1500px; padding-top: 1.2rem; padding-bottom: 1rem; }

/* ---------- TOP BAR ---------- */
.topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 20px;
    padding: 16px 26px; border-radius: 20px;
    background: linear-gradient(120deg,rgba(218,41,28,.28),rgba(255,188,0,.12));
    border: 1px solid rgba(255,255,255,.15);
    animation: fadeUp .8s ease;
}
.brand { display: flex; align-items: center; gap: 16px; }
.logo { font-size: 46px; animation: float 4s ease-in-out infinite; }
.eyebrow { color: var(--gold); letter-spacing: 3px; font-weight: 800; font-size: 11px; }
.brand h1 {
    font-family: 'Space Grotesk',sans-serif; font-size: 32px; line-height: 1.15;
    margin: 2px 0 0; color: white; padding: 0;
}
.brand h1 span { color: var(--gold); }
.chips { display: flex; gap: 12px; }
.chip {
    background: rgba(0,0,0,.25); border: 1px solid var(--line);
    border-radius: 14px; padding: 8px 16px; text-align: center; min-width: 96px;
}
.chip b { display: block; color: var(--gold); font-family: 'Space Grotesk',sans-serif; font-size: 21px; }
.chip span { color: var(--muted); font-size: 12px; }

/* ---------- PANELS ---------- */
.pane-title {
    font-family: 'Space Grotesk',sans-serif; font-size: 22px; font-weight: 700;
    margin: 4px 0 8px;
}
.panel {
    background: var(--card); border: 1px solid var(--line);
    border-radius: 18px; padding: 22px; animation: fadeUp .8s ease;
}
.out { min-height: 430px; }
.empty {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    text-align: center; border-style: dashed;
}
.ghost-stars { font-size: 54px; letter-spacing: 8px; color: rgba(255,255,255,.18); }
.empty p { color: var(--muted); margin-top: 10px; font-size: 16px; }

/* ---------- INPUTS ---------- */
.stTextArea textarea {
    background: rgba(255,255,255,.07) !important; color: white !important;
    border-radius: 14px !important; border: 1px solid rgba(255,255,255,.2) !important;
    font-size: 16px !important;
}
.stTextArea textarea:focus { border-color: var(--gold) !important; box-shadow: 0 0 0 1px var(--gold) !important; }
.stTextArea label { display: none; }
.stButton button, .stFormSubmitButton button {
    width: 100%;
    background: linear-gradient(90deg,var(--red),var(--red-2)) !important;
    color: white !important; border: none !important; border-radius: 12px !important;
    font-weight: 800 !important; transition: .25s ease !important;
}
.stButton button:hover, .stFormSubmitButton button:hover {
    transform: translateY(-3px); box-shadow: 0 8px 25px rgba(218,41,28,.4);
}
.sample-label { color: var(--muted); font-size: 13px; margin-bottom: 2px; }
[data-testid="stForm"] { border: none !important; padding: 0 !important; }

/* ---------- RESULT ---------- */
.out-top {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 16px 20px; border-radius: 16px; margin-bottom: 14px;
    background: linear-gradient(145deg,rgba(255,188,0,.15),rgba(218,41,28,.15));
    border: 1px solid rgba(255,188,0,.4); animation: popIn .6s ease;
}
.stars { color: var(--gold); font-size: 34px; letter-spacing: 4px; line-height: 1.1; }
.rating { font-size: 34px; font-weight: 800; color: white; line-height: 1.1; }
.badge {
    display: inline-block; padding: 8px 20px; border-radius: 999px;
    font-weight: 800; font-size: 16px; white-space: nowrap;
}
.sub { color: var(--muted); font-size: 13px; margin-top: 4px; }

/* ---------- BARS ---------- */
.bar-row { display: flex; align-items: center; gap: 12px; margin: 8px 0; }
.bar-label { width: 56px; font-size: 14px; color: #ded5d2; }
.bar-track { flex: 1; height: 14px; background: rgba(255,255,255,.09); border-radius: 99px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 99px; animation: grow 1s ease; }
.bar-value { width: 58px; text-align: right; font-size: 14px; font-weight: 700; }
.stack { display: flex; height: 16px; border-radius: 99px; overflow: hidden; margin: 8px 0 6px; }
.stack div { height: 100%; animation: grow 1s ease; }
.legend { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); }
.note { color: var(--muted); font-size: 12.5px; margin-top: 10px; }
.mini-title { font-weight: 700; font-size: 15px; margin: 0 0 4px; }

/* ---------- LOWER TABS ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
    background: var(--card); border-radius: 12px 12px 0 0;
    padding: 8px 20px; color: var(--muted); font-weight: 700;
}
.stTabs [aria-selected="true"] { color: var(--gold) !important; background: rgba(255,188,0,.1); }
.hist-row {
    display: flex; justify-content: space-between; align-items: center; gap: 14px;
    padding: 10px 14px; margin-bottom: 8px; border-radius: 12px;
    background: var(--card); border: 1px solid var(--line); font-size: 14px;
}
.hist-text { color: #ded5d2; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.footer { text-align: center; color: #9d918d; padding: 22px 0 6px; font-size: 13px; }

@keyframes fadeUp { from {opacity:0; transform:translateY(16px);} to {opacity:1; transform:translateY(0);} }
@keyframes popIn { from {opacity:0; transform:scale(.92);} to {opacity:1; transform:scale(1);} }
@keyframes float { 0%,100% {transform:translateY(0);} 50% {transform:translateY(-7px);} }
@keyframes grow { from {width: 0;} }

@media (max-width: 900px) {
    .topbar { flex-direction: column; align-items: flex-start; }
    .chips { flex-wrap: wrap; }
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


def clear_all():
    st.session_state["review_text"] = ""
    st.session_state["result"] = None


if "history" not in st.session_state:
    st.session_state["history"] = []
if "result" not in st.session_state:
    st.session_state["result"] = None

# ----------------------------------------------------------------------------
# TOP BAR (title + model metrics in one row)
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="topbar">
    <div class="brand">
        <div class="logo">🍔</div>
        <div>
            <div class="eyebrow">AI POWERED CUSTOMER EXPERIENCE ANALYSIS</div>
            <h1>McDonald's Review <span>Intelligence</span></h1>
        </div>
    </div>
    <div class="chips">
        <div class="chip"><b>69.78%</b><span>Test Accuracy</span></div>
        <div class="chip"><b>0.62</b><span>Macro F1</span></div>
        <div class="chip"><b>0.69</b><span>Weighted F1</span></div>
        <div class="chip"><b>5 ★</b><span>Rating Classes</span></div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.write("")

# ----------------------------------------------------------------------------
# MAIN ROW: write a review (left)  ->  prediction (right)
# ----------------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    st.markdown('<div class="pane-title">✍️ Write a Review</div>', unsafe_allow_html=True)

    st.markdown('<div class="sample-label">Try a sample:</div>', unsafe_allow_html=True)
    sample_cols = st.columns(len(SAMPLE_REVIEWS))
    for col, (name, text) in zip(sample_cols, SAMPLE_REVIEWS.items()):
        with col:
            st.button(name, key=f"sample_{name}", on_click=set_sample, args=(text,))

    with st.form("review_form"):
        review = st.text_area(
            "Enter your review",
            key="review_text",
            placeholder="Type your McDonald's experience here... "
                        "e.g. The food was delicious and the staff were friendly.",
            height=210,
            max_chars=3000,
        )
        b1, b2 = st.columns([3, 1])
        with b1:
            submitted = st.form_submit_button("✦ Predict Customer Rating")
        with b2:
            st.form_submit_button("↺ New", on_click=clear_all)

# ---------- run prediction ----------
if submitted:
    text = (review or "").strip()
    if not text:
        st.session_state["result"] = None
        with left:
            st.warning("Please enter a customer review.")
    else:
        with right:
            with st.spinner("BERT is analyzing your review..."):
                res = predict_rating(text)
        res["text"] = text
        st.session_state["result"] = res
        st.session_state["history"].insert(0, res)
        st.session_state["history"] = st.session_state["history"][:5]

# ---------- right side: prediction ----------
with right:
    st.markdown('<div class="pane-title">🎯 Prediction</div>', unsafe_allow_html=True)

    res = st.session_state["result"]
    if not res:
        st.markdown(
            """
<div class="panel out empty">
    <div class="ghost-stars">☆☆☆☆☆</div>
    <p>Write a review and press <b>Predict</b><br>to see the star rating here.</p>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        rating, conf, sentiment, probs = res["rating"], res["confidence"], res["sentiment"], res["probs"]
        color = SENTIMENT_COLORS[sentiment]
        stars = "★" * rating + "☆" * (5 - rating)

        neg = (probs[0] + probs[1]) * 100
        neu = probs[2] * 100
        pos = (probs[3] + probs[4]) * 100
        dist_rows = "".join(
            bar_row(f"{i + 1} ★", p * 100, STAR_COLORS[i]) for i, p in enumerate(probs)
        )

        st.markdown(
            f"""
<div class="panel out">
    <div class="out-top">
        <div>
            <div class="stars">{stars}</div>
            <div class="rating">{rating} / 5 Stars</div>
            <div class="sub">Top score: {conf * 100:.1f}%</div>
        </div>
        <span class="badge" style="background:{color}22;color:{color};border:1px solid {color}">
            {sentiment}
        </span>
    </div>
    <div class="mini-title">Score for every star level</div>
    {dist_rows}
    <div class="mini-title" style="margin-top:14px">Overall sentiment mix</div>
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
        if res["truncated"]:
            st.caption("This review is longer than 128 tokens, so the model only read the first part.")

st.write("")

# ----------------------------------------------------------------------------
# LOWER SECTION (below the fold, so it stays out of the screen recording)
# ----------------------------------------------------------------------------
tab_recent, tab_insights, tab_about = st.tabs(
    ["🕘  Recent Predictions", "📊  Model Insights", "ℹ️  About"]
)

with tab_recent:
    if not st.session_state["history"]:
        st.caption("Your last 5 predictions will appear here.")
    else:
        rows = ""
        for h in st.session_state["history"]:
            c = SENTIMENT_COLORS[h["sentiment"]]
            snippet = html.escape(h["text"][:110] + ("…" if len(h["text"]) > 110 else ""))
            rows += (
                f'<div class="hist-row"><div class="hist-text">{snippet}</div>'
                f'<div style="color:#ffbc00;font-weight:800">{"★" * h["rating"]}</div>'
                f'<div style="color:{c};font-weight:700;width:80px;text-align:right">{h["sentiment"]}</div></div>'
            )
        st.markdown(rows, unsafe_allow_html=True)
        st.button("Clear history", key="clear_history",
                  on_click=lambda: st.session_state.update(history=[], result=None))

with tab_insights:
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<div class="pane-title">Model Comparison</div>', unsafe_allow_html=True)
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
        st.markdown(
            f'<div class="panel">{rows}<p class="note">Test accuracy, 5-class rating prediction.</p></div>',
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown('<div class="pane-title">Training Data Balance</div>', unsafe_allow_html=True)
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

with tab_about:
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

st.markdown(
    """
<div class="footer">
    Built with Python · PyTorch · Hugging Face Transformers · Streamlit<br>
    McDonald's Customer Review Rating Prediction | BERT Classification
</div>
""",
    unsafe_allow_html=True,
)
