import streamlit as st
import numpy as np
import joblib
import sklearn
from datetime import datetime
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# ─────────────────────────────────────────────────────
# LOAD ALL ARTIFACTS ONCE
# ─────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    _model     = joblib.load("model.pkl")
    _scaler    = joblib.load("scaler.pkl")
    _threshold = joblib.load("threshold.pkl")
    _le_txn    = joblib.load("le_txn.pkl")
    _le_cat    = joblib.load("le_cat.pkl")
    _le_device = joblib.load("le_device.pkl")
    _le_net    = joblib.load("le_network.pkl")
    _le_state  = joblib.load("le_state.pkl")
    try:
        _ae_thresh = joblib.load("ae_threshold.pkl")
    except Exception:
        _ae_thresh = joblib.load("threshold.pkl")
    try:
        _meta = joblib.load("feature_meta.pkl")
    except Exception:
        _meta = None

    n_feat = _meta["n_features"] if _meta else 11
    _inp = Input(shape=(n_feat,), name="ae_input")
    x    = Dense(32, activation="relu",   name="ae_enc1")(_inp)
    x    = Dense(16, activation="relu",   name="ae_enc2")(x)
    x    = Dense(8,  activation="relu",   name="ae_enc3")(x)
    x    = Dense(16, activation="relu",   name="ae_dec1")(x)
    x    = Dense(32, activation="relu",   name="ae_dec2")(x)
    x    = Dense(n_feat, activation="linear", name="ae_dec3")(x)
    _ae  = Model(inputs=_inp, outputs=x, name="autoencoder")
    _ae.load_weights("autoencoder.weights.h5")

    return (_model, _scaler, _threshold, _ae_thresh,
            _le_txn, _le_cat, _le_device, _le_net, _le_state, _ae, _meta)

(model, scaler, threshold, ae_threshold,
 le_txn, le_cat, le_device, le_network, le_state, autoencoder, meta) = load_all()

# ─────────────────────────────────────────────────────
# PRESETS — real dataset rows
# ─────────────────────────────────────────────────────
PRESETS = {
    "n1": dict(amount=988.0,   amount_dev=-327.8,  txn_type="P2M", category="Healthcare",
               device="Android", network="4G",   state="Karnataka",
               device_change=0, network_change=0, hour=12),
    "n2": dict(amount=1288.0,  amount_dev=-93.7,   txn_type="P2P", category="Grocery",
               device="Android", network="4G",   state="West Bengal",
               device_change=0, network_change=0, hour=14),
    "f1": dict(amount=14675.0, amount_dev=13370.5, txn_type="P2P", category="Shopping",
               device="Android", network="WiFi", state="Tamil Nadu",
               device_change=0, network_change=1, hour=0),
    "f2": dict(amount=10783.0, amount_dev=9538.5,  txn_type="P2P", category="Shopping",
               device="Android", network="4G",   state="Maharashtra",
               device_change=1, network_change=0, hour=23),
}

# ─────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────
DEFAULTS = dict(
    amount=500.0, amount_dev=0.0,
    txn_type="Bill Payment", category="Education",
    device="Android", network="3G", state="Andhra Pradesh",
    device_change=0, network_change=0,
    hour=datetime.now().hour, active_preset=None
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────
# PAGE
# ─────────────────────────────────────────────────────
st.set_page_config(page_title="UPI Fraud Detection", page_icon="💳", layout="centered")
st.title("💳 UPI Fraud Detection")
st.caption("XGBoost + Autoencoder · 97.3% accuracy · AUC 0.866")

if meta:
    if meta.get("sklearn_version") != sklearn.__version__:
        st.error(
            f"⚠️ **sklearn mismatch** — trained `{meta.get('sklearn_version')}` "
            f"vs running `{sklearn.__version__}`. Re-run `train.py`."
        )

# ─────────────────────────────────────────────────────
# PRESET BUTTONS
# ─────────────────────────────────────────────────────
st.markdown("##### ⚡ Load a Real Example")
st.caption("Auto-fills all fields with a real row from the dataset.")

def apply_preset(key):
    for f, v in PRESETS[key].items():
        st.session_state[f] = v
    st.session_state["active_preset"] = key

c1, c2, c3, c4 = st.columns(4)
with c1:
    if st.button("🟢 Safe #1",  use_container_width=True,
                 help="₹988, deviation −₹328, P2M, hour 12"):
        apply_preset("n1")
with c2:
    if st.button("🟢 Safe #2",  use_container_width=True,
                 help="₹1,288, deviation −₹94, P2P, hour 14"):
        apply_preset("n2")
with c3:
    if st.button("🔴 Fraud #1", use_container_width=True,
                 help="₹14,675, deviation +₹13,370, P2P, midnight"):
        apply_preset("f1")
with c4:
    if st.button("🔴 Fraud #2", use_container_width=True,
                 help="₹10,783, deviation +₹9,538, P2P, 11pm"):
        apply_preset("f2")

ap = st.session_state["active_preset"]
if ap in ("n1", "n2"):
    d = st.session_state["amount_dev"]
    st.success(f"✅ Safe sample — Amount **₹{st.session_state['amount']:,.0f}** | "
               f"Deviation **₹{d:+,.0f}** {'(less than usual)' if d < 0 else '(near average)'}. Expected: **Safe**.")
elif ap in ("f1", "f2"):
    st.error(f"🚨 Fraud sample — Amount **₹{st.session_state['amount']:,.0f}** | "
             f"Deviation **+₹{st.session_state['amount_dev']:,.0f}** (far above average). Expected: **Fraud**.")

st.divider()

# ─────────────────────────────────────────────────────
# PRIMARY SIGNALS
# ─────────────────────────────────────────────────────
st.markdown("##### 🔑 Primary Signals")
pa, pb = st.columns(2)

with pa:
    amount = st.number_input(
    "💰 Amount (INR)",
    min_value=0.0,          # allow 0 or more
    max_value=10000000.0,   # optional: increase limit
    step=0.01,              # 👈 key change (allows decimals)
    format="%.2f",          # 👈 show 2 decimal places
    value=float(st.session_state["amount"]),
    key="amount",
    help="Enter any amount (supports decimals like 123.45)"
)

with pb:
    amount_dev = st.number_input(
        "📊 Amount Deviation (INR)  ◀ #1 Signal",
        min_value=-5000.0, max_value=1000000.0, step=100.0,
        value=float(st.session_state["amount_dev"]), key="amount_dev",
        help=(
            "= This txn − user's usual average spend\n\n"
            "• Negative → less than usual → ✅ Safe\n"
            "• 0 to +₹500 → near average → ✅ Safe\n"
            "• +₹500–₹5,000 → above average → 🟡 Borderline\n"
            "• +₹10,000+ → far above usual → 🔴 Fraud\n\n"
            "E.g. avg=₹500, txn=₹15,000 → enter 14500"
        )
    )

with st.expander("🧮 Calculate deviation from user average"):
    user_avg = st.number_input("User's usual average spend (₹)", min_value=0.0,
                                value=500.0, step=50.0, key="avg_helper")
    computed_dev = st.session_state["amount"] - user_avg
    col_r = "red" if computed_dev > 5000 else "orange" if computed_dev > 500 else "green"
    st.markdown(
        f"**₹{st.session_state['amount']:,.0f} − ₹{user_avg:,.0f} = "
        f"<span style='color:{col_r};font-size:1.1em'>₹{computed_dev:+,.0f}</span>**",
        unsafe_allow_html=True
    )
    if computed_dev > 10000:   st.warning("⚠️ Very high deviation — strong fraud signal.")
    elif computed_dev > 2000:  st.info("🟡 Moderate deviation — borderline.")
    else:                      st.success("✅ Low deviation — likely safe.")

st.divider()

# ─────────────────────────────────────────────────────
# TRANSACTION METADATA
# ─────────────────────────────────────────────────────
st.markdown("##### 📝 Transaction Metadata")
m1, m2 = st.columns(2)

with m1:
    txn_type = st.selectbox(
        "🔄 Transaction Type", list(le_txn.classes_),
        index=list(le_txn.classes_).index(st.session_state["txn_type"]),
        key="txn_type",
        help="P2P = 3.7% fraud  |  P2M = 0.6%  |  Bill Payment = 0.6%  |  Recharge = 0.4%"
    )
    category = st.selectbox(
        "🏪 Merchant Category", list(le_cat.classes_),
        index=list(le_cat.classes_).index(st.session_state["category"]),
        key="category",
        help="Education = 5.3% fraud  |  Utilities = 2.6%  |  Fuel = 1.5% (lowest)"
    )
    state = st.selectbox(
        "📍 Sender State", list(le_state.classes_),
        index=list(le_state.classes_).index(st.session_state["state"]),
        key="state"
    )

with m2:
    device = st.selectbox(
        "📱 Device Type", list(le_device.classes_),
        index=list(le_device.classes_).index(st.session_state["device"]),
        key="device"
    )
    network = st.selectbox(
        "📡 Network Type", list(le_network.classes_),
        index=list(le_network.classes_).index(st.session_state["network"]),
        key="network"
    )
    device_change = st.selectbox(
        "📲 Device Changed?", [0, 1],
        index=int(st.session_state["device_change"]), key="device_change",
        format_func=lambda x: "No — same device" if x == 0 else "Yes — different device"
    )
    network_change = st.selectbox(
        "🌐 Network Changed?", [0, 1],
        index=int(st.session_state["network_change"]), key="network_change",
        format_func=lambda x: "No — same network" if x == 0 else "Yes — different network"
    )
    hour = st.slider(
        "🕐 Hour of Transaction (0–23)",
        min_value=0, max_value=23,
        value=int(st.session_state["hour"]), key="hour",
        help="Fraud peaks at midnight (0) and 11pm (23). P2P at night = highest risk combination."
    )

trust_score = 80
st.divider()

# ─────────────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────────────
if st.button("🔍 Check This Transaction", type="primary", use_container_width=True):

    _amount         = float(st.session_state["amount"])
    _amount_dev     = float(st.session_state["amount_dev"])
    _txn_type_str   = st.session_state["txn_type"]
    _category_str   = st.session_state["category"]
    _hour           = int(st.session_state["hour"])

    # Encode categoricals
    txn_type_enc = int(le_txn.transform([_txn_type_str])[0])
    category_enc = int(le_cat.transform([_category_str])[0])

    # Derived features
    log_amount   = np.log1p(_amount)
    hour_sin     = np.sin(2 * np.pi * _hour / 24)
    hour_cos     = np.cos(2 * np.pi * _hour / 24)
    user_avg_est = max(_amount - _amount_dev, 1.0)
    amount_ratio = np.log1p(_amount / user_avg_est)

    # Interaction features — match train.py exactly
    is_night     = 1.0 if _hour in list(range(0, 6)) + [23] else 0.0
    is_p2p       = 1.0 if _txn_type_str == "P2P" else 0.0
    is_night_p2p = is_night * is_p2p   # strongest feature (corr=0.49)

    # Feature order MUST match train.py FEATURE_COLS exactly:
    # [log_amount, time_diff, amount_dev, hour_sin, hour_cos, amount_ratio,
    #  transaction_type, merchant_category, is_night, is_p2p, is_night_p2p]
    features = np.array([[
        log_amount, 32070.0, float(_amount_dev),
        hour_sin, hour_cos, amount_ratio,
        float(txn_type_enc), float(category_enc),
        is_night, is_p2p, is_night_p2p
    ]])

    scaled       = scaler.transform(features)
    ml_prob      = float(model.predict_proba(scaled)[0][1])
    recon        = autoencoder.predict(scaled, verbose=0)
    mse          = float(np.mean(np.square(scaled - recon)))
    anomaly_flag = mse > ae_threshold
    risk_score   = (0.7 * ml_prob + 0.3 * float(anomaly_flag)) * (1 - trust_score / 150)
    risk_pct     = min(int(risk_score * 100), 100)

    # ── Verdict ──
    st.subheader("🔎 Verdict")
    if mse > ae_threshold * 100:
        st.error("🚨 **FRAUD — Extreme Anomaly** (autoencoder: highly abnormal pattern)")
    elif ml_prob >= threshold:
        st.error(f"🚨 **FRAUD** — ML confidence: **{ml_prob:.1%}**")
    elif mse > ae_threshold:
        st.warning("⚠️ **SUSPICIOUS** — Anomaly detected. Manual review recommended.")
    elif ml_prob > threshold * 0.5:
        st.warning(f"⚠️ **BORDERLINE** — ML fraud probability: **{ml_prob:.1%}**. Monitor this.")
    else:
        st.success(f"✅ **SAFE** — ML fraud probability: **{ml_prob:.1%}**")

    # ── Risk bar ──
    bar_color = "#e74c3c" if risk_pct > 60 else "#f39c12" if risk_pct > 25 else "#27ae60"
    st.markdown(f"""
    <div style='margin:12px 0 20px 0'>
        <div style='display:flex;justify-content:space-between;margin-bottom:5px'>
            <b>Overall Risk Score</b>
            <b style='color:{bar_color};font-size:1.1em'>{risk_pct}%</b>
        </div>
        <div style='background:#e0e0e0;border-radius:10px;height:28px;width:100%'>
            <div style='background:{bar_color};width:{max(risk_pct,2)}%;height:28px;
                        border-radius:10px;transition:width 0.4s ease'></div>
        </div>
        <div style='display:flex;justify-content:space-between;margin-top:5px'>
            <small style='color:#888'>0% — Safe</small>
            <small style='color:#888'>50% — Borderline</small>
            <small style='color:#888'>100% — Definite Fraud</small>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Why ──
    st.markdown("**🧠 Why this verdict:**")

    # Night + P2P combo — the single most powerful signal
    if is_night_p2p:
        st.markdown("- 🔴 **P2P transaction at night** — this combination has a 40.7% fraud rate (vs 2% overall). Strongest fraud signal in the model.")
    elif is_night and not is_p2p:
        st.markdown(f"- 🟠 **Night-time transaction (hour {_hour:02d}:00)** — elevated risk window")
    elif is_p2p and not is_night:
        st.markdown("- 🟡 **P2P transaction** — 3.7% fraud rate (6× higher than P2M/Bill Payment)")
    else:
        st.markdown(f"- 🟢 **{_txn_type_str} at hour {_hour:02d}:00** — low-risk combination")

    if _amount_dev >= 10000:
        st.markdown(f"- 🔴 **Deviation +₹{_amount_dev:,.0f}** — far above user's usual spend")
    elif _amount_dev >= 2000:
        st.markdown(f"- 🟠 **Deviation +₹{_amount_dev:,.0f}** — noticeably above average")
    elif _amount_dev >= 0:
        st.markdown(f"- 🟢 **Deviation +₹{_amount_dev:,.0f}** — close to user's average")
    else:
        st.markdown(f"- 🟢 **Deviation ₹{_amount_dev:,.0f}** — spent less than usual. Safe.")

    if _amount >= 10000:
        st.markdown(f"- 🟠 **Amount ₹{_amount:,.0f}** — high-risk bracket (>₹10k = 21% fraud rate)")
    elif _amount >= 1592:
        st.markdown(f"- 🟡 **Amount ₹{_amount:,.0f}** — above typical but not extreme")
    else:
        st.markdown(f"- 🟢 **Amount ₹{_amount:,.0f}** — within normal range")

    if _category_str in ["Education", "Utilities"]:
        st.markdown(f"- 🟠 **{_category_str}** — above-average fraud rate category")
    else:
        st.markdown(f"- 🟢 **{_category_str}** — normal fraud rate category")

    with st.expander("🧪 Technical Details"):
        t1, t2, t3 = st.columns(3)
        t1.metric("ML Fraud Probability", f"{ml_prob:.2%}")
        t2.metric("Autoencoder MSE",      f"{mse:.6f}")
        t3.metric("AE Threshold",         f"{ae_threshold:.6f}")
        st.write(f"**ML threshold:** {threshold:.4f}  |  "
                 f"**Anomaly:** {'Yes ⚠️' if anomaly_flag else 'No ✅'}  |  "
                 f"**Raw risk:** {risk_score:.4f}")
        st.write(f"**is_night:** {int(is_night)}  |  **is_p2p:** {int(is_p2p)}  |  "
                 f"**is_night_p2p:** {int(is_night_p2p)}")
        st.write(f"**Scaled features:** {np.round(scaled[0], 3).tolist()}")
        if meta:
            st.write(f"**sklearn trained:** `{meta.get('sklearn_version')}` | "
                     f"**running:** `{sklearn.__version__}`")