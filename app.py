import streamlit as st
import numpy as np
import joblib
import sklearn
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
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
    try:
        _shap_explainer = joblib.load("shap_explainer.pkl")
    except Exception:
        _shap_explainer = None
    try:
        _txn_fraud_rates = joblib.load("txn_fraud_rates.pkl")
    except Exception:
        _txn_fraud_rates = {
            "P2P": 0.037, "P2M": 0.006,
            "Bill Payment": 0.006, "Recharge": 0.004
        }

    n_feat = _meta["n_features"] if _meta else 9
    _inp = Input(shape=(n_feat,), name="ae_input")
    x    = Dense(32, activation="relu",    name="ae_enc1")(_inp)
    x    = Dense(16, activation="relu",    name="ae_enc2")(x)
    x    = Dense(8,  activation="relu",    name="ae_enc3")(x)
    x    = Dense(16, activation="relu",    name="ae_dec1")(x)
    x    = Dense(32, activation="relu",    name="ae_dec2")(x)
    x    = Dense(n_feat, activation="linear", name="ae_dec3")(x)
    _ae  = Model(inputs=_inp, outputs=x, name="autoencoder")
    _ae.load_weights("autoencoder.weights.h5")

    return (_model, _scaler, _threshold, _ae_thresh,
            _le_txn, _le_cat, _le_device, _le_net, _le_state, _ae, _meta,
            _shap_explainer, _txn_fraud_rates)

(model, scaler, threshold, ae_threshold,
 le_txn, le_cat, le_device, le_network, le_state, autoencoder, meta,
 shap_explainer, txn_fraud_rates) = load_all()

# ─────────────────────────────────────────────────────
# PRESETS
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
# PAGE CONFIG
# ─────────────────────────────────────────────────────
st.set_page_config(page_title="UPI Fraud Detection", page_icon="💳", layout="centered")
st.title("💳 UPI Fraud Detection")
st.caption("XGBoost + Autoencoder · Scores reflect hour + amount + transaction type together")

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
    st.rerun()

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
        min_value=0.0, max_value=10000000.0,
        step=1.0, format="%.2f",
        key="amount",
        help="Enter transaction amount in INR (decimals supported e.g. 1288.50)"
    )

with pb:
    amount_dev = st.number_input(
        "📊 Amount Deviation (INR)  ◀ #1 Signal",
        min_value=-1000000.0, max_value=10000000.0,
        step=1.0, format="%.2f",
        key="amount_dev",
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
        key="txn_type",
        help="P2P = 3.7% fraud  |  P2M = 0.6%  |  Bill Payment = 0.6%  |  Recharge = 0.4%"
    )
    category = st.selectbox(
        "🏪 Merchant Category", list(le_cat.classes_),
        key="category",
        help="Education = 5.3% fraud  |  Utilities = 2.6%  |  Fuel = 1.5% (lowest)"
    )
    state = st.selectbox("📍 Sender State", list(le_state.classes_), key="state")

with m2:
    device  = st.selectbox("📱 Device Type",  list(le_device.classes_),  key="device")
    network = st.selectbox("📡 Network Type", list(le_network.classes_), key="network")
    device_change = st.selectbox(
        "📲 Device Changed?", [0, 1], key="device_change",
        format_func=lambda x: "No — same device" if x == 0 else "Yes — different device"
    )
    network_change = st.selectbox(
        "🌐 Network Changed?", [0, 1], key="network_change",
        format_func=lambda x: "No — same network" if x == 0 else "Yes — different network"
    )
    hour = st.slider(
        "🕐 Hour of Transaction (0–23)", min_value=0, max_value=23,
        key="hour",
        help="Fraud peaks at midnight (0) and 11pm (23). P2P at night = highest risk."
    )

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
    _device_change  = int(st.session_state.get("device_change", 0))
    _network_change = int(st.session_state.get("network_change", 0))

    if _amount < 0:
        st.error("❌ Amount cannot be negative.")
        st.stop()

    def safe_encode(le, value):
        return int(le.transform([value])[0]) if value in le.classes_ else 0

    category_enc    = safe_encode(le_cat, _category_str)
    _txn_fraud_rate = float(txn_fraud_rates.get(_txn_type_str, 0.02))

    # ── Derived features ──────────────────────────────────
    log_amount   = np.log1p(_amount)
    hour_sin     = np.sin(2 * np.pi * _hour / 24)
    hour_cos     = np.cos(2 * np.pi * _hour / 24)
    user_avg_est = _amount - _amount_dev
    amount_ratio = np.log1p(_amount / (user_avg_est + 1))

    is_night     = 1.0 if (_hour <= 5 or _hour == 23) else 0.0
    is_p2p       = 1.0 if _txn_type_str == "P2P" else 0.0
    is_night_p2p = is_night * is_p2p

    # ── Feature vector — matches train.py FEATURE_COLS exactly ───────────
    # [log_amount, amount_dev, hour_sin, hour_cos, amount_ratio,
    #  txn_fraud_rate, merchant_category, is_night, is_night_p2p]
    features = np.array([[
        log_amount, float(_amount_dev),
        hour_sin, hour_cos, amount_ratio,
        _txn_fraud_rate, float(category_enc),
        is_night, is_night_p2p,
    ]])

    expected_len = len(meta["feature_cols"]) if meta else features.shape[1]
    if features.shape[1] != expected_len:
        st.error(f"❌ Feature mismatch: model expects {expected_len}, got {features.shape[1]}. Re-run train.py.")
        st.stop()

    scaled       = scaler.transform(features)
    ml_prob      = float(model.predict_proba(scaled)[0][1])
    recon        = autoencoder.predict(scaled, verbose=0)
    mse          = float(np.mean(np.square(scaled - recon)))
    anomaly_flag = mse > ae_threshold

    # ── Risk Score — calibrated to produce mid-range values ──────────────
    # Problem: XGBoost with scale_pos_weight pushes probabilities to extremes
    # (near 0 or near 1). We build a multi-signal score instead:
    #
    #   base  = ml_prob (already 0–1, but extreme)
    #   We blend it with a hand-crafted sub-score based on the key signals
    #   so that borderline cases (e.g. P2P daytime + high dev) land in 30–70%
    #
    # Sub-scores (each 0–1, weighted):
    #   dev_score    : deviation relative to amount — strongest numeric signal
    #   night_score  : is_night + is_night_p2p boost
    #   ae_score     : how far above AE threshold (normalised)
    #   session_score: device/network change flags

    dev_score = float(np.clip(_amount_dev / max(_amount, 1), 0, 1))   # 0 if no dev, 1 if dev=amount

    if is_night_p2p:
        night_score = 1.0
    elif is_night:
        night_score = 0.55
    elif is_p2p:
        night_score = 0.25
    else:
        night_score = 0.05

    ae_ratio  = float(np.clip(mse / (ae_threshold + 1e-9), 0, 3)) / 3.0  # 0–1, capped at 3× threshold
    ae_score  = ae_ratio if anomaly_flag else ae_ratio * 0.3

    session_score = 0.15 * (_device_change + _network_change)  # max 0.30

    # Weighted blend: ml_prob dominates (50%) but other signals pull it toward middle
    hand_score  = (0.40 * dev_score +
                   0.35 * night_score +
                   0.15 * ae_score +
                   0.10 * session_score)

    # Final: 60% ML prob + 40% hand-crafted score → prevents all-or-nothing
    risk_score  = float(np.clip(0.60 * ml_prob + 0.40 * hand_score, 0.0, 1.0))
    risk_pct    = int(round(risk_score * 100))

    # ── Verdict ──────────────────────────────────────────
    st.subheader("🔎 Verdict")
    if ml_prob >= threshold and anomaly_flag:
        st.error(f"🚨 **FRAUD** — ML confidence: **{ml_prob:.1%}** + autoencoder anomaly confirmed")
    elif ml_prob >= threshold:
        st.error(f"🚨 **FRAUD** — ML confidence: **{ml_prob:.1%}**")
    elif anomaly_flag and ml_prob >= threshold * 0.4:
        st.warning(
            f"⚠️ **SUSPICIOUS** — Anomaly detected (MSE {mse:.4f} > {ae_threshold:.4f}) "
            f"+ ML {ml_prob:.1%}. Manual review recommended."
        )
    elif anomaly_flag:
        st.warning("⚠️ **SUSPICIOUS** — Anomaly detected. Manual review recommended.")
    elif ml_prob >= threshold * 0.6:
        st.warning(f"⚠️ **BORDERLINE** — ML fraud probability: **{ml_prob:.1%}**. Monitor this.")
    else:
        st.success(f"✅ **SAFE** — ML fraud probability: **{ml_prob:.1%}**")

    # ── Risk bar ──────────────────────────────────────────
    bar_color = "#e74c3c" if risk_pct >= 65 else "#f39c12" if risk_pct >= 35 else "#27ae60"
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

    # ── Why this verdict — SHAP values + plain-English context ───────────
    # SHAP tells us HOW MUCH each feature contributed (+/-).
    # We translate that into a human sentence for each signal.
    st.markdown("**🧠 Why this verdict:**")

    FEATURE_LABELS = {
        "log_amount":        f"Transaction amount (₹{_amount:,.0f})",
        "amount_dev":        f"Deviation from usual spend (₹{_amount_dev:+,.0f})",
        "hour_sin":          f"Hour of day — sine (hour {_hour:02d}:00)",
        "hour_cos":          f"Hour of day — cosine (hour {_hour:02d}:00)",
        "amount_ratio":      "Amount vs user average ratio",
        "txn_fraud_rate":    f"Transaction type risk ({_txn_type_str} = {_txn_fraud_rate:.1%} fraud rate)",
        "merchant_category": f"Merchant category ({_category_str})",
        "is_night":          f"Night-time flag (hour {_hour:02d}:00 → {'night' if is_night else 'daytime'})",
        "is_night_p2p":      f"Night × P2P combo ({'ACTIVE ⚠️' if is_night_p2p else 'inactive'})",
    }

    if shap_explainer is not None:
        feature_names = meta["feature_cols"] if meta else list(FEATURE_LABELS.keys())
        shap_vals     = shap_explainer.shap_values(scaled)
        sv            = shap_vals[0] if shap_vals.ndim == 2 else shap_vals[1][0]
        shap_map      = dict(zip(feature_names, sv))

        # ── Combined plain-English bullets using SHAP values ─────────────
        # Signal 1: Transaction type + Hour — evaluated together
        combo_shap = shap_map.get("is_night_p2p", 0) + shap_map.get("is_night", 0) + shap_map.get("txn_fraud_rate", 0)
        if is_night_p2p:
            emoji = "🔴" if combo_shap > 0.1 else "🟠"
            st.markdown(
                f"- {emoji} **P2P transaction at night (hour {_hour:02d}:00)** — "
                "40.7% fraud rate combination. Strongest fraud signal. "
                f"*(SHAP contribution: {combo_shap:+.3f})*"
            )
        elif is_night:
            emoji = "🟠" if combo_shap > 0 else "🟡"
            st.markdown(
                f"- {emoji} **{_txn_type_str} at night (hour {_hour:02d}:00)** — "
                f"{_txn_type_str} has {_txn_fraud_rate:.1%} base fraud rate; "
                f"night-time window adds risk. "
                f"*(SHAP contribution: {combo_shap:+.3f})*"
            )
        elif is_p2p:
            emoji = "🟡" if combo_shap > 0 else "🟢"
            st.markdown(
                f"- {emoji} **P2P at hour {_hour:02d}:00 (daytime)** — "
                "P2P has 3.7% fraud rate (6× higher than P2M/Bill Payment), "
                "but daytime P2P without high deviation is usually safe. "
                f"*(SHAP contribution: {combo_shap:+.3f})*"
            )
        else:
            st.markdown(
                f"- 🟢 **{_txn_type_str} at hour {_hour:02d}:00** — "
                f"low fraud-rate type ({_txn_fraud_rate:.1%}) and daytime hours. Safe combination. "
                f"*(SHAP contribution: {combo_shap:+.3f})*"
            )

        # Signal 2: Deviation + Amount together
        dev_shap    = shap_map.get("amount_dev", 0)
        amt_shap    = shap_map.get("log_amount", 0) + shap_map.get("amount_ratio", 0)
        combined_dev_shap = dev_shap + amt_shap
        if _amount_dev >= 10000:
            st.markdown(
                f"- 🔴 **Deviation +₹{_amount_dev:,.0f} on ₹{_amount:,.0f} transaction** — "
                "far above user's usual spend. Strongest numeric fraud indicator. "
                f"*(SHAP: deviation {dev_shap:+.3f}, amount {amt_shap:+.3f})*"
            )
        elif _amount_dev >= 2000:
            emoji = "🟠" if combined_dev_shap > 0.05 else "🟡"
            st.markdown(
                f"- {emoji} **Deviation +₹{_amount_dev:,.0f} on ₹{_amount:,.0f} transaction** — "
                "above user's average spend. "
                f"{'High-value transaction adds to risk.' if _amount >= 10000 else 'Borderline signal.'} "
                f"*(SHAP: deviation {dev_shap:+.3f}, amount {amt_shap:+.3f})*"
            )
        elif _amount_dev >= 0:
            st.markdown(
                f"- 🟢 **Deviation +₹{_amount_dev:,.0f} on ₹{_amount:,.0f} transaction** — "
                "close to user's usual average. Safe. "
                f"*(SHAP: deviation {dev_shap:+.3f})*"
            )
        else:
            st.markdown(
                f"- 🟢 **Deviation ₹{_amount_dev:,.0f} on ₹{_amount:,.0f} transaction** — "
                "spent less than usual. Very safe signal. "
                f"*(SHAP: deviation {dev_shap:+.3f})*"
            )

        # Signal 3: Category
        cat_shap = shap_map.get("merchant_category", 0)
        if _category_str == "Education":
            st.markdown(
                f"- 🟠 **{_category_str}** — highest fraud rate category (5.3%). "
                f"*(SHAP: {cat_shap:+.3f})*"
            )
        elif _category_str == "Utilities":
            st.markdown(
                f"- 🟠 **{_category_str}** — above-average fraud rate (2.6%). "
                f"*(SHAP: {cat_shap:+.3f})*"
            )
        else:
            st.markdown(
                f"- 🟢 **{_category_str}** — normal fraud rate category. "
                f"*(SHAP: {cat_shap:+.3f})*"
            )

        # Signal 4: Autoencoder
        if anomaly_flag:
            st.markdown(
                f"- 🟠 **Unusual pattern detected** — autoencoder flagged this transaction "
                f"(MSE {mse:.4f} > threshold {ae_threshold:.4f}). "
                "Behaviour differs from typical transactions."
            )
        else:
            st.markdown(
                f"- 🟢 **Normal pattern** — autoencoder confirmed typical transaction behaviour "
                f"(MSE {mse:.4f} ≤ threshold {ae_threshold:.4f})."
            )

        # ── Full SHAP bar chart ───────────────────────────────
        with st.expander("🔬 Full SHAP feature contributions", expanded=False):
            ev       = shap_explainer.expected_value
            base_val = float(ev[1] if hasattr(ev, "__len__") else ev)
            st.caption(
                f"Base (average) fraud probability: **{base_val:.3f}** → "
                f"This prediction: **{ml_prob:.3f}**. "
                "🔴 Red = pushed toward fraud · 🔵 Blue = pushed toward safe."
            )
            labels     = [FEATURE_LABELS.get(f, f) for f in feature_names]
            shap_df    = pd.DataFrame({"Feature": labels, "SHAP Value": sv})
            shap_sorted = shap_df.sort_values("SHAP Value", key=abs, ascending=True)
            colors     = ["#e74c3c" if v >= 0 else "#2980b9" for v in shap_sorted["SHAP Value"]]
            fig, ax    = plt.subplots(figsize=(7, max(3, len(feature_names) * 0.55)))
            bars       = ax.barh(shap_sorted["Feature"], shap_sorted["SHAP Value"], color=colors)
            for bar, val in zip(bars, shap_sorted["SHAP Value"]):
                x_pos = val + (0.003 if val >= 0 else -0.003)
                ax.text(x_pos, bar.get_y() + bar.get_height() / 2,
                        f"{val:+.4f}", va="center",
                        ha="left" if val >= 0 else "right", fontsize=8)
            ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_xlabel("SHAP value (contribution to fraud probability)")
            ax.set_title(f"base={base_val:.3f}  →  model output={ml_prob:.3f}")
            ax.tick_params(axis="y", labelsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    else:
        # Fallback if shap_explainer.pkl not found — plain English only
        st.info("ℹ️ SHAP explainer not loaded — run train.py to generate shap_explainer.pkl for detailed explanations.")
        if is_night_p2p:
            st.markdown(f"- 🔴 **P2P at night (hour {_hour:02d}:00)** — 40.7% fraud rate combination.")
        elif is_night:
            st.markdown(f"- 🟠 **{_txn_type_str} at night (hour {_hour:02d}:00)** — elevated risk window.")
        elif is_p2p:
            st.markdown(f"- 🟡 **P2P at hour {_hour:02d}:00 (daytime)** — 3.7% type fraud rate, safe if deviation is low.")
        else:
            st.markdown(f"- 🟢 **{_txn_type_str} at hour {_hour:02d}:00** — low-risk combination.")
        if _amount_dev >= 10000:
            st.markdown(f"- 🔴 **Deviation +₹{_amount_dev:,.0f}** — far above usual spend.")
        elif _amount_dev >= 2000:
            st.markdown(f"- 🟠 **Deviation +₹{_amount_dev:,.0f}** — above average.")
        elif _amount_dev < 0:
            st.markdown(f"- 🟢 **Deviation ₹{_amount_dev:,.0f}** — spent less than usual.")
        else:
            st.markdown(f"- 🟢 **Deviation +₹{_amount_dev:,.0f}** — near average.")
        if anomaly_flag:
            st.markdown(f"- 🟠 **Unusual pattern** — autoencoder anomaly (MSE {mse:.4f} > {ae_threshold:.4f}).")
        else:
            st.markdown(f"- 🟢 **Normal pattern** — autoencoder OK.")

    # ── Technical Details ─────────────────────────────────
    with st.expander("🧪 Technical Details"):
        t1, t2, t3 = st.columns(3)
        t1.metric("ML Fraud Probability", f"{ml_prob:.2%}")
        t2.metric("Autoencoder MSE",      f"{mse:.6f}")
        t3.metric("AE Threshold",         f"{ae_threshold:.6f}")
        st.write(
            f"**ML threshold:** {threshold:.4f}  |  "
            f"**Anomaly:** {'Yes ⚠️' if anomaly_flag else 'No ✅'}  |  "
            f"**dc/nc:** {_device_change}/{_network_change}  |  "
            f"**Risk score (calibrated):** {risk_score:.4f}"
        )
        st.write(
            f"**is_night:** {int(is_night)}  |  "
            f"**is_p2p:** {int(is_p2p)}  |  "
            f"**is_night_p2p:** {int(is_night_p2p)}  |  "
            f"**txn_fraud_rate:** {_txn_fraud_rate:.4f}"
        )
        st.write(
            f"**Score breakdown →** "
            f"dev_score={dev_score:.3f}  night_score={night_score:.2f}  "
            f"ae_score={ae_score:.3f}  session={session_score:.2f}  "
            f"hand={hand_score:.3f}  final={risk_score:.3f}"
        )
        st.write(f"**Scaled features:** {np.round(scaled[0], 3).tolist()}")
        if meta:
            st.write(
                f"**Feature cols:** {meta.get('feature_cols')}  \n"
                f"**sklearn trained:** `{meta.get('sklearn_version')}` | "
                f"**running:** `{sklearn.__version__}`"
            )