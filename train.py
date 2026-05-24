
import pandas as pd
import numpy as np
import joblib
import sklearn
import time
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score,
                              precision_recall_curve, confusion_matrix,
                              precision_score, recall_score, f1_score)
from xgboost import XGBClassifier
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

t0 = time.time()
print(f"sklearn {sklearn.__version__}  |  Starting training...")
print("="*55)

# ─────────────────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────────────────
print("[1/8] Loading data...")
df = pd.read_csv("modified_upi_fraud_dataset.csv")
df = df.dropna(subset=["fraud_flag"])
df.fillna({"prev_device": "Unknown", "prev_network": "Unknown"}, inplace=True)
df_raw = df.copy()   # keep original strings for interaction features
print(f"      {len(df):,} rows | Fraud: {int(df['fraud_flag'].sum())} ({df['fraud_flag'].mean()*100:.2f}%)")

# ─────────────────────────────────────────────────────
# 2. ENCODE CATEGORICALS
# ─────────────────────────────────────────────────────
print("[2/8] Encoding categoricals...")
le_txn     = LabelEncoder()
le_cat     = LabelEncoder()
le_device  = LabelEncoder()
le_network = LabelEncoder()
le_state   = LabelEncoder()

df["transaction_type"]  = le_txn.fit_transform(df["transaction_type"])
df["merchant_category"] = le_cat.fit_transform(df["merchant_category"])
df["device_type"]       = le_device.fit_transform(df["device_type"])
df["network_type"]      = le_network.fit_transform(df["network_type"])
df["sender_state"]      = le_state.fit_transform(df["sender_state"])

joblib.dump(le_txn,     "le_txn.pkl")
joblib.dump(le_cat,     "le_cat.pkl")
joblib.dump(le_device,  "le_device.pkl")
joblib.dump(le_network, "le_network.pkl")
joblib.dump(le_state,   "le_state.pkl")
print(f"      txn_type : {list(le_txn.classes_)}")
print(f"      category : {list(le_cat.classes_)}")
print(f"      device   : {list(le_device.classes_)}")
print(f"      network  : {list(le_network.classes_)}")

# ─────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────
print("[3/8] Engineering features...")

# Standard transforms
df["log_amount"]   = np.log1p(df["amount_INR"])
df["hour_sin"]     = np.sin(2 * np.pi * df["hour_of_day"] / 24)
df["hour_cos"]     = np.cos(2 * np.pi * df["hour_of_day"] / 24)
df["amount_ratio"] = np.log1p(df["amount_INR"] / (df["avg_amount"] + 1))

# ── INTERACTION FEATURES ──────────────────────────────
# is_night: fraud peaks at hours 0-5 and 23
# is_night_p2p: night × P2P — fraud rate ~40% (kept as strong interaction)

df["is_night"]     = df["hour_of_day"].isin(list(range(0, 6)) + [23]).astype(float)
is_p2p_bool        = (df_raw["transaction_type"] == "P2P")   # temp, for interaction only
df["is_night_p2p"] = df["is_night"] * is_p2p_bool.astype(float)

# ── FIX: txn_fraud_rate replaces both "transaction_type" + "is_p2p" ──
# Compute actual fraud rate per transaction type from the training data.
# This gives the model a CONTINUOUS risk signal per type without dominating
# the whole prediction the way a binary is_p2p did.
txn_fraud_rates = (
    df_raw.groupby("transaction_type")["fraud_flag"].mean()
)
print(f"      Fraud rate per txn type:\n{txn_fraud_rates.to_string()}")
df["txn_fraud_rate"] = df_raw["transaction_type"].map(txn_fraud_rates).fillna(
    df["fraud_flag"].mean()
)
joblib.dump(txn_fraud_rates.to_dict(), "txn_fraud_rates.pkl")

night_p2p_fraud_rate = df[df["is_night_p2p"]==1]["fraud_flag"].mean()
print(f"      is_night_p2p fraud rate: {night_p2p_fraud_rate*100:.1f}%  (overall: {df['fraud_flag'].mean()*100:.1f}%)")

# ── FEATURE COLS (fixed) ──────────────────────────────
# REMOVED: "transaction_type"  ← was duplicate of is_p2p (same info, double weight)
# REMOVED: "is_p2p"            ← binary flag too dominant; replaced by txn_fraud_rate
# ADDED:   "txn_fraud_rate"    ← continuous fraud rate per type (P2P=3.7%, P2M=0.6%)
FEATURE_COLS = [
    "log_amount",        # log-transformed amount
    "amount_dev",        # deviation from user avg  ← numeric signal #1
    "hour_sin",          # cyclic hour
    "hour_cos",          # cyclic hour              ← numeric signal #2
    "amount_ratio",      # log(amount / user_avg)
    "txn_fraud_rate",    # FIX: continuous risk per type — no more P2P domination
    "merchant_category", # Education=5.3% fraud
    "is_night",          # hour in [0-5, 23]
    "is_night_p2p",      # night × P2P interaction
]

X = df[FEATURE_COLS].values
y = df["fraud_flag"].values
print(f"      {len(FEATURE_COLS)} features | fraud rate: {y.mean()*100:.2f}%")

# ─────────────────────────────────────────────────────
# 4. SCALE
# ─────────────────────────────────────────────────────
print("[4/8] Scaling...")
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "scaler.pkl")
joblib.dump({
    "sklearn_version": sklearn.__version__,
    "feature_cols":    FEATURE_COLS,
    "n_features":      len(FEATURE_COLS),
}, "feature_meta.pkl")
print(f"      Saved (sklearn {sklearn.__version__})")

# ─────────────────────────────────────────────────────
# 5. SPLIT
# ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────
# 6. XGBOOST MODEL
# scale_pos_weight handles 49:1 imbalance
# ─────────────────────────────────────────────────────
print("[5/8] Training XGBClassifier...")
t1 = time.time()

ratio = float((y == 0).sum()) / float((y == 1).sum())

model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    scale_pos_weight=ratio,
    random_state=42,
    eval_metric="aucpr",
    verbosity=0,
)
model.fit(X_train, y_train)
joblib.dump(model, "model.pkl")
print(f"      Done in {time.time()-t1:.0f}s")

# ─────────────────────────────────────────────────────
# 7. TUNE THRESHOLD
# ─────────────────────────────────────────────────────
print("[6/8] Tuning threshold...")
probs = model.predict_proba(X_test)[:, 1]
auc   = roc_auc_score(y_test, probs)
precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
f1s      = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_idx = int(np.argmax(f1s[:-1]))
best_threshold = float(thresholds[best_idx])
joblib.dump(best_threshold, "threshold.pkl")

y_pred = (probs >= best_threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"      AUC-ROC={auc:.4f}  |  threshold={best_threshold:.4f}")
print(f"      Precision={precisions[best_idx]:.3f}  Recall={recalls[best_idx]:.3f}  F1={f1s[best_idx]:.3f}")
print()
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))
print(f"Confusion: TP={tp}  FP={fp}  TN={tn}  FN={fn}")
print()

print("Feature importances:")
for col, imp in sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1]):
    print(f"  {col:22s}: {imp:.4f}  {'█'*int(imp*50)}")
print()

# ─────────────────────────────────────────────────────
# 7b. SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────
print("[6b/8] Computing SHAP values...")
t1 = time.time()

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

joblib.dump(explainer, "shap_explainer.pkl")

shap.summary_plot(shap_values, X_test, feature_names=FEATURE_COLS,
                  plot_type="bar", show=False)
plt.title("SHAP Feature Importance (mean |SHAP value|)", fontsize=13)
plt.tight_layout()
plt.savefig("shap_importance.png", dpi=150, bbox_inches="tight")
plt.close()

shap.summary_plot(shap_values, X_test, feature_names=FEATURE_COLS, show=False)
plt.title("SHAP Summary — feature impact direction", fontsize=13)
plt.tight_layout()
plt.savefig("shap_summary_dot.png", dpi=150, bbox_inches="tight")
plt.close()

mean_abs = np.abs(shap_values).mean(axis=0)
print("  SHAP mean |value| per feature:")
for col, val in sorted(zip(FEATURE_COLS, mean_abs), key=lambda x: -x[1]):
    print(f"    {col:22s}: {val:.5f}  {'█'*int(val*200)}")
print(f"      Done in {time.time()-t1:.0f}s | Saved shap_explainer.pkl + plots")

# ─────────────────────────────────────────────────────
# 8. AUTOENCODER
# ─────────────────────────────────────────────────────
print(f"[7/8] Training autoencoder on {(y==0).sum():,} normal transactions...")
t1 = time.time()
normal_data = X_scaled[y == 0]
n_feat = len(FEATURE_COLS)

inp = Input(shape=(n_feat,), name="ae_input")
enc = Dense(32, activation="relu",    name="ae_enc1")(inp)
enc = Dense(16, activation="relu",    name="ae_enc2")(enc)
enc = Dense(8,  activation="relu",    name="ae_enc3")(enc)
dec = Dense(16, activation="relu",    name="ae_dec1")(enc)
dec = Dense(32, activation="relu",    name="ae_dec2")(dec)
dec = Dense(n_feat, activation="linear", name="ae_dec3")(dec)
ae  = Model(inputs=inp, outputs=dec, name="autoencoder")
ae.compile(optimizer="adam", loss="mse")
ae.fit(
    normal_data, normal_data,
    epochs=20, batch_size=256,
    validation_split=0.1,
    callbacks=[EarlyStopping(monitor="val_loss", patience=3,
                             restore_best_weights=True, verbose=0)],
    verbose=0
)
ae.save_weights("autoencoder.weights.h5")
print(f"      Done in {time.time()-t1:.0f}s")

# ─────────────────────────────────────────────────────
# 9. ANOMALY THRESHOLD
# ─────────────────────────────────────────────────────
print("[8/8] Computing anomaly threshold...")
recon     = ae.predict(normal_data, verbose=0)
mse_vals  = np.mean(np.square(normal_data - recon), axis=1)
ae_thresh = float(np.percentile(mse_vals, 95))
joblib.dump(ae_thresh, "ae_threshold.pkl")
print(f"      AE threshold: {ae_thresh:.8f}")

# ─────────────────────────────────────────────────────
# SANITY CHECK — verifies fix is working
# Expected: P2P at normal hour/amount = SAFE, P2M at night+high dev = not 100% safe
# ─────────────────────────────────────────────────────
print("\n=== SANITY CHECK ===")
# txn_fraud_rate: P2P≈0.037, P2M≈0.006, BillPayment≈0.006, Recharge≈0.004
P2P_RATE = txn_fraud_rates.get("P2P",  0.037)
P2M_RATE = txn_fraud_rates.get("P2M",  0.006)
BILL_RATE = txn_fraud_rates.get("Bill Payment", 0.006)

def make(amount, dev, hour, fraud_rate, cat_enc):
    avg  = max(amount - dev, 1)
    is_n = 1.0 if (hour <= 5 or hour == 23) else 0.0
    # is_night_p2p fires only when it's P2P (fraud_rate ≈ P2P_RATE) AND night
    is_p = 1.0 if abs(fraud_rate - P2P_RATE) < 0.005 else 0.0
    return [np.log1p(amount), dev,
            np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
            np.log1p(amount/avg), fraud_rate, cat_enc,
            is_n, is_n * is_p]

cases = [
    # ── These must score LOW (safe) ────────────────────────────────────────
    ("✅ EXPECT SAFE  | P2P  day   normal-amt  dev=-328", make(988,    -327.8, 12, P2P_RATE,  5)),
    ("✅ EXPECT SAFE  | P2P  day   normal-amt  dev=-94",  make(1288,   -93.7,  14, P2P_RATE,  4)),
    ("✅ EXPECT SAFE  | P2M  day   normal-amt  dev=-200", make(800,    -200.0, 10, P2M_RATE,  5)),
    # ── These must score HIGH (fraud) ──────────────────────────────────────
    ("🚨 EXPECT FRAUD | P2P  night huge-dev",             make(14675, 13370.5,  0, P2P_RATE,  7)),
    ("🚨 EXPECT FRAUD | P2P  night huge-dev",             make(10783,  9538.5, 23, P2P_RATE,  7)),
    # ── Key test: P2M at night with high deviation must NOT be 10% ─────────
    ("⚠️  EXPECT MED  | P2M  night huge-dev",             make(12000, 10000.0,  2, P2M_RATE,  7)),
    # ── P2P at daytime with HIGH deviation must flag ────────────────────────
    ("🚨 EXPECT FRAUD | P2P  day   huge-dev",             make(15000, 14000.0, 14, P2P_RATE,  7)),
    # ── Bill Payment at night with huge dev ────────────────────────────────
    ("⚠️  EXPECT MED  | Bill night huge-dev",             make(9000,   8000.0,  1, BILL_RATE, 7)),
]

print(f"  {'Label':<52} {'prob':>6}  verdict")
print(f"  {'-'*52} {'------'}  -------")
for label, feat in cases:
    sc   = scaler.transform([feat])
    prob = model.predict_proba(sc)[0][1]
    flag = "🚨 FRAUD" if prob >= best_threshold else ("⚠️  BORDER" if prob > best_threshold*0.5 else "✅ SAFE")
    print(f"  {label:<52} {prob:.3f}  {flag}")

print(f"\n✅ Done in {(time.time()-t0)/60:.1f} min")
print(f"Files: model.pkl  scaler.pkl  threshold.pkl  ae_threshold.pkl")
print(f"       feature_meta.pkl  autoencoder.weights.h5  txn_fraud_rates.pkl")
print(f"       le_txn.pkl  le_cat.pkl  le_device.pkl  le_network.pkl  le_state.pkl")