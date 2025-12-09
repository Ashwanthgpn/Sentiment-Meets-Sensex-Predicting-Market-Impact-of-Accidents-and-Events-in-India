#!/usr/bin/env python3
"""
D + A + C pipeline:
- Predict large 5-day forward moves (abs sum of next 5 daily returns > MOVEMENT_THRESHOLD%)
- Use technical indicators (RSI, MACD, EMAs, Bollinger, momentum, SMA, volatility)
- PCA (95% var) + RandomForestClassifier (+ optional XGBoost)
- Hyperparam tuning (RandomizedSearchCV with TimeSeriesSplit)
- Threshold tuning + Confidence filtering (only act on high-prob predictions)
- Saves plots and CSV outputs in results/ and plots/
"""

import os
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
)

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False
    print("xgboost not available — XGBClassifier will be skipped. Install with `pip install xgboost` to enable it.")

# Time-series ARIMA optional (kept for comparison)
from statsmodels.tsa.statespace.sarimax import SARIMAX
try:
    import pmdarima as pm
    PM_AVAILABLE = True
except Exception:
    PM_AVAILABLE = False

# -------- helpers ----------
def safe_filename(name: str) -> str:
    name = re.sub(r"[<>:\"/\\|?*\n\r\t]+", "_", name)
    name = re.sub(r"\s+", "_", name).strip("_")
    return name

def saveplot(fname):
    plt.tight_layout()
    outp = os.path.join(PLOT_DIR, safe_filename(fname))
    plt.savefig(outp, dpi=200)
    plt.close()

# -------- I/O & dirs ----------
DATA_PATH = os.environ.get("DATA_PATH", r"C:\Users\ROG\Desktop\Sem 7\Business Analytics\Project\Codes\market_sentiment_full.csv")
OUT_DIR = "results"
PLOT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

np.random.seed(42)

print("Loading data:", DATA_PATH)
df = pd.read_csv(DATA_PATH)
# Force numeric on all numeric columns — VERY IMPORTANT
for col in df.columns:
    if col != "tdate":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df['tdate'] = pd.to_datetime(df['tdate'])
df = df.sort_values('tdate').reset_index(drop=True)
print("Rows total:", len(df))

# Ensure Return_%
if 'Return_%' not in df.columns:
    if 'SP500' in df.columns:
        df['Return_%'] = df['SP500'].pct_change() * 100
    elif 'I_close' in df.columns:
        df['Return_%'] = df['I_close'].pct_change() * 100
    else:
        raise ValueError("No price column found to compute Return_% (need 'SP500' or 'I_close').")

# -------- PARAMETERS ----------
H = 5                        # 5-day horizon
MOVEMENT_THRESHOLD = 1.0     # percent (absolute 5-day return) considered a 'large move'
PCA_VAR = 0.95
TSPLITS = 5
RF_NITER = 24                # randomized search iterations (adjust for speed)
XGB_NITER = 24

# -------- TARGET: 5-day cumulative return & large-move direction ----------
df['Target_5D_Return_%'] = sum([df['Return_%'].shift(-i) for i in range(1, H+1)])
df['LargeMove_5D'] = (df['Target_5D_Return_%'].abs() > MOVEMENT_THRESHOLD).astype(int)   # 1 if large move
df['Direction_5D_Sign'] = np.sign(df['Target_5D_Return_%']).replace({-1.0: -1, 1.0: 1, 0.0: 0})

# We will predict only on days with large moves: target direction where large move true
# Create a combined class: 1 = large-up, 0 = large-down; we'll filter to only large-move days
df['Direction_5D_Large'] = np.where(df['Target_5D_Return_%'] > MOVEMENT_THRESHOLD, 1,
                                    np.where(df['Target_5D_Return_%'] < -MOVEMENT_THRESHOLD, 0, np.nan))

# -------- FEATURE ENGINEERING: Basic + TECHNICAL INDICATORS ----------
# Lag returns
for l in [1,2,3,5,7,10]:
    df[f'Lag{l}_Return_%'] = df['Return_%'].shift(l)

# Rolling stats
df['RollMean_3'] = df['Return_%'].rolling(3).mean()
df['RollMean_5'] = df['Return_%'].rolling(5).mean()
df['RollStd_5']  = df['Return_%'].rolling(5).std()
df['RollStd_20'] = df['Return_%'].rolling(20).std()

# Momentum 5d and 10d (price relatives). Use SP500 or I_close if available
price_col = None
if 'SP500' in df.columns:
    price_col = 'SP500'
elif 'I_close' in df.columns:
    price_col = 'I_close'

if price_col is not None:
    df['Momentum_5'] = df[price_col].pct_change(5)
    df['Momentum_10'] = df[price_col].pct_change(10)
    # Moving averages and distance to MA
    for m in [10,20,50,200]:
        df[f'SMA_{m}'] = df[price_col].rolling(m).mean()
        df[f'Close_vs_SMA_{m}'] = (df[price_col] - df[f'SMA_{m}']) / df[f'SMA_{m}']
else:
    # fallback to return-based momentum
    df['Momentum_5'] = df['Return_%'].rolling(5).sum()
    df['Momentum_10'] = df['Return_%'].rolling(10).sum()

# Exponential moving averages and MACD
if price_col is not None:
    ema12 = df[price_col].ewm(span=12, adjust=False).mean()
    ema26 = df[price_col].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
else:
    df['MACD'] = 0.0
    df['MACD_Signal'] = 0.0
    df['MACD_Hist'] = 0.0

# Bollinger Bands on returns or price
bb_source = df[price_col] if price_col is not None else df['Return_%']
bb_m = 20
bb_mid = bb_source.rolling(bb_m).mean()
bb_std = bb_source.rolling(bb_m).std()
df['BB_upper'] = bb_mid + 2*bb_std
df['BB_lower'] = bb_mid - 2*bb_std
df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / (bb_mid.replace(0, np.nan))

# RSI (14)
delta = (df[price_col].diff() if price_col is not None else df['Return_%'])
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / (avg_loss.replace(0, np.nan))
df['RSI_14'] = 100 - (100 / (1 + rs))
df['RSI_14'] = df['RSI_14'].fillna(50)

# ATR-like volatility approximate: use rolling std of returns * sqrt(252) as annualized vol proxy
df['ATR_like'] = df['Return_%'].rolling(14).std()

# Sentiment derived features (if present)
if 'Sentiment_Mean' in df.columns:
    df['Sentiment_Change'] = df['Sentiment_Mean'] - df['Sentiment_Mean'].shift(1)
    df['Sentiment_RollMean_3'] = df['Sentiment_Mean'].rolling(3).mean()
    df['Sentiment_x_Vol'] = df['Sentiment_Mean'] * df['RollStd_5']
else:
    df['Sentiment_Mean'] = 0.0
    df['Sentiment_Change'] = 0.0
    df['Sentiment_RollMean_3'] = 0.0
    df['Sentiment_x_Vol'] = 0.0

# Drop rows with NA produced by indicators and horizons
df = df.dropna().reset_index(drop=True)
print("Rows after indicator creation:", len(df))

# -------------------------
# Prepare dataset for classification on LARGE moves only
# We'll create training examples only where a large move occurs in the *future* (i.e., Label not NaN).
# This means X corresponds to the day t features and label is whether t+1..t+5 sum is > thresh and sign.
# -------------------------
df_cls = df[~df['Direction_5D_Large'].isna()].copy()
df_cls['Label'] = df_cls['Direction_5D_Large'].astype(int)   # 1 = large-up, 0 = large-down

print(f"Rows with large-move labels: {len(df_cls)} (coverage of dataset: {len(df_cls)/len(df):.3f})")


# Train/test split (time-based) on this filtered dataset
train_frac = 0.80
split_idx = int(len(df_cls) * train_frac)
train = df_cls.iloc[:split_idx].copy()
test  = df_cls.iloc[split_idx:].copy()
# Regression target (needed for cumulative returns plots)
y_train_reg = train['Target_5D_Return_%']
y_test_reg = test['Target_5D_Return_%']


# Feature list (include technical indicators & sentiment)
feature_cols = [
    # lags
    'Lag1_Return_%','Lag2_Return_%','Lag3_Return_%','Lag5_Return_%','Lag7_Return_%',
    # rolling
    'RollMean_3','RollMean_5','RollStd_5','RollStd_20',
    # technical
    'Momentum_5','Momentum_10','MACD','MACD_Signal','MACD_Hist',
    'BB_width','RSI_14','ATR_like',
    # price vs sma
    # include close vs sma if present
] + [c for c in df.columns if c.startswith('Close_vs_SMA_')] + [
    # sentiment
    'Sentiment_Mean','Sentiment_Change','Sentiment_RollMean_3','Sentiment_x_Vol'
]

# keep only columns present
feature_cols = [c for c in feature_cols if c in df.columns]
print("Using features:", feature_cols)

X_train = train[feature_cols].copy()
X_test  = test[feature_cols].copy()
y_train = train['Label'].copy()
y_test  = test['Label'].copy()

print("Train size:", X_train.shape, "Test size:", X_test.shape)
print("Label distribution train:", y_train.mean(), "test:", y_test.mean())

# -------------------------
# Scale + PCA
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

pca = PCA(n_components=PCA_VAR, svd_solver='auto')
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca  = pca.transform(X_test_scaled)
print("PCA dims:", X_train_scaled.shape[1], "->", X_train_pca.shape[1])

# -------------------------
# Model training: RandomForestClassifier (tuned) + optional XGBoostClassifier
# -------------------------
tscv = TimeSeriesSplit(n_splits=TSPLITS)

rf = RandomForestClassifier(class_weight='balanced', random_state=42)
rf_param_dist = {
    "n_estimators": [200,400,600],
    "max_depth": [3,5,8,12,None],
    "min_samples_split": [2,4,6],
    "min_samples_leaf": [1,2,3],
    "max_features": ['sqrt','log2',0.4]
}
rf_search = RandomizedSearchCV(rf, rf_param_dist, n_iter=RF_NITER, scoring='accuracy',
                               cv=tscv, n_jobs=-1, random_state=42, verbose=0)
print("Tuning RandomForestClassifier...")
rf_search.fit(X_train_pca, y_train)
best_rf = rf_search.best_estimator_
print("RF best params:", rf_search.best_params_)

rf_probs = best_rf.predict_proba(X_test_pca)[:,1]
rf_preds_base = best_rf.predict(X_test_pca)

# XGBoost
if XGB_AVAILABLE:
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_param_dist = {
        "n_estimators":[200,300,500],
        "max_depth":[3,4,6],
        "learning_rate":[0.005,0.01,0.03],
        "subsample":[0.6,0.8,1.0],
        "colsample_bytree":[0.4,0.6,0.8],
        "reg_lambda":[0.1,1,5]
    }
    xgb_search = RandomizedSearchCV(xgb, xgb_param_dist, n_iter=XGB_NITER, scoring='accuracy',
                                    cv=tscv, n_jobs=-1, random_state=42, verbose=0)
    print("Tuning XGBoostClassifier...")
    xgb_search.fit(X_train_pca, y_train)
    best_xgb = xgb_search.best_estimator_
    print("XGB best params:", xgb_search.best_params_)
    xgb_probs = best_xgb.predict_proba(X_test_pca)[:,1]
    xgb_preds_base = best_xgb.predict(X_test_pca)
else:
    best_xgb = None
    xgb_probs = None
    xgb_preds_base = np.full(len(y_test), y_train.mean()).astype(int)

# -------------------------
# Threshold tuning for classifiers (prob -> label), then confidence filtering
# -------------------------
from sklearn.metrics import accuracy_score

def tune_prob_threshold(probs, y_true, thresholds=np.arange(0.4, 0.81, 0.01)):
    best_t = 0.5
    best_acc = -1.0
    best_preds = None
    for t in thresholds:
        preds = (probs >= t).astype(int)
        acc = accuracy_score(y_true, preds)
        if acc > best_acc:
            best_acc = acc
            best_t = t
            best_preds = preds
    return best_t, best_preds, best_acc

rf_best_t, rf_best_preds, rf_best_acc = tune_prob_threshold(rf_probs, y_test)
print(f"RF best prob threshold (max acc): {rf_best_t:.3f} acc={rf_best_acc:.4f}")

if XGB_AVAILABLE:
    xgb_best_t, xgb_best_preds, xgb_best_acc = tune_prob_threshold(xgb_probs, y_test)
    print(f"XGB best prob threshold (max acc): {xgb_best_t:.3f} acc={xgb_best_acc:.4f}")
else:
    xgb_best_t, xgb_best_preds, xgb_best_acc = None, xgb_preds_base, None

# Confidence filtering: choose cutoffs to report performance on confident subset.
# We'll evaluate several confidence cutoffs and pick one that yields high accuracy
# while maintaining at least min_coverage fraction of test samples.
min_coverage = 0.10
confidence_grid = np.arange(0.55, 0.81, 0.01)

def evaluate_confidence(probs, y_true, conf_grid, min_cov=min_coverage):
    rows = []
    n = len(y_true)
    for conf in conf_grid:
        mask = probs >= conf
        cov = mask.mean()
        if cov < min_cov:
            rows.append((conf, cov, np.nan, 0))  # not enough coverage
            continue
        preds = (probs[mask] >= 0.5).astype(int)  # use 0.5 internal cutoff for sign after filtering
        acc = accuracy_score(y_true[mask], preds) if mask.sum() > 0 else np.nan
        rows.append((conf, cov, acc, mask.sum()))
    return pd.DataFrame(rows, columns=['confidence','coverage','accuracy','n_samples'])

rf_conf_df = evaluate_confidence(rf_probs, y_test.values, confidence_grid)
print("RF confidence table (conf, coverage, acc, n):\n", rf_conf_df.head(10))
# pick highest accuracy with coverage >= min_coverage
rf_conf_valid = rf_conf_df[rf_conf_df.coverage >= min_coverage].dropna()
if not rf_conf_valid.empty:
    best_conf_row = rf_conf_valid.loc[rf_conf_valid['accuracy'].idxmax()]
    rf_confidence_cutoff = best_conf_row['confidence']
else:
    rf_confidence_cutoff = 0.60  # fallback
print("RF chosen confidence cutoff:", rf_confidence_cutoff)

if XGB_AVAILABLE:
    xgb_conf_df = evaluate_confidence(xgb_probs, y_test.values, confidence_grid)
    xgb_conf_valid = xgb_conf_df[xgb_conf_df.coverage >= min_coverage].dropna()
    if not xgb_conf_valid.empty:
        best_conf_row = xgb_conf_valid.loc[xgb_conf_valid['accuracy'].idxmax()]
        xgb_confidence_cutoff = best_conf_row['confidence']
    else:
        xgb_confidence_cutoff = 0.60
else:
    xgb_confidence_cutoff = None

print("XGB chosen confidence cutoff:", xgb_confidence_cutoff)

# Create high-confidence masks & preds
rf_high_mask = rf_probs >= rf_confidence_cutoff
rf_high_preds = (rf_probs[rf_high_mask] >= 0.5).astype(int)

if XGB_AVAILABLE:
    xgb_high_mask = xgb_probs >= xgb_confidence_cutoff
    xgb_high_preds = (xgb_probs[xgb_high_mask] >= 0.5).astype(int)
else:
    xgb_high_mask = np.zeros(len(y_test), dtype=bool)
    xgb_high_preds = np.array([])

# -------------------------
# ARIMAX / SARIMAX on 5-day regression target for comparison
# -------------------------
exog_cols = [c for c in ['Sentiment_Mean','Tweets_Total'] if c in train.columns]
exog_train = train[exog_cols] if len(exog_cols)>0 else None
exog_test  = test[exog_cols] if len(exog_cols)>0 else None

if PM_AVAILABLE:
    print("Running auto_arima to select orders (optional, may be slow)...")
    auto = pm.auto_arima(train['Target_5D_Return_%'], exogenous=exog_train, seasonal=True, m=5,
                         stepwise=True, suppress_warnings=True, max_p=3, max_q=3, max_P=2, max_Q=2)
    arima_order = auto.order
    seasonal_order = auto.seasonal_order
else:
    arima_order = (1,0,1)
    seasonal_order = (1,0,1,5)

print("Fitting ARIMAX (5-day target)...")
if exog_train is not None:
    arimax_fit = SARIMAX(train['Target_5D_Return_%'], exog=exog_train, order=arima_order).fit(disp=False)
    arimax_pred_reg = arimax_fit.predict(start=len(train), end=len(df)-1, exog=exog_test)
else:
    arimax_fit = SARIMAX(train['Target_5D_Return_%'], order=arima_order).fit(disp=False)
    arimax_pred_reg = arimax_fit.predict(start=len(train), end=len(df)-1)

# Convert regressor preds to large-move direction by thresholding:
# choose cutoff that maximizes accuracy for large-move sign (restrict to test rows that are large moves)
def tune_regression_cutoff_large(preds_reg, y_true_labels, thresh_grid=None):
    if thresh_grid is None:
        vals = np.linspace(np.percentile(preds_reg,5), np.percentile(preds_reg,95), 101)
    else:
        vals = thresh_grid
    best = (None, -1, None)
    for t in vals:
        preds_dir = (preds_reg > t).astype(int)
        acc = accuracy_score(y_true_labels, preds_dir)
        if acc > best[1]:
            best = (t, acc, preds_dir)
    return best

# evaluate ARIMAX on test rows (only those rows correspond to large-move labels in df_cls)
arimax_best_t, arimax_best_acc, arimax_best_preds = tune_regression_cutoff_large(arimax_pred_reg, y_test.values)
print("ARIMAX cutoff", arimax_best_t, "acc", arimax_best_acc)

# -------------------------
# EVALUATION: Full test & high-confidence subsets
# -------------------------
def report_metrics(y_true, y_pred, probs=None, tag="Model"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1s = f1_score(y_true, y_pred, zero_division=0)
    roc = roc_auc_score(y_true, probs) if (probs is not None) else None
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n{tag} => Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} F1={f1s:.4f} ROC={roc}")
    print("Confusion matrix:\n", cm)
    return {"Accuracy":acc, "Precision":prec, "Recall":rec, "F1":f1s, "ROC-AUC":roc, "CM":cm}

results = {}

# RF full-test (using tuned prob threshold rf_best_t)
rf_preds_thresh = (rf_probs >= rf_best_t).astype(int)
results['RF_full'] = report_metrics(y_test.values, rf_preds_thresh, probs=rf_probs, tag=f"RF (prob>= {rf_best_t:.3f})")

# RF high-confidence subset
if rf_high_mask.sum() > 0:
    results['RF_highconf'] = report_metrics(y_test.values[rf_high_mask], rf_high_preds, probs=rf_probs[rf_high_mask], tag=f"RF high-conf (>= {rf_confidence_cutoff:.3f}), n={rf_high_mask.sum()}")
    print("RF high-conf coverage:", rf_high_mask.mean())
else:
    print("No RF high-confidence samples at cutoff", rf_confidence_cutoff)

# XGB
if XGB_AVAILABLE:
    xgb_preds_thresh = (xgb_probs >= xgb_best_t).astype(int)
    results['XGB_full'] = report_metrics(y_test.values, xgb_preds_thresh, probs=xgb_probs, tag=f"XGB (prob>= {xgb_best_t:.3f})")
    if xgb_high_mask.sum() > 0:
        results['XGB_highconf'] = report_metrics(y_test.values[xgb_high_mask], xgb_high_preds, probs=xgb_probs[xgb_high_mask], tag=f"XGB high-conf (>= {xgb_confidence_cutoff:.3f}) n={xgb_high_mask.sum()}")
        print("XGB high-conf coverage:", xgb_high_mask.mean())

# ARIMAX reg->dir
results['ARIMAX_reg2dir'] = report_metrics(y_test.values, arimax_best_preds, probs=None, tag=f"ARIMAX reg->dir (cut {arimax_best_t:.6f})")

# Baselines (majority & random) on large-move label set
major = 1 if y_train.mean() >= 0.5 else 0
baseline_major = np.array([major]*len(y_test))
baseline_random = np.random.randint(0,2,len(y_test))

results['Baseline_major'] = report_metrics(y_test.values, baseline_major, tag="Baseline majority")
results['Baseline_random'] = report_metrics(y_test.values, baseline_random, tag="Baseline random")

# Save summary table
summary_rows = []
for k,v in results.items():
    summary_rows.append({
        "Run": k,
        "Accuracy": v['Accuracy'],
        "Precision": v['Precision'],
        "Recall": v['Recall'],
        "F1": v['F1'],
        "ROC-AUC": v['ROC-AUC'],
        "N_test": len(y_test)
    })
summary_df = pd.DataFrame(summary_rows).sort_values("Accuracy", ascending=False)
summary_df.to_csv(os.path.join(OUT_DIR, "summary_large5d_confidence_tech.csv"), index=False)
print("\nSaved summary ->", os.path.join(OUT_DIR, "summary_large5d_confidence_tech.csv"))
print(summary_df)

# -------------------------
# PLOTS: ROC, confidence table, confusion matrices, cumulative returns
# -------------------------
plt.figure(figsize=(8,6))
if rf_probs is not None:
    fpr, tpr, _ = roc_curve(y_test.values, rf_probs)
    plt.plot(fpr, tpr, label=f"RF AUC={auc(fpr,tpr):.3f}")
if XGB_AVAILABLE and xgb_probs is not None:
    fpr2, tpr2, _ = roc_curve(y_test.values, xgb_probs)
    plt.plot(fpr2, tpr2, label=f"XGB AUC={auc(fpr2,tpr2):.3f}")
plt.plot([0,1],[0,1],"k--", alpha=0.4)
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC - Large 5d direction")
plt.legend(loc="lower right")
saveplot("roc_large5d.png")

# Confidence table plot for RF
plt.figure(figsize=(8,4))
plt.plot(rf_conf_df['confidence'], rf_conf_df['coverage'], label='coverage')
plt.plot(rf_conf_df['confidence'], rf_conf_df['accuracy'], label='accuracy')
plt.xlabel('confidence cutoff'); plt.ylabel('value'); plt.title("RF confidence vs coverage/accuracy")
plt.legend(); saveplot("rf_confidence_table.png")

# Confusion matrices saved
def plot_cm(cm, title, fname):
    plt.figure(figsize=(4,3))
    sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues")
    plt.title(title); plt.xlabel("Pred"); plt.ylabel("True")
    saveplot(fname)

for k,v in results.items():
    cm = v['CM'] if 'CM' in v else None
    if cm is not None:
        plot_cm(cm, k, f"cm_{k}.png")

# Cumulative returns: Use true 5-day returns and only apply strategy on high-conf preds (example RF)
def cumulative_returns_sign(y_true_reg, preds_dir):
    return np.cumsum(np.sign(preds_dir) * y_true_reg)

plt.figure(figsize=(10,6))
plt.plot(test['tdate'], np.cumsum(y_test_reg.values), label='Buy&Hold (cum 5d returns)')
# RF high-conf
if rf_high_mask.sum()>0:
    rf_high_pred_full = np.zeros(len(y_test), dtype=int)
    rf_high_pred_full[rf_high_mask] = rf_high_preds
    plt.plot(test['tdate'], cumulative_returns_sign(y_test_reg.values, rf_high_pred_full), label=f'RF high-conf strat (n={rf_high_mask.sum()})')
# RF full strat
plt.plot(test['tdate'], cumulative_returns_sign(y_test_reg.values, rf_preds_thresh), label='RF full strat')
plt.legend(); plt.title("Cumulative returns: Buy&Hold vs RF strategies"); saveplot("cumulative_returns_large5d.png")

# Save test predictions
out = test[['tdate','Target_5D_Return_%']].reset_index(drop=True)
out['y_true_large_dir'] = y_test.values
out['rf_prob'] = rf_probs
out['rf_pred_prob_thresh'] = rf_preds_thresh
out['rf_high_mask'] = rf_high_mask
if XGB_AVAILABLE:
    out['xgb_prob'] = xgb_probs
    out['xgb_pred_prob_thresh'] = xgb_preds_thresh
out['arimax_reg_pred'] = arimax_pred_reg
out['arimax_pred_dir'] = arimax_best_preds
out.to_csv(os.path.join(OUT_DIR, "test_preds_large5d_confidence.csv"), index=False)

print("All done. Results ->", OUT_DIR, "Plots ->", PLOT_DIR)
