"""
NIDS: Train on CIC-IDS2017  ->  Cross-dataset validation on UNSW-NB15
      -> pick best 3 models -> real-time 2-of-3 majority voting.

USAGE
-----
1) Train + compare 6 algorithms + save best 3:
       python nids.py train --cic "D:/data/CICIDS2017" --unsw "D:/data/UNSW"

2) Detect on new/real-time data (CSV from CICFlowMeter, UNSW-style, or custom):
       python nids.py detect --file new_traffic.csv
       python nids.py detect --file new_traffic.csv --schema cic

Folders:
  --cic  : folder with CIC-IDS2017 "MachineLearningCVE" CSVs
  --unsw : folder with UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv

Install:
  pip install pandas numpy scikit-learn joblib tensorflow
"""
import os, glob, json, argparse, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix,
                             roc_auc_score, balanced_accuracy_score)

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG  (reduce these if your laptop is still struggling)
# ----------------------------------------------------------------------------
import sys
IN_NOTEBOOK = "ipykernel" in sys.modules or "google.colab" in sys.modules

# ---- EDIT THESE (works in Colab / Jupyter / terminal) ----
MODE          = "train"        # "train"  or  "detect"
CIC_DIR       = "/content/drive/MyDrive/NIDS/CICIDS2017"   # folder with CIC-IDS2017 CSVs
UNSW_DIR      = "/content/drive/MyDrive/NIDS/UNSW"         # folder with UNSW-NB15 CSVs
REALTIME_FILE = "/content/drive/MyDrive/NIDS/new_traffic.csv"  # used when MODE = "detect"
SCHEMA        = None           # None = auto-detect, or "cic" / "unsw" / "custom"
MODEL_DIR     = "/content/drive/MyDrive/NIDS/models" if IN_NOTEBOOK else "models"
# -----------------------------------------------------------

CHUNK_SIZE      = 100_000     # rows read from CSV at a time (memory saver)
CIC_SAMPLE_FRAC = 0.15        # fraction of each chunk kept from CIC-IDS2017
UNSW_SAMPLE_FRAC = 0.50       # fraction of each chunk kept from UNSW
# Cross-dataset fixes (CIC -> UNSW):
EXCLUDE_FEATURES = ["fwd_win", "bwd_win"]  # TCP window values mean different things in CIC vs UNSW
FINE_TUNE         = True  # True = pre-train on CIC, then fine-tune on UNSW *train* split,
                          #        evaluate on the official UNSW *test* split.
                          # False = pure cross-dataset (CIC only) -> UNSW test
UNSW_TRAIN_WEIGHT = 3.0   # sample weight of UNSW rows when sklearn models are re-fit
FT_LR             = 1e-4  # learning rate for fine-tuning the neural net
CIC_REPLAY_FRAC   = 0.2   # share of CIC rows replayed while fine-tuning the MLP (avoids forgetting)
DOMAIN_ADAPT     = True   # scale UNSW with its OWN mean/std (no labels used) to reduce dataset shift
ATTACK_BOOST    = 3           # keep attack rows 3x more often than benign rows
MAX_TRAIN_ROWS  = 300_000     # hard cap for training rows
MAX_TEST_ROWS   = 150_000     # hard cap for UNSW rows
EPOCHS          = 150         # for the neural network
BATCH_SIZE      = 512
SEED            = 42

# ----------------------------------------------------------------------------
# COMMON FEATURE SPACE  (handles different columns in different datasets)
# Each common feature -> (column name in dataset, multiplier to fix units)
# All column names are lower-case & stripped.
# ----------------------------------------------------------------------------
BASE_FEATURES = ["duration", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes",
                 "bytes_per_s", "pkts_per_s", "fwd_pkt_mean", "bwd_pkt_mean",
                 "fwd_iat_mean", "bwd_iat_mean", "fwd_win", "bwd_win"]
ALL_FEATURES = BASE_FEATURES + ["byte_ratio", "pkt_ratio"]
FEATURES = [f for f in ALL_FEATURES if f not in EXCLUDE_FEATURES]

CIC_MAP = {
    "duration":     ("flow duration", 1e-6),          # microsec -> sec
    "fwd_pkts":     ("total fwd packets", 1),
    "bwd_pkts":     ("total backward packets", 1),
    "fwd_bytes":    ("total length of fwd packets", 1),
    "bwd_bytes":    ("total length of bwd packets", 1),
    "bytes_per_s":  ("flow bytes/s", 1),
    "pkts_per_s":   ("flow packets/s", 1),
    "fwd_pkt_mean": ("fwd packet length mean", 1),
    "bwd_pkt_mean": ("bwd packet length mean", 1),
    "fwd_iat_mean": ("fwd iat mean", 1e-3),           # microsec -> millisec
    "bwd_iat_mean": ("bwd iat mean", 1e-3),
    "fwd_win":      ("init_win_bytes_forward", 1),
    "bwd_win":      ("init_win_bytes_backward", 1),
}
UNSW_MAP = {
    "duration":     ("dur", 1),                       # already seconds
    "fwd_pkts":     ("spkts", 1),
    "bwd_pkts":     ("dpkts", 1),
    "fwd_bytes":    ("sbytes", 1),
    "bwd_bytes":    ("dbytes", 1),
    "fwd_pkt_mean": ("smean", 1),
    "bwd_pkt_mean": ("dmean", 1),
    "fwd_iat_mean": ("sinpkt", 1),                    # already millisec
    "bwd_iat_mean": ("dinpkt", 1),
    "fwd_win":      ("swin", 1),
    "bwd_win":      ("dwin", 1),
    # bytes_per_s & pkts_per_s are computed automatically below
}


def detect_schema(cols):
    cols = set(cols)
    if {"flow duration", "total fwd packets"} <= cols:
        return "cic"
    if {"dur", "spkts", "sbytes"} <= cols:
        return "unsw"
    return "custom"


def to_common(df, schema=None, custom_map=None):
    """Convert ANY dataframe (CIC / UNSW / real-time / custom) into the
    common 15-feature table. Missing columns are filled automatically."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    schema = schema or detect_schema(df.columns)
    mapping = {"cic": CIC_MAP, "unsw": UNSW_MAP}.get(schema, custom_map or {})
    if schema == "custom" and not custom_map:
        print("[warn] Unknown columns and no custom_map given -> "
              "features will be mostly empty. Pass custom_map={'duration':('your_col',scale),...}")

    out = pd.DataFrame(index=df.index)
    for feat in BASE_FEATURES:
        spec = mapping.get(feat)
        if spec and spec[0] in df.columns:
            out[feat] = pd.to_numeric(df[spec[0]], errors="coerce") * spec[1]
        else:
            out[feat] = np.nan

    out = out.replace([np.inf, -np.inf], np.nan)
    dur = out["duration"].replace(0, np.nan)
    out["bytes_per_s"] = out["bytes_per_s"].fillna((out["fwd_bytes"] + out["bwd_bytes"]) / dur)
    out["pkts_per_s"] = out["pkts_per_s"].fillna((out["fwd_pkts"] + out["bwd_pkts"]) / dur)
    out["byte_ratio"] = out["fwd_bytes"] / (out["bwd_bytes"] + 1)
    out["pkt_ratio"] = out["fwd_pkts"] / (out["bwd_pkts"] + 1)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0)
    return out[FEATURES].astype(np.float32)


def log_squash(X):
    """Signed log1p -> tames huge values & reduces scale mismatch between datasets."""
    X = np.asarray(X, dtype=np.float32)
    return np.sign(X) * np.log1p(np.abs(X))


# UNSW-only features (TTL, load, loss, jitter, connection counts, protocol/state flags).
# Used ONLY in fine-tune mode; for CIC rows / live traffic they are 0 and the domain flag is 0.
UNSW_NUM_EXTRA = ["sttl", "dttl", "sload", "dload", "sloss", "dloss", "sjit", "djit", "tcprtt",
                  "synack", "ackdat", "trans_depth", "response_body_len", "ct_srv_src",
                  "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
                  "ct_dst_src_ltm", "ct_src_ltm", "ct_srv_dst"]
UNSW_CAT_EXTRA = {"proto": ["tcp", "udp"], "state": ["fin", "con", "int"]}
EXTRA_FEATURES = UNSW_NUM_EXTRA + [f"{c}_{v}" for c, vs in UNSW_CAT_EXTRA.items() for v in vs]


def unsw_extra(df):
    d = df.copy()
    d.columns = d.columns.astype(str).str.strip().str.lower()
    out = pd.DataFrame(index=d.index)
    for c in UNSW_NUM_EXTRA:
        out[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else 0.0
    for c, vals in UNSW_CAT_EXTRA.items():
        col = d[c].astype(str).str.strip().str.lower() if c in d.columns else pd.Series("", index=d.index)
        for v in vals:
            out[f"{c}_{v}"] = (col == v).astype(float)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)


def get_labels(df, schema):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    if schema == "cic":
        return (df["label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int8)
    if schema == "unsw":
        if "label" in df.columns:
            return df["label"].astype(int).astype(np.int8)
        return (df["attack_cat"].astype(str).str.strip().str.lower() != "normal").astype(np.int8)
    raise ValueError("Unknown schema")


# ----------------------------------------------------------------------------
# CHUNKED LOADING  (so your machine does not run out of RAM)
# ----------------------------------------------------------------------------
def iter_chunks(path, chunksize=CHUNK_SIZE):
    """Yield DataFrames from a .csv OR .parquet file, a piece at a time."""
    if str(path).lower().endswith((".parquet", ".pq")):
        import pyarrow.parquet as pq          # pip install pyarrow (already in Colab)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=chunksize):
            yield batch.to_pandas()
    else:
        yield from pd.read_csv(path, chunksize=chunksize, low_memory=False, encoding="latin1")


def find_files(folder):
    if os.path.isfile(folder):          # a single file (csv / parquet) is also fine
        return [folder]
    files = []
    for ext in ("csv", "parquet", "pq"):
        files += glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True)
    return sorted(files)


def load_chunked(folder, schema, frac, max_rows):
    files = find_files(folder)
    if not files:
        raise FileNotFoundError(f"No CSV/Parquet files found in {folder} (check the path / unzip first)")
    Xs, ys = [], []
    for f in files:
        print(f"  reading {os.path.basename(f)}")
        for chunk in iter_chunks(f):
            cols = chunk.columns.astype(str).str.strip().str.lower()
            if detect_schema(cols) != schema or ("label" not in cols and "attack_cat" not in cols):
                print(f"    [skip] {os.path.basename(f)}: not a '{schema}' file with headers/labels")
                break
            # keep attacks at a higher rate than benign so rare attacks
            # (Infiltration, Heartbleed, SQL injection...) in small files are not lost
            y_all = get_labels(chunk, schema).values
            rng = np.random.RandomState(SEED)
            keep_p = np.where(y_all == 1, min(1.0, frac * ATTACK_BOOST), frac)
            mask = rng.rand(len(chunk)) < keep_p
            chunk, y = chunk[mask], y_all[mask]
            if len(chunk) == 0:
                continue
            X = to_common(chunk, schema)
            Xs.append(X.values); ys.append(y)
            del chunk
    if not Xs:
        raise ValueError(f"No usable '{schema}' data found in {folder}")
    X = np.vstack(Xs); y = np.concatenate(ys)
    if len(X) > max_rows:
        idx = np.random.RandomState(SEED).choice(len(X), max_rows, replace=False)
        X, y = X[idx], y[idx]
    print(f"  -> {len(X):,} rows | malicious = {y.mean()*100:.1f}%")
    return X, y


# ----------------------------------------------------------------------------
# NEURAL NETWORK (150 epochs)
# ----------------------------------------------------------------------------
def load_unsw_parts(folder):
    """Returns {"train": (Xcommon, Xextra, y), "test": (...)}. Uses the file names
    (*training*, *testing*) as the official split; falls back to a random 60/40 split."""
    got = {"train": [], "test": [], "other": []}
    for f in find_files(folder):
        low = os.path.basename(f).lower()
        part = "train" if "train" in low else ("test" if "test" in low else "other")
        print(f"  reading {os.path.basename(f)}  -> {part}")
        for chunk in iter_chunks(f):
            cols = chunk.columns.astype(str).str.strip().str.lower()
            if detect_schema(cols) != "unsw" or ("label" not in cols and "attack_cat" not in cols):
                print("    [skip] not a labelled UNSW file")
                break
            got[part].append((to_common(chunk, "unsw").values, unsw_extra(chunk).values,
                              get_labels(chunk, "unsw").values))
    pack = lambda lst: tuple(np.concatenate([p[k] for p in lst]) if k == 2 else np.vstack([p[k] for p in lst])
                             for k in range(3))
    if got["train"] and got["test"]:
        parts = {"train": pack(got["train"]), "test": pack(got["test"])}
    else:
        allp = pack(got["train"] + got["test"] + got["other"])
        idx_tr, idx_te = train_test_split(np.arange(len(allp[2])), test_size=0.4,
                                          stratify=allp[2], random_state=SEED)
        print("  [info] no separate train/test files found -> random 60/40 split of UNSW")
        parts = {"train": tuple(a[idx_tr] for a in allp), "test": tuple(a[idx_te] for a in allp)}
    for k, (a, _, y) in parts.items():
        print(f"  UNSW {k}: {len(y):,} rows | malicious = {y.mean()*100:.1f}%")
    return parts


class KerasMLP:
    def __init__(self, epochs=EPOCHS, batch_size=BATCH_SIZE):
        self.epochs, self.batch_size, self.model = epochs, batch_size, None

    def fit(self, X, y):
        from tensorflow import keras
        from tensorflow.keras import layers
        keras.utils.set_random_seed(SEED)
        self.model = keras.Sequential([
            layers.Input(shape=(X.shape[1],)),
            layers.Dense(128, activation="relu"), layers.BatchNormalization(), layers.Dropout(0.3),
            layers.Dense(64, activation="relu"), layers.Dropout(0.3),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="sigmoid")])
        self.model.compile(optimizer=keras.optimizers.Adam(1e-3),
                           loss="binary_crossentropy", metrics=["accuracy"])
        cw = self._cw(y)
        # runs up to 150 epochs; early stopping only kicks in if no improvement for 15 epochs.
        # Remove the callback if you want exactly 150 epochs.
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                            restore_best_weights=True)]
        self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size,
                       validation_split=0.1, class_weight=cw, callbacks=cb, verbose=2)
        return self

    @staticmethod
    def _cw(y):
        pos = y.mean()
        return {0: 1.0 / (1 - pos + 1e-9) / 2, 1: 1.0 / (pos + 1e-9) / 2}

    def finetune(self, X, y, Xv, yv):
        """Continue training the already-trained network on new-domain data (low learning rate)."""
        from tensorflow import keras
        self.model.compile(optimizer=keras.optimizers.Adam(FT_LR),
                           loss="binary_crossentropy", metrics=["accuracy"])
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)]
        self.model.fit(X, y, epochs=self.epochs, batch_size=self.batch_size, validation_data=(Xv, yv),
                       class_weight=self._cw(y), callbacks=cb, verbose=2)
        return self

    def predict_proba(self, X):
        p = self.model.predict(X, batch_size=4096, verbose=0).ravel()
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_models():
    return {
        "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=20, n_jobs=-1,
                                               class_weight="balanced", random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=150, max_depth=20, n_jobs=-1,
                                           class_weight="balanced", random_state=SEED),
        "HistGradBoost": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1,
                                                        class_weight="balanced", random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(max_depth=15, class_weight="balanced",
                                               random_state=SEED),
        "LogisticReg": LogisticRegression(max_iter=300, class_weight="balanced", n_jobs=-1),
        "NeuralNet_MLP": KerasMLP(),
    }


def metrics(y, p):
    return dict(acc=accuracy_score(y, p), prec=precision_score(y, p, zero_division=0),
                rec=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0),
                bacc=balanced_accuracy_score(y, p))


# ----------------------------------------------------------------------------
# TRAIN
# ----------------------------------------------------------------------------
def train(cic_dir, unsw_dir):
    from sklearn.base import clone
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("\n[1] Loading CIC-IDS2017 (pre-training data)")
    Xc, yc = load_chunked(cic_dir, "cic", CIC_SAMPLE_FRAC, MAX_TRAIN_ROWS)
    print("\n[2] Loading UNSW-NB15 (official train / test split)")
    U = load_unsw_parts(unsw_dir)
    (Utr_c, Utr_e, ytr_u), (Ute_c, Ute_e, yte_u) = U["train"], U["test"]
    print(f"Common features ({len(FEATURES)}): {FEATURES}")
    if FINE_TUNE:
        print(f"Extra UNSW-only features ({len(EXTRA_FEATURES)}) + domain flag used in fine-tuning")

    # ---- scaling (no labels used for the UNSW scalers) ----
    Xc, Utr_c, Ute_c = log_squash(Xc), log_squash(Utr_c), log_squash(Ute_c)
    sc_cic = StandardScaler().fit(Xc)
    sc_unsw = StandardScaler().fit(Utr_c) if DOMAIN_ADAPT else sc_cic
    sc_extra = StandardScaler().fit(log_squash(Utr_e))
    Xc, Utr_c, Ute_c = sc_cic.transform(Xc), sc_unsw.transform(Utr_c), sc_unsw.transform(Ute_c)
    Utr_e, Ute_e = sc_extra.transform(log_squash(Utr_e)), sc_extra.transform(log_squash(Ute_e))
    saved = {"cic": sc_cic, "unsw": sc_unsw}
    if FINE_TUNE:
        saved.update(extra=sc_extra, mode={"extras": True})
    joblib.dump(saved, f"{MODEL_DIR}/scalers.joblib")

    def build(common, extra=None, dom=0.0):
        """Design matrix: [common | extras | domain flag] in fine-tune mode, else just common."""
        if not FINE_TUNE:
            return common
        if extra is None:
            extra = np.zeros((len(common), len(EXTRA_FEATURES)), dtype=np.float32)
        return np.hstack([common, extra, np.full((len(common), 1), dom, dtype=np.float32)])

    # ---- data sets ----
    Xc_tr, Xc_va, yc_tr, yc_va = train_test_split(Xc, yc, test_size=0.2, stratify=yc, random_state=SEED)
    i_ft, i_val = train_test_split(np.arange(len(ytr_u)), test_size=0.15, stratify=ytr_u, random_state=SEED)
    A_cic_tr, A_cic_va = build(Xc_tr), build(Xc_va)
    A_unsw_base = build(Ute_c)                               # before fine-tuning: UNSW common features only
    A_unsw_ft = build(Utr_c[i_ft], Utr_e[i_ft], 1.0)         # fine-tune rows
    A_unsw_val = build(Utr_c[i_val], Utr_e[i_val], 1.0)      # early stopping only
    A_unsw_test = build(Ute_c, Ute_e, 1.0)                   # FINAL evaluation (official UNSW test split)
    y_ft, y_val = ytr_u[i_ft], ytr_u[i_val]
    rng = np.random.RandomState(SEED)
    rep_idx = rng.choice(len(yc_tr), int(CIC_REPLAY_FRAC * len(yc_tr)), replace=False)

    rows, trained = [], {}
    for name, model in get_models().items():
        print(f"\n[3] Training {name} on CIC ...")
        model.fit(A_cic_tr, yc_tr)
        before = metrics(yte_u, model.predict(A_unsw_base))
        m_cic = metrics(yc_va, model.predict(A_cic_va))
        print(f"    CIC val        : bal_acc={m_cic['bacc']:.4f} f1={m_cic['f1']:.4f}")
        print(f"    UNSW test BEFORE fine-tune: bal_acc={before['bacc']:.4f} f1={before['f1']:.4f}")
        if FINE_TUNE:
            print(f"    Fine-tuning {name} on UNSW train split ...")
            if isinstance(model, KerasMLP):
                Xmix = np.vstack([A_unsw_ft, A_cic_tr[rep_idx]])
                ymix = np.concatenate([y_ft, yc_tr[rep_idx]])
                model.finetune(Xmix, ymix, A_unsw_val, y_val)
            else:                       # sklearn models cannot be fine-tuned step by step -> weighted re-fit
                Xmix = np.vstack([A_cic_tr, A_unsw_ft])
                ymix = np.concatenate([yc_tr, y_ft])
                w = np.concatenate([np.ones(len(yc_tr)), np.full(len(y_ft), UNSW_TRAIN_WEIGHT)])
                model = clone(model).fit(Xmix, ymix, sample_weight=w)
            m_cic = metrics(yc_va, model.predict(A_cic_va))
        m_unsw = metrics(yte_u, model.predict(A_unsw_test))
        auc = roc_auc_score(yte_u, model.predict_proba(A_unsw_test)[:, 1])
        trained[name] = model
        rows.append(dict(model=name, cic_acc=m_cic["acc"], cic_f1=m_cic["f1"], cic_bacc=m_cic["bacc"],
                         unsw_bacc_before=before["bacc"], unsw_f1_before=before["f1"],
                         unsw_acc=m_unsw["acc"], unsw_prec=m_unsw["prec"], unsw_rec=m_unsw["rec"],
                         unsw_f1=m_unsw["f1"], unsw_bacc=m_unsw["bacc"], unsw_auc=auc,
                         score=0.5 * m_cic["bacc"] + 0.5 * m_unsw["bacc"]))
        print(f"    UNSW test AFTER : acc={m_unsw['acc']:.4f} prec={m_unsw['prec']:.4f} "
              f"rec={m_unsw['rec']:.4f} f1={m_unsw['f1']:.4f} bal_acc={m_unsw['bacc']:.4f} auc={auc:.4f}")

    res = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    print("\n======= RESULTS (UNSW = official test split; sorted by 0.5*CIC_bal_acc + 0.5*UNSW_bal_acc) =======")
    print(res.round(4).to_string(index=False))
    print(f"UNSW test malicious share = {yte_u.mean():.2f}; bal_acc/auc 0.5 = random guessing.")
    res.to_csv(f"{MODEL_DIR}/results.csv", index=False)

    best3 = res["model"].head(3).tolist()
    print("\nBest 3 models for real-time:", best3)
    for name in best3:
        m = trained[name]
        if isinstance(m, KerasMLP):
            m.model.save(f"{MODEL_DIR}/{name}.keras")
        else:
            joblib.dump(m, f"{MODEL_DIR}/{name}.joblib")
    json.dump(best3, open(f"{MODEL_DIR}/best3.json", "w"))

    votes = np.column_stack([trained[n].predict(A_unsw_test) for n in best3])
    ens = (votes.sum(axis=1) >= 2).astype(int)
    print("\nEnsemble (2 of 3 voting) on UNSW test:", {k: round(v, 4) for k, v in metrics(yte_u, ens).items()})
    print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(yte_u, ens))
    print(f"\nSaved everything in {MODEL_DIR}/")


# ----------------------------------------------------------------------------
# REAL-TIME DETECTION (2 of 3 voting)
# ----------------------------------------------------------------------------
def load_ensemble():
    names = json.load(open(f"{MODEL_DIR}/best3.json"))
    if os.path.exists(f"{MODEL_DIR}/scalers.joblib"):
        scalers = joblib.load(f"{MODEL_DIR}/scalers.joblib")     # {"cic": ..., "unsw": ...}
    else:                                                        # models saved by the older version
        sc = joblib.load(f"{MODEL_DIR}/scaler.joblib")
        scalers = {"cic": sc, "unsw": sc}
    models = []
    for n in names:
        if os.path.exists(f"{MODEL_DIR}/{n}.keras"):
            from tensorflow import keras
            m = KerasMLP()
            m.model = keras.models.load_model(f"{MODEL_DIR}/{n}.keras")
            models.append(m)
        else:
            models.append(joblib.load(f"{MODEL_DIR}/{n}.joblib"))
    return names, models, scalers


def ensemble_predict(df, names, models, scalers, schema=None, custom_map=None):
    """df = any batch of flows (even 1 row). Returns dataframe with votes + final verdict.
    The scaler is chosen by the detected data type (CIC-style or UNSW-style)."""
    schema = schema or detect_schema(df.columns.astype(str).str.strip().str.lower())
    scaler = scalers.get(schema, scalers["cic"])
    X = scaler.transform(log_squash(to_common(df, schema, custom_map).values))
    if scalers.get("mode"):                       # fine-tuned multi-domain models
        if schema == "unsw":
            E = scalers["extra"].transform(log_squash(unsw_extra(df).values))
        else:
            E = np.zeros((len(X), len(EXTRA_FEATURES)), dtype=np.float32)
        X = np.hstack([X, E, np.full((len(X), 1), 1.0 if schema == "unsw" else 0.0, dtype=np.float32)])
    votes = np.column_stack([m.predict(X) for m in models])
    out = pd.DataFrame(votes, columns=names)
    out["votes_malicious"] = votes.sum(axis=1)
    out["verdict"] = np.where(out["votes_malicious"] >= 2, "MALICIOUS", "BENIGN")
    return out


def detect(file, schema=None):
    names, models, scalers = load_ensemble()
    print("Using models:", names)
    total = mal = 0
    for chunk in iter_chunks(file, 50_000):
        res = ensemble_predict(chunk, names, models, scalers, schema)
        total += len(res); mal += (res["verdict"] == "MALICIOUS").sum()
        for i in res.index[res["verdict"] == "MALICIOUS"][:5]:
            print(f"  ALERT flow #{i}: {res.loc[i, names].tolist()} -> MALICIOUS")
    print(f"\nScanned {total:,} flows | malicious = {mal:,} ({mal/max(total,1)*100:.2f}%)")


def main():
    if IN_NOTEBOOK:
        # Colab / Jupyter: NO argparse, just use the CONFIG values at the top
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except Exception:
            pass  # not Colab, or Drive already mounted / not needed
        if MODE == "train":
            train(CIC_DIR, UNSW_DIR)
        else:
            detect(REALTIME_FILE, SCHEMA)
    else:
        # Normal terminal: python nids.py train --cic ... --unsw ...
        ap = argparse.ArgumentParser()
        ap.add_argument("mode", nargs="?", default=MODE, choices=["train", "detect"])
        ap.add_argument("--cic", default=CIC_DIR, help="folder with CIC-IDS2017 CSVs")
        ap.add_argument("--unsw", default=UNSW_DIR, help="folder with UNSW-NB15 CSVs")
        ap.add_argument("--file", default=REALTIME_FILE, help="CSV to scan in detect mode")
        ap.add_argument("--schema", choices=["cic", "unsw", "custom"], default=SCHEMA)
        a = ap.parse_args()
        if a.mode == "train":
            train(a.cic, a.unsw)
        else:
            detect(a.file, a.schema)


if __name__ == "__main__":
    main()
