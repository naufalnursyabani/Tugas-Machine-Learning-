"""Logika inti BudgetGuard: data, fitur, pelatihan, skoring, dan penjelasan red flag.

Dipakai bersama oleh `train_model.py`, `app.py`, dan tes, sehingga tidak ada train-serve skew.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "transaksi_anggaran.csv"
MODEL_PATH = ROOT / "models" / "model_fraud_anggaran.pkl"

BATAS = 50_000_000  # batas persetujuan / penunjukan langsung (Rp)

DEPARTEMEN = ["Keuangan", "Umum", "IT", "Pendidikan", "Kesehatan", "PU"]
KATEGORI_MEDIAN = {"ATK": 8e6, "Konsumsi": 12e6, "Perjalanan Dinas": 25e6,
                   "Jasa Konsultan": 60e6, "Peralatan IT": 45e6, "Pemeliharaan": 30e6}
KATEGORI = list(KATEGORI_MEDIAN)

FITUR_INPUT = ["departemen", "kategori", "bulan", "harga_referensi", "jumlah", "vendor_usia_hari",
               "transaksi_vendor_bulan", "jam_input", "akhir_pekan", "level_approval", "invoice_ganda"]
KAT = ["departemen", "kategori"]
NUM = ["bulan", "jumlah", "harga_referensi", "vendor_usia_hari", "transaksi_vendor_bulan", "jam_input",
       "akhir_pekan", "level_approval", "invoice_ganda", "rasio_harga", "dekat_ambang", "vendor_baru",
       "jam_tidak_wajar", "log_jumlah"]
NAMA_FITUR = {
    "rasio_harga": "Rasio harga / referensi", "dekat_ambang": "Dekat batas Rp50 jt",
    "vendor_baru": "Vendor baru", "jam_tidak_wajar": "Jam input tidak wajar",
    "log_jumlah": "Nilai transaksi (log)", "jumlah": "Nilai transaksi",
    "harga_referensi": "Harga referensi", "vendor_usia_hari": "Usia vendor",
    "transaksi_vendor_bulan": "Transaksi vendor / bulan", "jam_input": "Jam input",
    "akhir_pekan": "Akhir pekan", "level_approval": "Level approval",
    "invoice_ganda": "Invoice ganda", "bulan": "Bulan",
}


# --------------------------------------------------------------------------- data
def generate_data(n: int = 6000, seed: int = 42, fraud_rate: float = 0.05) -> pd.DataFrame:
    """Membangkitkan transaksi anggaran sintetis dengan 4 pola fraud."""
    rng = np.random.default_rng(seed)
    kat = rng.choice(KATEGORI, n, p=[.2, .2, .2, .1, .15, .15])
    harga_ref = np.array([KATEGORI_MEDIAN[k] for k in kat]) * rng.lognormal(0, 0.45, n)
    df = pd.DataFrame({
        "departemen": rng.choice(DEPARTEMEN, n),
        "kategori": kat,
        "bulan": rng.integers(1, 13, n),
        "harga_referensi": harga_ref,
        "jumlah": harga_ref * rng.lognormal(0, 0.07, n),
        "vendor_usia_hari": rng.integers(120, 3500, n).astype(float),
        "transaksi_vendor_bulan": rng.poisson(1.5, n) + 1,
        "jam_input": np.clip(rng.normal(11, 2.5, n), 0, 23).round(),
        "akhir_pekan": (rng.random(n) < 0.03).astype(int),
        "level_approval": rng.choice([1, 2, 3], n, p=[.5, .35, .15]),
        "invoice_ganda": (rng.random(n) < 0.003).astype(int),
    })
    df["is_fraud"] = 0
    idx = rng.choice(n, int(fraud_rate * n), replace=False)
    tipe = rng.choice(["markup", "splitting", "ganda", "ghost"], len(idx), p=[.4, .25, .15, .2])
    for i, t in zip(idx, tipe):
        df.loc[i, "is_fraud"] = 1
        if t == "markup":
            df.loc[i, "jumlah"] = df.loc[i, "harga_referensi"] * rng.uniform(1.35, 2.6)
            if rng.random() < .4:
                df.loc[i, "bulan"] = 12
        elif t == "splitting":
            df.loc[i, "jumlah"] = BATAS * rng.uniform(0.90, 0.99)
            df.loc[i, "harga_referensi"] = df.loc[i, "jumlah"] / rng.lognormal(0, 0.07)
            df.loc[i, "transaksi_vendor_bulan"] = rng.integers(3, 7)
            df.loc[i, "level_approval"] = 1
        elif t == "ganda":
            df.loc[i, "invoice_ganda"] = 1
        else:
            df.loc[i, "vendor_usia_hari"] = rng.integers(1, 30)
            df.loc[i, "jam_input"] = rng.choice([22, 23, 0, 1, 2, 3])
            df.loc[i, "akhir_pekan"] = int(rng.random() < .7)
            df.loc[i, "level_approval"] = 1
    df["tipe_fraud"] = "normal"
    df.loc[idx, "tipe_fraud"] = tipe
    return df


def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    df = generate_data()
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


# --------------------------------------------------------------------------- fitur
def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["rasio_harga"] = d["jumlah"] / d["harga_referensi"]
    d["dekat_ambang"] = ((d["jumlah"] >= 0.9 * BATAS) & (d["jumlah"] < BATAS)).astype(int)
    d["vendor_baru"] = (d["vendor_usia_hari"] < 30).astype(int)
    d["jam_tidak_wajar"] = ((d["jam_input"] < 6) | (d["jam_input"] > 19)).astype(int)
    d["log_jumlah"] = np.log1p(d["jumlah"])
    return d


def to_X(df: pd.DataFrame) -> pd.DataFrame:
    return add_features(df[FITUR_INPUT])[KAT + NUM]


def fmt_rp(x: float) -> str:
    """Format ringkas rupiah: Rp 49,2 jt / Rp 1,25 M."""
    x = float(x)
    if abs(x) >= 1e9:
        return f"Rp {x / 1e9:,.2f} M".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {x / 1e6:,.1f} jt".replace(",", "X").replace(".", ",").replace("X", ".")


# --------------------------------------------------------------------------- model
def _pipe(clf, scale: bool = True) -> Pipeline:
    pre = ColumnTransformer([
        ("kat", OneHotEncoder(handle_unknown="ignore"), KAT),
        ("num", StandardScaler() if scale else "passthrough", NUM)])
    return Pipeline([("pre", pre), ("clf", clf)])


def train_all(df: pd.DataFrame, seed: int = 42, fast: bool = False) -> dict:
    """Melatih 3 model, memilih terbaik (recall -> PR-AUC), menyetel threshold lewat CV."""
    X, y, tipe = to_X(df), df["is_fraud"], df["tipe_fraud"]
    Xtr, Xte, ytr, yte, _, tte = train_test_split(X, y, tipe, test_size=0.2, random_state=seed, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    rf_n, gb_n = (120, 100) if fast else (300, 200)
    models = {
        "Logistic Regression": _pipe(LogisticRegression(C=1, max_iter=3000, class_weight="balanced")),
        "Random Forest": _pipe(RandomForestClassifier(n_estimators=rf_n, class_weight="balanced",
                                                      random_state=seed, n_jobs=-1), scale=False),
        "Gradient Boosting": _pipe(GradientBoostingClassifier(n_estimators=gb_n, learning_rate=0.05,
                                                              max_depth=3, random_state=seed), scale=False),
    }
    metrik, pr_curves, probs = {}, {}, {}
    for nama, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        yp = m.predict(Xte)
        metrik[nama] = dict(akurasi=accuracy_score(yte, yp), precision=precision_score(yte, yp, zero_division=0),
                            recall=recall_score(yte, yp), f1=f1_score(yte, yp),
                            pr_auc=average_precision_score(yte, p), roc_auc=roc_auc_score(yte, p))
        pr, rc, _ = precision_recall_curve(yte, p)
        pr_curves[nama] = (np.round(pr, 4), np.round(rc, 4))
        probs[nama] = p

    terbaik = max(metrik, key=lambda n: (round(metrik[n]["recall"], 3), metrik[n]["pr_auc"]))
    model = models[terbaik]

    # threshold: precision tertinggi dengan recall CV >= 0.85 (dipilih di data train, bukan test)
    p_cv = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(ytr, p_cv)
    ok = np.where(rec[:-1] >= 0.85)[0]
    idx = ok[np.argmax(prec[:-1][ok])] if len(ok) else int(np.argmax(prec[:-1] * rec[:-1]))
    threshold = float(thr[idx])

    p_test = probs[terbaik]
    yp_thr = (p_test >= threshold).astype(int)
    cm = np.array([[np.sum((yte == a) & (yp_thr == b)) for b in (0, 1)] for a in (0, 1)])
    per_tipe = (pd.DataFrame({"tipe": tte.values, "hit": yp_thr})
                .query("tipe != 'normal'").groupby("tipe")["hit"].agg(["sum", "count"]))
    per_tipe["recall"] = per_tipe["sum"] / per_tipe["count"]

    names = [s.split("__")[-1] for s in model.named_steps["pre"].get_feature_names_out()]
    clf = model.named_steps["clf"]
    imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
    importance = pd.Series(imp, index=names).sort_values(ascending=False)

    return dict(
        model=model, threshold=threshold, nama_model=terbaik, metrik=metrik, pr_curves=pr_curves,
        cm=cm, per_tipe=per_tipe, importance=importance, y_test=yte.to_numpy(), p_test=p_test,
        metrik_thr=dict(precision=precision_score(yte, yp_thr), recall=recall_score(yte, yp_thr),
                        f1=f1_score(yte, yp_thr)),
        n_data=len(df), fraud_rate=float(y.mean()), sklearn=sklearn.__version__,
    )


def save_artifact(art: dict, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(exist_ok=True)
    joblib.dump(art, path, compress=3)


def load_artifact(path: Path = MODEL_PATH, retrain_fast: bool = True) -> dict:
    """Muat model; bila file hilang/rusak/beda versi scikit-learn, latih ulang otomatis."""
    try:
        art = joblib.load(path)
        if art.get("sklearn") == sklearn.__version__:
            return art
    except Exception:
        pass
    art = train_all(load_data(), fast=retrain_fast)
    try:
        save_artifact(art, path)
    except OSError:
        pass
    return art


# --------------------------------------------------------------------------- skoring
def red_flags(r: dict) -> list[tuple[str, str]]:
    """Penjelasan berbasis aturan (untuk interpretasi auditor, terpisah dari skor model)."""
    f = []
    rasio = r["jumlah"] / r["harga_referensi"]
    if rasio >= 1.3:
        f.append(("Indikasi mark-up", f"Harga {rasio:.2f}× harga referensi"))
    if 0.9 * BATAS <= r["jumlah"] < BATAS:
        f.append(("Mepet batas persetujuan", f"{r['jumlah'] / BATAS:.0%} dari batas {fmt_rp(BATAS)}"))
    if r["transaksi_vendor_bulan"] >= 3:
        f.append(("Vendor berulang", f"{int(r['transaksi_vendor_bulan'])} transaksi vendor sama bulan ini"))
    if r["vendor_usia_hari"] < 30:
        f.append(("Vendor baru", f"Terdaftar {int(r['vendor_usia_hari'])} hari"))
    if r["jam_input"] < 6 or r["jam_input"] > 19:
        f.append(("Input di luar jam kerja", f"Pukul {int(r['jam_input']):02d}.00"))
    if r["akhir_pekan"] == 1:
        f.append(("Input akhir pekan", "Transaksi dicatat Sabtu/Minggu"))
    if r["invoice_ganda"] == 1:
        f.append(("Invoice ganda", "Nomor invoice sama sudah pernah dibayar"))
    if r["level_approval"] == 1 and r["jumlah"] >= 0.9 * BATAS:
        f.append(("Approval minimal", "Nilai besar hanya disetujui level 1"))
    return f


def skor_df(art: dict, df: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    thr = art["threshold"] if threshold is None else threshold
    out = df.copy()
    p = art["model"].predict_proba(to_X(df))[:, 1]
    out["skor_risiko"] = p
    out["status"] = np.where(p >= thr, "Periksa", "Wajar")
    out["alasan"] = ["; ".join(t for t, _ in red_flags(r)) for r in df[FITUR_INPUT].to_dict("records")]
    return out
