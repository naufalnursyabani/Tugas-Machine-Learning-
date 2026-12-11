"""BudgetGuard - Deteksi Fraud Anggaran berbasis Machine Learning.
Jalankan: streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import fraud_core as fc

st.set_page_config(page_title="BudgetGuard · Deteksi Fraud Anggaran", page_icon="🛡️",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- gaya
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }

.hero { background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%);
        padding: 2.1rem 2.4rem; border-radius: 22px; color: #fff; margin-bottom: 1.4rem;
        box-shadow: 0 12px 30px -12px rgba(79,70,229,.55); }
.hero h1 { margin: 0; font-size: 2.2rem; font-weight: 800; letter-spacing: -.02em; color:#fff; }
.hero p  { margin: .5rem 0 0; font-size: 1.02rem; opacity: .92; max-width: 760px; color:#fff; }
.hero .pill { display:inline-block; margin-top:1rem; margin-right:.4rem; padding:.28rem .8rem;
        border-radius:999px; background:rgba(255,255,255,.18); font-size:.8rem; font-weight:500; }

.kpi { background: rgba(255,255,255,.85); border: 1px solid rgba(99,102,241,.18); border-radius: 18px;
       padding: 1rem 1.2rem; box-shadow: 0 4px 14px -8px rgba(15,23,42,.18); }
.kpi .l { font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; opacity:.62; font-weight:600; }
.kpi .v { font-size:1.75rem; font-weight:800; letter-spacing:-.02em; margin-top:.15rem; }
.kpi .s { font-size:.8rem; opacity:.62; margin-top:.1rem; }

.card { background: rgba(255,255,255,.85); border: 1px solid rgba(99,102,241,.18); border-radius: 18px;
        padding: 1.1rem 1.3rem; box-shadow: 0 4px 14px -8px rgba(15,23,42,.18); }
.badge { display:inline-block; padding:.45rem 1.1rem; border-radius:999px; font-weight:700; font-size:1rem; }
.badge.red   { background:rgba(239,68,68,.12);  color:#dc2626; border:1px solid rgba(239,68,68,.4); }
.badge.green { background:rgba(16,185,129,.12); color:#059669; border:1px solid rgba(16,185,129,.4); }
.chip { display:inline-block; padding:.3rem .75rem; margin:.2rem .25rem .2rem 0; border-radius:999px;
        font-size:.82rem; background:rgba(245,158,11,.13); color:#b45309; border:1px solid rgba(245,158,11,.4); }
.chip small { opacity:.75; }
.section-title { font-size:1.15rem; font-weight:700; margin:.2rem 0 .6rem; letter-spacing:-.01em; }

button[data-baseweb="tab"] { font-weight:600; }
div[data-testid="stSidebar"] { border-right: 1px solid rgba(99,102,241,.15); }
</style>
""", unsafe_allow_html=True)


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter"),
                      legend=dict(orientation="h", y=-0.2))
    return fig


# ----------------------------------------------------------------------------- data & model
@st.cache_resource(show_spinner="Menyiapkan model… (hanya sekali)")
def get_artifact():
    return fc.load_artifact()


@st.cache_data(show_spinner=False)
def get_data():
    return fc.load_data()


@st.cache_data(show_spinner="Menghitung skor risiko…")
def get_scored(thr: float):
    return fc.skor_df(get_artifact(), get_data(), thr)


art = get_artifact()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🛡️ BudgetGuard")
    st.caption("Skrining fraud anggaran & pengadaan")
    st.divider()
    thr = st.slider("Ambang risiko (threshold)", 0.05, 0.95, float(round(art["threshold"], 2)), 0.01,
                    help="Transaksi dengan skor ≥ ambang ditandai 'Periksa'. Turunkan untuk menjaring lebih banyak "
                         "(recall naik, alarm palsu naik); naikkan untuk lebih selektif.")
    st.caption(f"Default hasil tuning: **{art['threshold']:.2f}**")
    st.divider()
    st.markdown(f"**Model:** {art['nama_model']}")
    st.markdown(f"**Recall uji:** {art['metrik_thr']['recall']:.0%}  \n**Precision uji:** {art['metrik_thr']['precision']:.0%}")
    st.divider()
    st.caption("⚠️ Skor adalah alat **prioritisasi audit**, bukan vonis fraud. Data demo bersifat sintetis.")

# ----------------------------------------------------------------------------- hero
st.markdown(f"""
<div class="hero">
  <h1>🛡️ BudgetGuard</h1>
  <p>Deteksi dini transaksi anggaran yang mencurigakan: mark-up harga, pemecahan paket,
  invoice ganda, dan vendor fiktif, dengan skor risiko dan penjelasan <i>red flag</i> untuk auditor.</p>
  <span class="pill">🤖 {art['nama_model']}</span><span class="pill">📊 {art['n_data']:,} transaksi latih</span>
  <span class="pill">🎯 Recall {art['metrik_thr']['recall']:.0%}</span>
</div>
""".replace(",", "."), unsafe_allow_html=True)

tab_dash, tab_cek, tab_batch, tab_model, tab_about = st.tabs(
    ["📊 Dashboard", "🔍 Cek Transaksi", "📁 Audit Massal", "🧠 Performa Model", "ℹ️ Tentang"])

# ============================================================================= DASHBOARD
with tab_dash:
    d = get_scored(thr)
    flagged = d[d["status"] == "Periksa"]
    c1, c2, c3, c4 = st.columns(4)
    with c1: kpi("Total transaksi", f"{len(d):,}".replace(",", "."), "data sampel demo")
    with c2: kpi("Total nilai", fc.fmt_rp(d["jumlah"].sum()), "seluruh transaksi")
    with c3: kpi("Ditandai 'Periksa'", f"{len(flagged):,}".replace(",", "."), f"{len(flagged) / len(d):.1%} dari transaksi")
    with c4: kpi("Nilai berisiko", fc.fmt_rp(flagged["jumlah"].sum()), f"{flagged['jumlah'].sum() / d['jumlah'].sum():.1%} dari total nilai")
    st.write("")

    a, b = st.columns(2)
    with a:
        g = flagged.groupby("kategori").size().reset_index(name="jumlah_ditandai").sort_values("jumlah_ditandai")
        fig = px.bar(g, x="jumlah_ditandai", y="kategori", orientation="h", title="Transaksi ditandai per kategori",
                     color="jumlah_ditandai", color_continuous_scale=["#c7d2fe", "#6366f1", "#7c3aed"])
        fig.update_coloraxes(showscale=False); fig.update_layout(xaxis_title=None, yaxis_title=None)
        st.plotly_chart(style(fig), key="dash_kat")
    with b:
        g = flagged.groupby("bulan").size().reindex(range(1, 13), fill_value=0).reset_index(name="n")
        fig = px.area(g, x="bulan", y="n", title="Tren transaksi ditandai per bulan", markers=True)
        fig.update_traces(line_color="#7c3aed", fillcolor="rgba(124,58,237,.18)")
        fig.update_layout(xaxis=dict(dtick=1, title="Bulan"), yaxis_title=None)
        st.plotly_chart(style(fig), key="dash_bulan")

    a, b = st.columns([3, 2])
    with a:
        s = d.sample(min(2500, len(d)), random_state=1).copy()
        s["jumlah_jt"] = s["jumlah"] / 1e6
        s["rasio_harga"] = s["jumlah"] / s["harga_referensi"]
        fig = px.scatter(s, x="jumlah_jt", y="rasio_harga", color="status", opacity=.7,
                         color_discrete_map={"Wajar": "#a5b4fc", "Periksa": "#ef4444"},
                         title="Peta risiko: nilai transaksi vs rasio harga",
                         labels={"jumlah_jt": "Nilai (Rp juta)", "rasio_harga": "Rasio harga / referensi"},
                         hover_data=["kategori", "departemen"])
        fig.add_vline(x=fc.BATAS / 1e6, line_dash="dash", line_color="#475569",
                      annotation_text="Batas Rp50 jt", annotation_position="top")
        fig.add_hline(y=1.3, line_dash="dot", line_color="#f59e0b", annotation_text="Mark-up ≥ 1,3×")
        st.plotly_chart(style(fig, 380), key="dash_scatter")
    with b:
        fig = px.histogram(d, x="skor_risiko", nbins=40, title="Sebaran skor risiko", log_y=True,
                           color_discrete_sequence=["#6366f1"])
        fig.add_vline(x=thr, line_dash="dash", line_color="#ef4444", annotation_text="Ambang")
        fig.update_layout(xaxis_title="Skor risiko", yaxis_title="Jumlah (log)")
        st.plotly_chart(style(fig, 380), key="dash_hist")

    st.markdown('<div class="section-title">🚩 Transaksi berisiko tertinggi</div>', unsafe_allow_html=True)
    top = flagged.sort_values("skor_risiko", ascending=False).head(15)[
        ["departemen", "kategori", "jumlah", "skor_risiko", "alasan"]]
    st.dataframe(top, hide_index=True, column_config={
        "jumlah": st.column_config.NumberColumn("Nilai (Rp)", format="%,.0f"),
        "skor_risiko": st.column_config.ProgressColumn("Skor risiko", min_value=0, max_value=1, format="%.2f"),
        "alasan": st.column_config.TextColumn("Red flag", width="large")})

# ============================================================================= CEK TRANSAKSI
PRESET = {
    "✍️ Isi manual": dict(dep="Umum", kat="ATK", bulan=6, ref=8.0, jml=8.3, usia=1500, trx=1, jam=10, wk=False, app=2, dbl=False),
    "✅ Contoh wajar": dict(dep="Keuangan", kat="Konsumsi", bulan=4, ref=12.0, jml=12.4, usia=2100, trx=1, jam=10, wk=False, app=2, dbl=False),
    "🚩 Contoh pemecahan paket": dict(dep="IT", kat="Peralatan IT", bulan=9, ref=48.0, jml=49.2, usia=900, trx=5, jam=15, wk=False, app=1, dbl=False),
    "🚩 Contoh mark-up harga": dict(dep="PU", kat="Jasa Konsultan", bulan=12, ref=55.0, jml=118.0, usia=1300, trx=1, jam=11, wk=False, app=2, dbl=False),
    "🚩 Contoh vendor fiktif": dict(dep="Umum", kat="Pemeliharaan", bulan=7, ref=30.0, jml=33.0, usia=7, trx=1, jam=23, wk=True, app=1, dbl=False),
}

with tab_cek:
    left, right = st.columns([5, 4], gap="large")
    with left:
        st.markdown('<div class="section-title">Data transaksi</div>', unsafe_allow_html=True)
        pilih = st.selectbox("Mulai dari contoh", list(PRESET))
        p, k = PRESET[pilih], pilih  # key per preset agar nilai widget ikut berganti
        c1, c2 = st.columns(2)
        dep = c1.selectbox("Departemen", fc.DEPARTEMEN, fc.DEPARTEMEN.index(p["dep"]), key=f"dep{k}")
        kat = c2.selectbox("Kategori belanja", fc.KATEGORI, fc.KATEGORI.index(p["kat"]), key=f"kat{k}")
        c1, c2 = st.columns(2)
        jml = c1.number_input("Nilai transaksi (Rp juta)", 0.1, 5000.0, float(p["jml"]), 0.1, key=f"jml{k}")
        ref = c2.number_input("Harga referensi pasar (Rp juta)", 0.1, 5000.0, float(p["ref"]), 0.1, key=f"ref{k}",
                              help="Estimasi harga wajar dari survei harga / e-katalog.")
        c1, c2, c3 = st.columns(3)
        bulan = c1.selectbox("Bulan", list(range(1, 13)), p["bulan"] - 1, key=f"bln{k}")
        jam = c2.number_input("Jam input (0-23)", 0, 23, int(p["jam"]), key=f"jam{k}")
        app = c3.selectbox("Level approval", [1, 2, 3], p["app"] - 1, key=f"app{k}")
        c1, c2 = st.columns(2)
        usia = c1.number_input("Usia vendor (hari)", 0, 20000, int(p["usia"]), key=f"usia{k}")
        trx = c2.number_input("Transaksi vendor ini bulan ini", 1, 50, int(p["trx"]), key=f"trx{k}")
        c1, c2 = st.columns(2)
        wk = c1.toggle("Diinput di akhir pekan", p["wk"], key=f"wk{k}")
        dbl = c2.toggle("Invoice ganda", p["dbl"], key=f"dbl{k}")

    row = dict(departemen=dep, kategori=kat, bulan=int(bulan), harga_referensi=ref * 1e6, jumlah=jml * 1e6,
               vendor_usia_hari=float(usia), transaksi_vendor_bulan=int(trx), jam_input=float(jam),
               akhir_pekan=int(wk), level_approval=int(app), invoice_ganda=int(dbl))
    hasil = fc.skor_df(art, pd.DataFrame([row]), thr).iloc[0]
    skor = float(hasil["skor_risiko"])
    periksa = hasil["status"] == "Periksa"
    flags = fc.red_flags(row)

    with right:
        st.markdown('<div class="section-title">Hasil analisis</div>', unsafe_allow_html=True)
        warna = "#ef4444" if periksa else "#10b981"
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=skor * 100, number=dict(suffix="%", font=dict(size=44, family="Inter")),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=warna, thickness=.28),
                       steps=[dict(range=[0, thr * 100], color="rgba(16,185,129,.15)"),
                              dict(range=[thr * 100, 100], color="rgba(239,68,68,.15)")],
                       threshold=dict(line=dict(color="#0f172a", width=3), thickness=.85, value=thr * 100)),
            title=dict(text="Skor risiko fraud", font=dict(size=15))))
        st.plotly_chart(style(fig, 270), key="gauge")
        if periksa:
            st.markdown('<span class="badge red">🚨 PERIKSA: risiko tinggi</span>', unsafe_allow_html=True)
            st.caption("Rekomendasi: verifikasi dokumen, bandingkan harga pasar, dan konfirmasi vendor.")
        else:
            st.markdown('<span class="badge green">✅ WAJAR: risiko rendah</span>', unsafe_allow_html=True)
            st.caption("Tidak ada pola fraud yang menonjol pada transaksi ini.")
        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Rasio harga", f"{jml / ref:.2f}×", f"{(jml / ref - 1):+.0%} vs referensi", delta_color="inverse")
        m2.metric("Jarak ke batas Rp50 jt", fc.fmt_rp(fc.BATAS - row["jumlah"]) if row["jumlah"] < fc.BATAS else "Di atas batas")
        st.markdown("**Red flag terdeteksi**")
        if flags:
            st.markdown("".join(f'<span class="chip">{t} · <small>{dtl}</small></span>' for t, dtl in flags),
                        unsafe_allow_html=True)
        else:
            st.caption("Tidak ada red flag aturan yang terpicu.")

# ============================================================================= AUDIT MASSAL
with tab_batch:
    st.markdown('<div class="section-title">Unggah daftar transaksi untuk diskor sekaligus</div>', unsafe_allow_html=True)
    wajib = fc.FITUR_INPUT
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("File CSV", type="csv", help="Kolom wajib: " + ", ".join(wajib))
    with c2:
        st.markdown("**Belum punya file?**")
        contoh = (fc.ROOT / "data" / "contoh_batch.csv")
        if contoh.exists():
            st.download_button("⬇️ Unduh templat contoh", contoh.read_bytes(), "contoh_batch.csv", "text/csv")
        pakai_contoh = st.toggle("Pakai data contoh bawaan", value=up is None)

    sumber = None
    if up is not None:
        sumber = pd.read_csv(up)
    elif pakai_contoh and contoh.exists():
        sumber = pd.read_csv(contoh)

    if sumber is not None:
        hilang = [c for c in wajib if c not in sumber.columns]
        if hilang:
            st.error("Kolom wajib belum ada: " + ", ".join(hilang))
        else:
            num_cols = [c for c in wajib if c not in fc.KAT]
            sumber[num_cols] = sumber[num_cols].apply(pd.to_numeric, errors="coerce")
            bersih = sumber.dropna(subset=wajib).reset_index(drop=True)
            if len(bersih) < len(sumber):
                st.warning(f"{len(sumber) - len(bersih)} baris dilewati karena nilainya kosong/tidak valid.")
            res = fc.skor_df(art, bersih, thr)
            n_flag = int((res["status"] == "Periksa").sum())
            c1, c2, c3 = st.columns(3)
            with c1: kpi("Transaksi diperiksa", f"{len(res):,}".replace(",", "."))
            with c2: kpi("Ditandai 'Periksa'", f"{n_flag}", f"{n_flag / max(len(res), 1):.1%}")
            with c3: kpi("Nilai ditandai", fc.fmt_rp(res.loc[res.status == 'Periksa', 'jumlah'].sum()))
            st.write("")
            f1, f2 = st.columns([1, 2])
            hanya = f1.toggle("Hanya yang ditandai", value=True)
            tampil = res[res["status"] == "Periksa"] if hanya else res
            tampil = tampil.sort_values("skor_risiko", ascending=False)
            kolom = ["status", "skor_risiko", "departemen", "kategori", "jumlah", "alasan"]
            st.dataframe(tampil[kolom], hide_index=True, column_config={
                "skor_risiko": st.column_config.ProgressColumn("Skor risiko", min_value=0, max_value=1, format="%.2f"),
                "jumlah": st.column_config.NumberColumn("Nilai (Rp)", format="%,.0f"),
                "alasan": st.column_config.TextColumn("Red flag", width="large")})
            st.download_button("⬇️ Unduh hasil (CSV)", res.sort_values("skor_risiko", ascending=False).to_csv(index=False).encode(),
                               "hasil_skor_fraud.csv", "text/csv", type="primary")
    else:
        st.info("Unggah file CSV atau aktifkan data contoh untuk memulai.")

# ============================================================================= PERFORMA MODEL
with tab_model:
    st.markdown('<div class="section-title">Perbandingan model (data uji 20%)</div>', unsafe_allow_html=True)
    tbl = pd.DataFrame(art["metrik"]).T[["akurasi", "precision", "recall", "f1", "pr_auc", "roc_auc"]]
    tbl.columns = ["Akurasi", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"]
    st.dataframe(tbl.style.format("{:.3f}").highlight_max(axis=0, color="#c7d2fe"))
    st.caption(f"Model terpilih: **{art['nama_model']}** (recall tertinggi, lalu PR-AUC). Data tidak seimbang "
               f"({art['fraud_rate']:.0%} fraud), sehingga akurasi bukan metrik utama.")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for n, (pr, rc) in art["pr_curves"].items():
            fig.add_trace(go.Scatter(x=rc, y=pr, mode="lines", name=n, line=dict(width=3 if n == art["nama_model"] else 1.5)))
        fig.update_layout(title="Kurva Precision-Recall", xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(style(fig, 360), key="pr")
    with b:
        imp = art["importance"].head(10).iloc[::-1]
        imp.index = [fc.NAMA_FITUR.get(i, i) for i in imp.index]
        fig = px.bar(imp, orientation="h", title="10 fitur paling berpengaruh", color_discrete_sequence=["#6366f1"])
        fig.update_layout(showlegend=False, xaxis_title="Pentingnya fitur", yaxis_title=None)
        st.plotly_chart(style(fig, 360), key="imp")

    st.markdown('<div class="section-title">🎚️ Simulator ambang risiko</div>', unsafe_allow_html=True)
    t = st.slider("Ambang yang disimulasikan", 0.05, 0.95, float(thr), 0.01, key="sim")
    yt, pt = art["y_test"], art["p_test"]
    yp = (pt >= t).astype(int)
    tp, fp, fn = int(((yp == 1) & (yt == 1)).sum()), int(((yp == 1) & (yt == 0)).sum()), int(((yp == 0) & (yt == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall", f"{rec:.1%}"); m2.metric("Precision", f"{prec:.1%}")
    m3.metric("Fraud tertangkap", f"{tp} / {tp + fn}"); m4.metric("Alarm palsu", fp)

    a, b = st.columns(2)
    with a:
        cm = art["cm"]
        fig = px.imshow(cm, text_auto=True, x=["Pred Wajar", "Pred Fraud"], y=["Aktual Wajar", "Aktual Fraud"],
                        color_continuous_scale=["#eef2ff", "#6366f1"], title=f"Confusion matrix (ambang {art['threshold']:.2f})")
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(style(fig, 320), key="cm")
    with b:
        pt_df = art["per_tipe"].reset_index()
        pt_df["tipe"] = pt_df["tipe"].map({"markup": "Mark-up", "splitting": "Pemecahan paket", "ganda": "Invoice ganda", "ghost": "Vendor fiktif"})
        fig = px.bar(pt_df, x="tipe", y="recall", text=pt_df["recall"].map("{:.0%}".format), title="Recall per tipe fraud",
                     color_discrete_sequence=["#7c3aed"])
        fig.update_layout(yaxis=dict(range=[0, 1.05], tickformat=".0%", title=None), xaxis_title=None)
        st.plotly_chart(style(fig, 320), key="tipe")

# ============================================================================= TENTANG
with tab_about:
    a, b = st.columns(2)
    with a:
        st.markdown("""
<div class="card">

**Cara kerja**

1. Data transaksi dibersihkan dan diperkaya fitur turunan (rasio harga, jarak ke batas persetujuan, vendor baru, jam tidak wajar).
2. Tiga model dilatih dan dibandingkan; yang dipilih memiliki **recall** tertinggi karena fraud yang lolos lebih mahal daripada alarm palsu.
3. Ambang risiko disetel lewat *cross-validation* pada data latih agar recall tetap tinggi tanpa membanjiri auditor.
4. Setiap transaksi mendapat **skor 0-100%** plus daftar *red flag* berbasis aturan untuk membantu interpretasi.
</div>""", unsafe_allow_html=True)
    with b:
        st.markdown("""
<div class="card">

**Pola fraud yang dideteksi**

| Pola | Ciri |
|---|---|
| Mark-up harga | Harga ≥ 1,3× referensi pasar |
| Pemecahan paket | Nilai 90-99% dari batas Rp50 jt, vendor berulang |
| Invoice ganda | Nomor invoice yang sama dibayar lagi |
| Vendor fiktif | Vendor baru, input malam/akhir pekan |
</div>""", unsafe_allow_html=True)
    st.write("")
    st.warning("**Keterbatasan:** data demo bersifat sintetis sehingga performa pada data nyata akan lebih rendah. "
               "Skor risiko hanya memprioritaskan pemeriksaan dan tidak membuktikan adanya kecurangan. "
               "Model perlu dilatih ulang berkala karena pola fraud berubah.", icon="⚠️")
