"""Melatih ulang model & menyimpan ke models/. Jalankan: python train_model.py"""
import json
import fraud_core as fc

if not fc.DATA_PATH.exists():
    fc.DATA_PATH.parent.mkdir(exist_ok=True)
    fc.generate_data().to_csv(fc.DATA_PATH, index=False)
    print("Dataset sintetis dibuat:", fc.DATA_PATH)

df = fc.load_data()
art = fc.train_all(df)
fc.save_artifact(art)

for n, m in art["metrik"].items():
    print(f"{n:20s} | Precision={m['precision']:.3f} Recall={m['recall']:.3f} F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f}")
print(f"\nModel terbaik: {art['nama_model']} | threshold={art['threshold']:.3f}")
print("Pada threshold terpilih:", {k: round(v, 3) for k, v in art["metrik_thr"].items()})

with open(fc.ROOT / "models" / "metrik_fraud.json", "w") as f:
    json.dump({"terbaik": art["nama_model"], "threshold": art["threshold"],
               "metrik": art["metrik"], "pada_threshold": art["metrik_thr"]}, f, indent=2)
