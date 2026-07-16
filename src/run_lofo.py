import matplotlib
matplotlib.use("Agg")
import shutil, os, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from nids_extensions import lofo_evaluate, RANDOM_STATE
from sklearn.ensemble import RandomForestClassifier

if os.path.exists("results_lofo.csv") and not os.path.exists("results_lofo_prepatch.csv"):
    shutil.copy("results_lofo.csv", "results_lofo_prepatch.csv")

train = pd.read_parquet("train.parquet"); test = pd.read_parquet("test.parquet")
df_all = pd.concat([train, test], ignore_index=True)
HARD_EXCLUDE = ["Flow ID","Src IP","Source IP","Dst IP","Destination IP","Timestamp","source_file"]
SERVICE_IDENTITY = ["Dst Port","Destination Port","Src Port","Source Port","Protocol"]
numeric = train.select_dtypes(include=[np.number]).columns
FEATURES_FULL   = [c for c in numeric if c != "is_attack" and c not in HARD_EXCLUDE]
FEATURES_STRICT = [c for c in FEATURES_FULL if c not in SERVICE_IDENTITY]

def rf_train(X, y):
    m = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                               random_state=RANDOM_STATE, n_jobs=-1)
    m.fit(X, y); return m

LOFO_FAMILIES = ["DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "Bot"]
frames = []
for fs_name, feats in [("STRICT", FEATURES_STRICT), ("FULL", FEATURES_FULL)]:
    t0 = time.perf_counter()
    r = lofo_evaluate(rf_train, lambda m, X: m.predict_proba(X)[:, 1],
                      df_all, LOFO_FAMILIES, feats, operating_fpr=0.01)
    r.insert(0, "feature_set", fs_name)
    frames.append(r)
    print(f"LOFO {fs_name}: {time.perf_counter()-t0:.0f}s", flush=True)

lofo_all = pd.concat(frames, ignore_index=True)
lofo_all.round(4).to_csv("results_lofo.csv", index=False)

piv = lofo_all.pivot(index="held_out_family", columns="feature_set",
                     values="detection_rate_unseen")
ax = piv.plot(kind="bar", figsize=(9,5), rot=20)
ax.set_ylabel("detection rate on UNSEEN family @ 1% FPR")
ax.set_title("Zero-day generalization: STRICT vs FULL (RF)")
ax.axhline(1.0, color="k", lw=0.5, ls="--")
plt.tight_layout(); plt.savefig("fig_lofo_strict_vs_full.png", dpi=150)
print(lofo_all.round(4).to_string())
print("DONE")
