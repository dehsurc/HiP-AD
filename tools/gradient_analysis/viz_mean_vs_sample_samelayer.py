"""Same layer (inter_gnn L1 K/Q): MEAN analysis vs PER-SAMPLE analysis.

Both panels use the SAME data (inter_gnn first-decoder-layer K/Q, HiP-AD 256, 18ep):
  Left  = MEAN/aggregate view  -> the averaged cosine is ~0  ("looks unrelated")
  Right = PER-SAMPLE view      -> wide +/- spread            (strong interaction)

Message: at the very same layer, summarizing by the mean hides the per-sample
interaction; the coupling is real but sign-cancels in the average.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/yongjae/e2e/HiP-AD-pcgrad/gradient_analysis_results/tsv_gradient/persample_18ep"
OUT = "/home/yongjae/e2e/HiP-AD-pcgrad/gradient_analysis_results/tsv_gradient/mean_vs_sample_samelayer.png"

m = pd.read_csv(f"{D}/per_sample_metrics.csv")
m["type"] = m["matrix"].str.extract(r"ig\d+\.(in_proj_[kqv]|out_proj)")[0]
m["ig"] = m["matrix"].str.extract(r"ig(\d+)").astype(float)[0]
kq = m[(m["ig"] == 2) & (m["type"].isin(["in_proj_k", "in_proj_q"]))]["flat_cos"].values

rng = np.random.default_rng(0)
means = np.array([rng.choice(kq, len(kq), replace=True).mean() for _ in range(3000)])  # sampling dist of the mean

XL = 0.8
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), sharex=True)

# ---- left: MEAN analysis (same layer) ----
a1.hist(means, bins=60, color="#4c72b0", alpha=.9, edgecolor="white")
a1.axvline(0, color="k", ls="--", lw=1)
a1.axvline(kq.mean(), color="crimson", lw=2, label=f"mean = {kq.mean():+.3f}")
a1.set_xlim(-XL, XL); a1.set_xlabel("cos(g_aux, g_plan)"); a1.set_ylabel("count")
a1.set_title("MEAN analysis @ inter_gnn L1 K/Q\n"
             f"averaged cosine = {kq.mean():+.3f}  ->  'looks unrelated'")
a1.legend(); a1.grid(alpha=.3)

# ---- right: PER-SAMPLE analysis (SAME layer) ----
pos = kq[kq >= 0]; neg = kq[kq < 0]
a2.hist(neg, bins=41, range=(-XL, XL), color="#c44e52", alpha=.8, edgecolor="white", label=f"cos<0 ({len(neg)/len(kq)*100:.0f}%)")
a2.hist(pos, bins=41, range=(-XL, XL), color="#55a868", alpha=.8, edgecolor="white", label=f"cos>=0 ({len(pos)/len(kq)*100:.0f}%)")
a2.axvline(0, color="k", ls="--", lw=1)
a2.axvline(kq.mean(), color="crimson", lw=2, label=f"mean = {kq.mean():+.3f}")
a2.set_xlim(-XL, XL); a2.set_xlabel("cos(g_aux, g_plan)")
a2.set_title("PER-SAMPLE analysis @ inter_gnn L1 K/Q (SAME layer)\n"
             f"std {kq.std():.3f}, {(kq<0).mean()*100:.0f}% negative  ->  strong interaction")
a2.legend(); a2.grid(alpha=.3)

fig.suptitle("Same layer (inter_gnn L1 K/Q): the mean says ~0 (left), but per-sample reveals strong +/- coupling that cancels (right)",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT, dpi=140)
print("saved", OUT)
print(f"inter_gnn L1 K/Q: mean {kq.mean():+.4f}  std {kq.std():.4f}  frac_neg {(kq<0).mean():.2f}  n {len(kq)}")
