"""Mean-0 hides local interaction: global vs inter_gnn L2 K/Q per-sample cosine.

Left : global per-sample cos(g_aux, g_plan) over ALL shared params -> tight at 0
       ("looks like no relationship").
Right: inter_gnn layer-2 K/Q projections per-sample cos -> WIDE +/- spread, mean~0
       (strong sample-level interaction that sign-cancels).

Message: mean 0 does not imply no relationship; averaging hides local/per-sample
coupling. Data from tsv_gradient/persample_18ep (HiP-AD 256, 18ep).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/yongjae/e2e/HiP-AD-pcgrad/gradient_analysis_results/tsv_gradient/persample_18ep"
OUT = "/home/yongjae/e2e/HiP-AD-pcgrad/gradient_analysis_results/tsv_gradient/local_vs_global.png"

g = pd.read_csv(f"{D}/per_sample_global.csv")            # sample,aux,flat_cos,...
m = pd.read_csv(f"{D}/per_sample_metrics.csv")           # matrix,aux,flat_cos,...,sample

glob = g["flat_cos"].values                              # all aux pooled
kq = m[m["matrix"].isin(["ig2.in_proj_k", "ig2.in_proj_q"])]["flat_cos"].values

XL = 0.8
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), sharey=False)

# ---- left: global ----
a1.hist(glob, bins=41, range=(-XL, XL), color="#4c72b0", alpha=.85, edgecolor="white")
a1.axvline(0, color="k", ls="--", lw=1)
a1.axvline(glob.mean(), color="crimson", lw=2, label=f"mean = {glob.mean():+.3f}")
a1.set_xlim(-XL, XL); a1.set_xlabel("cos(g_aux, g_plan)"); a1.set_ylabel("count")
a1.set_title(f"GLOBAL (all shared params)\nmean {glob.mean():+.3f}, std {glob.std():.3f}"
             f"  -> tight at 0, 'looks unrelated'")
a1.legend(); a1.grid(alpha=.3)

# ---- right: inter_gnn L2 K/Q ----
pos = kq[kq >= 0]; neg = kq[kq < 0]
a2.hist(neg, bins=41, range=(-XL, XL), color="#c44e52", alpha=.8, edgecolor="white", label=f"cos<0 ({len(neg)/len(kq)*100:.0f}%)")
a2.hist(pos, bins=41, range=(-XL, XL), color="#55a868", alpha=.8, edgecolor="white", label=f"cos>=0 ({len(pos)/len(kq)*100:.0f}%)")
a2.axvline(0, color="k", ls="--", lw=1)
a2.axvline(kq.mean(), color="crimson", lw=2, label=f"mean = {kq.mean():+.3f}")
a2.set_xlim(-XL, XL); a2.set_xlabel("cos(g_aux, g_plan)")
a2.set_title(f"inter_gnn L2  K/Q projections\nmean {kq.mean():+.3f}, std {kq.std():.3f}"
             f"  -> WIDE +/- spread that cancels")
a2.legend(); a2.grid(alpha=.3)

fig.suptitle("Mean ~ 0 hides local/sample interaction  "
             f"(global std {glob.std():.3f}  vs  ig-L2 K/Q std {kq.std():.3f}, ~{kq.std()/glob.std():.0f}x wider)",
             fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=140)
print("saved", OUT)
print(f"global: mean {glob.mean():+.4f} std {glob.std():.4f} n {len(glob)}")
print(f"ig2 K/Q: mean {kq.mean():+.4f} std {kq.std():.4f} n {len(kq)} frac_neg {(kq<0).mean():.2f}")
