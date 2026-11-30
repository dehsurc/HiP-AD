"""inter_gnn-only view: averaging hides where the interaction lives.

(a) inter_gnn AGGREGATED (all matrices/layers pooled)  -> std ~0.07, still tight-ish
(b) inter_gnn L2 (shallowest) K/Q                       -> std ~0.20, WIDE +/- spread
(c) K/Q cos std vs decoder depth                        -> only the FIRST layer is wide

Message: even restricting to inter_gnn (not all shared params), aggregating over
matrices/layers hides the interaction; it is concentrated in the shallowest
inter_gnn K/Q and sign-cancels. Data: tsv_gradient/persample_18ep (HiP-AD 256, 18ep).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/home/yongjae/e2e/HiP-AD-pcgrad/gradient_analysis_results/tsv_gradient/persample_18ep"
OUT = "/home/yongjae/e2e/HiP-AD-pcgrad/gradient_analysis_results/tsv_gradient/intergnn_local.png"

m = pd.read_csv(f"{D}/per_sample_metrics.csv")
g = pd.read_csv(f"{D}/per_sample_global.csv")
m["type"] = m["matrix"].str.extract(r"ig\d+\.(in_proj_[kqv]|out_proj)")[0]
m["ig"] = m["matrix"].str.extract(r"ig(\d+)").astype(float)[0]

glob = g["flat_cos"].values
ig_all = m[m["type"].notna()]["flat_cos"].values
kq = m[m["type"].isin(["in_proj_k", "in_proj_q"])]
ig2_kq = kq[kq["ig"] == 2]["flat_cos"].values
depth = kq.groupby("ig")["flat_cos"].std().sort_index()

XL = 0.8
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 4.8))

# (a) inter_gnn aggregated
a1.hist(ig_all, bins=41, range=(-XL, XL), color="#8172b3", alpha=.85, edgecolor="white")
a1.axvline(0, color="k", ls="--", lw=1)
a1.axvline(ig_all.mean(), color="crimson", lw=2, label=f"mean {ig_all.mean():+.3f}")
a1.set_xlim(-XL, XL); a1.set_xlabel("cos(g_aux, g_plan)"); a1.set_ylabel("count")
a1.set_title(f"(a) inter_gnn ONLY, all matrices/layers pooled\n"
             f"std {ig_all.std():.3f}  (global-all-params std {glob.std():.3f})")
a1.legend(); a1.grid(alpha=.3)

# (b) ig2 K/Q
pos = ig2_kq[ig2_kq >= 0]; neg = ig2_kq[ig2_kq < 0]
a2.hist(neg, bins=41, range=(-XL, XL), color="#c44e52", alpha=.8, edgecolor="white", label=f"cos<0 ({len(neg)/len(ig2_kq)*100:.0f}%)")
a2.hist(pos, bins=41, range=(-XL, XL), color="#55a868", alpha=.8, edgecolor="white", label=f"cos>=0 ({len(pos)/len(ig2_kq)*100:.0f}%)")
a2.axvline(0, color="k", ls="--", lw=1)
a2.axvline(ig2_kq.mean(), color="crimson", lw=2, label=f"mean {ig2_kq.mean():+.3f}")
a2.set_xlim(-XL, XL); a2.set_xlabel("cos(g_aux, g_plan)")
a2.set_title(f"(b) inter_gnn L2 (first decoder layer) K/Q\n"
             f"std {ig2_kq.std():.3f}  -> WIDE +/- spread, cancels")
a2.legend(); a2.grid(alpha=.3)

# (c) depth trend
labs = [f"L{i+1}" for i in range(len(depth))]
a3.bar(labs, depth.values, color=["#c44e52"] + ["#4c72b0"] * (len(depth) - 1))
a3.set_xlabel("inter_gnn by decoder depth (shallow -> deep)")
a3.set_ylabel("cos std (K/Q)")
a3.set_title("(c) only the SHALLOWEST inter_gnn K/Q is wide\n(deeper layers: tasks already separated)")
a3.grid(alpha=.3, axis="y")

fig.suptitle("inter_gnn-only: interaction is real but concentrated in the first layer's K/Q, "
             "hidden by any averaging (mean ~ 0 everywhere)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT, dpi=140)
print("saved", OUT)
print(f"global std {glob.std():.4f} | inter_gnn-all std {ig_all.std():.4f} | ig2 K/Q std {ig2_kq.std():.4f}")
print("depth K/Q std:", {f'L{i+1}': round(v,4) for i,v in enumerate(depth.values)})
