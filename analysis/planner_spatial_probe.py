"""Analysis A (spatial) -- does the planner attend to the RIGHT agents?

Correlates the planner's inter_gnn attention over the 900 det queries with
each query's (a) detection confidence and (b) distance-to-ego. Resolves the
"diffuse over 900 slots" ambiguity: if attention concentrates on high-conf /
near agents, the planner IS selective on real, relevant objects.

Reuses the attention-capture monkey-patch from planner_attention_probe.
"""
import os, sys, math
import numpy as np
import torch

REPO = "/home/yongjae/e2e/HiP-AD-revision"
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/tools")
sys.path.insert(0, REPO + "/analysis")

import planner_attention_probe as pap  # applies the attention monkey-patch on import
from planner_attention_probe import MultiheadFlashAttention, _CAP
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector
from mmcv.parallel import scatter
from scipy.stats import spearmanr

CFG = "projects/configs/experiments/E2_E1_stage2_18ep_new.py"
CKPT = "/home/yongjae/e2e/HiP-AD/ckpts/rev_nusc/70+stage2_18ep.pth"
LAYER = int(os.environ.get("LAYER", "5"))   # agent-heavy layer (0 or 5)
N = int(os.environ.get("N_SCENES", "150"))


def main():
    cfg = Config.fromfile(CFG)
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, CKPT, map_location="cpu")
    model.to("cuda:0").eval()
    dec = model.head.onedecoder_head

    # hook last det refine -> (anchor, cls) per query
    refine_cache = {}
    def refine_hook(mod, inp, out):
        # out: (anchor, cls, ...) ; anchor [b,N,box], cls [b,N,num_cls]
        refine_cache["anchor"] = out[0].detach().float().cpu()
        refine_cache["cls"] = out[1].detach().float().cpu() if out[1] is not None else None
    dec.det_refine[-1].register_forward_hook(refine_hook)

    from projects.mmdet3d_plugin.datasets.builder import build_dataloader as bdl
    from mmdet.datasets import build_dataset
    cfg.data.val.test_mode = True
    ds = build_dataset(cfg.data.val)
    dl = bdl(ds, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    attn_mods = [m for m in model.modules() if isinstance(m, MultiheadFlashAttention)]

    sp_conf, sp_dist = [], []          # per-scene Spearman corr
    lift_conf, lift_dist = [], []      # attn-weighted mean vs plain mean
    top_masses = {10: [], 30: [], 50: []}
    conf_bins = np.array([0, .1, .2, .3, .5, 1.01]); conf_attn = {i: [] for i in range(len(conf_bins) - 1)}
    dist_bins = np.array([0, 10, 20, 30, 50, 1e4]);   dist_attn = {i: [] for i in range(len(dist_bins) - 1)}
    sec = total = None

    for n, data in enumerate(dl):
        if n >= N: break
        refine_cache.clear()
        for m in attn_mods:
            if hasattr(m, "_attn_cache"): del m._attn_cache
        data = scatter(data, [0])[0]
        _CAP["on"] = True
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        _CAP["on"] = False
        if sec is None:
            sec = dec.num_anchor_section; total = int(dec.total_num_anchor)
            ds_, de_ = map(int, sec["det"]); ps_, pe_ = map(int, sec["plan"])
        inter = [m for m in attn_mods if getattr(m, "_attn_cache", None) is not None and m._attn_cache.shape[-1] == total]
        if len(inter) != 6 or "anchor" not in refine_cache: continue
        A = inter[LAYER]._attn_cache[0].mean(0)         # [Sq,Sk]
        a = A[ps_:pe_, ds_:de_].mean(0).numpy()         # planner->agent attention, [900]
        a = a / (a.sum() + 1e-9)
        anchor = refine_cache["anchor"][0]              # [900, box]
        cls = refine_cache["cls"][0]                    # [900, num_cls]
        if anchor.shape[0] != (de_ - ds_):              # align guard
            continue
        conf = torch.sigmoid(cls).max(-1).values.numpy()          # [900]
        dist = torch.norm(anchor[:, :2], dim=-1).numpy()          # xy distance to ego

        sp_conf.append(spearmanr(a, conf).correlation)
        sp_dist.append(spearmanr(a, dist).correlation)
        lift_conf.append(float((a * conf).sum() / (conf.mean() + 1e-9)))   # >1 = attends to higher conf
        lift_dist.append(float((a * dist).sum() / (dist.mean() + 1e-9)))   # <1 = attends to nearer
        for K in top_masses:
            idx = np.argsort(-conf)[:K]                 # top-K by confidence
            top_masses[K].append(float(a[idx].sum()))
        for bi in range(len(conf_bins) - 1):
            mask = (conf >= conf_bins[bi]) & (conf < conf_bins[bi + 1])
            if mask.any(): conf_attn[bi].append(float(a[mask].mean()))
        for bi in range(len(dist_bins) - 1):
            mask = (dist >= dist_bins[bi]) & (dist < dist_bins[bi + 1])
            if mask.any(): dist_attn[bi].append(float(a[mask].mean()))

    ns = len(sp_conf)
    print(f"[scenes] {ns}  layer {LAYER}")
    print(f"[Spearman attn vs confidence] {np.nanmean(sp_conf):+.3f}  (>0 = attends to high-conf/real agents)")
    print(f"[Spearman attn vs distance]   {np.nanmean(sp_dist):+.3f}  (<0 = attends to nearer agents)")
    print(f"[conf lift]  {np.mean(lift_conf):.2f}x  (attn-weighted mean conf / plain mean; >1 = selective on real)")
    print(f"[dist lift]  {np.mean(lift_dist):.2f}x  (attn-weighted mean dist / plain mean; <1 = nearer)")
    for K in sorted(top_masses):
        print(f"[top-{K} conf agents receive] {100*np.mean(top_masses[K]):.1f}% of planner attention "
              f"(uniform baseline {100*K/(de_-ds_):.1f}%)")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4.5))
    cb = [f"{conf_bins[i]:.1f}-{conf_bins[i+1]:.1f}" for i in range(len(conf_bins) - 1)]
    a1.bar(range(len(cb)), [np.mean(conf_attn[i]) if conf_attn[i] else 0 for i in range(len(cb))], color="#2c7fb8")
    a1.set_xticks(range(len(cb))); a1.set_xticklabels(cb, rotation=30); a1.set_xlabel("det confidence bin")
    a1.set_ylabel("mean planner attention / agent"); a1.set_title(f"attn vs confidence (layer {LAYER})\nSpearman {np.nanmean(sp_conf):+.2f}")
    db = [f"{int(dist_bins[i])}-{int(dist_bins[i+1]) if dist_bins[i+1]<1e3 else 'inf'}" for i in range(len(dist_bins)-1)]
    a2.bar(range(len(db)), [np.mean(dist_attn[i]) if dist_attn[i] else 0 for i in range(len(db))], color="#d95f0e")
    a2.set_xticks(range(len(db))); a2.set_xticklabels(db, rotation=30); a2.set_xlabel("distance-to-ego bin (m)")
    a2.set_ylabel("mean planner attention / agent"); a2.set_title(f"attn vs distance (layer {LAYER})\nSpearman {np.nanmean(sp_dist):+.2f}")
    Ks = sorted(top_masses)
    a3.bar([str(k) for k in Ks], [100*np.mean(top_masses[k]) for k in Ks], color="#31a354", label="attention on top-K conf")
    a3.plot([str(k) for k in Ks], [100*k/(de_-ds_) for k in Ks], "ko--", label="uniform baseline")
    a3.set_xlabel("top-K agents by confidence"); a3.set_ylabel("% of planner attention"); a3.set_title("does attention go to real agents?"); a3.legend()
    fig.suptitle(f"Analysis A spatial: does the planner attend to the RIGHT agents? (18ep, {ns} scenes, layer {LAYER})", fontsize=12)
    fig.tight_layout(); os.makedirs("analysis/planner_readout", exist_ok=True)
    fig.savefig(f"analysis/planner_readout/03_spatial_L{LAYER}.png", dpi=140)
    print(f"saved analysis/planner_readout/03_spatial_L{LAYER}.png")


if __name__ == "__main__":
    main()
