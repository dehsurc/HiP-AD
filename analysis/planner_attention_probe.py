"""Analysis A -- planner attention read-out (validation + capture).

Loads a trained HiP-AD (256) checkpoint, monkey-patches the decoder attention
to stash its softmax matrix, runs a few val forwards, and extracts the
inter_gnn attention rows for the planner (plan/ego queries) over det/map
columns. This tells us *what the planner actually reads* at inference.

Step 1 goal: validate capture + task-slicing, print shapes + a first
concentration number. Spatial (attention-vs-distance) comes next.
"""
import os, sys, math, argparse
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

REPO = "/home/yongjae/e2e/HiP-AD-revision"
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/tools")

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector
import importlib
importlib.import_module("projects.mmdet3d_plugin")
from projects.mmdet3d_plugin.models.attention import (
    MultiheadFlashAttention, _in_projection_packed,
)

CKPT = "/home/yongjae/e2e/HiP-AD/ckpts/rev_nusc/70+stage2_18ep.pth"
CFG = "projects/configs/experiments/E2_E1_stage2_18ep_new.py"  # 256 arch

# ---- monkey-patch: stash the attn softmax matrix on each attention module ----
_CAP = {"on": False}
def patched_forward(self, query, key=None, value=None, identity=None,
                    query_pos=None, key_pos=None, attn_mask=None,
                    key_padding_mask=None, **kwargs):
    if key is None: key = query
    if value is None: value = key
    if identity is None: identity = query
    if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
        key_pos = query_pos
    if query_pos is not None: query = query + query_pos
    if key_pos is not None: key = key + key_pos
    if not self.batch_first:
        query = query.transpose(0, 1); key = key.transpose(0, 1); value = value.transpose(0, 1)
    fmha = self.attn
    q, k, v = _in_projection_packed(query, key, value, fmha.in_proj_weight, fmha.in_proj_bias)
    q = rearrange(q, 'b s (h d) -> b h s d', h=fmha.num_heads)
    k = rearrange(k, 'b s (h d) -> b h s d', h=fmha.num_heads)
    v = rearrange(v, 'b s (h d) -> b h s d', h=fmha.num_heads)
    final_mask = attn_mask
    if key_padding_mask is not None:
        kpm = torch.zeros_like(key_padding_mask, dtype=q.dtype).masked_fill(key_padding_mask, float('-inf'))[:, None, None, :]
        final_mask = kpm if final_mask is None else (final_mask + kpm)
    scale = 1.0 / math.sqrt(q.shape[-1])
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    if final_mask is not None: attn = attn + final_mask
    attn = attn.softmax(dim=-1)
    if _CAP["on"]:
        self._attn_cache = attn.detach().float().cpu()  # [b, heads, Sq, Sk]
    context = torch.matmul(attn, v)
    out = rearrange(context, 'b h s d -> b s (h d)')
    out = fmha.out_proj(out)
    if not self.batch_first: out = out.transpose(0, 1)
    if self.residual_mode == 'concat':
        return torch.cat([identity, self.dropout_layer(self.proj_drop(out))], dim=2)
    return identity + self.dropout_layer(self.proj_drop(out))

MultiheadFlashAttention.forward = patched_forward


CKPTS = {
    "3ep":  "/home/yongjae/e2e/HiP-AD/ckpts/rev_nusc/70+stage2_3ep.pth",
    "9ep":  "/home/yongjae/e2e/HiP-AD/ckpts/rev_nusc/70+stage2_9ep.pth",
    "18ep": "/home/yongjae/e2e/HiP-AD/ckpts/rev_nusc/70+stage2_18ep.pth",
}


def run_ckpt(cfg, dl, ckpt, N):
    # fresh model per checkpoint -> isolate temporal instance-bank state
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, ckpt, map_location="cpu")
    model.to("cuda:0").eval()
    dec = model.head.onedecoder_head
    attn_mods = [m for m in model.modules() if isinstance(m, MultiheadFlashAttention)]
    from mmcv.parallel import scatter
    NL = 6
    acc = {L: {k: [] for k in ["ent", "eff", "t5", "t10", "bud_det", "bud_map", "bud_self"]} for L in range(NL)}
    sec = total = max_ent = None
    for n, data in enumerate(dl):
        if n >= N: break
        for m in attn_mods:
            if hasattr(m, "_attn_cache"): del m._attn_cache
        data = scatter(data, [0])[0]
        _CAP["on"] = True
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        _CAP["on"] = False
        if sec is None:
            sec = dec.num_anchor_section; total = int(dec.total_num_anchor)
            ds_, de_ = map(int, sec["det"]); ms_, me_ = map(int, sec["map"]); ps_, pe_ = map(int, sec["plan"])
            max_ent = math.log(de_ - ds_)
        inter = [m for m in attn_mods if getattr(m, "_attn_cache", None) is not None and m._attn_cache.shape[-1] == total]
        if len(inter) != NL: continue
        for L, m in enumerate(inter):
            A = m._attn_cache[0].mean(0)
            plan = A[ps_:pe_]; to_det = plan[:, ds_:de_]; to_map = plan[:, ms_:me_]
            acc[L]["bud_det"].append(float(to_det.sum(-1).mean()))
            acc[L]["bud_map"].append(float(to_map.sum(-1).mean()))
            acc[L]["bud_self"].append(float(plan[:, ps_:].sum(-1).mean()))
            p = to_det / (to_det.sum(-1, keepdim=True) + 1e-9)
            ent = -(p * (p + 1e-9).log()).sum(-1)
            acc[L]["ent"].append(float(ent.mean())); acc[L]["eff"].append(float(ent.exp().mean()))
            acc[L]["t5"].append(float(torch.topk(p, 5, -1).values.sum(-1).mean()))
            acc[L]["t10"].append(float(torch.topk(p, 10, -1).values.sum(-1).mean()))
    rows = []
    for L in range(NL):
        a = acc[L]; mn = lambda k: float(np.mean(a[k]))
        rows.append(dict(layer=L, eff_agents=mn("eff"), ent_ratio=mn("ent") / max_ent,
                         top5=mn("t5"), top10=mn("t10"), bud_det=mn("bud_det"),
                         bud_map=mn("bud_map"), bud_self=mn("bud_self")))
    return rows, (de_ - ds_)


def main():
    cfg = Config.fromfile(CFG)
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader as bdl
    from mmdet.datasets import build_dataset
    cfg.data.val.test_mode = True
    ds = build_dataset(cfg.data.val)
    dl = bdl(ds, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)

    N = int(os.environ.get("N_SCENES", "100"))
    import json
    allrows = {}
    for tag, ck in CKPTS.items():
        print(f"=== {tag} ===")
        rows, nag = run_ckpt(cfg, dl, ck, N)
        allrows[tag] = rows
        print(f"{'L':3s}{'eff#ag':>8s}{'det%':>7s}{'map%':>7s}")
        for r in rows:
            print(f"{r['layer']:<3d}{r['eff_agents']:>8.0f}{r['bud_det']:>7.2f}{r['bud_map']:>7.2f}")
    os.makedirs("analysis/planner_readout", exist_ok=True)
    json.dump(dict(n_agents=nag, ckpts=allrows), open("analysis/planner_readout/epoch_compare.json", "w"), indent=2)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Ls = list(range(6)); col = {"3ep": "#a6cee3", "9ep": "#1f78b4", "18ep": "#08306b"}
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.6))
    for tag in CKPTS:
        r = allrows[tag]
        a1.plot(Ls, [x["eff_agents"] for x in r], "o-", color=col[tag], lw=2, label=tag)
        a2.plot(Ls, [x["bud_det"] for x in r], "o-", color=col[tag], lw=2, label=tag)
        a3.plot(Ls, [x["bud_map"] for x in r], "o-", color=col[tag], lw=2, label=tag)
    a1.set_title(f"effective #agents read (of {nag})\n(low=focused)"); a1.set_xlabel("decoder layer"); a1.legend(); a1.grid(alpha=.3)
    a2.set_title("attention budget -> agents(det)"); a2.set_xlabel("decoder layer"); a2.set_ylim(0, 1); a2.legend(); a2.grid(alpha=.3)
    a3.set_title("attention budget -> map"); a3.set_xlabel("decoder layer"); a3.set_ylim(0, 1); a3.legend(); a3.grid(alpha=.3)
    fig.suptitle("Analysis A across training (70+stage2 3/9/18ep): does the planner's read-out change with training?", fontsize=12)
    fig.tight_layout(); fig.savefig("analysis/planner_readout/02_epoch_compare.png", dpi=140)
    print("saved analysis/planner_readout/02_epoch_compare.png")
    return

    from projects.mmdet3d_plugin.datasets.builder import build_dataloader as bdl
    from mmdet.datasets import build_dataset
    from mmcv.parallel import scatter
    cfg.data.val.test_mode = True
    ds = build_dataset(cfg.data.val)
    dl = bdl(ds, samples_per_gpu=1, workers_per_gpu=1, dist=False, shuffle=False)
    attn_mods = [m for m in model.modules() if isinstance(m, MultiheadFlashAttention)]
    print(f"[#MultiheadFlashAttention modules] {len(attn_mods)}")

    N = int(os.environ.get("N_SCENES", "150"))
    NL = 6  # decoder layers
    # accumulators per layer: entropy over det, top5/top10 mass, budget det/map/self
    acc = {L: {"ent": [], "eff": [], "t5": [], "t10": [],
               "bud_det": [], "bud_map": [], "bud_self": []} for L in range(NL)}
    sec = total = None

    for n, data in enumerate(dl):
        if n >= N: break
        for m in attn_mods:
            if hasattr(m, "_attn_cache"): del m._attn_cache
        data = scatter(data, [0])[0]
        _CAP["on"] = True
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        _CAP["on"] = False
        if sec is None:
            sec = dec.num_anchor_section; total = int(dec.total_num_anchor)
            ds_, de_ = map(int, sec["det"]); ms_, me_ = map(int, sec["map"])
            ps_, pe_ = map(int, sec["plan"])
            max_ent = math.log(de_ - ds_)
            print("[task sections]", {k: list(map(int, v)) for k, v in sec.items()}, "total", total)
        inter = [m for m in attn_mods
                 if getattr(m, "_attn_cache", None) is not None and m._attn_cache.shape[-1] == total]
        if len(inter) != NL:
            continue
        for L, m in enumerate(inter):
            A = m._attn_cache[0].mean(0)                 # [Sq,Sk] avg heads
            plan = A[ps_:pe_]                            # planner rows
            to_det = plan[:, ds_:de_]; to_map = plan[:, ms_:me_]
            acc[L]["bud_det"].append(float(to_det.sum(-1).mean()))
            acc[L]["bud_map"].append(float(to_map.sum(-1).mean()))
            acc[L]["bud_self"].append(float(plan[:, ps_:].sum(-1).mean()))
            p = to_det / (to_det.sum(-1, keepdim=True) + 1e-9)
            ent = -(p * (p + 1e-9).log()).sum(-1)
            acc[L]["ent"].append(float(ent.mean()))
            acc[L]["eff"].append(float(ent.exp().mean()))
            acc[L]["t5"].append(float(torch.topk(p, 5, -1).values.sum(-1).mean()))
            acc[L]["t10"].append(float(torch.topk(p, 10, -1).values.sum(-1).mean()))
    print(f"[scenes processed] {len(acc[0]['ent'])}")

    import json
    rows = []
    print(f"\n{'layer':6s}{'eff#agents':>12s}{'entRatio':>10s}{'top5':>8s}{'top10':>8s}"
          f"{'bud_det':>9s}{'bud_map':>9s}{'bud_self':>9s}")
    for L in range(NL):
        a = acc[L]; mean = lambda k: float(np.mean(a[k]))
        rows.append(dict(layer=L, eff_agents=mean("eff"), ent_ratio=mean("ent")/max_ent,
                         top5=mean("t5"), top10=mean("t10"),
                         bud_det=mean("bud_det"), bud_map=mean("bud_map"), bud_self=mean("bud_self")))
        print(f"{L:<6d}{mean('eff'):>12.1f}{mean('ent')/max_ent:>10.3f}{mean('t5'):>8.3f}"
              f"{mean('t10'):>8.3f}{mean('bud_det'):>9.3f}{mean('bud_map'):>9.3f}{mean('bud_self'):>9.3f}")
    os.makedirs("analysis/planner_readout", exist_ok=True)
    json.dump(dict(n_agents=de_-ds_, rows=rows), open("analysis/planner_readout/summary.json", "w"), indent=2)

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Ls = list(range(NL))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    a1.plot(Ls, [r["eff_agents"] for r in rows], "o-", lw=2)
    a1.set_xlabel("decoder layer"); a1.set_ylabel("effective #agents read (exp entropy)")
    a1.set_title(f"How many of {de_-ds_} agents does the planner read?\n(low = focused, high = diffuse)")
    a1.grid(alpha=.3)
    a2.stackplot(Ls, [r["bud_det"] for r in rows], [r["bud_map"] for r in rows],
                 [r["bud_self"] for r in rows], labels=["-> agents(det)", "-> map", "-> self(plan/ego)"],
                 alpha=.8)
    a2.set_xlabel("decoder layer"); a2.set_ylabel("planner attention budget")
    a2.set_title("Where does the planner spend attention?"); a2.legend(loc="upper right"); a2.grid(alpha=.3)
    fig.suptitle("Analysis A: planner attention read-out (70+stage2 256, val)", fontsize=12)
    fig.tight_layout(); fig.savefig("analysis/planner_readout/01_readout.png", dpi=140)
    print("saved analysis/planner_readout/01_readout.png")
    print("VALIDATION_OK")


if __name__ == "__main__":
    main()
