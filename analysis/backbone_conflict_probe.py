"""Backbone (shared trunk) gradient conflict -- the fair comparison to classic MTL.

Classic MTL papers measure aux-vs-primary gradient conflict on the SHARED TRUNK
(backbone). Our prior deep dives were on inter_gnn (a thin decoder interface).
This measures cos(g_aux, g_plan) on backbone_stem / backbone_layer1..4 / neck
directly, per-task backward, to see if the trunk shows the classic-MTL conflict.
"""
import os, sys, math
import numpy as np
import torch

REPO = "/home/yongjae/e2e/HiP-AD-revision"
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, REPO + "/tools")
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector
from mmcv.parallel import scatter
import importlib
importlib.import_module("projects.mmdet3d_plugin")
from projects.mmdet3d_plugin.core.hooks.pcgrad_optimizer_hook import get_shared_parameters_grouped
from analyze_gradient_conflict import TASK_GROUPS

CFG = "projects/configs/experiments/E2_E1_stage2_18ep_new.py"
CKPT = "/home/yongjae/e2e/HiP-AD/ckpts/rev_nusc/70+stage2_18ep.pth"
TASKS = ["det", "map", "motion", "plan"]
N = int(os.environ.get("N_SCENES", "80"))


def sum_task_loss(loss_dict, task):
    prefixes = TASK_GROUPS.get(task, [])
    tot = None
    for k, v in loss_dict.items():
        if any(k.startswith(p) for p in prefixes) and isinstance(v, torch.Tensor) and v.requires_grad:
            tot = v.sum() if tot is None else tot + v.sum()
    return tot


def main():
    cfg = Config.fromfile(CFG)
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, CKPT, map_location="cpu")
    model.to("cuda:0").train()
    # disable activation checkpointing (needed for multi-task retain_graph backward)
    for m in model.modules():
        if hasattr(m, "with_cp"):
            m.with_cp = False

    # shared groups: backbone (stem+layer1..4) + neck + inter_gnn (reference)
    groups, _ = get_shared_parameters_grouped(model, ["backbone", "neck", "inter_gnn"])
    gkeys = [k for k in groups.keys()]
    print("[groups]", gkeys)
    flat_params, slices, off = [], {}, 0
    for k in gkeys:
        ps = groups[k]; n = sum(p.numel() for p in ps)
        slices[k] = (off, off + n, ps); off += n
    print(f"[total shared params over these groups] {off:,}")

    # dataloader (train -> has GT for losses)
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader as bdl
    from mmdet.datasets import build_dataset
    ds = build_dataset(cfg.data.train)
    dl = bdl(ds, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=True)

    pairs = [(a, "plan") for a in ["det", "map", "motion"]]
    acc = {gk: {p: [] for p in pairs} for gk in gkeys}   # cos values

    it = iter(dl); done = 0
    while done < N:
        try:
            data = next(it)
        except StopIteration:
            it = iter(dl); continue
        data = scatter(data, [0])[0]
        try:
            loss_dict = model(return_loss=True, **data)
        except Exception as e:
            continue
        # per-task grad on each group
        allp = [p for k in gkeys for p in slices[k][2]]
        gvec = {}
        for t in TASKS:
            tl = sum_task_loss(loss_dict, t)
            if tl is None:
                gvec[t] = None; continue
            grads = torch.autograd.grad(tl, allp, retain_graph=True, allow_unused=True)
            # split back per group -> flat vector per group
            perg = {}
            gi = 0
            for k in gkeys:
                ps = slices[k][2]; chunks = []
                for p in ps:
                    g = grads[gi]; gi += 1
                    chunks.append((torch.zeros_like(p) if g is None else g).reshape(-1))
                perg[k] = torch.cat(chunks)
            gvec[t] = perg
        model.zero_grad(set_to_none=True)
        # cos per group per aux-plan
        if gvec.get("plan") is None:
            continue
        for gk in gkeys:
            gp = gvec["plan"][gk]
            for (a, _) in pairs:
                if gvec.get(a) is None: continue
                ga = gvec[a][gk]
                d = (ga.norm() * gp.norm())
                if d > 0:
                    acc[gk][(a, "plan")].append(float((ga @ gp) / d))
        done += 1
        if done % 20 == 0:
            print(f"  ... {done}/{N}")

    print(f"\n[scenes] {done}")
    print(f"{'group':22s}{'det-plan':>18s}{'map-plan':>18s}{'motion-plan':>18s}   (mean / std)")
    order = [k for k in gkeys if k.startswith("backbone")] + [k for k in gkeys if k == "neck"] \
            + [k for k in gkeys if "inter_gnn" in k]
    import json
    rows = {}
    for gk in order:
        cells = []
        rows[gk] = {}
        for (a, _) in pairs:
            v = np.array(acc[gk][(a, "plan")])
            if len(v):
                cells.append(f"{v.mean():+.4f}/{v.std():.4f}")
                rows[gk][a] = dict(mean=float(v.mean()), std=float(v.std()), n=len(v))
            else:
                cells.append("NA")
        print(f"{gk:22s}{cells[0]:>18s}{cells[1]:>18s}{cells[2]:>18s}")
    os.makedirs("analysis/backbone_conflict", exist_ok=True)
    json.dump(rows, open("analysis/backbone_conflict/summary.json", "w"), indent=2)
    print("saved analysis/backbone_conflict/summary.json")


if __name__ == "__main__":
    main()
