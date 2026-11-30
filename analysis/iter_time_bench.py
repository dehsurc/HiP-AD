"""Benchmark training iter time: embed_dims 64 vs 256, matched config.
Same batch, same GPU, fp32, real train dataloader. Times forward+backward.
"""
import os, sys, time
import torch
REPO = "/home/yongjae/e2e/HiP-AD-revision"
os.chdir(REPO); sys.path.insert(0, REPO)
from mmcv import Config
from mmdet.models import build_detector
from mmcv.parallel import scatter
import importlib
importlib.import_module("projects.mmdet3d_plugin")

CFG = os.environ["CFG"]
BATCH = int(os.environ.get("BATCH", "4"))
WARM = 10
MEASURE = 50


def main():
    cfg = Config.fromfile(CFG)
    ed = cfg.embed_dims
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    model.to("cuda:0").train()

    from projects.mmdet3d_plugin.datasets.builder import build_dataloader as bdl
    from mmdet.datasets import build_dataset
    ds = build_dataset(cfg.data.train)
    dl = bdl(ds, samples_per_gpu=BATCH, workers_per_gpu=4, dist=False, shuffle=True)

    it = iter(dl)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for i in range(WARM + MEASURE):
        try:
            data = next(it)
        except StopIteration:
            it = iter(dl); data = next(it)
        data = scatter(data, [0])[0]
        torch.cuda.synchronize(); t0 = time.time()
        out = model.train_step(data, None)
        loss = out["loss"]
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if i >= WARM:
            times.append(dt)
    import numpy as np
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[embed_dims={ed} batch={BATCH}] iter time "
          f"mean {np.mean(times)*1000:.0f} ms  (median {np.median(times)*1000:.0f} ms)  "
          f"peak_mem {peak:.1f} GB")


if __name__ == "__main__":
    main()
