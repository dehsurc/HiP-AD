# X1 -- ATTITTUD with a rank-1 (SVD-less) compass.
#
# The surgery subspace U is the *instantaneous* plan gradient direction only
# (U = g_plan / ||g_plan||, k=1), NOT the 16-step SVD ring buffer (adaptive
# k~6). Everything else is identical to E10: plan is the primary/compass task
# and is trained normally (merged = g_plan.clone() + modified aux), alphas
# 1/-1/1, batch-1 x accum8, fp32, FreezeBN, 3 epochs from the 3ep ckpt.
#
# Rationale (from analysis/attittud_surgery_analysis + jsonl diagnostics):
#   The SVD subspace captures only ~0.03% of each aux gradient's energy, so
#   surgery is nearly inert (mean mod_ratio 2-5%). rank1 raises the *frequency*
#   of intervention to ~49% (every micro-step whose cos(g_aux,g_plan) < 0) even
#   though the per-step *energy* touched stays ~cos^2 (still small for
#   det/map/motion: 0.02-0.08%). This isolates ONE variable vs E10 -- the
#   compass dimension (1 vs ~6) -- and tests whether high-frequency
#   micro-alignment of the (real but sign-cancelled) coupling accumulates into
#   a planning gain.
#
# Predicted (honest): det/map/motion behave ~like E10 (their in-direction
# energy is nearly identical at k=1 vs k=6). The one real difference is ego:
# rank1 amplifies the ego flip 2.3x (ego cos^2 = 12.9% at k=1 vs 5.5% at k=6),
# so the main effect -- good or bad -- will show up in ego stability. batch-1
# ego divergence risk is up; SafeOptimizerHook NaN-guard + bank reset covers it.
_base_ = ["./E10_attittud_b1_ft3ep.py"]

work_dir = "work_dirs/exp/X1_rank1_pcgrad_b1_ft3ep"

# Only change vs E10. mmcv merges dicts key-wise, so buffer_size/svd_energy/
# k_max stay inherited but are simply ignored on the rank1 code path.
attittud = dict(mode="rank1")

wandb_name = "X1_rank1_pcgrad_b1_ft3ep"
log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(
            type="WandbLoggerHook",
            init_kwargs=dict(entity="e2ekd", project="hipad_rev",
                             name="X1_rank1_pcgrad_b1_ft3ep"),
            by_epoch=False,
        ),
    ],
)
