# E13 -- FAIR baseline for ATTITTUD at MATCHED effective batch (8), NO surgery.
#
# ATTITTUD = batch1 x accum8 (effective batch 8) + per-sample gradient surgery.
# The straight-6ep baseline was batch16, confounding the batch size AND the
# finetune protocol. This trains a normal (no-surgery) model at effective
# batch 8 with the SAME 3ep-finetune-from-3ep-ckpt protocol, so ATTITTUD vs
# normal training is compared at matched effective batch and matched budget.
#
# What this isolates: removes the batch-size (16->8) and finetune-vs-straight
# confounds. The only remaining differences are ATTITTUD's per-sample (batch1)
# forward + the surgery -- which are inseparable (surgery needs per-sample
# grads). So this answers "does the ATTITTUD package beat normal training at
# the same effective batch?", not "does the surgery alone help?".
#
# Cheap + stable: batch8 forward dilutes the ego divergence (no NaN), and
# 3ep = 28130//8*3 = 10548 iters (~2-3h) vs batch1's 84390 iters (~34h).
_base_ = ["./E2_E1_stage2_18ep_new.py"]

work_dir = "work_dirs/exp/E13_baseline_b8_ft3ep"

version = 'trainval'
length = {'trainval': 28130, 'mini': 323}
num_gpus = 1
batch_size = 8
num_iters_per_epoch = int(length[version] // (num_gpus * batch_size))  # 3516
num_epochs = 3

runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)  # 10548
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=-1)
evaluation = dict(interval=num_iters_per_epoch)

load_from = "ckpts/rev_nusc/70+stage2_3ep.pth"
resume_from = None

# fp32 to match ATTITTUD numerics (avoid fp16/fp32 confound + known fp16 NaN).
fp16 = None

# BN frozen to match ATTITTUD (finetune-from-checkpoint convention).
model = dict(
    img_backbone=dict(norm_eval=True, with_cp=False),
)

data = dict(samples_per_gpu=batch_size, workers_per_gpu=4)

# Standard optimizer + nan-guard insurance (batch8 should not diverge, but the
# guard + bank reset costs nothing if it never fires).
optimizer_config = dict(
    type="SafeOptimizerHook",
    accum_steps=1,
    grad_clip=dict(max_norm=25, norm_type=2),
)

optimizer = dict(
    type="AdamW",
    lr=7e-5,  # effective batch 8, identical to ATTITTUD (1e-4 * sqrt(8/16))
    weight_decay=0.001,
    paramwise_cfg=dict(custom_keys={"img_backbone": dict(lr_mult=0.5)}),
)
lr_config = dict(
    policy="CosineAnnealing",
    warmup="linear",
    warmup_iters=200,          # ~2% of 10548, comparable relative warmup
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
)

wandb_project = "hipad_rev"
wandb_name = "E13_baseline_b8_ft3ep"
log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(
            type="WandbLoggerHook",
            init_kwargs=dict(entity="e2ekd", project=wandb_project, name=wandb_name),
            by_epoch=False,
        ),
    ],
)

custom_hooks = [
    dict(type="FreezeBNHook", priority="HIGH"),
]
