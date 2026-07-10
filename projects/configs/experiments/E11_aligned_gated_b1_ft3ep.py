# E11 -- "Planning as compass only": parasitic planning via aligned auxiliary
# gradients (Du 2018 cosine gate), planning never updated.
#
# Hypothesis: freeze the planning head and NEVER apply the planning gradient to
# the shared representation. Compute g_p only as a reference direction. Keep the
# whole auxiliary gradient of each aux task iff cos(g_a, g_p) > 0 (Du et al.
# 2018 gate), and use only those to drive the shared decoder ops. If planning
# L2 still drops below the 3-epoch start point (L2 1.0337), planning was learned
# parasitically through aligned auxiliary gradients alone.
#
# Clean causal isolation: freeze planning head + backbone + neck, so the only
# trainable shared representation is the cross-task decoder ops
# (inter_gnn/ffn/norm), which the surgery fully controls (no g_p). Aux private
# heads (det/map/motion/ego) keep training on their own losses.
#
# Start point == ATTITTUD start: ckpts/rev_nusc/70+stage2_3ep.pth.
# Paired controls (same freeze regime): E11_ctrl_allaux (gate_mode='full'),
# E11_ctrl_antialign (gate_sign=-1), E11_aligned_component (ATTITTUD projection).
_base_ = ["./E2_E1_stage2_18ep_new.py"]

work_dir = "work_dirs/exp/E11_aligned_gated_b1_ft3ep"

version = 'trainval'
length = {'trainval': 28130, 'mini': 323}
num_gpus = 1
batch_size = 1
num_iters_per_epoch = int(length[version] // (num_gpus * batch_size))
num_epochs = 3

runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=-1)
evaluation = dict(interval=num_iters_per_epoch)

load_from = "ckpts/rev_nusc/70+stage2_3ep.pth"
resume_from = None

# fp32: multi-backward gradient surgery (same rationale as ATTITTUD E10).
fp16 = None

model = dict(
    img_backbone=dict(
        norm_eval=True,
        with_cp=False,
    ),
)

data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=4,
)

# LR sqrt-scaled to eff batch 8 (accum_steps): 1e-4 * sqrt(8/16) = 7.07e-5.
# Backbone frozen -> the img_backbone lr_mult is moot but kept for parity.
optimizer = dict(
    type="AdamW",
    lr=7e-5,
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys={
            "img_backbone": dict(lr_mult=0.5),
        }
    ),
)
lr_config = dict(
    policy="CosineAnnealing",
    warmup="linear",
    warmup_iters=1000,
    warmup_ratio=1.0 / 3,
    min_lr_ratio=1e-3,
)

# Aligned-auxiliary-only shared update (planning frozen, compass only).
attittud = dict(
    type="AlignedAuxOptimizerHook",
    shared_layers=["inter_gnn", "ffn", "norm"],
    mode="svd_buffer",       # subspace kept for span/coverage diagnostics
    buffer_size=16,
    svd_energy=0.90,
    k_max=8,
    primary_task="plan",
    # --- aligned-aux specifics ---
    apply_primary=False,     # g_p is a compass only, never applied to shared
    gate_mode="cosine_gate", # Du-2018: keep whole g_a iff cos(g_a, g_p) > 0
    gate_sign=1.0,           # +1 aligned; -1 = anti-aligned control
    renorm="none",           # cosine_gate preserves magnitude already
    include_extra_aux=False, # shared driven purely by aligned task-aux
    freeze_layers=[
        "plan_refine", "plan_deformable", "plan_instance_bank", "plan_anchor",
        "img_backbone", "img_neck",
    ],
    warmup_iters=0,          # no g_p ever -> surgery active from step 1
    accum_steps=8,
    log_interval=50,
    log_verbose=False,
    dump_per_sample=True,
    track_direction=True,
    ema_beta=0.99,
)

wandb_project = "hipad_rev"
wandb_name = "E11_aligned_gated_b1_ft3ep"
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
