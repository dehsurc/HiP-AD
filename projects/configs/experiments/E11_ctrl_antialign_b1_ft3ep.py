# E11 control (iii) -- ANTI-ALIGNED sign control. Same as the aligned run but
# keeps the auxiliary gradients that CONFLICT with the planning compass
# (cos(g_a, g_p) < 0) instead of the aligned ones. If planning degrades
# relative to the aligned run, the alignment sign is causal (not just "any aux
# motion helps"). gate_sign=-1 flips the Du-2018 cosine gate.
_base_ = ["./E11_aligned_gated_b1_ft3ep.py"]

work_dir = "work_dirs/exp/E11_ctrl_antialign_b1_ft3ep"

attittud = dict(gate_sign=-1.0)

wandb_name = "E11_ctrl_antialign_b1_ft3ep"
log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(
            type="WandbLoggerHook",
            init_kwargs=dict(entity="e2ekd", project="hipad_rev",
                             name="E11_ctrl_antialign_b1_ft3ep"),
            by_epoch=False,
        ),
    ],
)
