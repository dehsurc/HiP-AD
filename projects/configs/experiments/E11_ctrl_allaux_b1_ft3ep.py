# E11 control (ii) -- ALL-AUX upper reference. Same freeze regime as the
# aligned run (planning head + backbone + neck frozen, planning never updated),
# but every auxiliary gradient drives the shared decoder ops untouched (no
# alignment gating). Tests whether planning improves from generic shared-feature
# change regardless of alignment. Compare: aligned(i) < allaux(ii) => aligned
# selection is the bottleneck; (i) ~ (ii) => alignment carries the signal.
_base_ = ["./E11_aligned_gated_b1_ft3ep.py"]

work_dir = "work_dirs/exp/E11_ctrl_allaux_b1_ft3ep"

attittud = dict(gate_mode="full")

wandb_name = "E11_ctrl_allaux_b1_ft3ep"
log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(
            type="WandbLoggerHook",
            init_kwargs=dict(entity="e2ekd", project="hipad_rev",
                             name="E11_ctrl_allaux_b1_ft3ep"),
            by_epoch=False,
        ),
    ],
)
