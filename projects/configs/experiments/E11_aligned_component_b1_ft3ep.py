# E11 variant -- STRICT ATTITTUD projection (component) instead of the whole
# aligned gradient. Keeps only the in-subspace, sign-agreeing part of each aux
# gradient (alpha_good=1, alpha_bad=0, alpha_neutral=0). Because the measured
# aligned fraction is tiny (frac_good ~0.03-0.1% for det/map/motion, ~10% for
# ego), the raw projection is near-inert; renorm='aux_full' rescales the
# assembled aligned direction to the natural aux magnitude, so the test isolates
# DIRECTION from magnitude ("is the aligned direction useful when it can move").
_base_ = ["./E11_aligned_gated_b1_ft3ep.py"]

work_dir = "work_dirs/exp/E11_aligned_component_b1_ft3ep"

attittud = dict(
    gate_mode="component",
    renorm="aux_full",
    alpha_good=1.0,
    alpha_bad=0.0,
    alpha_neutral=0.0,
)

wandb_name = "E11_aligned_component_b1_ft3ep"
log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(
            type="WandbLoggerHook",
            init_kwargs=dict(entity="e2ekd", project="hipad_rev",
                             name="E11_aligned_component_b1_ft3ep"),
            by_epoch=False,
        ),
    ],
)
