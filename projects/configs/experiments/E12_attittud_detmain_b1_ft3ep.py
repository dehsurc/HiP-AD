# E12 -- ATTITTUD variant with DETECTION as the primary (compass) task.
#
# Identical to E10_attittud_b1_ft3ep in every setting (batch-1, lr 7e-5,
# accum_steps=8, fp32, FreezeBN, warmup 50, alphas 1/-1/1, same start ckpt,
# 3 epochs) EXCEPT the primary task: det is now the protected compass and the
# planning gradient is one of the AUX gradients that gets decomposed against
# the det subspace and (its conflicting component) flipped.
#
# Tests whether the choice of primary task matters: does a det-centric surgery
# (protect det, modify plan/map/motion/ego) help or hurt planning, vs the
# plan-primary E10 run?
_base_ = ["./E10_attittud_b1_ft3ep.py"]

work_dir = "work_dirs/exp/E12_attittud_detmain_b1_ft3ep"

# Only change vs E10: the compass task. surgery_tasks=None => every non-primary
# task (plan/map/motion/ego) is an aux gradient that gets modified.
attittud = dict(primary_task="det")

wandb_name = "E12_attittud_detmain_b1_ft3ep"
log_config = dict(
    interval=50,
    hooks=[
        dict(type="TextLoggerHook", by_epoch=False),
        dict(
            type="WandbLoggerHook",
            init_kwargs=dict(entity="e2ekd", project="hipad_rev",
                             name="E12_attittud_detmain_b1_ft3ep"),
            by_epoch=False,
        ),
    ],
)
