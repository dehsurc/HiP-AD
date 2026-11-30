"""Aligned-Auxiliary Optimizer Hook -- "planning as compass only".

Research question
-----------------
Can the *primary* task (planning) be trained **parasitically**?  The planning
head is frozen and the planning gradient is **never applied** to the shared
representation.  The planning gradient ``g_p`` is computed only as a
*reference direction* (a compass).  Each auxiliary gradient is then filtered
to its planning-aligned part, and only that aligned part drives the shared
decoder ops.  If planning L2 still improves, the primary was learned purely
through aligned auxiliary gradients.

Relation to prior work
-----------------------
* **Du et al. 2018** (arXiv:1812.02224) "Adapting Auxiliary Losses Using
  Gradient Similarity" -- gate an auxiliary loss by the sign of its cosine
  with the *main* gradient, but they keep updating the main task.  Our
  ``gate_mode='cosine_gate'`` reproduces their gate; the novelty is that the
  primary is **never updated** (compass only) and its head is frozen.
* **Dery et al. 2021 ATTITTUD** (arXiv:2108.11346) -- good/bad/neutral
  decomposition of an aux gradient against a subspace of the *primary*
  gradient.  Our ``gate_mode='component'`` == ATTITTUD with
  ``(alpha_good=1, alpha_bad=0, alpha_neutral=0)`` and the primary
  self-update removed.

Clean causal isolation (primary experiment)
-------------------------------------------
We freeze the planning head *and* the image backbone + neck via
``freeze_layers`` so the only trainable shared representation is the
cross-task decoder ops (inter_gnn / ffn / norm) -- exactly the set the
surgery controls.  Then:

  * planning head frozen                      -> planning never updated (head)
  * backbone / neck frozen                    -> planning gradient cannot leak
                                                 into shared features there
  * surgery excludes ``g_p`` on decoder ops   -> planning never shapes the one
                                                 remaining trainable shared set
  * aux private heads (det/map/motion/ego)    -> keep training on their own loss

So the shared representation is shaped ONLY by planning-aligned auxiliary
gradients, never by planning itself.

Inherits the ATTITTUD machinery: per-task ``retain_graph`` backward, plan-grad
ring-buffer subspace, nan-guard, gradient-accumulation window, and per-task
direction diagnostics.
"""

import logging
from typing import Dict, List, Optional

import torch
from mmcv.runner import HOOKS

from .attittud_optimizer_hook import ATTITTUDOptimizerHook
from .nan_guard import skip_bad_step

logger = logging.getLogger(__name__)


@HOOKS.register_module()
class AlignedAuxOptimizerHook(ATTITTUDOptimizerHook):
    """Planning-aligned auxiliary-only shared-gradient update.

    Extra args (on top of :class:`ATTITTUDOptimizerHook`):
        apply_primary: if False (default) the planning gradient ``g_p`` is
            NOT added to the shared update -- it is used only as a compass.
        freeze_layers: list of name substrings; every model parameter whose
            name contains any of them is set ``requires_grad=False`` on the
            first optimizer iteration.  For the primary experiment this is
            the planning head plus the backbone and neck.
        gate_mode:
            'component'   -> keep the ATTITTUD good/bad/neutral projection
                             (defaults alpha_good=1, alpha_bad=0,
                             alpha_neutral=0 => aligned in-subspace part only).
            'cosine_gate' -> Du-2018 style: keep the WHOLE aux gradient when
                             cos(g_a, g_p) > 0, drop it otherwise
                             (magnitude preserving).
            'full'        -> keep every aux gradient untouched (all-aux
                             control arm; planning still frozen).
        renorm: rescale the assembled aligned shared vector before the step:
            'none'      -> leave as is.
            'aux_full'  -> scale to the norm of the raw summed aux gradient
                           (gives the aligned direction the aux tasks' natural
                           magnitude; uses no planning info).
            'plan'      -> scale to ``||g_p||`` (uses only the scalar magnitude
                           of the planning gradient, not its direction).
        include_extra_aux: if True, add non-task extra losses (e.g. dense
            depth ``aux_loss``) to the shared update.  Default False keeps the
            shared representation driven purely by aligned task-aux gradients.
    """

    def __init__(
        self,
        *args,
        apply_primary: bool = False,
        freeze_layers: Optional[List[str]] = None,
        gate_mode: str = 'component',
        gate_sign: float = 1.0,
        renorm: str = 'none',
        include_extra_aux: bool = False,
        alpha_good: float = 1.0,
        alpha_bad: float = 0.0,
        alpha_neutral: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, alpha_good=alpha_good, alpha_bad=alpha_bad,
                         alpha_neutral=alpha_neutral, **kwargs)
        assert gate_mode in ('component', 'cosine_gate', 'full'), gate_mode
        assert renorm in ('none', 'aux_full', 'plan'), renorm
        self.apply_primary = apply_primary
        self.freeze_layers = freeze_layers or []
        self.gate_mode = gate_mode
        self.gate_sign = gate_sign
        self.renorm = renorm
        self.include_extra_aux = include_extra_aux
        self._frozen_done = False

    # ------------------------------------------------------------- setup

    def before_run(self, runner):
        """Freeze the compass/primary head + backbone/neck BEFORE any forward,
        so those leaves never enter the autograd graph and never receive a
        gradient (freezing after the first forward would leak one step)."""
        if hasattr(super(), 'before_run'):
            super().before_run(runner)
        n_t, n_p = self._apply_freeze(runner.model)
        inner = runner.model.module if hasattr(runner.model, 'module') else runner.model
        trainable = sum(p.numel() for p in inner.parameters() if p.requires_grad)
        total = sum(p.numel() for p in inner.parameters())
        # log through the runner's (mmdet, file-backed) logger so the freeze is
        # visibly confirmed in the training log.
        runner.logger.info(
            f"[AlignedAux] before_run froze {n_t} tensors ({n_p:,} params) "
            f"matching {self.freeze_layers}; trainable {trainable:,}/{total:,} "
            f"({100.0 * trainable / max(total, 1):.1f}%) | gate_mode={self.gate_mode} "
            f"apply_primary={self.apply_primary} renorm={self.renorm}")
        # sanity: every planning-head parameter must be frozen.
        plan_pat = [f for f in self.freeze_layers if f.startswith('plan_')]
        leaked = [n for n, p in inner.named_parameters()
                  if p.requires_grad and any(f in n for f in plan_pat)]
        if leaked:
            runner.logger.warning(
                f"[AlignedAux] WARNING {len(leaked)} planning params still "
                f"trainable, e.g. {leaked[:3]}")
        else:
            runner.logger.info("[AlignedAux] planning head fully frozen (0 leaks)")

    def _apply_freeze(self, model):
        if self._frozen_done or not self.freeze_layers:
            return 0, 0
        inner = model.module if hasattr(model, 'module') else model
        n_t = n_p = 0
        for name, p in inner.named_parameters():
            if any(f in name for f in self.freeze_layers) and p.requires_grad:
                p.requires_grad_(False)
                if p.grad is not None:
                    p.grad = None
                n_t += 1
                n_p += p.numel()
        logger.info(
            f"[AlignedAux] gate_mode={self.gate_mode} apply_primary="
            f"{self.apply_primary} renorm={self.renorm} | froze {n_t} tensors "
            f"({n_p:,} params) matching {self.freeze_layers}")
        self._frozen_done = True
        return n_t, n_p

    def _lazy_init(self, model):
        # Freeze first (idempotent) so get_shared_parameters_grouped's
        # requires_grad filter sees the final trainable set, then set up the
        # shared-parameter bookkeeping.
        self._apply_freeze(model)
        super()._lazy_init(model)

    # ------------------------------------------------------------- main

    def _surgery_micro(self, runner):
        """One aligned-aux micro-sample.

        Same per-task backward / subspace machinery as ATTITTUD, but the
        shared update is assembled from the planning-ALIGNED auxiliary
        components only (no ``g_p`` unless ``apply_primary``).  Returns
        ``(ok, merged_shared)``.
        """
        model = runner.model
        task_losses = runner.outputs['task_losses']
        aux_loss = runner.outputs.get('aux_loss', None)
        has_aux = aux_loss is not None

        if self.surgery_tasks is not None:
            aux_tasks = [t for t in task_losses
                         if t != self.primary_task and t in self.surgery_tasks]
        else:
            aux_tasks = [t for t in task_losses if t != self.primary_task]

        bad_loss = (not all(torch.isfinite(v).all()
                            for v in task_losses.values())
                    or (has_aux and not torch.isfinite(aux_loss).all()))
        if bad_loss:
            skip_bad_step(runner, "non-finite task loss")
            return False, None

        # ---- per-task backward, capture shared flat grads ----
        order = aux_tasks + [self.primary_task]
        flat: Dict[str, torch.Tensor] = {}
        for i, task in enumerate(order):
            self._zero_shared_grads()
            retain = (i < len(order) - 1) or has_aux
            task_losses[task].backward(retain_graph=retain)
            flat[task] = self._flatten_shared()

        aux_flat = None
        if has_aux:
            self._zero_shared_grads()
            aux_loss.backward()
            aux_flat = self._flatten_shared()

        # Leave private params holding their accumulated per-task grads (frozen
        # planning/backbone/neck params stay grad-None); clear shared slots.
        self._zero_shared_grads()

        g_p = flat[self.primary_task]
        finite = all(torch.isfinite(v).all() for v in flat.values())
        if not finite or (aux_flat is not None
                          and not torch.isfinite(aux_flat).all()):
            skip_bad_step(runner, "non-finite shared gradient")
            return False, None

        if self.mode == 'svd_buffer':
            self._push_buffer(g_p)
        U, k, evals = self._compute_basis(g_p)

        eps = 1e-12
        should_log = (runner.iter % self.log_interval == 0)
        want_stats = should_log or self.dump_per_sample
        gp_norm = g_p.norm().item()
        stats = ({'aligned/k': float(k),
                  'aligned/plan_grad_norm': gp_norm} if should_log else None)

        # ---- assemble the aligned shared update ----
        merged = torch.zeros_like(g_p)
        raw_aux_sum = torch.zeros_like(g_p)   # for energy-ratio + renorm
        c_p = U.t() @ g_p if U is not None else None
        n_kept = 0
        for t in aux_tasks:
            g = flat[t]
            raw_aux_sum += g
            cosp = (g.dot(g_p) / (g.norm() * g_p.norm()).clamp_min(eps)).item()

            if self.gate_mode == 'full':
                contrib = g
                n_kept += 1
            elif self.gate_mode == 'cosine_gate':
                # keep whole aux grad when aligned with the compass; gate_sign
                # = -1 flips to the ANTI-aligned control arm.
                if cosp * self.gate_sign > 0:
                    contrib = g
                    n_kept += 1
                else:
                    contrib = torch.zeros_like(g)
            else:  # 'component' -- ATTITTUD good/bad/neutral projection
                if U is not None:
                    c = U.t() @ g
                    agree = c * c_p
                    good_c = torch.where(agree > 0, c, torch.zeros_like(c))
                    bad_c = torch.where(agree < 0, c, torch.zeros_like(c))
                    par_good = U @ good_c
                    par_bad = U @ bad_c
                    perp = g - U @ c
                    contrib = (self.alpha_good * par_good
                               + self.alpha_bad * par_bad
                               + self.alpha_neutral * perp)
                    if par_good.norm() > eps:
                        n_kept += 1
                else:
                    contrib = torch.zeros_like(g)
            merged += contrib

            if want_stats and stats is not None:
                stats[f'aligned/{t}/cos_plan'] = cosp
                stats[f'aligned/{t}/contrib_ratio'] = (
                    contrib.norm() / g.norm().clamp_min(eps)).item()

        # planning gradient: compass only (unless apply_primary)
        if self.apply_primary:
            merged += g_p
        if self.include_extra_aux and aux_flat is not None:
            merged += aux_flat

        # ---- optional renormalisation (direction vs magnitude) ----
        pre_norm = merged.norm()
        if self.renorm != 'none' and pre_norm > eps:
            if self.renorm == 'aux_full':
                target = raw_aux_sum.norm()
            else:  # 'plan'
                target = g_p.norm()
            merged = merged * (target / pre_norm)

        # ---- go / no-go diagnostics ----
        if should_log and stats is not None:
            aux_sum_norm = raw_aux_sum.norm().clamp_min(eps)
            # aligned energy ratio: how much aux energy survives the gate,
            # measured against the raw aux sum (pre_norm is before renorm).
            stats['aligned/energy_ratio'] = (pre_norm / aux_sum_norm).item()
            stats['aligned/gate_rate'] = n_kept / max(len(aux_tasks), 1)
            stats['aligned/merged_norm'] = merged.norm().item()
            stats['aligned/aux_sum_norm'] = aux_sum_norm.item()
            # span coverage: how well aux directions cover the plan subspace.
            if U is not None and len(aux_tasks) > 0:
                A = torch.stack([flat[t] / flat[t].norm().clamp_min(eps)
                                 for t in aux_tasks], dim=1)  # (d, T)
                proj = U.t() @ A                              # (k, T)
                stats['aligned/span_cover'] = (
                    proj.pow(2).sum() / (k * len(aux_tasks))).item()
            if self.track_direction:
                dir_stats = self._direction_metrics(flat, want_stats)
                stats.update(dir_stats)
        elif self.track_direction:
            # keep EMAs warm even on non-logging iters
            self._direction_metrics(flat, False)

        if should_log and stats is not None:
            runner.log_buffer.update(stats, runner.outputs['num_samples'])

        return True, merged
