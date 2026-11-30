"""Build an executed analysis notebook for the ATTITTUD per-sample surgery logs.

Produces  analysis/attittud_surgery_analysis.ipynb  (+ figs/*.png) covering every
quantity recorded in  work_dirs/exp/E1{0,2}_*/attittud_persample.jsonl :

  primary task grad norm, per-aux {cos vs primary, frac_bad, mod_ratio, grad_norm},
  subspace coherence / align_ema, ring-buffer fill, loss / ego_loss_status.

The notebook answers the live question: did the per-sample gradient *surgery*
actually change the shared gradient (mod_ratio), or is ATTITTUD's gain really
just the batch-8 finetune?  E10 (plan-primary) vs E12 (det-primary) lets us test
whether swapping the compass task changes the surgery footprint at all.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
co = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# ATTITTUD per-sample surgery diagnostics — E10 (plan-primary) vs E12 (det-primary)

**Data:** `work_dirs/exp/E10_attittud_b1_ft3ep/attittud_persample.jsonl` (plan = compass)
and `.../E12_attittud_detmain_b1_ft3ep/...` (det = compass). One row per micro-sample
(`k` = 1..8 grad-accumulation step within an iter), ~50-iter logging cadence.

**Recorded per row** (see `attittud_optimizer_hook.py:483-560`):
- `plan_grad_norm` — *primary* task grad norm `‖g_p‖`. **Caveat:** in E12 this key is
  overwritten by the aux `plan` grad norm, so E12 has no clean primary(det) norm.
- `{t}_cos_plan` — `cos(g_t, g_p)` = cosine of aux task *t* against the **primary**
  (mis-named "plan"; in E12 it is `cos(g_t, g_det)`).
- `{t}_frac_bad` — energy fraction of `g_t` that **conflicts** with the primary
  subspace (`agree<0` component). This is what surgery flips.
- `{t}_mod_ratio` — `‖g_mod − g_t‖ / ‖g_t‖` = how much surgery **changed** aux *t*.
  This is the direct measure of surgery intervention strength.
- `{t}_coherence`, `{t}_align_ema` — SVD ring-buffer subspace stability.
- `buffer_fill`, `loss`, `ego_loss_status`.

**Surgery rule:** `g_mod = 1·par_good − 1·par_bad + 1·perp` (α = 1/−1/1): keep the
components that agree with the primary subspace, **flip** the conflicting ones,
keep the orthogonal remainder.

> **Central question.** If `mod_ratio ≈ 0` (aux ⟂ primary ⇒ tiny conflicting part),
> surgery barely touches the gradient and ATTITTUD ≈ a plain batch-8 finetune —
> which would explain why plan-primary (E10) and det-primary (E12) score the same.
""")

co(r"""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':110,'axes.grid':True,
                     'grid.alpha':0.25,'font.size':10})

BASE = '/home/yongjae/e2e/HiP-AD-aligned'
FIG  = f'{BASE}/analysis/figs'; os.makedirs(FIG, exist_ok=True)
EPOCH = 28130
TASKS = ['det','map','motion','ego','plan']
COL = {'det':'tab:blue','map':'tab:green','motion':'tab:orange',
       'ego':'tab:red','plan':'tab:purple'}
DS = {
 'E10': dict(path=f'{BASE}/work_dirs/exp/E10_attittud_b1_ft3ep/attittud_persample.jsonl',
             primary='plan', label='E10 plan-primary'),
 'E12': dict(path=f'{BASE}/work_dirs/exp/E12_attittud_detmain_b1_ft3ep/attittud_persample.jsonl',
             primary='det',  label='E12 det-primary'),
}

def load(path):
    rows=[]
    with open(path) as f:
        for ln in f:
            try: rows.append(json.loads(ln))
            except Exception: pass
    return pd.DataFrame(rows)

RAW = {k: load(v['path']) for k,v in DS.items()}
for k,df in RAW.items():
    print(f"{DS[k]['label']:22s} rows={len(df):>7,}  iters {df['iter'].min()}..{df['iter'].max()}  cols={df.shape[1]}")
""")

co(r"""
# ---- per-iter aggregation (mean over the k=1..8 micro-samples) ----
def per_iter(df):
    num = df.select_dtypes('number')
    g = num.groupby('iter').mean()
    g['n_micro'] = df.groupby('iter').size()
    g = g.reset_index()
    g['epoch'] = (g['iter'] // EPOCH).astype(int)
    return g

G = {k: per_iter(df) for k,df in RAW.items()}

def aux_tasks(k):
    p = DS[k]['primary']
    return [t for t in TASKS if t!=p and f'{t}_mod_ratio' in G[k].columns]

def roll(s, w=400):
    return s.rolling(w, min_periods=max(1,w//5), center=True).mean()

for k in DS:
    print(f"{DS[k]['label']:22s} primary={DS[k]['primary']:6s} aux={aux_tasks(k)}  iters_logged={len(G[k])}")
""")

md(r"""## 1. Surgery intervention strength — `mod_ratio`
How much did surgery actually change each aux gradient? `mod_ratio = ‖g_mod−g‖/‖g‖`.
`0` = untouched, `1` = fully rewritten (e.g. a purely-conflicting grad that gets flipped
would be ~2). This is the headline number for "did surgery do anything?".""")
co(r"""
fig, axes = plt.subplots(1,2,figsize=(14,4.6), sharey=True)
for ax,k in zip(axes, DS):
    g = G[k]
    for t in aux_tasks(k):
        ax.plot(g['iter'], roll(g[f'{t}_mod_ratio']), label=t, color=COL[t], lw=1.5)
    for e in (EPOCH,2*EPOCH): ax.axvline(e, ls=':', c='gray', lw=.8)
    ax.set_title(f"{DS[k]['label']} — mod_ratio (rolling 400)")
    ax.set_xlabel('iter'); ax.legend(fontsize=8)
axes[0].set_ylabel('‖g_mod − g‖ / ‖g‖')
plt.tight_layout(); plt.savefig(f'{FIG}/01_mod_ratio.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    for t in aux_tasks(k):
        s=g[f'{t}_mod_ratio']
        rows.append(dict(dataset=DS[k]['label'], task=t, mean=s.mean(),
                         median=s.median(), p95=s.quantile(.95), max=s.max()))
tbl_mod=pd.DataFrame(rows)
print("mod_ratio summary (per-iter):"); print(tbl_mod.round(4).to_string(index=False))
print("\n>> Interpretation: mean mod_ratio ~ fraction of the aux gradient rewritten by surgery.")
""")

md(r"""## 2. Conflict structure — `frac_bad`
Energy fraction of each aux gradient that **conflicts** with the primary subspace
(the part surgery flips). `frac_bad ≈ 0` ⇒ aux is (near-)orthogonal / cooperative with
the primary ⇒ nothing for surgery to fix.""")
co(r"""
fig, axes = plt.subplots(1,2,figsize=(14,4.6), sharey=True)
for ax,k in zip(axes, DS):
    g=G[k]
    for t in aux_tasks(k):
        ax.plot(g['iter'], roll(g[f'{t}_frac_bad']), label=t, color=COL[t], lw=1.5)
    for e in (EPOCH,2*EPOCH): ax.axvline(e, ls=':', c='gray', lw=.8)
    ax.set_title(f"{DS[k]['label']} — frac_bad (rolling 400)")
    ax.set_xlabel('iter'); ax.legend(fontsize=8)
axes[0].set_ylabel('conflicting energy fraction')
plt.tight_layout(); plt.savefig(f'{FIG}/02_frac_bad.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    for t in aux_tasks(k):
        s=g[f'{t}_frac_bad']
        rows.append(dict(dataset=DS[k]['label'], task=t, mean=s.mean(),
                         median=s.median(), p95=s.quantile(.95)))
tbl_fb=pd.DataFrame(rows)
print("frac_bad summary:"); print(tbl_fb.round(5).to_string(index=False))
""")

md(r"""## 3. Alignment with the primary task — `cos_plan` (= cos vs primary)
`cos(g_t, g_primary)`. Near 0 ⇒ orthogonal (the geometry that makes surgery inert).
Negative ⇒ genuine opposition (surgery would flip a lot). We look at both the
trajectory and the full distribution.""")
co(r"""
fig, axes = plt.subplots(2,2,figsize=(14,8))
for j,k in enumerate(DS):
    g=G[k]; axt=axes[0,j]; axd=axes[1,j]
    for t in aux_tasks(k):
        axt.plot(g['iter'], roll(g[f'{t}_cos_plan']), label=t, color=COL[t], lw=1.4)
    axt.axhline(0, c='k', lw=.7);
    for e in (EPOCH,2*EPOCH): axt.axvline(e, ls=':', c='gray', lw=.8)
    axt.set_title(f"{DS[k]['label']} — cos vs primary (rolling 400)")
    axt.set_xlabel('iter'); axt.legend(fontsize=8)
    # distribution (per-iter values)
    data=[g[f'{t}_cos_plan'].dropna() for t in aux_tasks(k)]
    axd.violinplot(data, showmeans=True, showextrema=False)
    axd.set_xticks(range(1,len(aux_tasks(k))+1)); axd.set_xticklabels(aux_tasks(k))
    axd.axhline(0, c='k', lw=.7); axd.set_title(f"{DS[k]['label']} — cos vs primary dist.")
    axd.set_ylabel('cos')
plt.tight_layout(); plt.savefig(f'{FIG}/03_cos_primary.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    for t in aux_tasks(k):
        s=g[f'{t}_cos_plan']
        rows.append(dict(dataset=DS[k]['label'], task=t, mean=s.mean(),
                         std=s.std(), min=s.min(), max=s.max(),
                         pct_negative=float((s<0).mean())))
tbl_cos=pd.DataFrame(rows)
print("cos-vs-primary summary:"); print(tbl_cos.round(4).to_string(index=False))
""")

md(r"""## 4. Symmetry test — does swapping the compass change the surgery footprint?
This is the crux of the "is ATTITTUD just batch-8?" question.

- **Shared aux** `map / motion / ego` are auxiliaries in *both* runs → compare their
  `mod_ratio / frac_bad / cos` directly.
- **Swap pair:** in E10, `det` is an aux modified against `plan`; in E12, `plan` is an
  aux modified against `det`. By cosine symmetry `cos(g_det,g_plan)=cos(g_plan,g_det)`,
  so E10's `det_cos_plan` and E12's `plan_cos_plan` should track each other.

If the per-aux surgery footprint is ~invariant to the compass choice, then the compass
choice is a weak lever — consistent with E10≈E12 final scores.""")
co(r"""
common=['map','motion','ego']
rows=[]
for t in common:
    rows.append(dict(task=t,
        E10_mod=G['E10'][f'{t}_mod_ratio'].mean(), E12_mod=G['E12'][f'{t}_mod_ratio'].mean(),
        E10_fbad=G['E10'][f'{t}_frac_bad'].mean(), E12_fbad=G['E12'][f'{t}_frac_bad'].mean(),
        E10_cos=G['E10'][f'{t}_cos_plan'].mean(),  E12_cos=G['E12'][f'{t}_cos_plan'].mean()))
sym=pd.DataFrame(rows)
print("Shared-aux footprint, E10 vs E12 (means):")
print(sym.round(4).to_string(index=False))

# swap pair: cos(det,plan) seen from each side
d_e10 = G['E10']['det_cos_plan']; p_e12 = G['E12']['plan_cos_plan']
print(f"\nSwap-pair cosine  cos(det,plan):  E10 det_cos_plan mean={d_e10.mean():.4f}  "
      f"| E12 plan_cos_plan mean={p_e12.mean():.4f}")
print(f"Swap-pair surgery: E10 det mod_ratio={G['E10']['det_mod_ratio'].mean():.4f}  "
      f"| E12 plan mod_ratio={G['E12']['plan_mod_ratio'].mean():.4f}")

fig,axes=plt.subplots(1,3,figsize=(15,4.4))
for ax,(col,ttl) in zip(axes,[('mod_ratio','surgery mod_ratio'),
                              ('frac_bad','frac_bad'),('cos_plan','cos vs primary')]):
    x=np.arange(len(common)); w=0.36
    ax.bar(x-w/2,[G['E10'][f'{t}_{col}'].mean() for t in common],w,label='E10 plan-prim',color='tab:purple')
    ax.bar(x+w/2,[G['E12'][f'{t}_{col}'].mean() for t in common],w,label='E12 det-prim',color='tab:blue')
    ax.set_xticks(x); ax.set_xticklabels(common); ax.set_title(f'shared aux — {ttl}'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/04_symmetry.png'); plt.show()
""")

md(r"""## 5. Gradient-norm dynamics
Primary grad norm and aux grad norms over training. **Caveat:** E12's `plan_grad_norm`
column is overwritten by the *aux* `plan` grad (hook records primary norm under the same
key, then the aux loop overwrites it), so E12 has no clean primary(det) norm — we plot
what is available and label accordingly.""")
co(r"""
fig, axes = plt.subplots(1,2,figsize=(14,4.6))
for ax,k in zip(axes, DS):
    g=G[k]
    for t in TASKS:
        c=f'{t}_grad_norm'
        if c in g.columns:
            lbl=t + (' (aux)' if t!=DS[k]['primary'] else ' (primary)')
            ax.plot(g['iter'], roll(g[c]), label=lbl, color=COL[t], lw=1.3)
    if DS[k]['primary']=='plan' and 'plan_grad_norm' in g.columns:
        ax.plot(g['iter'], roll(g['plan_grad_norm']), label='plan (primary)', color='k', lw=1.6, ls='--')
    for e in (EPOCH,2*EPOCH): ax.axvline(e, ls=':', c='gray', lw=.8)
    ax.set_title(f"{DS[k]['label']} — grad norms (rolling 400)")
    ax.set_xlabel('iter'); ax.set_yscale('log'); ax.legend(fontsize=8)
axes[0].set_ylabel('grad norm (log)')
plt.tight_layout(); plt.savefig(f'{FIG}/05_grad_norms.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    for t in TASKS:
        c=f'{t}_grad_norm'
        if c in g.columns:
            rows.append(dict(dataset=DS[k]['label'], task=t, role=('primary' if t==DS[k]['primary'] else 'aux'),
                             gn_mean=g[c].mean(), gn_median=g[c].median(), gn_p99=g[c].quantile(.99)))
print(pd.DataFrame(rows).round(3).to_string(index=False))
""")

md(r"""## 6. Training stability — loss & ego_loss_status blow-ups
Batch-1 makes the ego status head unstable (unbounded MLP, forward positive feedback).
`ego_loss_status` spikes drive the NaN-skips. Compare how violent E10 vs E12 were and
where the spikes cluster.""")
co(r"""
fig, axes = plt.subplots(1,2,figsize=(14,4.6))
for k,c in zip(DS,['tab:purple','tab:blue']):
    g=G[k]
    if 'loss' in g.columns:
        axes[0].plot(g['iter'], roll(g['loss'],200), label=DS[k]['label'], color=c, lw=1.3)
    if 'ego_loss_status' in g.columns:
        axes[1].semilogy(g['iter'], g['ego_loss_status'].clip(lower=1e-3), '.', ms=1.5,
                         label=DS[k]['label'], color=c, alpha=.4)
axes[0].set_title('total loss (rolling 200)'); axes[0].set_xlabel('iter'); axes[0].legend(fontsize=8)
axes[1].set_title('ego_loss_status per logged iter (log)'); axes[1].set_xlabel('iter'); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/06_stability.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    if 'ego_loss_status' not in g.columns: continue
    e=g['ego_loss_status']
    rows.append(dict(dataset=DS[k]['label'], ego_mean=e.mean(), ego_median=e.median(),
                     ego_max=e.max(), n_gt10=int((e>10).sum()), n_gt1e3=int((e>1e3).sum()),
                     n_gt1e6=int((e>1e6).sum())))
print(pd.DataFrame(rows).to_string(index=False))
print("\n(n_gt* = # of logged iters whose mean ego_loss_status exceeded the threshold)")
""")

md(r"""## 7. Subspace stability — coherence, align_ema, buffer fill
`coherence = ‖mean grad‖ / mean‖grad‖ ∈ [0,1]` (1 = perfectly consistent direction across
the ring buffer). `align_ema = cos(g_t, mean)` (current step's alignment). `buffer_fill`
= how full the SVD ring buffer is.""")
co(r"""
fig, axes = plt.subplots(1,3,figsize=(15,4.4))
for k,ls in zip(DS,['-','--']):
    g=G[k]
    if 'buffer_fill' in g.columns:
        axes[0].plot(g['iter'], g['buffer_fill'], ls, label=DS[k]['label'])
    for t in TASKS:
        c=f'{t}_coherence'
        if c in g.columns:
            axes[1].plot(g['iter'], roll(g[c]), ls, color=COL[t], lw=1.1,
                         label=f"{k}:{t}")
    for t in TASKS:
        c=f'{t}_align_ema'
        if c in g.columns:
            axes[2].plot(g['iter'], roll(g[c]), ls, color=COL[t], lw=1.1)
axes[0].set_title('buffer_fill'); axes[0].set_xlabel('iter'); axes[0].legend(fontsize=8)
axes[1].set_title('coherence (rolling 400)'); axes[1].set_xlabel('iter'); axes[1].legend(fontsize=6, ncol=2)
axes[2].set_title('align_ema (rolling 400)'); axes[2].set_xlabel('iter')
plt.tight_layout(); plt.savefig(f'{FIG}/07_subspace.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    for t in TASKS:
        c=f'{t}_coherence'
        if c in g.columns:
            rows.append(dict(dataset=k, task=t, coherence_mean=g[c].mean(),
                             align_ema_mean=g.get(f'{t}_align_ema', pd.Series([np.nan])).mean()))
print(pd.DataFrame(rows).round(4).to_string(index=False))
""")

md(r"""## 8. Correlations — is `mod_ratio` explained by `frac_bad`, and does conflict track opposition?
`mod_ratio` should be driven almost entirely by `frac_bad` (surgery only rewrites the
conflicting energy), and `frac_bad` should rise as `cos_plan` goes negative. Quantifying
this confirms the mechanism and shows surgery has no hidden extra effect.""")
co(r"""
fig, axes = plt.subplots(1,2,figsize=(13,5))
for k,mk in zip(DS,['o','^']):
    g=G[k]
    for t in aux_tasks(k):
        axes[0].scatter(g[f'{t}_frac_bad'], g[f'{t}_mod_ratio'], s=4, alpha=.25, color=COL[t],
                        marker=mk, label=f"{k}:{t}")
        axes[1].scatter(g[f'{t}_cos_plan'], g[f'{t}_frac_bad'], s=4, alpha=.25, color=COL[t], marker=mk)
axes[0].set_xlabel('frac_bad'); axes[0].set_ylabel('mod_ratio'); axes[0].set_title('mod_ratio vs frac_bad')
axes[0].legend(fontsize=6, ncol=2)
axes[1].set_xlabel('cos vs primary'); axes[1].set_ylabel('frac_bad'); axes[1].set_title('frac_bad vs cos')
axes[1].axvline(0, c='k', lw=.7)
plt.tight_layout(); plt.savefig(f'{FIG}/08_correlations.png'); plt.show()

rows=[]
for k in DS:
    g=G[k]
    for t in aux_tasks(k):
        sub=g[[f'{t}_frac_bad',f'{t}_mod_ratio',f'{t}_cos_plan']].dropna()
        rows.append(dict(dataset=k, task=t,
                         r_fbad_mod=sub[f'{t}_frac_bad'].corr(sub[f'{t}_mod_ratio']),
                         r_cos_fbad=sub[f'{t}_cos_plan'].corr(sub[f'{t}_frac_bad'])))
print(pd.DataFrame(rows).round(3).to_string(index=False))
""")

md(r"""## 9. Summary & verdict""")
co(r"""
print("="*72)
print("SURGERY FOOTPRINT SUMMARY  (per-iter means over the full 3-epoch finetune)")
print("="*72)
for k in DS:
    g=G[k]; aux=aux_tasks(k)
    mod=np.mean([g[f'{t}_mod_ratio'].mean() for t in aux])
    fb =np.mean([g[f'{t}_frac_bad'].mean() for t in aux])
    cosabs=np.mean([g[f'{t}_cos_plan'].abs().mean() for t in aux])
    print(f"\n{DS[k]['label']}  (primary={DS[k]['primary']}, aux={aux})")
    print(f"  mean mod_ratio over aux : {mod:.4f}   (fraction of aux grad rewritten)")
    print(f"  mean frac_bad over aux  : {fb:.4f}   (conflicting energy fraction)")
    print(f"  mean |cos vs primary|   : {cosabs:.4f}   (0 = orthogonal)")
    worst=max(aux, key=lambda t:g[f'{t}_frac_bad'].mean())
    print(f"  most-conflicting aux    : {worst} (frac_bad={g[f'{worst}_frac_bad'].mean():.4f}, "
          f"cos={g[f'{worst}_cos_plan'].mean():+.4f})")
print("\n" + "="*72)
print("Read against eval:  E10 L2 0.6632 / mAP 0.5416   vs   E12 L2 0.6594 / mAP 0.5426")
print("="*72)
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name':'python3','display_name':'Python 3'}
nb.metadata['language_info'] = {'name':'python'}
out = '/home/yongjae/e2e/HiP-AD-aligned/analysis/attittud_surgery_analysis.ipynb'
with open(out,'w') as f:
    nbf.write(nb, f)
print('wrote', out, 'with', len(C), 'cells')
