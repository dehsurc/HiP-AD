"""Build an executed, comprehensive comparison notebook across the E10-E13 runs.

Covers everything the eval logs + training log.json + surgery jsonl expose:

  Eval (6 runs): planning L2, collision (obj_col / obj_box_col), detection mAP/NDS
    + per-class AP + TP errors (mATE/mASE/mAOE/mAVE/mAAE), map mAP_normal +
    ped_crossing/divider/boundary, motion car/ped EPA + minADE/minFDE/miss_rate.
  Training dynamics (E10/E12/E13 log.json): total & per-task loss curves,
    grad_norm, ego_loss_status blow-ups, lr schedule.
  Stability: NaN/skip counts (batch-1 vs batch-8).

Outputs analysis/comprehensive_analysis.ipynb (+ figs2/*.png) and prints every
table so the markdown report can quote exact numbers.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
co = lambda s: C.append(nbf.v4.new_code_cell(s))

md(r"""# Comprehensive comparison — E10 / E11 / E12 / E13 (+ baselines)

All runs finetune the SAME 3ep checkpoint for +3ep at effective batch 8, except
where noted. This notebook mines every eval log, training log.json and surgery
jsonl available.

| id | run | surgery | forward |
|----|-----|---------|---------|
| base_3ep | floor (start ckpt) | — | — |
| base_6ep | straight 6ep | ❌ | batch16 |
| E10 | ATTITTUD plan-primary | ✅ SVD | batch1 x accum8 |
| E11 | aligned-aux (plan head frozen) | align-only | batch1 x accum8 |
| E12 | ATTITTUD det-primary | ✅ SVD | batch1 x accum8 |
| E13 | plain finetune | ❌ | batch8 |
""")

co(r"""
import os, re, json, glob, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':110,'axes.grid':True,
                     'grid.alpha':0.25,'font.size':10})

HIPAD='/home/yongjae/e2e/HiP-AD'
ALN='/home/yongjae/e2e/HiP-AD-aligned'
FIG=f'{ALN}/analysis/figs2'; os.makedirs(FIG, exist_ok=True)

# ordered: floor -> baselines -> the 4 finetune runs
EVAL = [
 ('base_3ep',  f'{HIPAD}/eval_base_3ep.log',            'floor (3ep)'),
 ('base_6ep',  f'{HIPAD}/eval_base_6ep.log',            'baseline 6ep'),
 ('E13',       f'{ALN}/eval_e13_b8base.log',            'E13 batch8 (no surgery)'),
 ('E10',       f'{HIPAD}/eval_attittud_6ep_final.log',  'E10 ATTITTUD plan'),
 ('E12',       f'{ALN}/eval_e12_detmain.log',           'E12 ATTITTUD det'),
 ('E11',       f'{ALN}/eval_e11_aligned_gated.log',     'E11 aligned-aux'),
]
LABEL={k:l for k,_,l in EVAL}

def parse_eval(path):
    dline=None
    for ln in open(path, errors='ignore'):
        if 'img_bbox_NuScenes/NDS' in ln:
            s=ln.find('{'); e=ln.rfind('}')
            if s>=0 and e>s: dline=ln[s:e+1]
    if dline is None: return {}
    return eval(dline, {'nan': float('nan'), '__builtins__': {}})

def parse_col_ts(path):
    # per-timestep collision rows: '|   obj_col   | .. % | .. % | ...'
    out={}
    for ln in open(path, errors='ignore'):
        for key in ('obj_col','obj_box_col'):
            if key in ln and '%' in ln and ln.strip().startswith('|'):
                vals=[float(x.strip().rstrip('%')) for x in ln.split('|') if x.strip().endswith('%')]
                if len(vals)>=6: out[key]=vals[:6]  # 6 timesteps, drop avg
    return out

E={}; COL={}
for k,p,_ in EVAL:
    E[k]=parse_eval(p) if os.path.exists(p) else {}
    COL[k]=parse_col_ts(p) if os.path.exists(p) else {}
    print(f"{k:10s} parsed {len(E[k]):3d} keys | L2={E[k].get('L2',float('nan')):.4f} | file={'OK' if E[k] else 'MISSING'}")
""")

md(r"""## 1. Headline table — planning / map / detection / motion / safety""")
co(r"""
def g(k, key, default=np.nan): return E[k].get(key, default)
NB='img_bbox_NuScenes/'
rows=[]
for k,_,lab in EVAL:
    rows.append(dict(run=lab,
        planL2=g(k,'L2'),
        map_mAP=g(k,'mAP_normal'),
        det_mAP=g(k,NB+'mAP'), NDS=g(k,NB+'NDS'),
        car_EPA=g(k,'car_EPA'), car_minADE=g(k,'car_min_ade_err'), car_minFDE=g(k,'car_min_fde_err'),
        obj_col=g(k,'obj_col'), obj_box_col=g(k,'obj_box_col')))
head=pd.DataFrame(rows).set_index('run')
pd.set_option('display.width',200, 'display.max_columns',30)
print(head.round(4).to_string())

# rank each column (best first). L2/minADE/minFDE/col lower better; others higher.
lower=['planL2','car_minADE','car_minFDE','obj_col','obj_box_col']
print('\nBest run per metric:')
for c in head.columns:
    s=head[c]
    best=s.idxmin() if c in lower else s.idxmax()
    print(f"  {c:12s}: {best}  ({s[best]:.4f})")
""")

md(r"""## 2. Planning L2 & safety (collision) — the headline question
E13 (no surgery) vs the ATTITTUD runs. Collision shown per future timestep.""")
co(r"""
fig,axes=plt.subplots(1,3,figsize=(16,4.4))
order=['base_3ep','base_6ep','E13','E10','E12','E11']
cols=['#999','#bbb','tab:green','tab:blue','tab:cyan','tab:red']
axes[0].bar([LABEL[k] for k in order],[g(k,'L2') for k in order],color=cols)
axes[0].set_title('planning L2 (lower=better)'); axes[0].tick_params(axis='x',rotation=35)
axes[0].axhline(g('E13','L2'),ls='--',c='tab:green',lw=1)
for ax,key,ttl in [(axes[1],'obj_col','obj_col (lower=better)'),
                   (axes[2],'obj_box_col','obj_box_col (lower=better)')]:
    ax.bar([LABEL[k] for k in order],[g(k,key)*100 for k in order],color=cols)
    ax.set_title(ttl+' [%]'); ax.tick_params(axis='x',rotation=35)
plt.tight_layout(); plt.savefig(f'{FIG}/11_planning_safety.png'); plt.show()

# per-timestep collision
fig,axes=plt.subplots(1,2,figsize=(13,4.2))
ts=[0.5,1.0,1.5,2.0,2.5,3.0]
for ax,key in zip(axes,['obj_col','obj_box_col']):
    for k in ['E13','E10','E12','E11']:
        if key in COL[k]: ax.plot(ts,COL[k][key],'o-',label=LABEL[k])
    ax.set_title(f'{key} vs horizon'); ax.set_xlabel('future time [s]'); ax.set_ylabel('%'); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{FIG}/12_collision_ts.png'); plt.show()
print('per-timestep collision parsed for:', {k:list(COL[k]) for k in ['E13','E10','E12','E11']})
""")

md(r"""## 3. Detection — mAP, NDS, per-class AP, TP errors""")
co(r"""
CLS=['car','truck','construction_vehicle','bus','trailer','barrier',
     'motorcycle','bicycle','pedestrian','traffic_cone']
def cls_ap(k,c): return np.nanmean([g(k,f'{NB}{c}_AP_dist_{t}') for t in ['0.5','1.0','2.0','4.0']])
runs=['base_6ep','E13','E10','E12','E11']
M=np.array([[cls_ap(k,c) for c in CLS] for k in runs])
fig,ax=plt.subplots(figsize=(13,3.6))
im=ax.imshow(M,aspect='auto',cmap='viridis')
ax.set_xticks(range(len(CLS))); ax.set_xticklabels(CLS,rotation=40,ha='right')
ax.set_yticks(range(len(runs))); ax.set_yticklabels([LABEL[k] for k in runs])
for i in range(len(runs)):
    for j in range(len(CLS)): ax.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',fontsize=7,color='w')
plt.colorbar(im,label='per-class AP'); ax.set_title('Detection per-class AP')
plt.tight_layout(); plt.savefig(f'{FIG}/13_det_perclass.png'); plt.show()

tp=['mATE','mASE','mAOE','mAVE','mAAE']
tpm=pd.DataFrame({LABEL[k]:[g(k,NB+t) for t in tp] for k in runs}, index=tp)
print('Detection summary:')
print(pd.DataFrame({LABEL[k]:[g(k,NB+'mAP'),g(k,NB+'NDS')] for k in runs}, index=['mAP','NDS']).round(4).to_string())
print('\nTP errors (lower=better):'); print(tpm.round(4).to_string())
""")

md(r"""## 4. Map & Motion""")
co(r"""
runs=['base_6ep','E13','E10','E12','E11']
mp=pd.DataFrame({LABEL[k]:[g(k,'mAP_normal'),g(k,'ped_crossing'),g(k,'divider'),g(k,'boundary')] for k in runs},
                index=['mAP_normal','ped_crossing','divider','boundary'])
mo=pd.DataFrame({LABEL[k]:[g(k,'car_EPA'),g(k,'pedestrian_EPA'),g(k,'car_min_ade_err'),
                           g(k,'car_min_fde_err'),g(k,'car_miss_rate_err')] for k in runs},
                index=['car_EPA','ped_EPA','car_minADE','car_minFDE','car_miss_rate'])
print('Map (higher=better):'); print(mp.round(4).to_string())
print('\nMotion:'); print(mo.round(4).to_string())

fig,axes=plt.subplots(1,2,figsize=(13,4))
mp.T.plot.bar(ax=axes[0]); axes[0].set_title('Map AP'); axes[0].tick_params(axis='x',rotation=25); axes[0].legend(fontsize=7)
mo.loc[['car_EPA','ped_EPA']].T.plot.bar(ax=axes[1]); axes[1].set_title('Motion EPA'); axes[1].tick_params(axis='x',rotation=25)
plt.tight_layout(); plt.savefig(f'{FIG}/14_map_motion.png'); plt.show()
""")

md(r"""## 5. Training dynamics — loss curves, grad norm, ego blow-ups, lr
E10 log is split across two files (crash+resume at iter 56260); merged by iter
keeping the later record.""")
co(r"""
TRAIN={
 'E10':[f'{ALN}/work_dirs/exp/E10_attittud_b1_ft3ep/20260707_112140.log.json',
        f'{ALN}/work_dirs/exp/E10_attittud_b1_ft3ep/20260709_111156.log.json'],
 'E12':[f'{ALN}/work_dirs/exp/E12_attittud_detmain_b1_ft3ep/20260711_231108.log.json'],
 'E13':[f'{ALN}/work_dirs/exp/E13_baseline_b8_ft3ep/20260713_164357.log.json'],
}
IPE={'E10':28130,'E12':28130,'E13':3516}  # iters per epoch
def load_train(paths):
    rec={}
    for p in paths:
        if not os.path.exists(p): continue
        for ln in open(p, errors='ignore'):
            try: d=json.loads(ln)
            except: continue
            if d.get('mode')=='train' and 'iter' in d: rec[d['iter']]=d
    df=pd.DataFrame([rec[k] for k in sorted(rec)])
    return df
T={k:load_train(v) for k,v in TRAIN.items()}
for k in T:
    T[k]['epoch_f']=T[k]['iter']/IPE[k]
    print(f"{k}: {len(T[k])} train recs, iter {T[k]['iter'].min()}..{T[k]['iter'].max()}")
def roll(s,w=30): return s.rolling(w,min_periods=1,center=True).mean()
CT={'E13':'tab:green','E10':'tab:blue','E12':'tab:cyan'}
""")

co(r"""
fig,axes=plt.subplots(2,3,figsize=(16,8))
def plot_metric(ax,col,ttl,logy=False,roll_w=30):
    for k in ['E13','E10','E12']:
        if col in T[k].columns:
            ax.plot(T[k]['epoch_f'],roll(T[k][col],roll_w),color=CT[k],label=k,lw=1.3)
    ax.set_title(ttl); ax.set_xlabel('epoch'); ax.legend(fontsize=8)
    if logy: ax.set_yscale('log')
plot_metric(axes[0,0],'loss','total loss')
plot_metric(axes[0,1],'plan_loss_temp_reg','plan_loss_temp_reg (planning core)')
plot_metric(axes[0,2],'grad_norm','grad_norm')
plot_metric(axes[1,0],'ego_loss_status','ego_loss_status (log)',logy=True,roll_w=1)
plot_metric(axes[1,1],'det_loss_box','det_loss_box')
plot_metric(axes[1,2],'lr','lr schedule',roll_w=1)
plt.tight_layout(); plt.savefig(f'{FIG}/15_train_dynamics.png'); plt.show()

# end-of-training loss (last 5% mean)
print('End-of-training mean loss (last 5% of iters):')
for k in ['E13','E10','E12']:
    df=T[k]; tail=df[df['iter']>0.95*df['iter'].max()]
    print(f"  {k}: total={tail['loss'].mean():.3f}  plan_reg={tail['plan_loss_temp_reg'].mean():.3f}  "
          f"det_box={tail['det_loss_box'].mean():.3f}  ego={tail['ego_loss_status'].mean():.3f}")
""")

md(r"""## 6. Stability — NaN / skip events (batch-1 vs batch-8)""")
co(r"""
def count_skips(patterns):
    n=0; files=[]
    for pat in patterns:
        for p in glob.glob(pat):
            c=0
            try:
                for ln in open(p, errors='ignore'):
                    low=ln.lower()
                    if 'skip' in low or 'non-finite' in low or 'nan' in low: c+=1
            except: pass
            if c: files.append((os.path.basename(p),c)); n+=c
    return n, files
SK={
 'E10 (batch1)': [f'{ALN}/work_dirs/exp/E10_attittud_b1_ft3ep/2026*.log'],
 'E12 (batch1)': [f'{ALN}/E12_attittud_detmain_b1_ft3ep_train.log',
                  f'{ALN}/work_dirs/exp/E12_attittud_detmain_b1_ft3ep/2026*.log'],
 'E13 (batch8)': [f'{ALN}/E13_baseline_b8_ft3ep_train.log',
                  f'{ALN}/work_dirs/exp/E13_baseline_b8_ft3ep/2026*.log'],
}
print('NaN/skip-related log lines:')
for k,pats in SK.items():
    n,files=count_skips(pats)
    print(f"  {k:14s}: {n:5d} lines   {files}")

# ego_loss_status peak comparison from the json logs
print('\nego_loss_status stats from log.json:')
for k in ['E13','E10','E12']:
    e=T[k]['ego_loss_status']
    print(f"  {k}: mean={e.mean():.2f} median={e.median():.3f} max={e.max():.1f} "
          f"n(>10)={int((e>10).sum())} n(>1e3)={int((e>1e3).sum())}")
""")

md(r"""## 7. Verdict""")
co(r"""
print('='*70)
print('FINAL RANKING (plan L2, lower=better)')
print('='*70)
lb=sorted(EVAL, key=lambda x: E[x[0]].get('L2',9))
for k,_,lab in lb:
    print(f"  {E[k].get('L2',float('nan')):.4f}  {lab}")
print('\nKey deltas:')
print(f"  surgery cost   : E10 {g('E10','L2'):.4f} -> E13 {g('E13','L2'):.4f}  "
      f"({100*(g('E13','L2')-g('E10','L2'))/g('E10','L2'):+.1f}% by REMOVING surgery)")
print(f"  compass swap   : E10 {g('E10','L2'):.4f} vs E12 {g('E12','L2'):.4f}  (primary plan vs det)")
print(f"  finetune gain  : floor {g('base_3ep','L2'):.4f} -> E13 {g('E13','L2'):.4f}  "
      f"({100*(g('E13','L2')-g('base_3ep','L2'))/g('base_3ep','L2'):+.1f}%)")
""")

nb['cells']=C
nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3'}
nb.metadata['language_info']={'name':'python'}
out='/home/yongjae/e2e/HiP-AD-aligned/analysis/comprehensive_analysis.ipynb'
with open(out,'w') as f: nbf.write(nb,f)
print('wrote', out, 'with', len(C),'cells')
