"""Plot pooled confusion matrix, per-child votes and per-fold curves for a gkfold/loso run.
Usage: python plot_cv_summary.py results/gkfold_all19 1D-CNN-GRU out.png"""
import json, csv, glob, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(f'{d}/results.json'))['results'][name]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig = plt.figure(figsize=(13,9.0)); top, bot = fig.subfigures(2,1,hspace=0.06)
ax0, ax1 = top.subplots(1,2,gridspec_kw={'width_ratios':[1,2.5]})
cm = np.array([[r['tn'],r['fp']],[r['fn'],r['tp']]])
ax0.imshow(cm/cm.sum(1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
for i in range(2):
    for j in range(2):
        pct = cm[i,j]/cm[i].sum()*100
        ax0.text(j,i,f"{cm[i,j]:,}\n({pct:.1f}%)",ha='center',va='center',fontsize=11,color='white' if pct>60 else 'black')
ax0.set_xticks([0,1],['Control','Patient']); ax0.set_yticks([0,1],['Control','Patient'],rotation=90,va='center')
ax0.set_xlabel('Predicted label'); ax0.set_ylabel('True label'); [s.set_visible(False) for s in ax0.spines.values()]
ax0.set_title(f"(a) Pooled confusion matrix ({cm.sum():,} segments)\nacc {r['accuracy']:.1f}%  sens {r['sensitivity']:.1f}%  spec {r['specificity']:.1f}%",fontsize=10)
ps = r['per_subject']; order = sorted(ps,key=lambda s:(s[0],int(''.join(c for c in s if c.isdigit()) or 0)))
fr = [ps[s]['frac_pred_epileptic'] for s in order]; lab = [ps[s]['label'] for s in order]
bars = ax1.bar(order,fr,color=['#2a6fdb' if l==0 else '#e07a1f' for l in lab])
for b,l,f in zip(bars,lab,fr):
    if (f>=0.5)!=(l==1):
        b.set_edgecolor('black'); b.set_linewidth(1.8); ax1.text(b.get_x()+b.get_width()/2,f+0.02,'wrong',ha='center',fontsize=8)
ax1.axhline(0.5,color='gray',ls='--',lw=1); ax1.set_ylim(0,1.1); ax1.set_ylabel('Fraction of segments predicted epileptic')
ax1.set_title(f"(b) Per-child result: {r['subjects_correct']}/{r['n_subjects']} children correct by majority vote\nblue = IED-free (H), orange = epileptic (P); bars above the dashed line are called epileptic",fontsize=10)
axl, axa = bot.subplots(1,2); files = sorted(glob.glob(f'{d}/history_{name}_*.csv')); cl = plt.cm.viridis(np.linspace(0,0.85,len(files)))
for c,f in zip(cl,files):
    rows = list(csv.DictReader(open(f))); ep = [int(x['epoch'])+1 for x in rows]; tag = f.split('_')[-1][:-4]
    for ax,key in [(axl,'loss'),(axa,'accuracy')]:
        ax.plot(ep,[float(x[key]) for x in rows],color=c,lw=1.8,label=f'{tag} train')
        ax.plot(ep,[float(x['val_'+key]) for x in rows],color=c,lw=1.8,ls='--',label=f'{tag} validation')
axl.set(xlabel='Training epoch',ylabel='Binary cross-entropy',title='(c) Loss: solid = training children, dashed = held-out validation children')
axa.set(xlabel='Training epoch',ylabel='Accuracy',title='(d) Accuracy: solid = training children, dashed = held-out validation children')
for ax in (axl,axa): ax.grid(alpha=0.3,lw=0.5); ax.title.set_fontsize(10)
if len(files) <= 6: axa.legend(fontsize=7.5,ncol=2,frameon=False,loc='lower right')
top.suptitle(f'{name}: subject-wise cross-validation', fontsize=11, y=1.07)
fig.savefig(out,dpi=170,bbox_inches='tight'); fig.savefig(out.rsplit('.',1)[0]+'.pdf',bbox_inches='tight')
