from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
# Reported means and sample SDs from results/mnist_temperature_and_missing_class.pdf.
root=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#263640','text.color':'#263640','axes.edgecolor':'#89949c','axes.linewidth':.7,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(6.5,2.35),layout='constrained')
a,b=axs
colors=['#84939d']+['#226e86']*4
for x,m,sd,c in zip(range(5),[98.13,98.26,98.33,98.22,98.23],[.09,.13,.12,.08,.01],colors):
 a.errorbar(x,m,yerr=sd,fmt='o',markersize=5,capsize=3,elinewidth=1.2,color=c)
a.set(xticks=range(5),xticklabels=['CE','$T=1$','$T=4$','$T=8$','$T=20$'],ylabel='Overall accuracy (%)',ylim=(97.98,98.52),xlabel='Student objective / KD temperature')
a.set_title('(a) Full training set',loc='left',fontweight='bold',pad=10)
a.axhline(98.13,color='#84939d',ls='--',lw=.8,alpha=.6)
b.bar([0,1],[0,80.93],width=.48,color=['#84939d','#226e86'],zorder=3)
b.errorbar([1],[80.93],yerr=[2.36],fmt='none',capsize=4,color='#263640',lw=1.2,zorder=4)
b.set(xticks=[0,1],xticklabels=['CE','KD ($T=4$)'],ylim=(0,100),ylabel='Omitted-digit accuracy (%)',xlabel='Student objective')
b.set_title('(b) Digit 2 excluded from training',loc='left',fontweight='bold',pad=10)
b.text(0,3,'0.00%',ha='center');b.text(1,87,'80.93%',ha='center',fontweight='bold')
for ax in axs:
 ax.grid(axis='y',color='#e6e9ec',lw=.6,zorder=0);ax.set_axisbelow(True);ax.tick_params(length=3,color='#89949c')
fig.savefig(root/'mnist_summary.pdf',bbox_inches='tight');plt.close(fig)

# CIFAR-100: best-checkpoint validation differences from the matched TPU CE.
# Source: results/cifar100_*_validation_s42_202611*.csv; seed 42 only.
fig,ax=plt.subplots(figsize=(6.4,2.25),layout='constrained')
labels=['TCKD (unit weight)','NCKD (unit weight)','Classical KD','Full DKD (1, 8)']
gains=[-4.38,1.58,1.68,3.28]
for y,(v,c) in enumerate(zip(gains,['#b66045','#226e86','#226e86','#225740'])):
 ax.plot([0,v],[y,y],color=c,lw=2.5,alpha=.6)
 ax.scatter(v,y,s=42,color=c,zorder=3)
 ax.text(v+(.16 if v>0 else -.16),y,f'{v:+.2f}',va='center',ha='left' if v>0 else 'right',fontweight='bold',fontsize=9)
ax.axvline(0,color='#89949c',lw=1)
ax.set(yticks=range(4),yticklabels=labels,xlim=(-5.3,4.2),ylim=(-.5,3.5),xlabel='Validation accuracy difference from CE (percentage points)')
ax.invert_yaxis();ax.grid(axis='x',color='#e6e9ec',lw=.6);ax.set_axisbelow(True)
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
fig.savefig(root/'cifar100_gains.pdf',bbox_inches='tight')
plt.close(fig)
