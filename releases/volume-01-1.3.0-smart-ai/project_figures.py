"""Draw original teaching/result figures from locally saved JSON only."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def make(results,out):
 r=json.loads(Path(results).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 col=['#17395B','#078281','#C76125']
 def save(fig,name):fig.savefig(out/f'{name}.png',dpi=180,facecolor='white');plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(7.3,3.6),layout='constrained')
 p=r['project_01_demand']
 for a,m in zip(ax,['MAE','RMSE']):
  vals=[p[f'baseline_{m}'],p[f'regression_{m}']];a.bar(['Last observed','Regression'],vals,color=col[:2]);a.set_title(m+' (units)');[a.text(i,v*1.015,f'{v:,.0f}',ha='center',fontsize=9) for i,v in enumerate(vals)];a.set_ylim(0,max(vals)*1.15)
 fig.suptitle('Project 1 — recorded sales proxy, chronological test',fontweight='bold');save(fig,'project1')
 fig,ax=plt.subplots(figsize=(7.3,3.7),layout='constrained');p=r['project_02_fraud'];n=list(p['models']);v=[p['models'][m]['average_precision'] for m in n];ax.bar(n,v,color=col[:2]);ax.axhline(p['no_skill_average_precision'],linestyle='--',color=col[2],label='No-skill AP');ax.set_ylim(0,max(v)*1.15);ax.set_title(f"Project 2 — {p['source']}, average precision",fontweight='bold');ax.legend();save(fig,'project2')
 fig,ax=plt.subplots(figsize=(7.3,3.7),layout='constrained');p=r['project_03_segment'];v=p['cluster_sizes'];ax.bar(['Cluster '+str(i) for i in range(len(v))],v,color=col);ax.set_ylabel('Customer records');ax.set_title('Project 3 — exploratory customer groups',fontweight='bold');ax.text(.98,.94,f"Silhouette = {p['silhouette']:.3f}",ha='right',transform=ax.transAxes);save(fig,'project3')
 fig,ax=plt.subplots(figsize=(7.3,3.7),layout='constrained');p=r['project_04_pca'];v=[p['raw_accuracy'],p['pca_accuracy']];ax.bar(['64 features','16 principal components'],v,color=col[:2]);ax.set_ylim(0,1.1);ax.set_ylabel('Held-out accuracy');ax.set_title('Project 4 — UCI digits; not medical imaging',fontweight='bold');[ax.text(i,x+.02,f'{x:.3f}',ha='center') for i,x in enumerate(v)];save(fig,'project4')
if __name__=='__main__':make(sys.argv[1],sys.argv[2])
