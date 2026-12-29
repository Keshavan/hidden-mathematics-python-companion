"""Smart AI Volume 1: deterministic, small, educational experiments.
No production decisions, identification of people, clinical diagnosis, or live services.
Run: python smart_ai_labs.py --out results.json --figures figures
"""
import argparse, json, math
from pathlib import Path
import numpy as np

def c01():
    a,b=np.array([3.,4.]),np.array([4.,3.])
    return {"dot":float(a@b),"norm_a":float(np.linalg.norm(a)),
            "cosine":float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))}
def c02():
    x,y,w=2.,3.,1.
    loss=(w*x-y)**2; grad=2*x*(w*x-y); new=w-.1*grad
    h=1e-5
    fd=(((w+h)*x-y)**2-((w-h)*x-y)**2)/(2*h)
    return {"loss_before":loss,"gradient":grad,"finite_difference":fd,"weight_after":new,"loss_after":(new*x-y)**2}
def c03():
    tp,fp,fn,tn=9,50,1,940
    return {"prevalence":(tp+fn)/(tp+fp+fn+tn),"sensitivity":tp/(tp+fn),
            "precision":tp/(tp+fp),"specificity":tn/(tn+fp)}
def c04():
    x=np.array([48,52,49,51,50],float)
    from scipy.stats import t
    mean=x.mean(); sd=x.std(ddof=1); half=t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x))
    return {"n":len(x),"mean":float(mean),"sample_sd":float(sd),"ci95":[float(mean-half),float(mean+half)]}
def c05():
    # All values fictional; complete comparable baskets and mandatory fees.
    a=np.array([7,4,6]); b=np.array([6,5,4]); fee_a,fee_b=2,3
    choices={"store_a":int(a.sum()+fee_a),"store_b":int(b.sum()+fee_b),
             "split":int(np.minimum(a,b).sum()+fee_a+fee_b)}
    return {"costs":choices,"least_cost":min(choices,key=choices.get)}
def c06():
    p=np.array([.5,.25,.25]); q=np.array([.25,.5,.25])
    fs=8000; tone=np.sin(2*np.pi*440*np.arange(fs)/fs)
    freq=np.fft.rfftfreq(fs,1/fs); mag=np.abs(np.fft.rfft(tone))
    return {"entropy_bits":float(-p@np.log2(p)),"cross_entropy_bits":float(-p@np.log2(q)),
            "kl_bits":float(p@np.log2(p/q)),"original_tone_peak_hz":float(freq[mag.argmax()])}
def c07():
    x=np.linspace(-1,1,15); y=x+.13*np.random.default_rng(17).normal(size=x.size)
    tx=np.linspace(-.95,.95,31); true=tx
    low=np.polyfit(x,y,1); high=np.polyfit(x,y,12)
    def mse(a,b):return float(np.mean((a-b)**2))
    return {"degree_1_train_mse":mse(np.polyval(low,x),y),"degree_12_train_mse":mse(np.polyval(high,x),y),
            "degree_1_clean_grid_mse":mse(np.polyval(low,tx),true),"degree_12_clean_grid_mse":mse(np.polyval(high,tx),true)}
def c08():
    from sklearn.metrics import confusion_matrix, precision_score,recall_score,roc_auc_score
    y=np.array([1,0,1,0,0,1,0,0]); s=np.array([.9,.7,.6,.4,.4,.3,.2,.1])
    yh=s>=.5
    return {"confusion_matrix":confusion_matrix(y,yh).tolist(),"precision":float(precision_score(y,yh)),
            "recall":float(recall_score(y,yh)),"auc":float(roc_auc_score(y,s))}
def c09():
    # Toy learning decision; rewards are illustrative and no actions are executed.
    rewards=np.array([2.,0.,1.]); q=np.zeros(3); alpha=.5
    for i,r in enumerate(rewards):q[i]+=alpha*(r-q[i])
    return {"supervised_label_count":3,"unlabelled_record_count":3,"toy_value_estimates":q.tolist()}
def c10():
    x=np.array([1.,2.,3.,4.]); y=np.array([2.,3.,5.,4.])
    slope,intercept=np.polyfit(x,y,1)
    return {"slope":float(slope),"intercept":float(intercept),"prediction_at_5":float(5*slope+intercept),
            "in_sample_mse":float(np.mean((y-(slope*x+intercept))**2))}
def c11():
    from sklearn.neighbors import KNeighborsClassifier
    X=np.array([[0,0],[0,1],[1,0],[4,4],[4,5],[5,4]],float); y=np.array([0,0,0,1,1,1])
    model=KNeighborsClassifier(n_neighbors=3).fit(X,y)
    return {"query":[4.,4.5],"prediction":int(model.predict([[4,4.5]])[0]),"neighbours":model.kneighbors([[4,4.5]],return_distance=False)[0].tolist()}
def c12():
    def gini(y):
        p=np.bincount(y,minlength=2)/len(y);return float(1-p@p)
    y=np.array([0,0,0,1,1,1]); left=y[:3];right=y[3:]
    return {"parent_gini":gini(y),"weighted_child_gini":.5*gini(left)+.5*gini(right),"gain":gini(y)-.5*gini(left)-.5*gini(right)}
def c13():
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    X=np.array([[1,1],[1,2],[2,1],[8,8],[8,9],[9,8]],float)
    km=KMeans(n_clusters=2,random_state=17,n_init=10).fit(X)
    pca=PCA(n_components=1).fit(X)
    centers=sorted(km.cluster_centers_.tolist())
    return {"centers":centers,"inertia":float(km.inertia_),"first_component_variance_ratio":float(pca.explained_variance_ratio_[0])}

LABS=[c01,c02,c03,c04,c05,c06,c07,c08,c09,c10,c11,c12,c13]
def run_all():
    return {f"V1C{i:02d}-SMART01":fn() for i,fn in enumerate(LABS,1)}

def draw_all(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    navy='#17395B';teal='#078281';orange='#C76125'
    def fig(n,title):
        f,a=plt.subplots(figsize=(7.0,3.75),layout='constrained');a.set_title(f'{n:02d}  {title}',loc='left',color=navy,fontweight='bold',fontsize=13);return f,a
    def save(f,n):
        f.savefig(out/f'c{n:02d}.png',dpi=200,facecolor='white');plt.close(f)
    f,a=fig(1,'Vectors and cosine similarity')
    for xy,c,l in [([3,4],teal,'a=(3,4)'),([4,3],orange,'b=(4,3)')]:
        a.quiver(0,0,*xy,color=c,angles='xy',scale_units='xy',scale=1);a.text(xy[0]+.05,xy[1]+.12,l,color=c)
    a.set(xlim=(0,5),ylim=(0,5),xlabel='Feature 1',ylabel='Feature 2',aspect='equal');a.grid(alpha=.2);a.text(.2,4.5,'dot product = 24; cosine = 0.96',color=navy);save(f,1)
    f,a=fig(2,'One gradient update');w=np.linspace(0,2.5,200);a.plot(w,(2*w-3)**2,color=navy);a.scatter([1,1.4],[1,.04],c=[orange,teal]);a.annotate('w=1.0, L=1',(1,1),(.3,4),arrowprops={'arrowstyle':'->'});a.annotate('w=1.4, L=0.04',(1.4,.04),(1.65,2.5),arrowprops={'arrowstyle':'->'});a.set(xlabel='w',ylabel='Squared loss');save(f,2)
    f,a=fig(3,'A rare event changes the meaning of an alert');a.bar(['True alerts','False alerts'],[9,50],color=[teal,orange]);a.set_ylabel('Alerts');a.text(0,10,'9',ha='center');a.text(1,51,'50',ha='center');a.text(.25,35,'Precision = 9 / 59 ≈ 15.3%',color=navy);save(f,3)
    f,a=fig(4,'Sample average and uncertainty');v=[48,52,49,51,50];a.scatter(v,[1]*5,color=teal,s=60);r=c04();a.errorbar(r['mean'],1.25,xerr=[[r['mean']-r['ci95'][0]],[r['ci95'][1]-r['mean']]],fmt='o',color=navy,capsize=5);a.set(xlabel='Processing time (minutes)',yticks=[1,1.25],yticklabels=['Sample','95% t interval'],ylim=(.75,1.5));save(f,4)
    f,a=fig(5,'Compare complete payable costs');r=c05()['costs'];a.bar(['Store A','Store B','Split'],list(r.values()),color=[navy,teal,orange]);a.set_ylabel('Fictional cost (A$)');[a.text(i,v+.15,str(v),ha='center') for i,v in enumerate(r.values())];save(f,5)
    f,a=fig(6,'A signal represented in frequency');t=np.arange(8000)/8000;x=np.sin(2*np.pi*440*t);mag=np.abs(np.fft.rfft(x))/4000;freq=np.fft.rfftfreq(len(x),1/8000);a.plot(freq,mag,color=teal);a.set(xlim=(350,530),xlabel='Frequency (Hz)',ylabel='Amplitude');a.annotate('440 Hz original tone',(440,1),(455,.75),arrowprops={'arrowstyle':'->'});save(f,6)
    f,a=fig(7,'Training fit is not generalisation');x=np.linspace(-1,1,15);y=x+.13*np.random.default_rng(17).normal(size=x.size);tx=np.linspace(-1,1,200);a.scatter(x,y,color=navy);a.plot(tx,np.polyval(np.polyfit(x,y,1),tx),label='degree 1',color=teal);a.plot(tx,np.polyval(np.polyfit(x,y,12),tx),label='degree 12',color=orange);a.plot(tx,tx,'--',label='clean target',color='gray');a.set(xlabel='Feature',ylabel='Target',ylim=(-1.7,1.7));a.legend();save(f,7)
    f,a=fig(8,'Confusion matrix at threshold 0.5');m=np.array(c08()['confusion_matrix']);a.imshow(m,cmap='Blues',vmin=0,vmax=m.max()+1);a.set(xticks=[0,1],yticks=[0,1],xticklabels=['Predicted 0','Predicted 1'],yticklabels=['Actual 0','Actual 1']);[a.text(j,i,str(m[i,j]),ha='center',va='center',fontsize=17,color=navy) for i in range(2) for j in range(2)];save(f,8)
    f,a=fig(9,'Choose a learning formulation');a.axis('off')
    for x,y,s in [(.5,.8,'What evidence do we have?'),(.17,.25,'Numerical target\nRegression'),(.5,.25,'Category target\nClassification'),(.83,.25,'No task labels\nClustering')]:
        a.text(x,y,s,ha='center',va='center',transform=a.transAxes,bbox=dict(boxstyle='round,pad=.5',fc='#E8F5F4',ec=teal))
    for end in [.17,.5,.83]:a.annotate('',xy=(end,.43),xytext=(.5,.69),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':navy})
    save(f,9)
    f,a=fig(10,'Fit a line to four observations');x=np.arange(1,5);y=np.array([2,3,5,4]);r=c10();a.scatter(x,y,color=teal);xx=np.linspace(0,5,100);a.plot(xx,r['slope']*xx+r['intercept'],color=navy);a.set(xlabel='Input',ylabel='Output');a.text(.15,4.6,'ŷ = 1.5 + 0.8x',color=navy);save(f,10)
    f,a=fig(11,'Nearest neighbours');X=np.array([[0,0],[0,1],[1,0],[4,4],[4,5],[5,4]]);a.scatter(X[:3,0],X[:3,1],label='Class 0',color=teal,s=65);a.scatter(X[3:,0],X[3:,1],label='Class 1',color=orange,s=65);a.scatter(4,4.5,marker='*',s=150,label='query',color=navy);a.set(xlabel='Feature 1',ylabel='Feature 2');a.legend();save(f,11)
    f,a=fig(12,'A split reduces impurity');a.axis('off')
    for x,y,s in [(.5,.78,'Parent: 3 zeros, 3 ones\nGini = 0.5'),(.22,.22,'Child: 3 zeros\nGini = 0'),(.78,.22,'Child: 3 ones\nGini = 0')]:a.text(x,y,s,ha='center',va='center',transform=a.transAxes,bbox=dict(boxstyle='round,pad=.5',fc='#E8F5F4',ec=teal))
    for end in [.22,.78]:a.annotate('',xy=(end,.38),xytext=(.5,.61),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':navy})
    save(f,12)
    f,a=fig(13,'Clustering and the first principal direction');X=np.array([[1,1],[1,2],[2,1],[8,8],[8,9],[9,8]],float)
    a.scatter(X[:3,0],X[:3,1],color=teal,s=75);a.scatter(X[3:,0],X[3:,1],color=orange,s=75)
    for c in c13()['centers']:a.scatter(*c,marker='x',color=navy,s=90)
    a.plot([0,10],[0,10],'--',color=navy,label='principal direction');a.set(xlabel='Feature 1',ylabel='Feature 2',xlim=(0,10),ylim=(0,10));a.legend();save(f,13)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results.json');p.add_argument('--figures')
    a=p.parse_args();r=run_all();Path(a.out).write_text(json.dumps(r,indent=2)+'\n')
    if a.figures:draw_all(a.figures)
    print(json.dumps(r,indent=2))
