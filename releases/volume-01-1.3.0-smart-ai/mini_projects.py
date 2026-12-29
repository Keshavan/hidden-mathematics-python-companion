"""Four educational mini-projects. Real source data never redistributed by this package.
Run with --retail /path/to/Online Retail.xlsx --fraud to fetch OpenML 1597.
Without external inputs projects 1–3 run explicit synthetic fixtures for offline practice.
Project 4 uses the bundled UCI handwritten digits dataset, not clinical MRI.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error,mean_squared_error,average_precision_score,roc_auc_score,precision_score,recall_score,silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits,fetch_openml
from sklearn.model_selection import train_test_split

def retail_data(path):
    if path:
        d=pd.read_excel(path,engine="openpyxl")
        d=d[d.Quantity.gt(0)&d.UnitPrice.gt(0)&~d.InvoiceNo.astype(str).str.startswith("C")].copy()
        d["InvoiceDate"]=pd.to_datetime(d.InvoiceDate)
        return d,"UCI Online Retail (positive purchases; cancellations excluded)"
    rng=np.random.default_rng(17);n=4000
    d=pd.DataFrame({"InvoiceNo":np.arange(n).astype(str),"InvoiceDate":pd.Timestamp("2020-01-01")+pd.to_timedelta(rng.integers(0,150,n),unit="D"),"Quantity":rng.integers(1,9,n),"UnitPrice":rng.uniform(1,12,n),"CustomerID":rng.integers(1,151,n)})
    return d,"SYNTHETIC retail fixture"

def demand(d,src):
    d=d.copy();d["day"]=d.InvoiceDate.dt.normalize()
    # Daily positive purchases proxy, not latent demand. Use calendar days, exclude partial end days.
    ts=d.groupby("day").Quantity.sum().sort_index()
    # Missing calendar dates are not automatically known zero: skip days without observed records.
    ts=ts.iloc[1:-1]
    dd=pd.DataFrame({"y":ts,"lag":ts.shift(1),"weekday":ts.index.dayofweek},index=ts.index).dropna()
    cut=int(.8*len(dd));train,test=dd.iloc[:cut],dd.iloc[cut:]
    X=["lag","weekday"];f=LinearRegression().fit(train[X],train.y)
    pred=np.maximum(0,f.predict(test[X]))
    return {"source":src,"target":"positive recorded units on next observed sales date (sales proxy)", "train_days":len(train),"test_days":len(test),
            "train_end":str(train.index[-1].date()),"test_start":str(test.index[0].date()),
            "baseline_MAE":float(mean_absolute_error(test.y,test.lag)),"regression_MAE":float(mean_absolute_error(test.y,pred)),
            "baseline_RMSE":float(np.sqrt(mean_squared_error(test.y,test.lag))),"regression_RMSE":float(np.sqrt(mean_squared_error(test.y,pred)))}

def fraud(real=False,data_home=None):
    if real:
        ds=fetch_openml(data_id=1597,as_frame=True,data_home=data_home,parser="auto")
        X=ds.data.copy(); y=ds.target.astype(int).to_numpy();src="OpenML 1597, anonymised credit-card transactions"
        order=np.argsort(X["Time"].to_numpy(),kind="stable");X=X.iloc[order].to_numpy(dtype=float);y=y[order]
    else:
        rng=np.random.default_rng(17);n=12000;y=(rng.uniform(size=n)<.012).astype(int);X=rng.normal(size=(n,5));X[:,0]+=2*y;X[:,1]+=1.2*y;src="SYNTHETIC fraud fixture"
    cut=int(len(y)*.7);Xtr,Xte=X[:cut],X[cut:];ytr,yte=y[:cut],y[cut:]
    models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,class_weight="balanced",random_state=17)),
            "tree":DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,class_weight="balanced",random_state=17)}
    scores={}
    for name,m in models.items():
        m.fit(Xtr,ytr);p=m.predict_proba(Xte)[:,1];pred=p>=.5
        scores[name]={"average_precision":float(average_precision_score(yte,p)),"ROC_AUC":float(roc_auc_score(yte,p)),
                      "precision_at_0_5":float(precision_score(yte,pred,zero_division=0)),"recall_at_0_5":float(recall_score(yte,pred,zero_division=0))}
    return {"source":src,"n_train":len(ytr),"n_test":len(yte),"positive_test":int(yte.sum()),"no_skill_average_precision":float(yte.mean()),"models":scores,
            "limitations":"Temporal split by available Time for real data; upstream PCA and dependence across transactions are not independently verified; no accusation or automatic action."}

def segment(d,src):
    d=d.dropna(subset=["CustomerID"]).copy();d["revenue"]=d.Quantity*d.UnitPrice
    ref=d.InvoiceDate.max()+pd.Timedelta(days=1)
    r=d.groupby("CustomerID").agg(last=("InvoiceDate","max"),frequency=("InvoiceNo","nunique"),monetary=("revenue","sum"))
    r["recency"]=(ref-r["last"]).dt.days
    z=StandardScaler().fit_transform(np.log1p(r[["recency","frequency","monetary"]]))
    m=KMeans(n_clusters=3,n_init=10,random_state=17).fit(z)
    # Outputs contain only aggregate quantities, no customer IDs.
    return {"source":src,"customers":len(r),"features":["recency_days","invoice_count","purchase_value"],"k":3,
            "cluster_sizes":np.bincount(m.labels_,minlength=3).tolist(),
            "silhouette":float(silhouette_score(z,m.labels_,sample_size=min(2000,len(z)),random_state=17)),
            "limitations":"Exploratory snapshot, not proof of stable or causal customer segments; no individual identities republished."}

def pca_project():
    X,y=load_digits(return_X_y=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=17,stratify=y)
    # Standardise only on training data; compare same held-out images.
    raw=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=17))
    reduced=make_pipeline(StandardScaler(),PCA(n_components=16,random_state=17),LogisticRegression(max_iter=1000,random_state=17))
    raw.fit(Xtr,ytr);reduced.fit(Xtr,ytr)
    return {"source":"UCI handwritten digits via sklearn load_digits; non-clinical benchmark",
            "train_images":len(Xtr),"test_images":len(Xte),"original_features":64,"components":16,
            "explained_variance_training":float(reduced.named_steps["pca"].explained_variance_ratio_.sum()),
            "raw_accuracy":float(raw.score(Xte,yte)),"pca_accuracy":float(reduced.score(Xte,yte)),
            "limitations":"Illustrates dimension reduction; not a replication of the prostate MRI study and not medical evidence."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--retail");p.add_argument("--fraud",action="store_true");p.add_argument("--data-home");p.add_argument("--out",default="mini_project_results.json");a=p.parse_args()
    d,src=retail_data(a.retail)
    r={"project_01_demand":demand(d,src),"project_02_fraud":fraud(a.fraud,a.data_home),"project_03_segment":segment(d,src),"project_04_pca":pca_project()}
    Path(a.out).write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r,indent=2))
