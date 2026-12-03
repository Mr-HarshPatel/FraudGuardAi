"""Fit and evaluate five classifiers using private artifacts from train.py. Run from the repository root."""
import gc
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve, confusion_matrix,
                            roc_auc_score, auc, f1_score, precision_score, recall_score)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix, vstack
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

root = Path(__file__).resolve().parent.parent
data = root / 'work/cleaning'
results = root / 'work/compare'
results.mkdir(exist_ok=True, parents=True)
baseline = Path(__file__).resolve().parent/'dist/model.json'
prior=json.loads(baseline.read_text())
if prior.get('version')==2:(results/'baseline.json').write_text(json.dumps(prior,separators=(',',':')))
del prior
X = np.load(data/'model_matrix.npy', mmap_mode='r')
ids = pd.read_csv(data/'split_membership.csv')
rows = pd.read_csv(data/'cleaned_transactions.csv.gz',usecols=['TransactionID','isFraud','TransactionDT'])
assert np.array_equal(ids.TransactionID, rows.TransactionID)
a = int((ids.split=='train').sum())
b = a + int((ids.split=='validation').sum())
assert list(ids.split.unique()) == ['train','validation','test']
assert rows.TransactionDT.is_monotonic_increasing and rows.TransactionDT[a-1]<rows.TransactionDT[a] and rows.TransactionDT[b-1]<rows.TransactionDT[b]
y = rows.isFraud.to_numpy(dtype=int)
models = {
    'Random Forest': None,
    'LightGBM': LGBMClassifier(n_estimators=350,num_leaves=63,learning_rate=.08,random_state=42,n_jobs=4,verbosity=-1,force_col_wise=True),
    'XGBoost': XGBClassifier(n_estimators=300,max_depth=7,learning_rate=.10,tree_method='hist',max_bin=64,n_jobs=4,random_state=42),
    'CatBoost': CatBoostClassifier(iterations=350,depth=7,learning_rate=.12,border_count=64,thread_count=4,verbose=False,random_seed=42,allow_writing_files=False),
    'Logistic Regression': LogisticRegression(solver='lbfgs',max_iter=2500,tol=.002,class_weight='balanced',random_state=42)
}
def evaluate(target, scores, cutoff):
    pred=scores>=cutoff
    p,r,_=precision_recall_curve(target,scores)
    order=np.argsort(-scores,kind='stable')[:1000]
    return dict(top1000=int(target[order].sum()),average_precision=float(average_precision_score(target,scores)),
                roc_auc=float(roc_auc_score(target,scores)),pr_auc_trapezoidal=float(auc(r,p)),precision=float(precision_score(target,pred)),
                recall=float(recall_score(target,pred)),f1=float(f1_score(target,pred)),confusion_matrix=confusion_matrix(target,pred).tolist())

for name,model in models.items():
    if len(sys.argv)>1 and name not in sys.argv[1:]:continue
    stem=name.replace(' ','_')
    path=results/(stem+'.json')
    print('Fitting',name,flush=True)
    inputs=X
    if model is None:
        model=joblib.load(data/'random_forest.joblib')
    elif name=='Logistic Regression':
        scaler=StandardScaler(with_mean=False)
        for i in range(0,a,4000):scaler.partial_fit(X[i:min(a,i+4000)])
        inputs=vstack([csr_matrix(scaler.transform(X[i:i+4000])) for i in range(0,len(X),4000)],format='csr')
        joblib.dump(scaler,results/'scaler.joblib')
        model.fit(inputs[:a],y[:a])
        assert model.n_iter_.max()<model.max_iter, 'Logistic Regression reached its iteration limit'
    else:
        model.fit(inputs[:a],y[:a])
    if name!='Random Forest':joblib.dump(model,results/(stem+'.joblib'))
    scores=np.concatenate([model.predict_proba(inputs[i:min(i+4096,len(y))])[:,1] for i in range(a,len(y),4096)])
    validation=scores[:b-a]
    p,r,t=precision_recall_curve(y[a:b],validation)
    threshold=float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(1e-15,p[:-1]+r[:-1]))])
    np.save(results/(stem+'.scores.npy'),scores)
    result=dict(name=name,threshold=threshold,validation=evaluate(y[a:b],validation,threshold),test=evaluate(y[b:],scores[b-a:],threshold))
    path.write_text(json.dumps(result,indent=2))
    print(name,result['validation'],flush=True)
    del inputs,model,scores
    gc.collect()
