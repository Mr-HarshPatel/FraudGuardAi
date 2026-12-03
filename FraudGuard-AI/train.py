"""Reproducible IEEE-CIS audit, cleaning, chronological evaluation and model export.
Raw/cleaned row data stay outside the public source repository.
"""
import argparse, hashlib, json, pathlib, zipfile, gc, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
    precision_score, recall_score, f1_score, confusion_matrix, auc)
ROOT=pathlib.Path(__file__).parent
WORK=ROOT.parent/'work/cleaning'
WORK.mkdir(parents=True,exist_ok=True)

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))

def canonical(v):
    if pd.isna(v) or str(v).strip() in ('','nan'): return '__MISSING__'
    if isinstance(v,(int,float,np.number)): return format(float(v),'.12g')
    return str(v).strip()

def bucket(s,n=16):
    h=2166136261
    for b in s.encode('utf-8'): h=((h^b)*16777619)&0xffffffff
    return h%n

def read(z,name):
    chunks=[]
    for c in pd.read_csv(z.open(name),chunksize=40000):
        for f in c.select_dtypes('number'):
            if f!='TransactionID': c[f]=c[f].astype('float32')
        chunks.append(c)
    return pd.concat(chunks,ignore_index=True)

def profile(df):
    cols={}
    for f in df:
        s=df[f]; numeric=pd.api.types.is_numeric_dtype(s)
        d={'dtype':str(s.dtype),'missing':int(s.isna().sum()),'missing_pct':round(float(s.isna().mean()*100),4),'unique_nonmissing':int(s.nunique())}
        if numeric:
            finite=s[np.isfinite(s)]
            d.update(nonfinite_nonmissing=int((s.notna()&~np.isfinite(s)).sum()),minimum=float(finite.min()) if len(finite) else None,maximum=float(finite.max()) if len(finite) else None)
        else: d['whitespace_cells']=int((s.dropna().astype(str)!=s.dropna().astype(str).str.strip()).sum())
        cols[f]=d
    return {'rows':len(df),'columns':len(df.columns),'duplicate_ids':int(df.TransactionID.duplicated().sum()) if 'TransactionID' in df else None,'missing_ids':int(df.TransactionID.isna().sum()) if 'TransactionID' in df else None,'exact_duplicate_rows':int(pd.util.hash_pandas_object(df,index=False).duplicated().sum()),'fields':cols}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);args=ap.parse_args()
    source=pathlib.Path(args.dataset)
    digest=hashlib.sha256()
    with source.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    report={'source_sha256':digest.hexdigest(),'files':{},'policies':[
      'Preserve original ZIP; no raw records are published.',
      'Fail on duplicate/missing transaction IDs or invalid targets, times or amounts; investigate instead of silently deleting.',
      'Retain legitimate high amounts and repeated patterns; outlier flags are descriptive, not deletion rules.',
      'Normalize string whitespace and empty strings; convert feature infinities to missing.',
      'Join identity by TransactionID with one-to-one validation; keep every transaction.',
      'Fit missingness filters, constant filters and numeric medians on training only.',
      'Median-impute numeric values and append missing indicators; no scaling required for Random Forest.',
      'Categorical values use deterministic 16-bin one-hot hashing plus a missing flag; unseen values are supported; collisions are a limitation.',
      'Exclude ID, label and absolute time from predictors. Use time only for chronological splitting.',
      'No SMOTE or resampling; use training-only balanced_subsample class weights.',
      'Keep Kaggle unlabeled test files separate; they cannot provide labeled evaluation.',
      'Existing historical test period has been inspected before; results are not a fresh blind benchmark.'
    ]}
    with zipfile.ZipFile(source) as z:
        for name in ['test_transaction.csv','test_identity.csv','sample_submission.csv']:
            print('Auditing',name,flush=True);d=read(z,name);report['files'][name]=profile(d)
            if name=='test_transaction.csv': test_ids=set(d.TransactionID); test_columns=set(d.columns);report['unlabeled_test_has_target']='isFraud' in d
            if name=='test_identity.csv':report['test_orphan_identity_ids']=len(set(d.TransactionID)-test_ids); report['test_identity_renamed_fields']=[c for c in d if c.startswith('id-')]
            if name=='sample_submission.csv':report['sample_submission_id_match']=set(d.TransactionID)==test_ids
            del d;gc.collect()
        print('Reading labeled transaction and identity data',flush=True)
        df=read(z,'train_transaction.csv');identity=read(z,'train_identity.csv')
    for name,d in [('train_transaction.csv',df),('train_identity.csv',identity)]:
        print('Auditing',name,flush=True);report['files'][name]=profile(d)
        if d.TransactionID.isna().any() or d.TransactionID.duplicated().any(): raise ValueError(name+': invalid IDs; investigate')
    report['train_test_id_overlap']=len(set(df.TransactionID)&test_ids)
    report['train_test_transaction_schema_difference']=sorted(set(df.columns)^test_columns)
    report['orphan_identity_ids']=len(set(identity.TransactionID)-set(df.TransactionID))
    assert report['train_test_id_overlap']==0 and report['orphan_identity_ids']==0
    invalid=(~df.isFraud.isin([0,1]))|df.TransactionDT.isna()|~np.isfinite(df.TransactionDT)|(df.TransactionDT<0)|df.TransactionAmt.isna()|~np.isfinite(df.TransactionAmt)|(df.TransactionAmt<0)
    report['invalid_core_rows']=int(invalid.sum());assert not invalid.any(),'Invalid core rows: investigate'
    report['feature_pattern_duplicates']=int(pd.util.hash_pandas_object(df.drop(columns=['TransactionID','isFraud']),index=False).duplicated().sum())
    hashes=pd.util.hash_pandas_object(df.drop(columns=['TransactionID','isFraud']),index=False)
    report['conflicting_labels_same_feature_pattern']=int(pd.DataFrame({'h':hashes,'y':df.isFraud}).groupby('h').y.nunique().gt(1).sum())
    df=df.merge(identity,on='TransactionID',how='left',validate='one_to_one',indicator=True)
    report['identity_matched']=int(df['_merge'].eq('both').sum());df=df.drop(columns='_merge');del identity;gc.collect()
    changed=0;nonfinite=0
    for f in df:
        if df[f].dtype=='object':
            before=df[f].copy();df[f]=df[f].str.strip().replace('',np.nan);changed+=int((before.fillna('')!=df[f].fillna('')).sum())
        elif f not in ['TransactionID','isFraud','TransactionDT']:
            mask=df[f].notna()&~np.isfinite(df[f]);nonfinite+=int(mask.sum());df.loc[mask,f]=np.nan
    report['normalized_string_cells']=changed;report['feature_infinities_to_missing']=nonfinite;report['rows_removed']=0
    df=df.sort_values(['TransactionDT','TransactionID'],kind='stable').reset_index(drop=True)
    n=len(df); times=df.TransactionDT.to_numpy();a=int(np.searchsorted(times,times[int(n*.7)],side='left'));b=int(np.searchsorted(times,times[int(n*.85)],side='left'))
    report['splits']={k:{'rows':len(v),'fraud':int(v.isFraud.sum()),'fraud_rate':float(v.isFraud.mean()),'time_min':float(v.TransactionDT.min()),'time_max':float(v.TransactionDT.max())} for k,v in [('train',df.iloc[:a]),('validation',df.iloc[a:b]),('test',df.iloc[b:])]}
    assert times[a-1]<times[a] and times[b-1]<times[b]
    q1,q3=df.iloc[:a].TransactionAmt.quantile([.25,.75]);upper=float(q3+1.5*(q3-q1))
    report['amount_outlier_audit']={'training_iqr_upper_fence':upper,'rows_above_fence':int((df.TransactionAmt>upper).sum()),'action':'Retained; high amount alone is not an error or proof of fraud'}
    report['fraud_by_amount_band']=[{'band':str(k),'rows':len(g),'fraud_rate':float(g.isFraud.mean())} for k,g in df.groupby(pd.cut(df.TransactionAmt,[-1,50,100,250,1000,float('inf')]),observed=True)]
    report['fraud_by_product']=[{'product':str(k),'rows':len(g),'fraud_rate':float(g.isFraud.mean())} for k,g in df.groupby('ProductCD',dropna=False)]
    explicit_cat={'card1','card2','card3','card4','card5','card6','addr1','addr2'}|{f'id_{i:02}' for i in range(12,39)}
    features=[];dropped=[];blocks=[];names=[]
    for f in df.columns:
        if f in ['TransactionID','isFraud','TransactionDT']: continue
        s=df.iloc[:a][f];missing=float(s.isna().mean())
        if missing>.95 or s.nunique(dropna=True)<=1:
            dropped.append({'field':f,'reason':'over 95% missing in training' if missing>.95 else 'constant or empty in training'});continue
        categorical=df[f].dtype=='object' or f in explicit_cat
        if categorical:
            spec={'name':f,'kind':'categorical','bins':16,'optional':f.startswith('id_') or f in ['DeviceType','DeviceInfo']}
            values=df[f].map(canonical);indices=values.map(bucket).to_numpy();block=np.zeros((n,17),dtype=np.float32);block[np.arange(n),indices]=1;block[:,16]=values.eq('__MISSING__')
            # Cardinality/collisions only; never publish category dictionaries.
            cats=s.map(canonical).unique();report.setdefault('categorical_encoding',{})[f]={'training_categories':len(cats),'occupied_hash_bins':len(set(map(bucket,cats))),'bins':16}
            names.extend([f+'#'+str(i) for i in range(16)]+[f+' missing'])
        else:
            median=float(s.median());spec={'name':f,'kind':'numeric','median':median,'optional':f.startswith('id_')}
            block=np.column_stack([df[f].fillna(median).to_numpy(dtype=np.float32),df[f].isna().to_numpy(dtype=np.float32)]);names.extend([f,f+' missing'])
        features.append(spec);blocks.append(block)
    X=np.concatenate(blocks,axis=1);del blocks;gc.collect();assert np.isfinite(X).all()
    report['retained_raw_features']=len(features);report['encoded_features']=X.shape[1];report['dropped_features']=dropped
    report['final_rows']=n;report['final_missing_model_values']=int(np.isnan(X).sum())
    # Local reproducible cleaned data and split membership. Excluded from the public repository.
    print('Saving private cleaned records and split manifest',flush=True)
    df.to_csv(WORK/'cleaned_transactions.csv.gz',index=False,compression='gzip')
    np.save(WORK/'model_matrix.npy',X)
    membership=pd.DataFrame({'TransactionID':df.TransactionID,'split':np.where(np.arange(n)<a,'train',np.where(np.arange(n)<b,'validation','test'))});membership.to_csv(WORK/'split_membership.csv',index=False)
    save(WORK/'audit.json',report)
    y=df.isFraud.to_numpy(dtype=np.int8)
    print('Training Random Forest',X.shape,flush=True)
    model=RandomForestClassifier(n_estimators=60,max_depth=12,min_samples_leaf=20,max_features='sqrt',class_weight='balanced_subsample',random_state=42,n_jobs=4)
    model.fit(X[:a],y[:a]);v=model.predict_proba(X[a:b])[:,1];p,r,t=precision_recall_curve(y[a:b],v);f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12);threshold=float(t[np.argmax(f)])
    scores=model.predict_proba(X[b:])[:,1];pred=scores>=threshold;p,r,_=precision_recall_curve(y[b:],scores)
    trees=[]
    for estimator in model.estimators_:
        tr=estimator.tree_;val=tr.value[:,0,:];trees.append({'left':tr.children_left.tolist(),'right':tr.children_right.tolist(),'feature':tr.feature.tolist(),'threshold':tr.threshold.tolist(),'value':(val[:,1]/val.sum(axis=1)).tolist()})
    artifact={'version':2,'features':features,'encoded_features':names,'threshold':threshold,'trees':trees,'source_sha256':report['source_sha256']}
    save(ROOT/'dist/model.json',artifact)
    metrics={'dataset':'IEEE-CIS Fraud Detection','total':n,'fraud':int(y.sum()),'train':a,'validation':b-a,'test':n-b,'split':'Chronological 70/15/15; boundary timestamps kept together','threshold':threshold,'average_precision':float(average_precision_score(y[b:],scores)),'pr_auc_trapezoidal':float(auc(r,p)),'roc_auc':float(roc_auc_score(y[b:],scores)),'precision':float(precision_score(y[b:],pred,zero_division=0)),'recall':float(recall_score(y[b:],pred,zero_division=0)),'f1':float(f1_score(y[b:],pred,zero_division=0)),'confusion_matrix':confusion_matrix(y[b:],pred).tolist(),'model':f'Random Forest: 60 trees, depth 12; {len(features)} transaction and identity features','test_prevalence':float(y[b:].mean()),'threshold_selection':'Maximum F1 on validation only','limitations':['Historical test period was inspected during the earlier pilot; this is not a fresh blind benchmark.','Scores are uncalibrated and support human review only.','Categorical hashing can merge different categories.','Only compatible IEEE-CIS-style data is supported.','Missing identity fields are supported but may reduce predictive quality.'],'versions':{'python':platform.python_version(),'pandas':pd.__version__,'sklearn':sklearn.__version__},'top_features':sorted([{'feature':f['name'],'importance':float(sum(model.feature_importances_[sum(17 if k['kind']=='categorical' else 2 for k in features[:i]):sum(17 if k['kind']=='categorical' else 2 for k in features[:i+1])]))} for i,f in enumerate(features)],key=lambda x:-x['importance'])[:12]}
    k=min(1000,len(scores));metrics['top_1000_precision']=float(y[b:][np.argsort(-scores)[:k]].mean())
    save(ROOT/'dist/metrics.json',metrics);save(ROOT/'dist/audit.json',report)
    # Private parity fixture: fixed synthetic data only is created by verification script.
    import joblib
    joblib.dump(model,WORK/'random_forest.joblib')
    print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
