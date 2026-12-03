"""Reconcile original Kaggle keys, labels, joins and training-only feature rules with cleaned artifacts."""
from pathlib import Path
import json,hashlib,zipfile,sys
import numpy as np
import pandas as pd
from train import WORK,ROOT
archive=Path(sys.argv[1]); audit=json.loads((WORK/'audit.json').read_text())
with archive.open('rb') as f:
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
assert h.hexdigest()==audit['source_sha256']
manifest=json.loads((ROOT/'dist/model.json').read_text())
spec={f['name']:f for f in manifest['features']}
with zipfile.ZipFile(archive) as z:
    for prefix,clean in [('train','cleaned_transactions.csv.gz'),('test','cleaned_unlabeled_transactions.csv.gz')]:
        keys=['TransactionID','TransactionAmt','TransactionDT']+(['isFraud'] if prefix=='train' else [])
        raw=pd.read_csv(z.open(prefix+'_transaction.csv'),usecols=keys).set_index('TransactionID').sort_index()
        saved=pd.read_csv(WORK/clean,usecols=keys).set_index('TransactionID').sort_index()
        assert raw.index.is_unique and not raw.index.hasnans and raw.index.equals(saved.index)
        for c in keys[1:]:
            assert np.array_equal(raw[c].to_numpy('float32'),saved[c].to_numpy('float32'))
        assert (raw[['TransactionAmt','TransactionDT']]>=0).all().all()
        if prefix=='train':assert raw.isFraud.isin([0,1]).all()
        ident=pd.read_csv(z.open(prefix+'_identity.csv'),usecols=['TransactionID']).TransactionID
        assert ident.is_unique and ident.notna().all() and ident.isin(raw.index).all()
        print(prefix,'matched source IDs and core values',len(raw),'identity',len(ident),flush=True)
cut=audit['splits']['train']['rows']
columns=list(pd.read_csv(WORK/'cleaned_transactions.csv.gz',nrows=0))
excluded={x['field'] for x in audit['dropped_features']}
assert len(columns)==434 and set(columns)==set(spec)|excluded|{'TransactionID','TransactionDT','isFraud'}
# Read in column groups to bound memory. Verify training-only filters and numeric medians independently.
for i in range(0,len(columns),120):
    frame=pd.read_csv(WORK/'cleaned_transactions.csv.gz',nrows=cut,usecols=columns[i:i+120],low_memory=False)
    for c in frame:
        if c in ('TransactionID','TransactionDT','isFraud'):continue
        v=frame[c]
        assert (v.isna().mean()>.95 or v.nunique(dropna=True)<=1)==(c in excluded), c
        if c in spec and spec[c]['kind']=='numeric':
            assert np.isclose(v.astype('float32').median(),spec[c]['median'],rtol=1e-6,atol=1e-7),c
X=np.load(WORK/'model_matrix.npy',mmap_mode='r')
assert X.shape==(590540,1472)
assert all(np.isfinite(X[i:i+4096]).all() for i in range(0,len(X),4096))
print('434 joined columns; 10 training exclusions; 3 reserved fields; 421 selected fields; 1472 finite inputs per row.')

# Independently compare every cleaned field to its normalized source value.
with zipfile.ZipFile(archive) as z:
 for prefix,clean in [('train','cleaned_transactions.csv.gz'),('test','cleaned_unlabeled_transactions.csv.gz')]:
    identity=pd.read_csv(z.open(prefix+'_identity.csv'),low_memory=False)
    identity.rename(columns=lambda c:c.replace('id-','id_'),inplace=True)
    orig=pd.read_csv(z.open(prefix+'_transaction.csv'),chunksize=16000)
    saved=pd.read_csv(WORK/clean,chunksize=16000)
    count=0
    for tx,copy in zip(orig,saved):
        copy=copy.reset_index(drop=True)
        joined=tx.merge(identity,on='TransactionID',how='left',validate='one_to_one')
        assert set(joined)==set(copy) and set(joined.TransactionID)==set(copy.TransactionID)
        joined=joined.set_index('TransactionID').loc[copy.TransactionID].reset_index()
        for col in copy:
            a,b=joined[col],copy[col]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                v=a.to_numpy('float32');v[~np.isfinite(v)]=np.nan
                assert np.array_equal(v,b.to_numpy('float32'),equal_nan=True),(prefix,count,col)
            else:
                assert a.astype('string').str.strip().replace('',pd.NA).fillna('').equals(b.astype('string').fillna('')),(prefix,count,col)
        count+=len(tx)
    assert count=={'train':590540,'test':506691}[prefix]
    print(prefix,count,len(copy.columns),'all joined source fields reconciled',flush=True)
