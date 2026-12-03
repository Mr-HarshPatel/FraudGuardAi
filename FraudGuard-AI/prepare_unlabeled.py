"""Clean the separate unlabeled Kaggle test files without fitting any model rules."""
import argparse,json,pathlib,zipfile,gc
import numpy as np
from train import read,WORK,save
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);args=p.parse_args()
with zipfile.ZipFile(args.dataset) as z:
    tx=read(z,'test_transaction.csv');identity=read(z,'test_identity.csv')
renamed={f:f.replace('id-','id_') for f in identity if f.startswith('id-')};identity=identity.rename(columns=renamed)
assert tx.TransactionID.is_unique and identity.TransactionID.is_unique
assert not tx.TransactionID.isna().any() and not identity.TransactionID.isna().any()
assert set(identity.TransactionID)<=set(tx.TransactionID)
assert tx.TransactionAmt.notna().all() and np.isfinite(tx.TransactionAmt).all() and tx.TransactionAmt.ge(0).all()
assert tx.TransactionDT.notna().all() and np.isfinite(tx.TransactionDT).all() and tx.TransactionDT.ge(0).all()
df=tx.merge(identity,on='TransactionID',how='left',validate='one_to_one');del tx,identity;gc.collect()
for f in df:
    if df[f].dtype=='object':df[f]=df[f].str.strip().replace('',np.nan)
    elif f not in ['TransactionID','TransactionDT']:df[f]=df[f].replace([np.inf,-np.inf],np.nan)
df=df.sort_values(['TransactionDT','TransactionID'],kind='stable')
df.to_csv(WORK/'cleaned_unlabeled_transactions.csv.gz',index=False,compression='gzip')
result={'rows':len(df),'renamed_identity_columns':len(renamed),'target_available':False,'model_rules_fitted':False,'purpose':'Future compatible inference only; never used for labeled performance metrics'}
save(WORK/'unlabeled_cleaning.json',result);print(json.dumps(result))
