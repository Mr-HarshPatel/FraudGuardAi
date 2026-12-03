"""Select on validation only and export the fitted classifier for offline, browser and API scoring."""
import json
import math
from pathlib import Path
import joblib
import numpy as np

ROOT=Path(__file__).resolve().parent
PRIVATE=ROOT.parent/'work/compare'
DIST=ROOT/'dist'
NAMES=['Random Forest','CatBoost','XGBoost','LightGBM','Logistic Regression']

def flatten(node,parts):
    """Convert numerical LightGBM / XGBoost splits into arrays in parent-first order."""
    tree={key:[] for key in ('left','right','feature','threshold','value')}
    def visit(branch):
        index=len(tree['left'])
        for key in tree:tree[key].append(-1 if key in ('left','right','feature') else 0.)
        split=parts(branch)
        if len(split)==1:tree['value'][index]=split[0]
        else:
            feature,threshold,left,right=split
            tree['feature'][index]=feature
            tree['threshold'][index]=threshold
            tree['left'][index]=visit(left)
            tree['right'][index]=visit(right)
        return index
    visit(node)
    return tree

def light_parts(n):
    if 'leaf_value' in n:return (n['leaf_value'],)
    assert n['decision_type']=='<='
    return n['split_feature'],n['threshold'],n['left_child'],n['right_child']

def xgb_parts(n):
    if 'leaf' in n:return (n['leaf'],)
    children={x['nodeid']:x for x in n['children']}
    return int(n['split'].removeprefix('f')),float(np.float32(n['split_condition'])),children[n['yes']],children[n['no']]

def dump(path,value):
    path.write_text(json.dumps(value,allow_nan=False,separators=(',',':')))

def main():
    runs=[json.loads((PRIVATE/(n.replace(' ','_')+'.json')).read_text()) for n in NAMES]
    runs.sort(key=lambda r:(r['validation']['top1000'],r['validation']['average_precision']),reverse=True)
    best=runs[0];name=best['name']
    base=json.loads((PRIVATE/'baseline.json').read_text())
    model={k:base[k] for k in ('features','encoded_features','source_sha256')}
    model.update(version=3,name=name,threshold=best['threshold'])
    if name=='Random Forest':
        model.update(kind='forest',trees=base['trees'])
    else:
        estimator=joblib.load(PRIVATE/(name.replace(' ','_')+'.joblib'))
        if name=='LightGBM':
            trees=estimator.booster_.dump_model()['tree_info']
            model.update(kind='boost',bias=0.,operator='le',trees=[flatten(t['tree_structure'],light_parts) for t in trees])
        elif name=='XGBoost':
            booster=estimator.get_booster()
            bias=float(json.loads(booster.save_config())['learner']['learner_model_param']['base_score'])
            model.update(kind='boost',bias=math.log(bias/(1-bias)),operator='lt',
                         trees=[flatten(json.loads(t),xgb_parts) for t in booster.get_dump(dump_format='json')])
        elif name=='CatBoost':
            estimator.save_model(str(PRIVATE/'cat-export.json'),format='json')
            raw=json.loads((PRIVATE/'cat-export.json').read_text())
            model.update(kind='symmetric',scale=raw['scale_and_bias'][0],bias=raw['scale_and_bias'][1][0],trees=[])
            for t in raw['oblivious_trees']:
                splits=t['splits'] or []
                assert all(s['split_type']=='FloatFeature' for s in splits)
                model['trees'].append(dict(features=[s['float_feature_index'] for s in splits],thresholds=[s['border'] for s in splits],values=t['leaf_values']))
        else:
            scaler=joblib.load(PRIVATE/'scaler.joblib')
            model.update(kind='linear',weights=(estimator.coef_[0]/scaler.scale_).tolist(),bias=float(estimator.intercept_[0]))
    metrics=json.loads((DIST/'metrics.json').read_text())
    metrics.update(best['test'],model=name,top_1000_precision=best['test']['top1000']/1000,threshold=model['threshold'],comparison=runs,
                   selection='Validation fraud cases in the top 1,000 scores, then validation average precision.')
    metrics.pop('top_features',None)
    metrics['versions']={pkg:__import__(pkg).__version__ for pkg in ('sklearn','numpy','catboost','lightgbm','xgboost')}
    audit=json.loads((DIST/'audit.json').read_text())
    audit['policies']=[
        'Only Logistic Regression uses training-fitted feature scaling. Numeric fields use training medians and a missing indicator.' if 'no scaling required' in line else
        'Random Forest uses balanced subsample weighting and Logistic Regression uses balanced class weights. The boosted models use their default class weights.' if 'balanced_subsample' in line else line
        for line in audit['policies']]
    dump(DIST/'audit.json',audit)
    dump(DIST/'model.json',model);dump(DIST/'metrics.json',metrics)
    print(name, model['kind'])
if __name__=='__main__':main()
