import asyncio, json, pathlib, subprocess, unittest
import numpy as np
import joblib
from inference import predict,vector,score_vector
ROOT=pathlib.Path(__file__).parent
WORK=ROOT.parent/'work/cleaning'
MODEL=json.loads((ROOT/'dist/model.json').read_text())
def native_scores(x):
    name=MODEL['name']
    folder=ROOT.parent/'work/compare'
    path=WORK/'random_forest.joblib' if name=='Random Forest' else folder/(name.replace(' ','_')+'.joblib')
    if name=='Logistic Regression':x=joblib.load(folder/'scaler.joblib').transform(x)
    return joblib.load(path).predict_proba(x)[:,1]
def synthetic():
    row={f['name']:(f['median'] if f['kind']=='numeric' else '') for f in MODEL['features']}
    row.update(TransactionAmt=100,ProductCD='W',card4='visa',card1='1000.0',DeviceInfo='Synthetic café device')
    return row
async def request(path,method='GET',body=None):
    from app import app
    messages=[];sent=False
    async def receive():
        nonlocal sent
        if not sent:sent=True;return {'type':'http.request','body':json.dumps(body).encode() if body is not None else b'','more_body':False}
        return {'type':'http.disconnect'}
    async def send(m):messages.append(m)
    scope={'type':'http','asgi':{'version':'3.0'},'http_version':'1.1','method':method,'scheme':'http','path':path,'raw_path':path.encode(),'query_string':b'','root_path':'','headers':[(b'content-type',b'application/json')],'client':('test',1),'server':('test',80)}
    await app(scope,receive,send)
    status=next(m['status'] for m in messages if m['type']=='http.response.start')
    content=b''.join(m.get('body',b'') for m in messages if m['type']=='http.response.body')
    return status,json.loads(content) if content else None
class Tests(unittest.TestCase):
    def test_browser_python_sklearn_parity(self):
        rows=[synthetic() for _ in range(4)]
        rows[1]['C1']='';rows[2]['DeviceInfo']=' Unseen category ';rows[3]['TransactionAmt']=1000000
        payload={'model':MODEL,'rows':rows}
        code="const fs=require('fs');const E=require('./dist/engine.js');const p=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(p.rows.map(r=>({v:E.vector(r,p.model).x,p:E.predict(r,p.model).score}))));"
        js=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(payload).encode(),cwd=ROOT))
        expected=native_scores(np.asarray([vector(row,MODEL)[0] for row in rows],dtype=np.float32))
        for row,j,reference in zip(rows,js,expected):
            v,_=vector(row,MODEL);np.testing.assert_array_equal(v,j['v']);p=predict(row,MODEL)['score'];self.assertAlmostEqual(p,j['p'],12);self.assertAlmostEqual(p,reference,6)
    def test_label_and_id_never_inputs(self):
        r=synthetic();p=predict(r,MODEL);r.update(isFraud=1,TransactionID='secret');self.assertEqual(p,predict(r,MODEL))
    def test_bad_amount_rejected(self):
        for v in [-1,'','NaN','Infinity','1e100','0x100']:
            r=synthetic();r['TransactionAmt']=v
            with self.assertRaises(ValueError):predict(r,MODEL)
    def test_missing_and_unknown_category(self):
        r=synthetic();r['C1']='';r['DeviceInfo']='never seen before';p=predict(r,MODEL);self.assertTrue(0<=p['score']<=1);self.assertGreater(p['imputed'],0)
    def test_split_and_cleaning_invariants(self):
        a=json.loads((WORK/'audit.json').read_text());s=a['splits'];self.assertLess(s['train']['time_max'],s['validation']['time_min']);self.assertLess(s['validation']['time_max'],s['test']['time_min']);self.assertEqual(a['final_rows'],590540);self.assertEqual(a['final_missing_model_values'],0);self.assertEqual(a['train_test_id_overlap'],0)
    def test_api_valid_and_invalid_requests(self):
        self.assertEqual(asyncio.run(request('/api/health'))[0],200)
        status,data=asyncio.run(request('/api/predict','POST',{'transactions':[synthetic()]}));self.assertEqual(status,200);self.assertAlmostEqual(data['predictions'][0]['score'],predict(synthetic(),MODEL)['score'])
        for rows in [[],[{}],[dict(synthetic(),TransactionAmt=-1)]]:self.assertEqual(asyncio.run(request('/api/predict','POST',{'transactions':rows}))[0],422)
    def test_real_matrix_export_parity(self):
        x=np.load(WORK/'model_matrix.npy',mmap_mode='r')
        indices=np.linspace(0,len(x)-1,256,dtype=int)
        sample=x[indices]
        expected=native_scores(sample)
        np.testing.assert_allclose([score_vector(row.tolist(),MODEL) for row in sample],expected,atol=1e-6,rtol=0)
        code="const fs=require('fs'),e=require('./dist/engine'),m=require('./dist/model.json');console.log(JSON.stringify(JSON.parse(fs.readFileSync(0)).map(x=>e.scoreVector(x,m))))"
        js=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(sample.tolist()).encode(),cwd=ROOT))
        np.testing.assert_allclose(js,expected,atol=1e-6,rtol=0)
if __name__=='__main__':unittest.main(verbosity=2)
