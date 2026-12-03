import json,pathlib
from fastapi import FastAPI,HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from inference import predict as infer
root=pathlib.Path(__file__).parent
model=json.loads((root/'dist/model.json').read_text())
app=FastAPI(title='FraudGuard AI',version='3.0')
class Batch(BaseModel):
    transactions:list[dict]=Field(min_length=1,max_length=2000)
@app.get('/api/health')
def health():return {'status':'ok','model_version':model['version'],'model':model['name']}
@app.get('/api/metrics')
def metrics():return json.loads((root/'dist/metrics.json').read_text())
@app.post('/api/predict')
def predict(batch:Batch):
    try:
        result=[]
        for row in batch.transactions:
            absent=[f['name'] for f in model['features'] if not f['optional'] and f['name'] not in row]
            if absent:raise ValueError('Missing required columns: '+', '.join(absent))
            result.append(infer(row,model))
        return {'predictions':result}
    except (ValueError,TypeError,OverflowError) as e:raise HTTPException(422,str(e))
app.mount('/',StaticFiles(directory=root/'dist',html=True),name='frontend')
