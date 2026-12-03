"""Same preprocessing contract as dist/engine.js. No label or ID is a predictor."""
import math,re,struct
NUMERIC=re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$',re.I)
def missing(v): return v is None or str(v).strip()==''
def category(v,name):
    if missing(v): return '__MISSING__'
    s=str(v).strip()
    if re.match(r'^(card\d|addr\d|id_\d+)$',name) and NUMERIC.fullmatch(s): return format(float(s),'.12g')
    return s

def bucket(s,n):
    h=2166136261
    for b in s.encode('utf-8'):h=((h^b)*16777619)&0xffffffff
    return h%n

def vector(row,model):
    values=[];imputed=0
    for f in model['features']:
        v=row.get(f['name']);empty=missing(v);imputed+=int(empty)
        if f['kind']=='numeric':
            if not empty and not NUMERIC.fullmatch(str(v).strip()):raise ValueError('Invalid number in '+f['name'])
            number=f['median'] if empty else float(v)
            if not math.isfinite(number) or abs(number)>3.4028234663852886e38:raise ValueError('Numeric value out of range in '+f['name'])
            if f['name']=='TransactionAmt' and (empty or number<0):raise ValueError('TransactionAmt must contain a nonnegative amount')
            values.extend([struct.unpack('f',struct.pack('f',number))[0],int(empty)])
        else:
            b=bucket(category(v,f['name']),f['bins']);values.extend([int(i==b) for i in range(f['bins'])]+[int(empty)])
    return values,imputed

def score_vector(x, model):
    kind = model.get('kind', 'forest')
    total = model.get('bias', 0.)
    if kind == 'linear':
        total += sum(w*v for w,v in zip(model['weights'],x))
    elif kind == 'symmetric':
        for tree in model['trees']:
            leaf = sum(1 << i for i,(f,t) in enumerate(zip(tree['features'],tree['thresholds'])) if x[f] > t)
            total += model['scale'] * tree['values'][leaf]
    else:
        for tree in model['trees']:
            node = 0
            while tree['left'][node] != -1:
                value = x[tree['feature'][node]]
                threshold = tree['threshold'][node]
                left = value < threshold if model.get('operator')=='lt' else value <= threshold
                node = tree['left'][node] if left else tree['right'][node]
            total += tree['value'][node]
    if kind == 'forest':
        return total / len(model['trees'])
    if total >= 0:
        return 1 / (1 + math.exp(-total))
    exponential = math.exp(total)
    return exponential / (1 + exponential)

def predict(row, model):
    x, imputed = vector(row, model)
    score = score_vector(x, model)
    return {'score':score,'imputed':imputed,'review_suggested':score>=model['threshold']}
