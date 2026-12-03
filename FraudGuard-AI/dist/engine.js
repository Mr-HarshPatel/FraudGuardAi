(function(root){
'use strict';
const missing=v=>v===undefined||v===null||String(v).trim()==='';
function category(v,name){if(missing(v))return '__MISSING__';let s=String(v).trim();if(/^(card\d|addr\d|id_\d+)$/.test(name)&&/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(s))return String(Number(s));return s}
function hash(s,n){let h=2166136261;for(const b of new TextEncoder().encode(s))h=Math.imul(h^b,16777619)>>>0;return h%n}
function vector(row,m){let x=[],imputed=0;for(const f of m.features){let v=row[f.name],empty=missing(v);if(empty)imputed++;if(f.kind==='numeric'){let s=empty?'':String(v).trim();if(!empty&&!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(s))throw Error('Invalid number in '+f.name);let number=empty?f.median:Number(v);if(!Number.isFinite(number)||!Number.isFinite(Math.fround(number)))throw Error('Numeric value out of range in '+f.name);if(f.name==='TransactionAmt'&&(empty||number<0))throw Error('TransactionAmt must contain a nonnegative amount.');x.push(Math.fround(number),empty?1:0)}else{let s=category(v,f.name),b=hash(s,f.bins);for(let i=0;i<f.bins;i++)x.push(i===b?1:0);x.push(empty?1:0)}}return {x,imputed}}
function scoreVector(x, model) {
  const logistic = value => 1 / (1 + Math.exp(-value));
  if (model.kind === 'linear') {
    return logistic(model.weights.reduce((sum, weight, i) => sum + weight * x[i], model.bias));
  }
  if (model.kind === 'symmetric') {
    let total = 0;
    for (const tree of model.trees) {
      let leaf = 0;
      tree.features.forEach((feature, i) => {
        if (x[feature] > tree.thresholds[i]) leaf += 2 ** i;
      });
      total += tree.values[leaf];
    }
    return logistic(total * model.scale + model.bias);
  }
  let total = model.bias || 0;
  for (const tree of model.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      const value = x[tree.feature[node]];
      const goLeft = model.operator === 'lt' ? value < tree.threshold[node] : value <= tree.threshold[node];
      node = goLeft ? tree.left[node] : tree.right[node];
    }
    total += tree.value[node];
  }
  return model.kind === 'boost' ? logistic(total) : total / model.trees.length;
}
function predict(row, model) {
  const {x, imputed} = vector(row, model);
  return {score: scoreVector(x, model), imputed};
}
function parseCSV(text){let rows=[],row=[],cell='',quoted=false,closed=false;for(let i=0;i<text.length;i++){const c=text[i];if(quoted){if(c==='"'){if(text[i+1]==='"'){cell+='"';i++}else{quoted=false;closed=true}}else cell+=c;continue}if(c==='"'){if(cell||closed)throw Error('Unexpected quote in CSV.');quoted=true}else if(c===','||c==='\n'||c==='\r'){row.push(cell);cell='';closed=false;if(c!==','){if(c==='\r'&&text[i+1]==='\n')i++;if(row.some(v=>v.trim()))rows.push(row);row=[]}}else{if(closed)throw Error('Unexpected text after closing CSV quote.');cell+=c}}if(quoted)throw Error('Unclosed quote in CSV.');row.push(cell);if(row.some(v=>v.trim()))rows.push(row);return rows}
function importCSV(text,m){const rows=parseCSV(text.replace(/^\uFEFF/,''));if(rows.length<2)throw Error('Include at least one payment row after the header.');const h=rows.shift().map(s=>s.trim());if(h.some(s=>!s)||new Set(h).size!==h.length)throw Error('Empty or duplicate column names.');const absent=m.features.filter(f=>!f.optional&&!h.includes(f.name));if(absent.length)throw Error('Missing required columns: '+absent.slice(0,12).map(f=>f.name).join(', ')+(absent.length>12?' and '+(absent.length-12)+' more. Use the current CSV template.':''));let seen=new Set();return rows.map((r,i)=>{if(r.length!==h.length)throw Error('Column count mismatch on row '+(i+2));const input=Object.fromEntries(h.map((k,j)=>[k,r[j].trim()]));let id=input.TransactionID||'ROW-'+(i+1);if(seen.has(id))throw Error('Duplicate TransactionID on row '+(i+2));seen.add(id);const record=Object.fromEntries(m.features.map(f=>[f.name,input[f.name]??'']));record.TransactionID=id;try{return {...record,...predict(record,m)}}catch(e){throw Error('Row '+(i+2)+': '+e.message)}})}
const api={scoreVector,vector,predict,parseCSV,importCSV,category,hash};if(typeof module!=='undefined')module.exports=api;else root.FraudEngine=api;
})(typeof globalThis!=='undefined'?globalThis:this);
