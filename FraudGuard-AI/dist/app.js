let model,examples,records=[],selected=null;const $=id=>document.getElementById(id),pct=n=>(n*100).toFixed(1)+'%',num=n=>Number(n).toLocaleString();
function scoreLabel(score){
 if(score>0&&score<0.001)return '<0.1%';
 if(score<1&&score>0.999)return '>99.9%';
 return pct(score);
}
function text(id,s){$(id).textContent=s}
function card(label,value){let a=document.createElement('article'),s=document.createElement('small'),v=document.createElement('strong');s.textContent=label;v.textContent=value;a.append(s,v);return a}
function download(name,content,type='text/csv'){let u=URL.createObjectURL(new Blob([content],{type})),a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
function resetFilters(){$('search').value='';$('priority').value='all';$('limit').value='25'}
function demos(){
 resetFilters();
 records=examples.map(r=>({...r,...FraudEngine.predict(r,model)}));
 text('status',records.length+' synthetic payments scored. These examples have no ground-truth fraud labels.');
 render();
}
function render(){$("queue-summary").hidden=!records.length;$("score-chart").hidden=!records.length;records.sort((a,b)=>b.score-a.score);$('rows').replaceChildren();const q=$('search').value.toLowerCase(),filter=$('priority').value,limit=Number($('limit').value);let visible=records.filter(r=>r.TransactionID.toLowerCase().includes(q)&&(filter==='all'||(filter==='flagged'?r.score>=model.threshold:r.score<model.threshold)));text('shown',records.length?num(Math.min(limit,visible.length))+' of '+num(visible.length)+' matching payments':'Your review queue is empty. Import a CSV or load sample payments.');for(const r of visible.slice(0,limit)){let tr=document.createElement('tr');for(const s of [r.TransactionID,Number(r.TransactionAmt).toFixed(2),scoreLabel(r.score)]){let td=document.createElement('td');td.textContent=s;tr.append(td)}let td=document.createElement('td'),pill=document.createElement('span');pill.className='pill '+(r.score<model.threshold?'low':'');pill.textContent=r.score>=model.threshold?'Review suggested':'Lower priority';td.append(pill);tr.append(td);td=document.createElement('td');let select=document.createElement('select');select.setAttribute('aria-label','Review decision for '+r.TransactionID);for(const s of ['Pending','Investigate','Reviewed']){let o=document.createElement('option');o.textContent=s;select.append(o)}select.value=r.decision||'Pending';select.onchange=()=>{r.decision=select.value;text('reviewed',num(records.filter(x=>x.decision==='Reviewed').length));};td.append(select);tr.append(td);td=document.createElement('td');let b=document.createElement('button');b.textContent='Details';b.setAttribute('aria-label','Details for '+r.TransactionID);b.onclick=()=>showDetail(r);td.append(b);tr.append(td);$('rows').append(tr)}text('count',num(records.length));text('reviewed',num(records.filter(r=>r.decision==='Reviewed').length));$('export').disabled=!records.length;text('flagged',num(records.filter(r=>r.score>=model.threshold).length));text('missing',num(records.filter(r=>r.imputed>0).length));bars('distribution',Array.from({length:5},(_,i)=>({label:(i*20)+'–'+((i+1)*20)+'%',value:records.filter(r=>Math.min(4,Math.floor(r.score*5))===i).length})),false)}
function describeField(name){
 if(name==='TransactionAmt')return 'Payment amount in the dataset’s units.';
 if(name==='ProductCD')return 'Anonymized product code for the transaction.';
 if(name==='card4')return 'Card network or brand category.';
 if(name==='card6')return 'Card type category, such as debit or credit.';
 if(/^card\d+$/.test(name))return 'Anonymized card-related category; not a full card number.';
 if(/^addr\d+$/.test(name))return 'Anonymized address-related category; not a street address.';
 if(/^dist\d+$/.test(name))return 'Distance-related feature; exact meaning is not disclosed.';
 if(/emaildomain$/.test(name))return 'Email domain category, not a complete email address.';
 if(/^C\d+$/.test(name))return 'Anonymized counting feature; exact definition is not disclosed.';
 if(/^D\d+$/.test(name))return 'Anonymized time-difference feature; exact definition is not disclosed.';
 if(/^M\d+$/.test(name))return 'Anonymized matching indicator; exact definition is not disclosed.';
 if(/^V\d+$/.test(name))return 'Anonymized engineered feature; exact definition is not disclosed.';
 if(/^id_\d+$/.test(name))return 'Anonymized identity-related feature; exact definition is not disclosed.';
 if(name==='DeviceType')return 'Device category, such as mobile or desktop.';
 if(name==='DeviceInfo')return 'Device information category supplied with identity data.';
 return 'Anonymized transaction feature.';
}
function showDetail(r){
 text('detail-title',r.TransactionID);
 const priority=r.score>=model.threshold?'Review suggested':'Lower priority';
 text('detail-summary',`Model score ${scoreLabel(r.score)} · ${priority} · Review threshold ${(model.threshold*100).toFixed(2)}%. ${r.imputed} of ${model.features.length} input values are missing.${r.imputed>model.features.length/2?' Most inputs are missing: interpret this score with particular caution.':''}`);
 $('detail-body').replaceChildren();
 for(const f of model.features){
  const value=r[f.name],empty=value===undefined||value===null||String(value).trim()==='';
  let handling;
  if(f.kind==='numeric')handling=empty?`Training median: ${f.median}; missing flag: 1`:'Numeric value; missing flag: 0';
  else handling=empty?'Missing category encoded; missing flag: 1':`Category encoded into one of ${f.bins} bins; missing flag: 0`;
  let tr=document.createElement('tr');
  for(const v of [f.name,describeField(f.name),empty?'Missing':String(value),handling]){let td=document.createElement('td');td.textContent=v;tr.append(td)}
  $('detail-body').append(tr);
 }
 $('detail').showModal();document.querySelector('#detail .tablewrap').scrollTop=0;
}

function bars(id,items,percent){const box=$(id);box.replaceChildren();let max=Math.max(...items.map(x=>x.value),1e-12);for(const item of items){let row=document.createElement('div');row.className='barrow';let label=document.createElement('span'),track=document.createElement('div'),fill=document.createElement('i'),v=document.createElement('b');label.textContent=item.label;track.className='track';fill.style.width=(item.value/max*100)+'%';track.append(fill);v.textContent=percent?pct(item.value):num(item.value);if(id==='distribution'){row.classList.add('priority-chart-row');const tag=document.createElement('span');tag.className='range-priority';tag.textContent=item.label==='0–20%'?'Low priority':item.label==='80–100%'?'High priority':'';if(item.label==='80–100%')tag.classList.add('high');row.append(tag);}row.append(label,track,v);box.append(row)}}
$('import-button').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();if(model&&!uploadBusy)$('file').click()}};
$('demo').onclick=()=>model&&demos();$('close-detail').onclick=()=>$('detail').close();for(const id of ['search','priority','limit'])$(id).addEventListener('input',()=>model&&render());
$('download').onclick=()=>{if(!model)return;const fields=['TransactionID',...model.features.map(f=>f.name)];download('fraudguard-synthetic-payments.csv',[fields.join(','),...examples.map(r=>fields.map(f=>'"'+String(r[f]??'').replaceAll('"','""')+'"').join(','))].join('\n'))};
$('export').onclick=()=>download('fraudguard-review.csv','TransactionID,model_score,review_suggested,decision\n'+records.map(r=>[r.TransactionID,r.score,r.score>=model.threshold,r.decision||'Pending'].map(v=>'"'+String(v).replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'"').join(',')).join('\n'));
let uploadWorker=null,uploadBusy=false;
function uploadControls(busy){uploadBusy=busy;document.querySelectorAll('[data-needs-model]').forEach(el=>el.disabled=busy||!model);$('export').disabled=busy||!records.length;$('cancel-upload').hidden=!busy;}
function uploadError(error,file){
 const message=error.message||String(error);let title='We could not read this CSV',fix='Save your file as comma-separated UTF-8 CSV, then try again. Keep the header row and use one payment per row.';
 if(/100 MB/.test(message)){title='CSV file exceeds the 100 MB limit';fix='Split the file into smaller CSV files. Each file must be 100 MB or less.';}
 else if(/Wrong separator/.test(message)){title='Use commas between columns';fix='Export your file as comma-separated CSV (UTF-8), then try again. Semicolon, tab and pipe separators are not supported.';}
 else if(/Missing required columns/.test(message)){title='Required columns are missing';fix='Download the sample CSV and keep its required column names exactly as written. Ordinary payment exports cannot recreate the model’s anonymized fields by renaming columns.';}
 else if(/Duplicate TransactionID/.test(message)){title='A payment ID appears more than once';fix='Give every payment a unique TransactionID. Check the row listed above, then upload the corrected file.';}
 else if(/amount|number|range/i.test(message)){title='A payment value needs correcting';fix='Check the row and field listed above. Use numeric values for numeric fields and a nonnegative TransactionAmt for every payment.';}
 else if(/at least one payment row/.test(message)){title='This CSV has no payments';fix='Keep the header row and add at least one payment, then upload the file again.';}
 else if(/column|header/i.test(message)){title='The CSV columns do not match';fix='Use unique, nonempty column names. Every row must have the same number of columns as the header. Put values containing commas inside double quotes.';}
 else if(/quote/i.test(message)){title='The CSV has a formatting problem';fix='Check the indicated row for unmatched quotation marks. Export again as CSV, or enclose values containing commas in double quotes.';}
 else if(/UTF-8|encoded/i.test(message)){title='The file is not readable UTF-8 text';fix='Export as CSV UTF-8, not an Excel workbook or other binary file.';}
 else if(/extension/.test(message)){title='Please choose a CSV file';fix='Export your spreadsheet as a .csv file. Renaming an Excel file will not convert it to CSV.';}
 text('upload-error-title',title);text('upload-error-file',file.name);text('upload-error-message',message);text('upload-error-fix',fix);$('upload-error').showModal();
}
$('error-close').onclick=()=>$('upload-error').close();
$('error-choose').onclick=()=>{$('upload-error').close();$('file').click();};
$('cancel-upload').onclick=()=>{if(uploadWorker){uploadWorker.terminate();uploadWorker=null;}uploadControls(false);text('status','Upload cancelled. Your previous review is unchanged.');};
$('file').onchange=async e=>{
 const file=e.target.files[0];e.target.value='';if(!file||uploadBusy)return;
 try{
  if(!model)throw Error('Wait for the model to load.');
  if(file.size>100000000)throw Error('This file is '+(file.size/1000000).toFixed(2)+' MB ('+num(file.size)+' bytes). The maximum is 100 MB (100,000,000 bytes).');
  if(!/\.csv$/i.test(file.name))throw Error('Unsupported file extension. Choose a .csv file.');
  uploadControls(true);text('status','Checking and scoring '+file.name+'…');
  const worker=new Worker('upload-worker.js');uploadWorker=worker;
  worker.onmessage=event=>{
   if(uploadWorker!==worker)return;
   const result=event.data;
   if(result.type==='progress'){text('status','Reading '+file.name+' · '+result.percent+'% · '+num(result.rows)+' payments checked');return;}
   worker.terminate();uploadWorker=null;uploadControls(false);
   if(result.type==='error'){const err=new Error(result.message);text('status','Import rejected: '+err.message+' Your existing review is unchanged.');uploadError(err,file);return;}
   records=result.records;resetFilters();render();text('status',file.name+' · '+num(records.length)+' payments imported · '+num(file.size)+' bytes. Ready for review.');
  };
  worker.onerror=()=>{worker.terminate();uploadWorker=null;uploadControls(false);text('status','Upload could not finish. Your previous review is unchanged.');uploadError(new Error('The browser could not finish processing this file. Try a smaller CSV or refresh the page.'),file);};
  worker.postMessage({file,model});
 }catch(err){uploadControls(false);text('status','Import rejected: '+err.message+' Your existing review is unchanged.');uploadError(err,file);}
};
Promise.all(['model','examples'].map(name=>fetch(name+'.json').then(r=>{if(!r.ok)throw Error(name+' unavailable');return r.json()}))).then(([m,rows])=>{
 if(m.version!==3)throw Error('Model version mismatch');
 model=m;examples=rows;
 text('review-model','LightGBM');
 text('required-count',m.features.filter(f=>!f.optional).length);
 text('optional-count',m.features.filter(f=>f.optional).length);
 renderDictionary();render();
 text('status','Ready. Import a compatible CSV to begin, or load sample payments to try the review tools.');
 document.querySelectorAll('[data-needs-model]').forEach(el=>el.disabled=false);
 $('export').disabled=true;
}).catch(e=>text('status','Unable to load payment review: '+e.message+'. Refresh the page to try again.'));

function renderDictionary() {
 const query=$('field-query').value.trim().toLowerCase();
 const fields=[{name:'TransactionID',kind:'id',optional:true},...model.features];
 const body=$('dictionary');
 body.replaceChildren();
 let matches=0;
 for(const f of fields){
  if(!f.name.toLowerCase().includes(query))continue;
  matches++;
  const id=f.kind==='id', amount=f.name==='TransactionAmt';
  const meaning=id?'Unique payment identifier':(f.kind==='numeric'?'Number. ':'Category. ')+describeField(f.name);
  const blank=id?'Generate row ID':amount?'Reject row':f.kind==='numeric'?'Training median + flag':'Missing category + flag';
  const tr=document.createElement('tr');
  for(const label of [f.name,f.optional?'Optional':'Required header',meaning,blank]){
   const td=document.createElement('td');td.textContent=label;tr.append(td);
  }
  body.append(tr);
 }
 text('field-count',matches+' matching field'+(matches===1?'':'s'));
}
$('field-query').addEventListener('input',()=>model&&renderDictionary());

$('hero-import').onclick=()=>$('file').click();
$('hero-sample').onclick=()=>{if(model){demos();$('queue').scrollIntoView({behavior:'smooth'});}};
