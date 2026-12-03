'use strict';
importScripts('engine.js');
self.onmessage=async ({data:{file,model}})=>{
 try{
  if(file.size>100000000)throw Error('File exceeds 100 MB (100,000,000 bytes).');
  const known=new Set(['TransactionID',...model.features.map(f=>f.name)]),seen=new Set(),records=[];
  let headers=null,headerCSV='',row=[],cell='',cellStarted=false,quoted=false,closed=false,skipLF=false,hasValue=false,first=true;
  const escape=v=>'"'+v.replaceAll('"','""')+'"';
  function add(c){cellStarted=true;if(c.trim())hasValue=true;if(!headers||known.has(headers[row.length])){cell+=c;if(cell.length>1000000)throw Error('Row '+(records.length+2)+': field is too long. Keep each model input below 1,000,000 characters.');}}
  function endCell(){row.push(cell);cell='';cellStarted=false;closed=false;}
  function endRow(){
   if(!hasValue){row=[];return;}
   if(!headers){if(row.length===1&&/[;\t|]/.test(row[0]))throw Error('Wrong separator: this file uses semicolons, tabs or pipes. Use commas between columns.');headers=row.map(v=>v.trim());if(headers.some(v=>!v)||new Set(headers).size!==headers.length)throw Error('Empty or duplicate column names.');const absent=model.features.filter(f=>!f.optional&&!headers.includes(f.name));if(absent.length)throw Error('Missing required columns: '+absent.slice(0,12).map(f=>f.name).join(', ')+(absent.length>12?' and '+(absent.length-12)+' more.':''));headerCSV=headers.map(escape).join(',');}
   else{
    if(row.length!==headers.length)throw Error('Column count mismatch on row '+(records.length+2)+'. Expected '+headers.length+' columns; found '+row.length+'.');
    const index=headers.indexOf('TransactionID');const id=index<0||!row[index].trim()?'ROW-'+(records.length+1):row[index].trim();
    if(seen.has(id))throw Error('Duplicate TransactionID on row '+(records.length+2)+': '+id);seen.add(id);
    try{const record=FraudEngine.importCSV(headerCSV+'\n'+row.map(escape).join(','),model)[0];if(!record)throw Error('No payment values found.');record.TransactionID=id;records.push(record);}catch(e){throw Error(e.message.replace(/^Row 2:/,'Row '+(records.length+2)+':'));}
   }
   row=[];hasValue=false;
  }
  function parse(text){for(const c of text){if(first){first=false;if(c==='\uFEFF')continue;}if(skipLF){skipLF=false;if(c==='\n')continue;}
   if(quoted){if(c==='"'){quoted=false;closed=true;}else add(c);continue;}
   if(c==='"'){if(closed){add('"');closed=false;quoted=true;}else{if(cellStarted)throw Error('Unexpected quote on row '+(records.length+2)+'.');quoted=true;}}
   else if(c===','||c==='\n'||c==='\r'){endCell();if(c!==','){endRow();if(c==='\r')skipLF=true;}}
   else{if(closed)throw Error('Unexpected text after closing quote on row '+(records.length+2)+'.');add(c);}
  }}
  const decoder=new TextDecoder('utf-8',{fatal:true});
  for(let offset=0;offset<file.size;offset+=1048576){const end=Math.min(file.size,offset+1048576);parse(decoder.decode(await file.slice(offset,end).arrayBuffer(),{stream:true}));self.postMessage({type:'progress',percent:Math.round(end/file.size*100),rows:records.length});}
  parse(decoder.decode());if(quoted)throw Error('Unclosed quote on row '+(records.length+2)+'.');endCell();endRow();
  if(!records.length)throw Error('Include at least one payment row after the header.');
  self.postMessage({type:'done',records});
 }catch(error){self.postMessage({type:'error',message:error.message});}
};
