/* Streaming model, pinned original causal Zipformer. Audio remains local. */
'use strict';
importScripts('./sherpa-onnx-wasm-web.js','./sherpa-onnx-asr.js');
const REV='47cc0a000218901e012ac84fa7d176e2b5916e8a';
const BASE='https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt-streaming/resolve/'+REV+'/';
const EXPERIMENTAL_ENCODERS={
 '9022ce2387419989701ca77d1a490f273584cdc859a4c36a47b449008d71751a':{size:70099319,variant:'Streaming V4 exact coalesced (research)'},
 'bbab1de77333259636ef61b9eb98859a225e2cb878e910308004c66525fd76a8':{size:69614880,variant:'Streaming V4 exact + graph dedup (research)'},
};
const MANIFEST={
 'encoder.int8.onnx':[70102144,'77f296c1b90146325aa00184898945d67d6482c16d58ceca8f63b9df706607e9'],
 'decoder.int8.onnx':[1308690,'6721f611ac4f95e4420ae274725db5fdf3cac875976fbabc46af3d646a79067e'],
 'joiner.int8.onnx':[1033417,'fa4d84d347d0dc772b9dd040607146e3691d3009ce105cb10341a6571bcdf75a'],
 'tokens.txt':[25847,'f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15']
};
let M=null,r=null,loading=false,active=null;
const send=(kind,extra={})=>postMessage({kind,...extra});
async function load(m){
 if(loading||r)throw Error('Reset trước khi nạp model khác.');loading=true;
 const start=performance.now();try{
 const local=new Map();if(m.source==='local'){for(const f of m.files||[]){if(Object.hasOwn(MANIFEST,f.name)){if(local.has(f.name))throw Error('Trùng '+f.name);local.set(f.name,f);}}if(local.size!==4)throw Error('Chọn đủ 4 file từ model STREAMING (khác model offline).');}else if(m.source!=='remote')throw Error('Nguồn model không hợp lệ.');
 M=await SherpaOnnx({locateFile:f=>new URL(f,self.location.href).href,print:()=>{},printErr:()=>{}});M.FS.mkdir('/model');let total=0,variant='Gipformer 1.5 Streaming INT8 gốc';
 for(const [n,[size,sha]] of Object.entries(MANIFEST)){send('progress',{percent:Math.floor(total/72470098*90),stage:'Đọc '+n});let b;if(m.source==='local'){if(local.get(n).size!==size&&!(n==='encoder.int8.onnx'&&Object.values(EXPERIMENTAL_ENCODERS).some(v=>v.size===local.get(n).size)))throw Error('Sai kích thước model streaming: '+n);b=await local.get(n).arrayBuffer();}else{const response=await fetch(BASE+n,{credentials:'omit',referrerPolicy:'no-referrer'});if(!response.ok)throw Error('Không tải được '+n+' (HTTP '+response.status+'). Chọn file local.');b=await response.arrayBuffer();}
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');if(b.byteLength!==size||hash!==sha){const alt=m.source==='local'&&n==='encoder.int8.onnx'&&EXPERIMENTAL_ENCODERS[hash];if(!alt||alt.size!==b.byteLength)throw Error('SHA-256 không khớp: '+n+'. Chọn model gốc hoặc đúng bản streaming V4 đã nghiệm thu.');variant=alt.variant;}M.FS.writeFile('/model/'+n,new Uint8Array(b));total+=size;
 }
 send('progress',{percent:94,stage:'Tạo online recognizer'});
 r=createOnlineRecognizer(M,{featConfig:{sampleRate:16000,featureDim:80},modelConfig:{transducer:{encoder:'/model/encoder.int8.onnx',decoder:'/model/decoder.int8.onnx',joiner:'/model/joiner.int8.onnx'},tokens:'/model/tokens.txt',numThreads:1,provider:'cpu',debug:0},decodingMethod:'greedy_search',enableEndpoint:1,rule1MinTrailingSilence:2.4,rule2MinTrailingSilence:1.2,rule3MinUtteranceLength:20});
 // ONNX sessions and tokenizer are initialized. Release the separate MEMFS copies; no forced GC or RSS claim.
 let releasedBytes=0;for(const n of Object.keys(MANIFEST)){try{const size=M.FS.stat('/model/'+n).size;M.FS.unlink('/model/'+n);releasedBytes+=size;}catch{}}
 send('ready',{loadMs:performance.now()-start,heapBytes:M.HEAPU8.buffer.byteLength,modelBytes:total,variant,releasedBytes});
 }finally{loading=false;}
}
function requireSession(m){if(!active||active.id!==m.session)throw Error('Phiên streaming không hợp lệ.');return active;}
function drain(a,finish=false){const t=performance.now();let n=0;while(r.isReady(a.stream)){r.decode(a.stream);if(++n>200)throw Error('Giới hạn decode một chunk bị vượt.');}a.inferenceMs+=performance.now()-t;let partial=String(r.getResult(a.stream).text||'').trim();if(finish||r.isEndpoint(a.stream)){if(partial)a.sentences.push(partial);if(!finish)r.reset(a.stream);partial='';}return {committed:a.sentences.join(' '),partial,text:[...a.sentences,partial].filter(Boolean).join(' ')};}
function start(m){if(!r||active)throw Error('Model chưa nạp hoặc phiên cũ chưa kết thúc.');if(!Number.isInteger(m.sampleRate)||m.sampleRate<8000||m.sampleRate>48000)throw Error('Sample rate phải từ 8–48 kHz.');active={id:m.session,stream:r.createStream(),sr:m.sampleRate,seq:0,n:0,inferenceMs:0,sentences:[]};send('started',{session:m.session});}
function chunk(m){const a=requireSession(m),x=m.samples;if(m.seq!==a.seq||!(x instanceof Float32Array)||!x.length||x.length>a.sr||a.n+x.length>a.sr*301)throw Error('Thứ tự hoặc kích thước chunk không hợp lệ.');for(const v of x)if(!Number.isFinite(v))throw Error('PCM không hợp lệ.');a.seq++;a.n+=x.length;a.stream.acceptWaveform(a.sr,x);const d=drain(a);send('partial',{session:a.id,seq:m.seq,...d,seconds:a.n/a.sr,inferenceMs:a.inferenceMs});}
function finish(m){const a=requireSession(m);try{if(a.n){a.stream.acceptWaveform(a.sr,new Float32Array(a.sr));a.stream.inputFinished();}let d=a.n?drain(a,true):{committed:'',partial:'',text:''};send('final',{session:a.id,...d,seconds:a.n/a.sr,inferenceMs:a.inferenceMs,heapBytes:M.HEAPU8.buffer.byteLength});}finally{a.stream.free();active=null;}}
self.onmessage=async({data:m})=>{try{if(m.type==='load')await load(m);else if(m.type==='start')start(m);else if(m.type==='chunk')chunk(m);else if(m.type==='finish')finish(m);else throw Error('Lệnh không hợp lệ.');}catch(e){if(active){active.stream.free();active=null;}send('error',{session:m.session,message:e?.message||'Lỗi streaming WASM.'});}};
