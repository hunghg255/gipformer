/* Local Sherpa-ONNX 2.0.4 WebAssembly worker; no transmission of audio or text. */
'use strict';
importScripts('./sherpa-onnx-wasm-web.js', './sherpa-onnx-asr.js');
const REV='c9afce3d7b1920daf60b32685e7aa3dca2c6fe52';
const BASE=`https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt/resolve/${REV}/`;
const MANIFEST={
 'encoder.int8.onnx': {size:70876359, sha:'b528768939c7711a889be81a718ea7f2ee50d0d2d384d53f399e15b44bd9408c', exactSize:70871340, exactSha:'a68b5cacd3ba8a4c38c46c8816cf7703e4bfdc574aef1a882bc71e16543caae9'},
 'decoder.int8.onnx': {size:1308690, sha:'e0a156b5454722a524230f9e35d5d928cfcdd3723437b418e5bd5e04f1c3a101'},
 'joiner.int8.onnx': {size:1033417, sha:'12636559d135315f002a1e1b477077d415e888477378db0fd450aee5b21ac551'},
 'tokens.txt': {size:25847, sha:'f536d03c2e95ebd2930cf0abec88e823bd17d3c1933da7ae6a82db3b80605e15'},
};
let runtime=null,recognizer=null,variant=null,busy=false;
const send=(kind,id,data={})=>postMessage({kind,id,...data});
const sha=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),x=>x.toString(16).padStart(2,'0')).join('');
function checkLocal(files){
 const m=new Map();for(const f of files||[]){if(MANIFEST[f.name]){if(m.has(f.name))throw Error(`Trùng file ${f.name}`);m.set(f.name,f);}}
 if(m.size!==4)throw Error('Cần chọn đủ encoder, decoder, joiner INT8 và tokens.txt.');return m;
}
async function load(id,msg){
 if(recognizer)throw Error('Model đã được nạp. Khởi tạo worker mới để đổi model.');
 const local=msg.source==='local'?checkLocal(msg.files):null;
 if(msg.source!=='local'&&msg.source!=='remote')throw Error('Nguồn model không hợp lệ.');
 send('progress',id,{stage:'Khởi tạo WebAssembly',percent:0});
 const t=performance.now();runtime=await SherpaOnnx({locateFile:path=>new URL(path,self.location.href).href,print:()=>{},printErr:()=>{}});
 if(typeof runtime.FS?.writeFile!=='function')throw Error('Runtime thiếu hệ thống file ảo.');
 runtime.FS.mkdir('/model');const names=Object.keys(MANIFEST);let total=0;const expectedTotal=names.reduce((s,n)=>s+MANIFEST[n].size,0);
 for(const name of names){
  const spec=MANIFEST[name];send('progress',id,{stage:`Đọc ${name}`,percent:Math.round(total/expectedTotal*85)});
  let buf;if(local){const f=local.get(name);if(f.size!==spec.size&&f.size!==spec.exactSize)throw Error(`Kích thước không đúng: ${name}`);buf=await f.arrayBuffer();}else{
   const response=await fetch(BASE+name,{credentials:'omit',mode:'cors',referrerPolicy:'no-referrer'});if(!response.ok)throw Error(`Không tải được ${name}: HTTP ${response.status}. Dùng model local.`);buf=await response.arrayBuffer();}
  const digest=await sha(buf);if(name==='encoder.int8.onnx'&&digest===spec.exactSha&&buf.byteLength===spec.exactSize){variant='V4 exact coalesced INT8';}else if(digest===spec.sha&&buf.byteLength===spec.size){if(name==='encoder.int8.onnx')variant='Gipformer 1.5 INT8 gốc';}else throw Error(`SHA-256 không khớp: ${name}. Chỉ hỗ trợ bản original hoặc exact V4 đã kiểm chứng.`);
  runtime.FS.writeFile('/model/'+name,new Uint8Array(buf));total+=buf.byteLength;
 }
 send('progress',id,{stage:'Tạo recognizer CPU',percent:92});
 recognizer=new OfflineRecognizer({featConfig:{sampleRate:16000,featureDim:80},modelConfig:{transducer:{encoder:'/model/encoder.int8.onnx',decoder:'/model/decoder.int8.onnx',joiner:'/model/joiner.int8.onnx'},tokens:'/model/tokens.txt',numThreads:1,provider:'cpu',modelType:'transducer',modelingUnit:'cjkchar',debug:0},decodingMethod:'greedy_search',maxActivePaths:4},runtime);
 send('ready',id,{variant,modelBytes:total,loadMs:performance.now()-t,heapBytes:runtime.HEAPU8.buffer.byteLength});
}
function transcribe(id,msg){
 if(!recognizer)throw Error('Nạp model trước khi nhận dạng.');
 const samples=msg.samples,sr=msg.sampleRate;if(!(samples instanceof Float32Array)||!Number.isInteger(sr)||sr<8000||sr>48000||samples.length<Math.ceil(.1*sr)||samples.length>60*sr)throw Error('Audio cần có thời lượng 0,1–60 giây, 8–48 kHz.');
 for(const value of samples)if(!Number.isFinite(value))throw Error('Waveform không hợp lệ.');
 const t=performance.now(),stream=recognizer.createStream();let result;try{stream.acceptWaveform(sr,samples);recognizer.decode(stream);result=recognizer.getResult(stream);}finally{stream.free();}
 const ms=performance.now()-t;send('result',id,{text:String(result.text||'').trim(),duration:samples.length/sr,inferenceMs:ms,rtf:ms/1000/(samples.length/sr),heapBytes:runtime.HEAPU8.buffer.byteLength,requiresConfirmation:true,clinicalUse:false});
}
self.onmessage=async ({data:msg})=>{const id=msg.id;if(busy){send('error',id,{message:'Worker đang xử lý. Vui lòng đợi.'});return;}busy=true;try{if(msg.type==='load')await load(id,msg);else if(msg.type==='transcribe')transcribe(id,msg);else throw Error('Lệnh không hợp lệ.');}catch(e){send('error',id,{message:e?.message||'Runtime WASM không thể xử lý. Hãy reset và thử lại.'});}finally{busy=false;}};
