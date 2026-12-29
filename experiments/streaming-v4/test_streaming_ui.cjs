/* deterministic UI regression controls, no real browser/mic or audio required */
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm');
const script=fs.readFileSync(process.argv[2]||'docs/streaming.js','utf8').replace(/^import[^\n]*\n/,'');
function setup(){
 const controls=new Map(),events={},workers=[];let now=0;
 const $=id=>{if(!controls.has(id))controls.set(id,{value:'',files:[],checked:false,textContent:'',dataset:{},disabled:false});return controls.get(id);};
 class MockWorker{constructor(){this.messages=[];workers.push(this);}postMessage(x){this.messages.push(x);}terminate(){this.dead=true;}}
 const env={document:{getElementById:$},window:{addEventListener:(name,fn)=>events[name]=fn},navigator:{mediaDevices:{}},AudioWorkletNode:class{},Worker:MockWorker,performance:{now:()=>now},setTimeout,clearTimeout,Float32Array,Map,Math,Number,console};
 vm.createContext(env);vm.runInContext(script+'\nthis.testApi={startSession,push,stop,reset};',env);
 $('license').checked=true;$('remote').onclick();const w=workers[0];w.onmessage({data:{kind:'ready',variant:'mock',loadMs:1,heapBytes:536870912,releasedBytes:72470098}});
 const a=env.testApi.startSession(16000,'sample');
 const send=(data)=>w.onmessage({data:{session:a.id,...data}});
 const push=(n,text='')=>{const seq=a.seq;env.testApi.push(a,new Float32Array(n));send({kind:'partial',seq,committed:'',partial:text,text,seconds:a.total/a.sr,inferenceMs:0});};
 const final=(text='đây là bản nháp')=>send({kind:'final',committed:text,partial:'',text,seconds:a.total/a.sr,inferenceMs:0,heapBytes:536870912});
 return {$,w,a,push,final,env,time:n=>now=n,events};
}
{
 const f=setup();f.push(1600);f.time(100);f.env.testApi.stop('manual');f.time(150);f.final();assert.equal(f.$('first').textContent,'—');assert.equal(f.$('stoplatency').textContent,'50 ms');assert.equal(f.$('output').value,'đây là bản nháp');
}
{
 const f=setup();f.time(100);f.push(1600,'đây');assert.equal(f.$('first').textContent,'100 ms');f.env.testApi.stop('manual');f.time(120);f.final('đây là');assert.equal(f.$('first').textContent,'100 ms');assert.equal(f.$('stoplatency').textContent,'20 ms');
}
for(const overshoot of [false,true]){
 const f=setup();for(let i=0;i<2999;i++)f.push(1600);f.push(overshoot?3200:1600,'cuối');assert.equal(f.a.total,4_800_000);assert.equal(f.w.messages.filter(x=>x.type==='finish').length,1);f.final('đây là bản nháp');assert.match(f.$('status').textContent,/giới hạn 5 phút/);assert.equal(f.$('output').value,'đây là bản nháp');
}
{
 const f=setup();f.push(1600,'cũ');f.env.testApi.reset();f.final('không được quay lại');assert.equal(f.$('output').value,'');assert.equal(f.$('mic').disabled,true);assert.equal(f.w.dead,true);
}
console.log('5 UI regression controls passed (final-only, live first ms, exact cap, cap overshoot, stale worker after reset)');
