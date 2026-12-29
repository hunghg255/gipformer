/* Captures 100 ms Float32 PCM chunks; flushes residual samples on stop. */
class PcmCapture extends AudioWorkletProcessor {
 constructor(){super();this.block=new Float32Array(Math.max(1,Math.round(sampleRate/10)));this.n=0;this.closed=false;this.port.onmessage=({data})=>{if(data==='flush'&&!this.closed){this.closed=true;this.emit();this.port.postMessage({kind:'flushed'});}};}
 emit(){if(!this.n)return;const x=this.n===this.block.length?this.block:this.block.slice(0,this.n);this.port.postMessage({kind:'pcm',samples:x},[x.buffer]);this.block=new Float32Array(Math.max(1,Math.round(sampleRate/10)));this.n=0;}
 process(inputs,outputs){for(const channel of outputs[0]||[])channel.fill(0);if(this.closed)return false;const channels=inputs[0];if(!channels?.length)return true;for(let i=0;i<channels[0].length;i++){let v=0;for(const c of channels)v+=c[i];this.block[this.n++]=v/channels.length;if(this.n===this.block.length)this.emit();}return true;}
}
registerProcessor('gipformer-pcm',PcmCapture);
