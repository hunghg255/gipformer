#!/usr/bin/env python3
"""Coalesce independent quantized projections with same activation/zero points."""
import argparse, collections, json, shutil
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

def coalesce(src, dst):
    m = onnx.load(src)
    nodes = list(m.graph.node)
    init = {t.name: t for t in m.graph.initializer}
    groups = collections.defaultdict(list)
    for idx,n in enumerate(nodes):
        if n.op_type != 'MatMulInteger' or len(n.input) != 4: continue
        a,b,az,bz=n.input
        if b not in init or bz not in init: continue
        w=numpy_helper.to_array(init[b]); zero=numpy_helper.to_array(init[bz])
        if w.ndim != 2 or zero.size!=1: continue
        # Worst case for uint8/int8 input and weights with scalar zero points.
        # Every centered operand has magnitude <=255; exclude potential int32 wrap.
        if w.dtype not in (np.dtype('int8'),np.dtype('uint8')) or w.shape[0]*255*255 > np.iinfo(np.int32).max: continue
        key=(a,az,w.shape[0],str(w.dtype),str(zero.dtype),int(zero.item()))
        groups[key].append((idx,n,w))
    starts={};skip=set();replaced=0;weights=[]
    for j,group in enumerate(groups.values()):
        if len(group)<2:continue
        idx,n,_=group[0]; prefix=f'exact_group_{j}'
        W=np.concatenate([w for _,_,w in group],axis=1)
        m.graph.initializer.extend([numpy_helper.from_array(W,name=prefix+'_weights'),numpy_helper.from_array(np.array([w.shape[1] for _,_,w in group],dtype=np.int64),name=prefix+'_sizes')])
        starts[idx]=[
            helper.make_node('MatMulInteger',[n.input[0],prefix+'_weights',n.input[2],n.input[3]],[prefix+'_joint'],name=prefix+'_matmul'),
            helper.make_node('Split',[prefix+'_joint',prefix+'_sizes'],[x.output[0] for _,x,_ in group],name=prefix+'_split',axis=-1),
        ]
        skip.update(k for k,_,_ in group[1:])
        weights.extend(x.input[1] for _,x,_ in group);replaced+=len(group)
    if not replaced: raise ValueError('No compatible projections')
    new=[]
    for i,n in enumerate(nodes):
        if i in starts:new.extend(starts[i])
        elif i not in skip:new.append(n)
    del m.graph.node[:];m.graph.node.extend(new)
    used={v for n in new for v in n.input}|{v.name for v in m.graph.output}|{v.name for v in m.graph.input}
    kept=[v for v in m.graph.initializer if v.name not in weights or v.name in used]
    del m.graph.initializer[:]; m.graph.initializer.extend(kept)
    onnx.checker.check_model(m);onnx.save(m,dst)
    return {'replaced_matmuls':replaced,'grouped_matmuls':len(starts),'removed_matmul_calls':replaced-len(starts),'weights_same_math':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    a.out.mkdir()
    for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
    print(json.dumps(coalesce(a.base/'encoder.int8.onnx',a.out/'encoder.int8.onnx')))
if __name__=='__main__':main()
