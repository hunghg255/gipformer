#!/usr/bin/env python3
"""Offline, research-only symbolic rational activation experiment; no weights shipped."""
from pathlib import Path
import argparse, json, shutil
import numpy as np
import onnx
from onnx import helper, numpy_helper

# Search a small explicit expression family: clip(x*(a+x²)/(a+b*x²),-1,1)
# Saturating input at +/-L prevents the rational form from diverging far out.
def search():
    x=np.linspace(-12,12,24001,dtype=np.float64); y=np.tanh(x)
    best=None
    for L in (3.,3.5,4.,4.5,5.):
        q=np.clip(x,-L,L); z=q*q
        for a in range(15,46):
            for b in np.arange(7.,12.01,.25):
                v=np.clip(q*(a+z)/(a+b*z),-1,1)
                error=float(np.max(np.abs(v-y)))
                if best is None or error<best[0]: best=(error,float(a),float(b),L)
    return best

def rewrite(src,dst,a,b,L):
    m=onnx.load(src); new=[]; names={t.name for t in m.graph.initializer}
    prefix='symbolic_tanh_exp'
    assert all(not n.startswith(prefix) for n in names)
    def scalar(n,v):
        name=prefix+'_'+n
        m.graph.initializer.append(numpy_helper.from_array(np.array(v,np.float32),name=name));return name
    ca,cb,lo,hi,neg,pos=[scalar(n,v) for n,v in [('a',a),('b',b),('lo',-L),('hi',L),('neg',-1),('pos',1)]]
    count=0
    for n in m.graph.node:
        if n.op_type!='Tanh': new.append(n);continue
        count+=1; p=f'{prefix}_{count}'; inp=n.input[0]
        def op(kind,ins,suffix,out=None):
            output=out or p+'_'+suffix
            new.append(helper.make_node(kind,ins,[output],name=p+'_'+suffix));return output
        q=op('Clip',[inp,lo,hi],'clamp'); z=op('Mul',[q,q],'sq'); num=op('Add',[ca,z],'num'); num=op('Mul',[q,num],'prod'); den=op('Mul',[cb,z],'denmul'); den=op('Add',[ca,den],'den'); r=op('Div',[num,den],'ratio'); op('Clip',[r,neg,pos],'out',n.output[0])
    assert count
    del m.graph.node[:];m.graph.node.extend(new);onnx.checker.check_model(m);onnx.save(m,dst)
    return count

def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('--scope',choices=['encoder','joiner','both'],default='both');a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    err,aa,b,L=search(); a.out.mkdir(parents=True)
    results={}
    for name in ('encoder','decoder','joiner'):
        fname=f'{name}.int8.onnx';src=a.base/fname;dst=a.out/fname
        if name!='decoder' and a.scope in (name,'both'): results[name]=rewrite(src,dst,aa,b,L)
        else: shutil.copyfile(src,dst)
    shutil.copyfile(a.base/'tokens.txt',a.out/'tokens.txt')
    print(json.dumps(dict(a=aa,b=b,clip_input=L,grid_max_abs_error=err,rewritten=results,scope=a.scope)))
if __name__=='__main__': main()
