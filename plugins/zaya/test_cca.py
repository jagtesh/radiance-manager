"""Compare real layer-0 CCA to Transformers, including chunk boundaries and reused slots."""
import argparse
import ctypes as c
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.zaya.configuration_zaya import ZayaConfig
from transformers.models.zaya.modeling_zaya import ZayaCCAProjection, ZayaQKNorm

p = argparse.ArgumentParser()
p.add_argument("plugin")
p.add_argument("checkpoint", type=Path)
p.add_argument("--hip")
p.add_argument("--single-forward", action="store_true")
args = p.parse_args()

class Tensor(c.Structure):
    _fields_ = [("data",c.c_void_p),("dtype",c.c_uint32),("rank",c.c_uint32),
                ("shape",c.c_int64*6),("stride",c.c_int64*6)]

class Args(c.Structure):
    _fields_ = [("t",c.POINTER(Tensor)),("n_t",c.c_int),("p",c.c_void_p),("n_p",c.c_int),
                ("scratch",c.c_void_p),("scratch_bytes",c.c_int64),("instance",c.c_void_p),
                ("rank",c.c_int),("world_size",c.c_int),("kv_used_max_h",c.c_int32),("wgp_count",c.c_int32)]

def checked(call, *args):
    rc = call(*args)
    if rc: raise RuntimeError(f"{call.__name__}: {rc}")

hip = c.CDLL(args.hip) if args.hip else None
plugin = c.CDLL(args.plugin)
if args.single_forward and not hip:
    p.error("--single-forward needs --hip")
launch = plugin.zaya_sf_cca if args.single_forward else (plugin.zaya_cca if hip else plugin.zaya_cca_host)
launch.argtypes = [c.POINTER(Args), c.c_void_p]
if hip:
    hip.hipMalloc.argtypes=[c.POINTER(c.c_void_p),c.c_size_t]
    hip.hipMemcpy.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t,c.c_int]
    hip.hipFree.argtypes=[c.c_void_p]

def invoke(*tensors, outputs=(9,13,14,15), kernel=None):
    ds = []
    ptrs = []
    for t in tensors:
        if t is None:
            ds.append(Tensor())
            ptrs.append((None,None))
            continue
        assert t.is_contiguous()
        ptr = c.c_void_p(t.data_ptr())
        if hip:
            ptr = c.c_void_p()
            checked(hip.hipMalloc,c.byref(ptr),t.nbytes)
            ptrs.append((ptr,t))
            checked(hip.hipMemcpy,ptr,t.data_ptr(),t.nbytes,1)
        ds.append(Tensor(ptr,{torch.float32:1,torch.bfloat16:3,torch.int32:11}[t.dtype],t.ndim,
                         (c.c_int64*6)(*t.shape),(c.c_int64*6)(*t.stride())))
    table = (Tensor*len(ds))(*ds)
    kernel = kernel or launch
    kernel.argtypes = [c.POINTER(Args), c.c_void_p]
    try:
        checked(kernel,c.byref(Args(table,len(ds))),None)
        if hip:
            for i in outputs:
                ptr,t=ptrs[i]
                checked(hip.hipMemcpy,t.data_ptr(),ptr,t.nbytes,2)
    finally:
        for ptr,_ in ptrs:
            if ptr: checked(hip.hipFree,ptr)

torch.set_num_threads(2)
torch.manual_seed(38)
torch.set_default_dtype(torch.bfloat16)
cfg = ZayaConfig.from_pretrained(args.checkpoint)
cca = ZayaCCAProjection(cfg,0).eval()
qkn = ZayaQKNorm(cfg).eval()
with safe_open(args.checkpoint/"model-00001-of-00041.safetensors",framework="pt",device="cpu") as f:
    prefix="model.layers.0.self_attn.qkv_proj."
    cca.load_state_dict({k.removeprefix(prefix):f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
    qkn.temp.data.copy_(f.get_tensor("model.layers.0.self_attn.qk_norm.temp"))

def close(got, ref):
    q,k,v=got
    a,b,d=ref
    # Norm and convolution accumulate in a different order from PyTorch.
    for x,y,scale in ((q,a,1),(k,b,qkn.temp.float().abs().view(1,1,-1,1))):
        x,y=x.float(),y.float()
        avg=float(((x-y)/scale).abs().mean())
        peak=float(((x-y)/scale).abs().max())
        print(f"  q/k peak={peak:.5f} mean={avg:.6f}",flush=True)
        assert avg < .002 and peak < .08
    assert torch.equal(v,d)

@torch.inference_mode()
def test():
    x=torch.randn(2,7,cfg.hidden_size)
    refq,refk,refv=cca(x,None)
    refq,refk=qkn(refq,refk)
    q=cca.q_proj(x)
    k=cca.k_proj(x)
    vc=cca.v_proj_current(x)
    vd=cca.v_proj_delayed(x)
    st=torch.ones(2,1408,2)
    weights=(cca.conv_qk_depthwise.weight,cca.conv_qk_depthwise.bias,
             cca.conv_qk_grouped.weight,cca.conv_qk_grouped.bias,qkn.temp)
    def run(start,end,past,slots=(1,0)):
        src=tuple(t[:,start:end,:].reshape(2*(end-start),-1).contiguous() for t in (q,k,vc,vd))
        outputs=(torch.zeros(2*(end-start),1024),torch.zeros(2*(end-start),256),
                 torch.zeros(2*(end-start),256))
        ix=lambda a:torch.tensor(a,dtype=torch.int32)
        invoke(*src,*weights,st,ix([0,end-start,2*(end-start)]),ix(slots),ix([past,past]),*outputs)
        return tuple(t.view(2,end-start,-1,128) for t in outputs)
    whole=run(0,7,0)
    print("full pass vs published layer",flush=True)
    close(whole,(refq,refk,refv))
    pieces=[run(0,1,0),run(1,3,1),run(3,7,3)]
    for full, parts in zip(whole,zip(*pieces)):
        assert torch.equal(full,torch.cat(parts,dim=1)), "chunk boundary changed output"
    for full, switched in zip(whole,run(0,7,0,(0,1))):
        assert torch.equal(full,switched), "stale sequence slot changed output"
    print("PASS: packed sequences, cached split [1,2,4], reused slots",flush=True)

@torch.inference_mode()
def test_single_forward():
    x=torch.randn(1,8,cfg.hidden_size)
    proposals=torch.randn(1,7,cfg.hidden_size)
    mask_rows=torch.randn(1,16,cfg.hidden_size)
    state=torch.zeros(1,1408,9)
    weights=(cca.conv_qk_depthwise.weight,cca.conv_qk_depthwise.bias,
             cca.conv_qk_grouped.weight,cca.conv_qk_grouped.bias,qkn.temp)
    def run(real, pos, masks=None):
        joined=real if masks is None else torch.cat((real,masks),dim=1)
        src=tuple(project(joined)[0].contiguous() for project in
                  (cca.q_proj,cca.k_proj,cca.v_proj_current,cca.v_proj_delayed))
        rows=joined.shape[1]
        outs=(torch.zeros(rows,1024),torch.zeros(rows,256),torch.zeros(rows,256))
        ix=lambda a:torch.tensor(a,dtype=torch.int32)
        count=real.shape[1]
        anchor=None if masks is None else ix([0])
        invoke(*src,*weights,state,ix([0,count]),ix([0]),ix(range(pos,pos+count)),anchor,
               *outs,outputs=(9,14,15,16))
        return tuple(t.view(1,rows,-1,128) for t in outs)
    def reference(inp):
        first,second,value=cca(inp,None)
        first,second=qkn(first,second)
        return first,second,value

    run(x[:,:3],0)
    verify=torch.cat((x[:,3:4],proposals),dim=1)
    before=state.clone()
    got=run(verify,3,mask_rows)
    spec_state=state.clone()
    state.copy_(before)
    run(verify,3)
    assert torch.equal(spec_state,state), "masked rows changed committed storage"
    print("canvas vs prefix through anchor plus masks",flush=True)
    want=reference(torch.cat((x[:,:4],mask_rows),dim=1))
    close(tuple(t[:,-16:] for t in got),tuple(t[:,-16:] for t in want))
    print("next step after rejecting all seven drafts",flush=True)
    want=reference(x)
    close(run(x[:,4:8],4),tuple(t[:,4:8] for t in want))
    print("PASS: canvas isolation and rejection preserve the rolling CCA history",flush=True)

@torch.inference_mode()
def test_canvas_attention():
    # A short request and a request crossing a 512-key tile share the launch.
    # Every row past the logical prefix is poisoned, including the verify positions.
    seqs, real, heads, dim, canvas, block = 2, 2, 8, 128, 16, 16
    lengths=(7, 530)
    allocated=(2, 34)
    kv=torch.full((sum(allocated),2,block,2*dim),8,dtype=torch.bfloat16)
    table=torch.full((seqs,max(allocated)),-1,dtype=torch.int32)
    q=torch.randn(real+seqs*canvas,heads*dim)
    k=torch.randn(real+seqs*canvas,2*dim)
    v=torch.randn(real+seqs*canvas,2*dim)
    expected=[]
    page=0
    for seq,length in enumerate(lengths):
        begin=real+seq*canvas
        pk=torch.randn(length,2,dim)
        pv=torch.randn(length,2,dim)
        for t in range(length):
            kv[page+t//block,:,t%block,:dim]=pk[t]
            kv[page+t//block,:,t%block,dim:]=pv[t]
        table[seq,:allocated[seq]]=torch.arange(page,page+allocated[seq],dtype=torch.int32)
        page+=allocated[seq]
        keys=torch.cat((pk,k[begin:begin+canvas].view(canvas,2,dim))).repeat_interleave(4,dim=1)
        vals=torch.cat((pv,v[begin:begin+canvas].view(canvas,2,dim))).repeat_interleave(4,dim=1)
        query=q[begin:begin+canvas].view(canvas,heads,dim)
        score=torch.einsum("qhd,khd->qhk",query.float(),keys.float())/dim**.5
        expected.append(torch.einsum("qhk,khd->qhd",score.softmax(-1),vals.float()))
    out=torch.zeros_like(q)
    scratch=torch.zeros(2,seqs,canvas,heads,dim+2,dtype=torch.float32)
    bases=torch.tensor([n-1 for n in lengths],dtype=torch.int32)
    invoke(q,k,v,kv,table,bases,scratch,out,outputs=(7,),kernel=plugin.zaya_sf_attention)
    error=(out[real:].view(seqs,canvas,heads,dim).float()-torch.stack(expected)).abs()
    print(f"canvas attention peak={float(error.max()):.5f}, mean={float(error.mean()):.6f}",flush=True)
    assert float(error.max())<.02 and float(error.mean())<.001
    assert not torch.count_nonzero(out[:real])
    print("PASS: bidirectional canvas attends only to its own committed prefix and masks",flush=True)

if args.single_forward:
    test_single_forward()
    test_canvas_attention()
else:
    test()
