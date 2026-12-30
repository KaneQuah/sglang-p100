"""Prompt attention with 12 query heads a KV head: same bits as separate 8-head calls, and the error of both over many seeds.

_stored compares with the 8-bit rows the kernel reads, _script with rows this script rounds itself: those can differ by one
step, which alone gives errors up to about 4e-3 with 8 heads as with 12.

Run on a P100: python test/manual/pascal_kv_hot_heads_check.py"""
import torch
from sglang.srt.pascal import kv_hot
from sglang.srt.pascal.sparse_prefill import sparse_prefill_q8
dev=torch.device("cuda"); N,D,H,TK=40000,256,2,2051; n=[17000,900]; T=[1024,300]
def q8(x):
    f=x.float().unflatten(-1,(-1,32)); m=f.abs().amax(-1,keepdim=True); return torch.round(f*(127/m)).flatten(-2).to(torch.int8),(m/127).half().squeeze(-1)
def de(q,s): return (q.float().unflatten(-1,(-1,32))*s.float().unsqueeze(-1)).flatten(-2)
rel=lambda a,b:((a-b).norm()/b.norm()).item()
for lines in (8192,32768):
  for seed in range(8):
    torch.manual_seed(seed); K,V=(torch.randn(N,H,D,device=dev).half() for _ in range(2))
    r2t=torch.stack([torch.randperm(N-1,device=dev)+1 for _ in range(2)]).int(); r2t[1]=r2t[0].flip(0)
    c=kv_hot.HotKVCache(1,dev); c.lines=lines; c.ensure(0,K,torch.float16); req=torch.tensor([0,1],device=dev)
    for i in range(0,n[0],1024): s=r2t[0,i:min(i+1024,n[0])].long(); c.put(0,s,K[s].flatten(1),V[s].flatten(1))
    s=r2t[1,:n[1]].long(); c.put(0,s,K[s].flatten(1),V[s].flatten(1))
    cu=torch.tensor([0,n[0],sum(n)],device=dev).int(); cq=torch.tensor([0,T[0],sum(T)],device=dev).int(); lens=torch.tensor(n,device=dev).int()
    idx=torch.full((sum(T),TK),-1,device=dev).int(); q=(torch.randn(sum(T),12*H,D,device=dev)*2).half(); out=torch.empty_like(q)
    for b in range(2):
        for j in range(T[b]): x=torch.randperm(n[b]-T[b]+j+1,device=dev)[:TK].sort().values.int(); idx[int(cq[b])+j,:x.numel()]=x
    S=sum(n); buf=torch.empty(S*544,dtype=torch.uint8,device=dev); same=True; w={k:0. for k in("12_script","12_stored","8_script","8_stored","head_stored")}; hot=[]
    for g in range(H):
        c.pack(0,K,V,r2t,req,cu,S,g,buf); o=out[:,12*g:12*g+12]; qq=q[:,12*g:12*g+12]
        for p in kv_hot.head_passes(12): sparse_prefill_q8(qq[:,p],buf,S,idx,cq,cu,lens,D**-0.5,o[:,p])
        alone=[torch.empty(sum(T),8,D,device=dev,dtype=torch.float16) for _ in range(2)]
        for a,p in zip(alone,(slice(0,8),slice(4,12))): sparse_prefill_q8(qq[:,p].contiguous().clone(),buf,S,idx,cq,cu,lens,D**-0.5,a)
        same&=torch.equal(alone[0],o[:,:8]) and torch.equal(alone[1],o[:,4:]) 
        i8=buf[:S*512].view(torch.int8).view(2,S,D); sc=buf[S*512:].view(torch.float16).view(2,S,8)
        for r in list(range(0,sum(T),7))+[sum(T)-1]:
            b=int(r>=T[0]); vis=n[b]-T[b]+r-int(cq[b])+1; ix=idx[r,:min(TK,vis)].long(); s=r2t[b,ix].long(); base=int(cu[b])
            def ref(k,v): return torch.softmax(qq[r].double()@k.double().T*D**-0.5,-1)@v.double()
            a=ref(de(*q8(K[s,g])),de(*q8(V[s,g]))); e=ref(de(i8[0,base+ix],sc[0,base+ix]),de(i8[1,base+ix],sc[1,base+ix])); x=o[r].double()
            w["12_script"]=max(w["12_script"],rel(x,a)); w["12_stored"]=max(w["12_stored"],rel(x,e)); w["8_script"]=max(w["8_script"],rel(x[:8],a[:8])); w["8_stored"]=max(w["8_stored"],rel(x[:8],e[:8]))
            w["head_stored"]=max(w["head_stored"],((x-e).norm(dim=-1)/e.norm(dim=-1)).max().item())
    print(lines,seed,"passes equal separate 8-head calls:",same,{k:f"{v:.1e}" for k,v in w.items()},flush=True)
    assert same and max(w["12_stored"],w["8_stored"],w["head_stored"])<5e-4
print("heads ok")
