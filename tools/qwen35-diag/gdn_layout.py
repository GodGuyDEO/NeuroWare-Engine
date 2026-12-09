import numpy as np

import sys as _sys
MAN = _sys.argv[1] if len(_sys.argv)>1 else "/tmp/w_gdnonly.txt"
BIN = MAN.rsplit(".",1)[0] + ".bin"
T={}
for line in open(MAN):
    p=line.rstrip("\n").split("\t")
    if len(p)!=4: continue
    T[p[0]]=(int(p[3]),int(p[1]),int(p[2]))  # (off,K,N)
mm=np.memmap(BIN,dtype=np.float32,mode="r")
def W(n):
    o,K,N=T[n]; return np.asarray(mm[o//4:o//4+N*K]).reshape(N,K)
def V(n):
    o,K,N=T[n]; assert N==1; return np.asarray(mm[o//4:o//4+K]).copy()
def rms(x,w,eps=1e-6): return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)*w
def silu(x): return x/(1+np.exp(-x))
def softplus(x): return np.log1p(np.exp(-np.abs(x)))+np.maximum(x,0.0)

n_embd=2560; d_inner=4096; n_group=16; d_state=128; n_v=32; head_v=128; C=d_inner+2*n_group*d_state; q_dim=n_group*d_state
gdn=[i for i in range(32) if i%4!=3]
conv_k=4
conv_flat={}
for i in gdn:
    o,K,N=T[f"blk.{i}.ssm_conv1d.weight"]
    conv_flat[i]=np.asarray(mm[o//4:o//4+N*K]).astype(np.float32).reshape(-1)

def split_qkv(qkv, layout, vminor=False):
    # returns q (n_group,d_state), k (n_group,d_state), v (n_v,head_v)
    if layout=="split":
        q=qkv[:q_dim].reshape(n_group,d_state)
        k=qkv[q_dim:2*q_dim].reshape(n_group,d_state)
        v=qkv[2*q_dim:].reshape(head_v,n_v).T if vminor else qkv[2*q_dim:].reshape(n_v,head_v)
    elif layout=="interleave":  # key part [16][q128|k128] per head
        key=qkv[:2*q_dim].reshape(n_group,2*d_state)
        q=key[:,:d_state].copy(); k=key[:,d_state:].copy()
        v=qkv[2*q_dim:].reshape(head_v,n_v).T if vminor else qkv[2*q_dim:].reshape(n_v,head_v)
    elif layout=="key_split":  # key part [q=2048][k=2048] but v interleaved per group?
        q=qkv[:q_dim].reshape(n_group,d_state)
        k=qkv[q_dim:2*q_dim].reshape(n_group,d_state)
        v=qkv[2*q_dim:].reshape(head_v,n_v).T if vminor else qkv[2*q_dim:].reshape(n_v,head_v)
    return q,k,v

def run(layout, vminor, conv_mode, krev, map_mode, ids, qk_minor=False, z_minor=False):
    emb_off,emb_K,emb_N=T["token_embd.weight"]
    def embed(t): return np.asarray(mm[emb_off//4+t*emb_K:emb_off//4+t*emb_K+emb_K]).astype(np.float32)
    S={i:np.zeros((n_v,d_state,d_state),dtype=np.float32) for i in gdn}
    hist={i:np.zeros((conv_k,C),dtype=np.float32) for i in gdn}
    for tok in ids:
        x=embed(tok)
        for i in range(32):
            if i in gdn:
                h=rms(x,V(f"blk.{i}.attn_norm.weight"))
                qkv=W(f"blk.{i}.attn_qkv.weight")@h
                z=W(f"blk.{i}.attn_gate.weight")@h
                alpha=W(f"blk.{i}.ssm_alpha.weight")@h
                beta=1/(1+np.exp(-(W(f"blk.{i}.ssm_beta.weight")@h)))
                dt_i=V(f"blk.{i}.ssm_dt.bias"); ssa_i=V(f"blk.{i}.ssm_a")
                vin=np.concatenate([hist[i],qkv[None]],0)
                flat=conv_flat[i]
                if conv_mode=="file":
                    cw=flat.reshape(C,4).T  # [4][C], cw[k,c]=flat[c*4+k]
                else:
                    cw=np.stack([flat[k*C:(k+1)*C] for k in range(4)],0)
                seq=vin if not krev else vin[::-1]
                qkv_c=silu(sum(cw[k]*seq[k] for k in range(4)))
                hist[i]=vin[1:]
                q,k,v=split_qkv(qkv_c,layout,vminor)
                if qk_minor:
                    q=q.reshape(d_state,n_group).T.copy(); k=k.reshape(d_state,n_group).T.copy()
                q=q/np.sqrt((q*q).sum(1,keepdims=True)+1e-6); k=k/np.sqrt((k*k).sum(1,keepdims=True)+1e-6)
                out=np.zeros((n_v,head_v))
                for hh in range(n_v):
                    kh = hh%n_group if map_mode=="strided" else hh*n_group//n_v
                    S[i][hh]=S[i][hh]*np.exp(softplus(alpha[hh]+dt_i[hh])*ssa_i[hh])
                    delta=(v[hh]-S[i][hh]@k[kh])*beta[hh]
                    S[i][hh]=S[i][hh]+np.outer(k[kh],delta)
                    out[hh]=(S[i][hh].T@q[kh])/np.sqrt(d_state)   # S is [state, value]; output is S^T q
                if z_minor:
                    z=z.reshape(d_state,n_v).T.copy()
                o2=rms(out.reshape(n_v,head_v),V(f"blk.{i}.ssm_norm.weight"))
                x=x+W(f"blk.{i}.ssm_out.weight")@(o2*silu(z.reshape(n_v,head_v))).reshape(-1)
            else:
                h=rms(x,V(f"blk.{i}.post_attention_norm.weight"))
                x=x+W(f"blk.{i}.ffn_down.weight")@(silu(W(f"blk.{i}.ffn_gate.weight")@h)*(W(f"blk.{i}.ffn_up.weight")@h))
    x=rms(x,V("output_norm.weight"))
    return W("token_embd.weight")@x

if __name__=="__main__":
    ids=[760,6511,314,9338,369]
    for qkm in [False,True]:
        for zm in [False,True]:
            for mp in ["strided"]:
                lg=run("split",False,"stack",0,mp,ids,qkm,zm)
                top=int(np.argmax(lg)); t5=np.argsort(lg)[-5:][::-1]
                print(f"qk_minor={int(qkm)} z_minor={int(zm)} map={mp:8s} argmax={top:6d} 11751={lg[11751]:7.3f} top5={[(int(t),round(float(lg[t]),1)) for t in t5[:3]]}")