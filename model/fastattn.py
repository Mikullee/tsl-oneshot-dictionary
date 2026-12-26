"""Exact rewrite of MViT decomposed relative-position attention for flash attention.
q.k + rel_t[k_t] + rel_h[k_h] + rel_w[k_w]  ==  [q, rel_t, rel_h, rel_w] . [k, onehot(k_t), onehot(k_h), onehot(k_w)]"""
import torch,torch.nn.functional as F,mvit
from mvit import attention_pool,resize_decomposed_rel_pos as rs0
_oh={}; GROW='stretch'   # pictures larger than 224 px: 'stretch' = the same scene in more detail (position tables are stretched), 'extend' = something added below at the same scale (distances keep their meaning, larger ones count as the largest known)
def rs(p,q,k):
    n=2*max(q,k)-1-len(p); return rs0(F.pad(p.T[None],(n//2,n-n//2),mode='replicate')[0].T if GROW=='extend' and n>0 else p,q,k)
def onehot(s,dev,dt):
    if (s,dt) not in _oh:
        t,h,w=s; g=torch.cartesian_prod(torch.arange(t),torch.arange(h),torch.arange(w)); o=torch.cat([F.one_hot(g[:,0],t),F.one_hot(g[:,1],h),F.one_hot(g[:,2],w)],1); _oh[s,dt]=F.pad(o,(0,0,1,0)).to(dev,dt)
    return _oh[s,dt]
def forward(self,x,in_size):
    B,N,_=x.shape; q,k,v=self.qkv(x).reshape(B,N,3,self.num_heads,-1).permute(2,0,3,1,4).unbind(0); c=self.with_cls_token
    q,qs=attention_pool(q,self.pool_q,in_size,norm=self.norm_q,with_cls_token=c); k,ks=attention_pool(k,self.pool_k,in_size,norm=self.norm_k,with_cls_token=c); v,_=attention_pool(v,self.pool_v,in_size,norm=self.norm_v,with_cls_token=c)
    H=self.num_heads; r=q[:,:,1:].reshape(B,H,*qs,q.shape[-1]); L=r.shape[2:5]
    T=torch.einsum('bythwc,tkc->bythwk',r,rs(self.rel_pos_t,qs[0],ks[0])); Y=torch.einsum('bythwc,hkc->bythwk',r,rs(self.rel_pos_h,qs[1],ks[1])); X=torch.einsum('bythwc,wkc->bythwk',r,rs(self.rel_pos_w,qs[2],ks[2]))
    e=F.pad(torch.cat([T,Y,X],-1).reshape(B,H,-1,sum(ks)),(0,0,1,0)); o=onehot(tuple(ks),x.device,e.dtype)[None,None].expand(B,H,-1,-1)
    dt=v.dtype; q2=torch.cat([q*self.scale,e.to(q.dtype)],-1); k2=torch.cat([k,o.to(k.dtype)],-1); p=-q2.shape[-1]%8
    if p: q2,k2=F.pad(q2,(0,p)),F.pad(k2,(0,p))
    y=F.scaled_dot_product_attention(q2.to(dt),k2.to(dt),v,scale=1.)
    if self.residual_pooling: y=torch.cat([y[:,:,:1],y[:,:,1:]+q[:,:,1:]],2)
    return self.proj(y.transpose(1,2).reshape(B,-1,self.out_dims)),qs
def patch(grow='stretch'): global GROW; GROW=grow; mvit.MultiScaleAttention.forward=forward
