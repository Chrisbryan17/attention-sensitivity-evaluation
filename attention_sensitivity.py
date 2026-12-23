"""Synthetic-only subset of an independent attention-sensitivity experiment."""
import math
from dataclasses import dataclass
import torch
D=64
QHEADS=14
KVHEADS=2
HIDDEN=896


def causal_mask_scores(scores:torch.Tensor,offset:int):
    # scores [H,G,T,L]; mask future tokens for both prefill & decode.
    t,l=scores.shape[-2:]
    if t==1:return scores
    row=torch.arange(offset,offset+t).view(t,1)
    col=torch.arange(l).view(1,l)
    return scores.masked_fill((col>row).view(1,1,t,l),torch.finfo(scores.dtype).min)


def fp_attention(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,offset:int):
    """q[H,G,T,D], k,v[H,L,D] - no KV-head replication."""
    scores=torch.einsum('hgtd,hld->hgtl',q,k) / math.sqrt(D)
    scores=causal_mask_scores(scores,offset)
    weights=torch.softmax(scores,dim=-1)
    out=torch.einsum('hgtl,hld->hgtd',weights,v)
    return out,weights


@dataclass
class AttentionTrace:
    layer: int
    q: torch.Tensor       # [kvheads, gqa, length, dim]
    k: torch.Tensor       # [length, kvheads, dim] post-RoPE
    v: torch.Tensor       # [length, kvheads, dim]


@torch.inference_mode()
def exact_attention_sensitivity(trace: AttentionTrace, proj:torch.Tensor|None=None) -> torch.Tensor:
    """Diagonal first-order context-output Jacobian for key coordinates.

    For each key token t, query position i, head h and GQA group g:
      do[h,g,i] / dk[h,t,j] = alpha[h,g,i,t] * (v[h,t]-o[h,g,i])
                               * q[h,g,i,j] / sqrt(D).
    The sum of squared derivative norms is an interaction-aware salience.
    This diagonal approximation neglects cross-channel / cross-token terms;
    actual candidate distortion is evaluated separately, without approximation.
    """
    q,k,v=trace.q,trace.k.transpose(0,1),trace.v.transpose(0,1)
    out,a=fp_attention(q,k,v,0)
    diff=(v[:,None,None,:,:]-out[:,:,:,None,:])  # [H,G,T,L,D]
    if proj is None:
        variance=(diff.square().sum(-1)*a.square()).sum(-1)/D  # [H,G,T]
    else:
        if proj.shape!=(HIDDEN,HIDDEN):raise ValueError('invalid model output projection')
        # Exact diagonal Jacobian of W_o-contracted multi-head output.
        # A KV head is SHARED by GQA's seven query heads. Thus the derivative
        # must sum the seven projected contributions BEFORE squaring: omitting
        # cross-GQA terms biases channel salience and can change its ranking.
        # For fixed h,i,t,j:
        # J = sum_g W_o[g] (v_ht - o_hgi) * a_hgit * q_hgij / sqrt(D)
        # score_j = sum_h,i,t ||J||_2^2, evaluated via small head Gram products.
        sal=torch.zeros((D,),dtype=q.dtype)
        groups=QHEADS//KVHEADS
        for h in range(KVHEADS):
            projected=[]
            for g in range(groups):
                block=proj[:,(h*groups+g)*D:(h*groups+g+1)*D]
                projected.append(diff[h,g]@block.T)  # [T,L,HIDDEN]
            projected=torch.stack(projected,dim=0)
            cov=torch.einsum('gtlm,ftlm->gftl',projected,projected)
            coeff=a[h,...,None]*q[h,:,:,None,:]/math.sqrt(D) # [G,T,L,D]
            sal+=torch.einsum('gftl,gtlj,ftlj->j',cov,coeff,coeff)
        return (sal/KVHEADS).clamp_min(0)
    per_head=(variance[...,None]*q.square()).sum(dim=(1,2))
    return per_head.mean(0).clamp_min(0)
