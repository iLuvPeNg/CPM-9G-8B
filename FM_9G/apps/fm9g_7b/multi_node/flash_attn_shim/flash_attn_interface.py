import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn


def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    **kwargs,
):
    if causal and window_size == (-1, -1):
        window_size = (-1, 0)
    enable_gqa = q.shape[1] != k.shape[1]
    out = varlen_attn(
        q,
        k,
        v,
        cu_seqlens_q.to(torch.int32),
        cu_seqlens_k.to(torch.int32),
        int(max_seqlen_q),
        int(max_seqlen_k),
        scale=softmax_scale,
        window_size=window_size,
        enable_gqa=enable_gqa,
    )
    if return_attn_probs:
        return out, None, None
    return out


def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    **kwargs,
):
    # q, k, v: (B, S, H, D)
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    enable_gqa = qt.shape[1] != kt.shape[1]
    out = F.scaled_dot_product_attention(
        qt, kt, vt,
        dropout_p=dropout_p if q.requires_grad else 0.0,
        is_causal=causal,
        scale=softmax_scale,
        enable_gqa=enable_gqa,
    ).transpose(1, 2)
    if return_attn_probs:
        return out, None, None
    return out
