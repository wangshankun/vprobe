"""Small SDPA adapter for the two unpadded attention calls in Wan's CLIP encoder."""

import torch.nn.functional as F


def flash_attention(q, k, v, dropout_p=0.0, causal=False, version=None):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=dropout_p,
        is_causal=causal,
    ).transpose(1, 2)
