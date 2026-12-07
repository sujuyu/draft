import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def flash_attn_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr, attn_mask_ptr, qk_scale,
    stride_q_b, stride_q_h, stride_q_s, stride_q_d,
    stride_k_b, stride_k_h, stride_k_s, stride_k_d,
    stride_v_b, stride_v_h, stride_v_s, stride_v_d,
    stride_o_b, stride_o_h, stride_o_s, stride_o_d,
    stride_mask_b, stride_mask_h, stride_mask_sq, stride_mask_sk,
    seq_len_q, seq_len_k,
    d_model: tl.constexpr,
    BLOCK_Q_S: tl.constexpr, TILE_KV_S: tl.constexpr
):
    batch_id, head_id, q_id = tl.program_id(2), tl.program_id(1), tl.program_id(0)
    q_ptr = q_ptr + batch_id * stride_q_b + head_id * stride_q_h
    k_ptr = k_ptr + batch_id * stride_k_b + head_id * stride_k_h
    v_ptr = v_ptr + batch_id * stride_v_b + head_id * stride_v_h
    o_ptr = o_ptr + batch_id * stride_o_b + head_id * stride_o_h
    attn_mask_ptr = attn_mask_ptr + batch_id * stride_mask_b + head_id * stride_mask_h

    offset_d = tl.arange(0, d_model)
    offset_q_s = q_id * BLOCK_Q_S + tl.arange(0, BLOCK_Q_S)
    q_valid = offset_q_s < seq_len_q

    # q 保持输入 dtype, scale 放到 fp32 的 qk 上乘
    q = tl.load(
        q_ptr + offset_q_s[:, None] * stride_q_s + offset_d[None, :] * stride_q_d,
        mask = q_valid[:, None],
        other = 0.0
    )

    m_i = tl.zeros([BLOCK_Q_S, ], dtype = tl.float32) - float('inf')
    l_i = tl.zeros([BLOCK_Q_S, ], dtype = tl.float32)
    acc = tl.zeros([BLOCK_Q_S, d_model], dtype = tl.float32)

    for start_kv_s in tl.range(0, seq_len_k, TILE_KV_S):
        offset_kv_s = start_kv_s + tl.arange(0, TILE_KV_S)
        kv_valid = offset_kv_s < seq_len_k
        # 载入中完成转置
        k = tl.load(
            k_ptr + offset_kv_s[None, :] * stride_k_s + offset_d[:, None] * stride_k_d,
            mask = kv_valid[None, :],
            other = 0.0
        )

        v = tl.load(
            v_ptr + offset_kv_s[:, None] * stride_v_s + offset_d[None, :] * stride_v_d,
            mask = kv_valid[:, None],
            other = 0.0
        )

        # 加性 float mask (0 / -1e4 / -inf), 越界补 0, 越界列下面单独置 -inf
        mask = tl.load(
            attn_mask_ptr + offset_q_s[:, None] * stride_mask_sq + offset_kv_s[None, :] * stride_mask_sk,
            mask = q_valid[:, None] & kv_valid[None, :],
            other = 0.0
        )

        # qk_scale 已折入 log2(e), mask 同样换到 log2 域, 后面用 exp2
        qk = tl.dot(q, k) * qk_scale + mask.to(tl.float32) * 1.4426950408889634
        qk = tl.where(kv_valid[None, :], qk, float('-inf'))

        m_i_new = tl.maximum(m_i, tl.max(qk, axis = 1))
        # 整个 tile 都被 -inf 屏蔽时, 用 0 做基准避免 -inf - (-inf) = NaN
        m_safe = tl.where(m_i_new == float('-inf'), 0.0, m_i_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])

        l_i = l_i * alpha + tl.sum(p, axis = 1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_i_new

    acc = acc / l_i[:, None]
    tl.store(o_ptr + offset_q_s[:, None] * stride_o_s + offset_d[None, :] * stride_o_d,
             acc,
             mask = q_valid[:, None])


def flash_attn(q, k, v, attn_mask, sm_scale=None, BLOCK_Q_S=64, TILE_KV_S=64):
    """q: [B, H, Sq, D], k / v: [B, H, Sk, D], attn_mask: 可广播到 [B, H, Sq, Sk] 的加性 float mask."""
    B, H, seq_len_q, d_model = q.shape
    seq_len_k = k.shape[2]
    if sm_scale is None:
        sm_scale = d_model ** -0.5
    attn_mask = attn_mask.expand(B, H, seq_len_q, seq_len_k)  # 广播维 stride 为 0, 不实际复制
    o = torch.empty_like(q)
    grid = (triton.cdiv(seq_len_q, BLOCK_Q_S), H, B)
    flash_attn_kernel[grid](
        q, k, v, o, attn_mask, sm_scale * LOG2E,
        *q.stride(), *k.stride(), *v.stride(), *o.stride(), *attn_mask.stride(),
        seq_len_q, seq_len_k, d_model, BLOCK_Q_S, TILE_KV_S,
    )
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    B, H, Sq, Sk, D = 2, 4, 200, 300, 64  # 序列长度故意不是 block 整数倍
    left_pad = torch.zeros(B, 1, 1, Sk, device="cuda")
    left_pad[..., :100] = float('-inf')  # 第一个 KV tile 整块 -inf
    masks = {
        "zero": torch.zeros(Sq, Sk, device="cuda"),
        "causal": torch.full((Sq, Sk), float('-inf'), device="cuda").triu(Sk - Sq + 1),
        "left_pad": left_pad,
        "random": torch.randn(B, H, Sq, Sk, device="cuda"),
    }
    for dtype in (torch.float16, torch.bfloat16):
        q = torch.randn(B, H, Sq, D, device="cuda", dtype=dtype)
        k = torch.randn(B, H, Sk, D, device="cuda", dtype=dtype)
        v = torch.randn(B, H, Sk, D, device="cuda", dtype=dtype)
        for name, mask in masks.items():
            mask = mask.to(dtype)
            out = flash_attn(q, k, v, mask)
            ref = torch.nn.functional.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=mask.float())
            err = (out.float() - ref).abs().max().item()
            print(f"{dtype} {name:8s} max_abs_err={err:.2e}")
            torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=0)
    print("ok")
