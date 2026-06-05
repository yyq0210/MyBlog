---
title: 手撕KDA
date: 2026-06-03 23:50:00
tags:
  - LLM
  - KDA
categories: LLM
mathjax: false
---

前置知识：KDA算法公式、triton、cuda、c++

从 **FLA**（flash-linear-attention）仓库的代码入手

仓库链接：[fla-org/flash-linear-attention: 🚀 Efficient implementations for emerging model architectures](https://github.com/fla-org/flash-linear-attention)

# 0 公式回顾

$$
M_{[t]} = \left( I + \operatorname{StrictTril} \left( \operatorname{Diag}(\beta_{[t]}) \left( \Gamma_{[t]}^{1\to C} \odot K_{[t]} \right) \left( \frac{K_{[t]}} {\Gamma_{[t]}^{1\to C}} \right)^{\!\top} \right) \right)^{-1} \operatorname{Diag}(\beta_{[t]})
$$

$$
W_{[t]} = M_{[t]} \left( \Gamma_{[t]}^{1\to C} \odot K_{[t]} \right), \qquad U_{[t]} = M_{[t]}V_{[t]}
$$

$$
S_{[t+1]} = \operatorname{Diag} \!\left( \gamma_{[t]}^{C} \right) S_{[t]} + \left( \Gamma_{[t]}^{1\to C} \odot K_{[t]} \right)^{\!\top} \left( U_{[t]} - W_{[t]}S_{[t]} \right) \in \mathbb{R}^{d_k\times d_v}
$$

$$
O_{[t]} = \left( \Gamma_{[t]}^{1\to C} \odot Q_{[t]} \right) S_{[t]} + \operatorname{Tril} \left( \left( \Gamma_{[t]}^{1\to C} \odot Q_{[t]} \right) \left( \frac{K_{[t]}} {\Gamma_{[t]}^{1\to C}} \right)^{\!\top} \right) \left( U_{[t]} - W_{[t]}S_{[t]} \right) \in \mathbb{R}^{C\times d_v}
$$



# 1 Naive

代码链接：[flash-linear-attention/fla/ops/kda/naive.py at main · fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/kda/naive.py)

```python
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
from einops import rearrange


def naive_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
):
    r"""
    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``. ``HV`` must be divisible by ``H``.
        g (torch.Tensor):
            Per-dimension decay gates (log-space) of shape ``[B, T, HV, K]``.
        beta (torch.Tensor):
            Beta scalars of shape ``[B, T, HV]``.
        scale (Optional[float]):
            Scale factor. Defaults to ``1 / sqrt(K)``.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape ``[B, HV, K, V]``.
        output_final_state (bool):
            Whether to return the final state.
        chunk_size (int):
            Chunk size for the chunked computation. Default: 64.

    Returns:
        A tuple ``(o, S)`` where ``o`` has shape ``[B, T, HV, V]`` and
        ``S`` has shape ``[B, HV, K, V]`` if ``output_final_state`` else ``None``.
    """
    dtype = v.dtype
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    G = HV // H
    BT = chunk_size
    NT = T // BT
    if scale is None:
        scale = K ** -0.5
    assert T % BT == 0

    # Rearrange into chunks: [B, head, NT, BT, ...]
    q, k = [rearrange(x, 'b (n c) h ... -> b h n c ...', c=BT).to(torch.float) for x in [q, k]]
    v, g, beta = [rearrange(x, 'b (n c) h ... -> b h n c ...', c=BT).to(torch.float) for x in [v, g, beta]]
    # Expand q/k to value head dim for GVA: [B, H, ...] -> [B, HV, ...]
    q = q.repeat_interleave(G, dim=1) * scale  # [B, HV, NT, BT, K]
    k = k.repeat_interleave(G, dim=1)          # [B, HV, NT, BT, K]
    g = g.cumsum(-2)

    # note that diagonal is masked.
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=0)

    # Akk uses k (expanded to HV) and g (per value head)
    A = torch.zeros(*g.shape[:-1], BT, dtype=torch.float, device=q.device)
    for i in range(BT):
        k_i = k[..., i, :]
        g_i = g[..., i:i+1, :]
        A[..., i] = torch.einsum('... c d, ... d -> ... c', k * (g - g_i).exp(), k_i)
    A = A * beta[..., None]

    A = -A.masked_fill(mask, 0)
    for i in range(1, BT):
        A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :, :i].clone()).sum(-2)
    A = (A + torch.eye(BT, dtype=torch.float, device=q.device)) * beta[..., None, :]

    w = A @ (g.exp() * k)
    u = A @ v

    S = k.new_zeros(B, HV, K, V).to(q)
    if initial_state is not None:
        S += initial_state
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(0, NT):
        # [B, HV, BT, ...]
        q_i = q[:, :, i]      # [B, HV, BT, K]
        k_i = k[:, :, i]      # [B, HV, BT, K]
        u_i = u[:, :, i]        # [B, HV, BT, V]
        g_i = g[:, :, i]        # [B, HV, BT, K]
        w_i = w[:, :, i]        # [B, HV, BT, K]
        # Aqk: per value head (q from qk head, g from value head, k from qk head)
        Aqk = torch.zeros(B, HV, BT, BT, dtype=torch.float, device=q.device)
        for j in range(BT):
            k_j = k[:, :, i, j]
            g_j = g[:, :, i, j:j+1, :]
            Aqk[..., j] = torch.einsum('... c d, ... d -> ... c', q_i * (g_i - g_j).exp(), k_j)
        Aqk = Aqk.masked_fill(mask, 0)
        v_i = u_i - w_i @ S
        o[:, :, i] = (q_i * g_i.exp()) @ S + Aqk @ v_i
        S = S * rearrange(g_i[:, :, -1].exp(), 'b h k -> b h k 1')
        S += rearrange((g_i[:, :, -1:] - g_i).exp() * k_i, 'b h c k -> b h k c') @ v_i
    if not output_final_state:
        S = None
    return rearrange(o, 'b h n c d -> b (n c) h d').to(dtype), S
```

1.1 pytorch 充满着向量化的计算，将其翻译成C++，代码如下

```c++
/**
 * Pure C++ implementation of naive_chunk_kda
 *
 * Key-Delta-Attention (KDA) chunked forward pass.
 * This is a reference implementation matching the Python naive_chunk_kda function.
 *
 * Uses h (per-chunk hidden state) instead of S (single final state) for clarity.
 * h[n] stores the hidden state BEFORE processing chunk n, matching FLA's convention.
 *
 * Data layout (all row-major):
 *   q:     [B][T][H][K]
 *   k:     [B][T][H][K]
 *   v:     [B][T][HV][V]
 *   g:     [B][T][HV][K]
 *   beta:  [B][T][HV]
 *   o:     [B][T][HV][V]
 *   h:     [B][HV][NT][K][V]   (hidden state per chunk)
 *   h0:    [B][HV][K][V]       (initial state)
 *   ht:    [B][HV][K][V]       (final state)
 */

#include <vector>
#include <cmath>
#include <cassert>
#include <algorithm>
#include <iostream>

// ============================================================================
// Tensor helper: a simple row-major multidimensional array
// ============================================================================
template <typename T>
struct Tensor {
    std::vector<int> shape;
    std::vector<T> data;

    Tensor() = default;

    // Create an uninitialized tensor with given shape
    Tensor(std::vector<int> shape_) : shape(std::move(shape_)) {
        int total = 1;
        for (int s : shape) total *= s;
        data.resize(total, T(0));
    }

    // Create a tensor filled with a value
    Tensor(std::vector<int> shape_, T val) : shape(std::move(shape_)) {
        int total = 1;
        for (int s : shape) total *= s;
        data.resize(total, val);
    }

    int size() const {
        int total = 1;
        for (int s : shape) total *= s;
        return total;
    }

    // Compute flat index from multi-dim indices
    template <typename... Idx>
    int index(Idx... idxs) const {
        std::vector<int> v = {idxs...};
        int flat = 0;
        int stride = 1;
        for (int d = (int)shape.size() - 1; d >= 0; --d) {
            flat += v[d] * stride;
            stride *= shape[d];
        }
        return flat;
    }

    template <typename... Idx>
    T& operator()(Idx... idxs) { return data[index(idxs...)]; }

    template <typename... Idx>
    const T& operator()(Idx... idxs) const { return data[index(idxs...)]; }
};

// ============================================================================
// Helper: compute exp2(x) = 2^x
// ============================================================================
static inline float exp2f_fast(float x) {
    return exp2f(x);  // or powf(2.0f, x)
}

// ============================================================================
// naive_chunk_kda in pure C++
// ============================================================================
struct ChunkKdaResult {
    Tensor<float> o;      // [B][T][HV][V]
    Tensor<float> h;      // [B][HV][NT][K][V]  (hidden state per chunk)
    Tensor<float> ht;     // [B][HV][K][V]      (final state) or empty
};

ChunkKdaResult naive_chunk_kda(
    const Tensor<float>& q,      // [B][T][H][K]
    const Tensor<float>& k,      // [B][T][H][K]
    const Tensor<float>& v,      // [B][T][HV][V]
    const Tensor<float>& g,      // [B][T][HV][K]
    const Tensor<float>& beta,   // [B][T][HV]
    float scale,
    const Tensor<float>* h0,     // nullable, [B][HV][K][V]  (initial state)
    bool output_final_state,
    int chunk_size
) {
    int B  = q.shape[0];
    int T  = q.shape[1];
    int H  = q.shape[2];
    int K  = q.shape[3];
    int HV = v.shape[2];
    int V  = v.shape[3];
    int G  = HV / H;
    int BT = chunk_size;
    int NT = T / BT;

    assert(T % BT == 0);
    assert(HV % H == 0);

    // -----------------------------------------------------------------------
    // Step 0: Expand q, k from H heads to HV heads (GQA repeat)
    //         Rearrange from [B][T][H][K] -> [B][HV][NT][BT][K]
    //         q is also scaled by `scale`
    // -----------------------------------------------------------------------

    // qe: [B][HV][NT][BT][K]  (expanded q with scale)
    // ke: [B][HV][NT][BT][K]  (expanded k)
    // ve: [B][HV][NT][BT][V]  (rearranged v)
    // ge: [B][HV][NT][BT][K]  (rearranged g, will be cumsum'd)
    // be: [B][HV][NT][BT]     (rearranged beta)
    Tensor<float> qe({B, HV, NT, BT, K}, 0.0f);
    Tensor<float> ke({B, HV, NT, BT, K}, 0.0f);
    Tensor<float> ve({B, HV, NT, BT, V}, 0.0f);
    Tensor<float> ge({B, HV, NT, BT, K}, 0.0f);
    Tensor<float> be({B, HV, NT, BT},    0.0f);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            int n = t / BT;       // chunk index
            int c = t % BT;       // position within chunk
            for (int hv = 0; hv < HV; hv++) {
                int h = hv / G;   // corresponding q/k head
                for (int kk = 0; kk < K; kk++) {
                    qe(b, hv, n, c, kk) = q(b, t, h, kk) * scale;
                    ke(b, hv, n, c, kk) = k(b, t, h, kk);
                }
                for (int vv = 0; vv < V; vv++) {
                    ve(b, hv, n, c, vv) = v(b, t, hv, vv);
                }
                for (int kk = 0; kk < K; kk++) {
                    ge(b, hv, n, c, kk) = g(b, t, hv, kk);
                }
                be(b, hv, n, c) = beta(b, t, hv);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 1: Compute g cumsum along the BT dimension (within each chunk)
    //         ge(b, hv, n, c, k) = sum_{j=0}^{c} g(b, hv, n, j, k)
    // -----------------------------------------------------------------------
    for (int b = 0; b < B; b++) {
        for (int hv = 0; hv < HV; hv++) {
            for (int n = 0; n < NT; n++) {
                for (int kk = 0; kk < K; kk++) {
                    float cumsum = 0.0f;
                    for (int c = 0; c < BT; c++) {
                        cumsum += ge(b, hv, n, c, kk);
                        ge(b, hv, n, c, kk) = cumsum;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 2: Compute Akk matrix (strictly lower triangular, then solve)
    //
    // Akk[i][j] = beta[i] * sum_k ( k[i][k] * 2^{g[i][k]-g[j][k]} * k[j][k] )
    // for i > j
    //
    // Then: A = -(I - M) where M = Akk (strict lower tri)
    //       Forward substitution: A becomes (I-M)^{-1}
    //       Then multiply by beta column-wise
    // -----------------------------------------------------------------------

    // Akk: [B][HV][NT][BT][BT]
    Tensor<float> Akk({B, HV, NT, BT, BT}, 0.0f);

    for (int b = 0; b < B; b++) {
        for (int hv = 0; hv < HV; hv++) {
            for (int n = 0; n < NT; n++) {
                // Compute raw Akk
                for (int i = 0; i < BT; i++) {
                    for (int j = 0; j < BT; j++) {
                        float val = 0.0f;
                        for (int kk = 0; kk < K; kk++) {
                            // k[i] * 2^{g[i]-g[j]} * k[j]
                            float decay = exp2f_fast(ge(b, hv, n, i, kk) - ge(b, hv, n, j, kk));
                            val += ke(b, hv, n, i, kk) * decay * ke(b, hv, n, j, kk);
                        }
                        // Upper triangular (i < j) is zero, diagonal (i==j) is also zero
                        if (i > j) {
                            Akk(b, hv, n, i, j) = -val * be(b, hv, n, i);
                        }
                        // i <= j: stays 0
                    }
                }

                // Forward substitution: A becomes (I - M)^{-1}
                // for i in range(1, BT):
                //     A[i, :i] += (A[i, :, None] * A[:, :i]).sum(dim=-2)
                for (int i = 1; i < BT; i++) {
                    for (int j = 0; j < i; j++) {
                        float sum = 0.0f;
                        for (int m = 0; m < i; m++) {
                            sum += Akk(b, hv, n, i, m) * Akk(b, hv, n, m, j);
                        }
                        Akk(b, hv, n, i, j) += sum;
                    }
                }

                // Add identity and multiply by beta (column-wise)
                for (int i = 0; i < BT; i++) {
                    for (int j = 0; j < BT; j++) {
                        if (i == j) {
                            Akk(b, hv, n, i, j) += 1.0f;
                        }
                        Akk(b, hv, n, i, j) *= be(b, hv, n, j);
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 3: Compute w and u from Akk
    //   w = Akk @ (2^g * k)    -- delta rule weight
    //   u = Akk @ v             -- WY corrected value
    // -----------------------------------------------------------------------

    // w: [B][HV][NT][BT][K]
    // u: [B][HV][NT][BT][V]
    Tensor<float> w({B, HV, NT, BT, K}, 0.0f);
    Tensor<float> u({B, HV, NT, BT, V}, 0.0f);

    for (int b = 0; b < B; b++) {
        for (int hv = 0; hv < HV; hv++) {
            for (int n = 0; n < NT; n++) {
                // w = Akk @ (exp2(g) * k)
                for (int i = 0; i < BT; i++) {
                    for (int kk = 0; kk < K; kk++) {
                        float val = 0.0f;
                        for (int j = 0; j < BT; j++) {
                            float k_gated = ke(b, hv, n, j, kk) * exp2f_fast(ge(b, hv, n, j, kk));
                            val += Akk(b, hv, n, i, j) * k_gated;
                        }
                        w(b, hv, n, i, kk) = val;
                    }
                }

                // u = Akk @ v
                for (int i = 0; i < BT; i++) {
                    for (int vv = 0; vv < V; vv++) {
                        float val = 0.0f;
                        for (int j = 0; j < BT; j++) {
                            val += Akk(b, hv, n, i, j) * ve(b, hv, n, j, vv);
                        }
                        u(b, hv, n, i, vv) = val;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step 4: Inter-chunk recurrence + output computation
    //
    // h[n] is the hidden state BEFORE processing chunk n.
    //   h[0] = h0 (initial state) or zeros
    //   h[n+1] = h[n] * 2^{g_last[n]} + kg[n]^T @ v_new[n]
    //
    // For each chunk n:
    //   1. Compute Aqk (Q-Key attention, lower triangular incl. diagonal)
    //   2. v_new = u - w @ h[n]    (Delta Rule: subtract key-state interaction)
    //   3. o_inter = (q * 2^g) @ h[n]
    //   4. o_intra = Aqk @ v_new
    //   5. o = o_inter + o_intra
    //   6. Compute h[n+1] from h[n] and chunk n's data
    // -----------------------------------------------------------------------

    // h: [B][HV][NT][K][V]  — per-chunk hidden state
    // h[n] = state at the BEGINNING of chunk n
    Tensor<float> h({B, HV, NT, K, V}, 0.0f);

    // Initialize h[0] from h0 (initial state)
    if (h0 != nullptr) {
        for (int b = 0; b < B; b++) {
            for (int hv = 0; hv < HV; hv++) {
                for (int kk = 0; kk < K; kk++) {
                    for (int vv = 0; vv < V; vv++) {
                        h(b, hv, 0, kk, vv) = (*h0)(b, hv, kk, vv);
                    }
                }
            }
        }
    }

    // o: [B][HV][NT][BT][V]
    Tensor<float> o({B, HV, NT, BT, V}, 0.0f);

    for (int n = 0; n < NT; n++) {
        for (int b = 0; b < B; b++) {
            for (int hv = 0; hv < HV; hv++) {

                // ---- Step 4a: Compute Aqk for this chunk ----
                // Aqk[i][j] = sum_k ( q[i][k] * 2^{g[i][k]-g[j][k]} * k[j][k] )
                // for i >= j (lower triangular including diagonal)
                std::vector<float> Aqk_vec(BT * BT, 0.0f);

                for (int i = 0; i < BT; i++) {
                    for (int j = 0; j <= i; j++) {  // only compute lower tri
                        float val = 0.0f;
                        for (int kk = 0; kk < K; kk++) {
                            float decay = exp2f_fast(ge(b, hv, n, i, kk) - ge(b, hv, n, j, kk));
                            val += qe(b, hv, n, i, kk) * decay * ke(b, hv, n, j, kk);
                        }
                        Aqk_vec[i * BT + j] = val;
                    }
                }

                // ---- Step 4b: Compute v_new = u - w @ h[n] ----
                // v_new[i][v] = u[i][v] - sum_k w[i][k] * h[n][k][v]
                std::vector<float> v_new(BT * V, 0.0f);

                for (int i = 0; i < BT; i++) {
                    for (int vv = 0; vv < V; vv++) {
                        float wh = 0.0f;
                        for (int kk = 0; kk < K; kk++) {
                            wh += w(b, hv, n, i, kk) * h(b, hv, n, kk, vv);
                        }
                        v_new[i * V + vv] = u(b, hv, n, i, vv) - wh;
                    }
                }

                // ---- Step 4c: Compute output ----
                // o = (q * 2^g) @ h[n] + Aqk @ v_new

                for (int i = 0; i < BT; i++) {
                    for (int vv = 0; vv < V; vv++) {
                        // inter-chunk: o_inter = (q * 2^g) @ h[n]
                        float o_inter = 0.0f;
                        for (int kk = 0; kk < K; kk++) {
                            float q_gated = qe(b, hv, n, i, kk) * exp2f_fast(ge(b, hv, n, i, kk));
                            o_inter += q_gated * h(b, hv, n, kk, vv);
                        }

                        // intra-chunk: o_intra = Aqk @ v_new
                        float o_intra = 0.0f;
                        for (int j = 0; j <= i; j++) {
                            o_intra += Aqk_vec[i * BT + j] * v_new[j * V + vv];
                        }

                        o(b, hv, n, i, vv) = o_inter + o_intra;
                    }
                }

                // ---- Step 4d: Compute h[n+1] from h[n] ----
                // h[n+1] = h[n] * 2^{g_last} + kg^T @ v_new
                // where kg[c][k] = k[c][k] * 2^{g_last[k] - g[c][k]}
                // and g_last = ge[..., BT-1, :]  (last token's cumulated gate in chunk)

                if (n + 1 < NT) {
                    for (int kk = 0; kk < K; kk++) {
                        float g_last_k = ge(b, hv, n, BT - 1, kk);
                        float decay = exp2f_fast(g_last_k);
                        for (int vv = 0; vv < V; vv++) {
                            // h[n+1][k][v] = h[n][k][v] * 2^{g_last[k]} + sum_c kg[c][k] * v_new[c][v]
                            float kg_dot_vnew = 0.0f;
                            for (int c = 0; c < BT; c++) {
                                float kg = ke(b, hv, n, c, kk) * exp2f_fast(g_last_k - ge(b, hv, n, c, kk));
                                kg_dot_vnew += kg * v_new[c * V + vv];
                            }
                            h(b, hv, n + 1, kk, vv) = h(b, hv, n, kk, vv) * decay + kg_dot_vnew;
                        }
                    }
                }

            } // hv
        } // b
    } // n (chunk)

    // -----------------------------------------------------------------------
    // Step 5: Rearrange output from [B][HV][NT][BT][V] -> [B][T][HV][V]
    // -----------------------------------------------------------------------
    Tensor<float> o_out({B, T, HV, V}, 0.0f);
    for (int b = 0; b < B; b++) {
        for (int n = 0; n < NT; n++) {
            for (int c = 0; c < BT; c++) {
                int t = n * BT + c;
                for (int hv = 0; hv < HV; hv++) {
                    for (int vv = 0; vv < V; vv++) {
                        o_out(b, t, hv, vv) = o(b, hv, n, c, vv);
                    }
                }
            }
        }
    }

    ChunkKdaResult result;
    result.o = std::move(o_out);
    result.h = std::move(h);

    // Compute final state ht = h[NT-1] after applying last chunk's gate + kg update
    // In the loop above, h[NT] is not stored (n+1 < NT check), so we compute ht separately
    if (output_final_state) {
        result.ht = Tensor<float>({B, HV, K, V}, 0.0f);
        int n_last = NT - 1;
        for (int b = 0; b < B; b++) {
            for (int hv = 0; hv < HV; hv++) {
                // We need to recompute the v_new for the last chunk
                // and then compute ht = h[n_last] * 2^{g_last} + kg^T @ v_new
                std::vector<float> v_new_last(BT * V, 0.0f);
                for (int i = 0; i < BT; i++) {
                    for (int vv = 0; vv < V; vv++) {
                        float wh = 0.0f;
                        for (int kk = 0; kk < K; kk++) {
                            wh += w(b, hv, n_last, i, kk) * h(b, hv, n_last, kk, vv);
                        }
                        v_new_last[i * V + vv] = u(b, hv, n_last, i, vv) - wh;
                    }
                }
                for (int kk = 0; kk < K; kk++) {
                    float g_last_k = ge(b, hv, n_last, BT - 1, kk);
                    float decay = exp2f_fast(g_last_k);
                    for (int vv = 0; vv < V; vv++) {
                        float kg_dot_vnew = 0.0f;
                        for (int c = 0; c < BT; c++) {
                            float kg = ke(b, hv, n_last, c, kk) * exp2f_fast(g_last_k - ge(b, hv, n_last, c, kk));
                            kg_dot_vnew += kg * v_new_last[c * V + vv];
                        }
                        result.ht(b, hv, kk, vv) = h(b, hv, n_last, kk, vv) * decay + kg_dot_vnew;
                    }
                }
            }
        }
    }

    return result;
}


// ============================================================================
// Test / example usage
// ============================================================================
#ifdef NAIVE_CHUNK_KDA_MAIN

#include <random>
#include <cstdio>

int main() {
    // Small test case
    int B = 2, T = 64, H = 4, HV = 8, K = 16, V = 32;
    int BT = 16;  // chunk_size
    float scale = 1.0f / sqrtf((float)K);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Create random inputs
    Tensor<float> q({B, T, H, K});
    Tensor<float> k({B, T, H, K});
    Tensor<float> v({B, T, HV, V});
    Tensor<float> g({B, T, HV, K});
    Tensor<float> beta({B, T, HV});

    for (auto& x : q.data) x = dist(rng) * 0.1f;
    for (auto& x : k.data) x = dist(rng) * 0.1f;
    for (auto& x : v.data) x = dist(rng) * 0.1f;
    // g should be negative (decay), typically from sigmoid/log
    for (auto& x : g.data) x = -fabs(dist(rng)) * 0.5f;
    // beta should be in (0, 1)
    for (auto& x : beta.data) x = 0.5f + 0.5f * tanhf(dist(rng));

    auto result = naive_chunk_kda(q, k, v, g, beta, scale,
                                  nullptr /* h0 */,
                                  true /* output_final_state */,
                                  BT);

    printf("Output shape: [%d, %d, %d, %d]\n",
           result.o.shape[0], result.o.shape[1],
           result.o.shape[2], result.o.shape[3]);
    printf("Hidden state shape: [%d, %d, %d, %d, %d]\n",
           result.h.shape[0], result.h.shape[1],
           result.h.shape[2], result.h.shape[3],
           result.h.shape[4]);
    printf("Final state shape:  [%d, %d, %d, %d]\n",
           result.ht.shape[0], result.ht.shape[1],
           result.ht.shape[2], result.ht.shape[3]);

    // Print a few output values for sanity check
    printf("o[0][0][0][0..3] = %.6f %.6f %.6f %.6f\n",
           result.o(0, 0, 0, 0), result.o(0, 0, 0, 1),
           result.o(0, 0, 0, 2), result.o(0, 0, 0, 3));
    printf("o[0][63][7][0..3] = %.6f %.6f %.6f %.6f\n",
           result.o(0, 63, 7, 0), result.o(0, 63, 7, 1),
           result.o(0, 63, 7, 2), result.o(0, 63, 7, 3));

    printf("Done.\n");
    return 0;
}

#endif // NAIVE_CHUNK_KDA_MAIN
```

**下面开始手撕 KDA**

# 2 baseline

先给出一套 c++ 版本 和 cuda 版本的 baseline

## 2.1 c++ 版本

```c++
// KDA chunk reference implementation (CPU, fp32).
//
// Forward + backward port of the KDA chunk algorithm, structurally faithful to
// the Triton `chunk_kda` pipeline but written as plain nested loops for clarity.
// Algorithmic template: fla/ops/kda/naive.py::naive_chunk_kda (+ gate / l2norm /
// beta-sigmoid pre-stages). Assumes HV == H and fixed sequence length.
//
// All math is done in fp32. Natural exp is used instead of the exp2/RCP_LN2
// folding of the Triton path (mathematically equivalent).

#include <torch/extension.h>

#include <cmath>
#include <vector>

namespace {

inline float softplusf(float x) {
  // numerically stable log(1+exp(x))
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

constexpr float L2_EPS = 1e-6f;

// Per (batch, head) workspace holding every intermediate the backward pass
// needs. Recomputed by running the forward; backward then sweeps in reverse.
struct Workspace {
  int T, K, V, BT, NT;
  // pre-stage (per token)
  std::vector<float> qn, kn;     // [T,K] l2-normed q,k
  std::vector<float> rq, rk;     // [T]   l2norm rstd
  std::vector<float> beta_s;     // [T]   sigmoid(beta_raw)
  std::vector<float> ga;         // [T,K] gate activation (pre-cumsum)
  std::vector<float> gc;         // [T,K] cumsum(ga) within chunk
  std::vector<float> qs;         // [T,K] qn * scale
  std::vector<float> vv;         // [T,V] copy of v
  // chunk-level
  std::vector<float> X;          // [NT,BT,BT] (I-Araw)^{-1}
  std::vector<float> Afull;      // [NT,BT,BT]
  std::vector<float> Aqk;        // [NT,BT,BT]
  std::vector<float> w;          // [T,K]
  std::vector<float> u;          // [T,V]
  std::vector<float> vcorr;      // [T,V]
  std::vector<float> Sentry;     // [NT+1, K, V]  state at entry of each chunk
};

// Forward for a single (b,h). Pointers already offset to this head's data.
// q_raw,k_raw,g_raw,beta_raw are the *raw* inputs for this head.
void forward_bh(
    const float* q_raw, const float* k_raw, const float* v_in,
    const float* g_raw, const float* beta_raw,
    float A_log_h, const float* dt_bias_h,
    const float* h0,  // [K,V]
    float scale, int T, int K, int V, int BT,
    float* o_out,       // [T,V]
    float* fs_out,      // [K,V]
    Workspace* ws) {
  const int NT = T / BT;
  const float aexp = std::exp(A_log_h);

  ws->T = T; ws->K = K; ws->V = V; ws->BT = BT; ws->NT = NT;
  ws->qn.assign(T * K, 0.f); ws->kn.assign(T * K, 0.f);
  ws->rq.assign(T, 0.f); ws->rk.assign(T, 0.f);
  ws->beta_s.assign(T, 0.f);
  ws->ga.assign(T * K, 0.f); ws->gc.assign(T * K, 0.f);
  ws->qs.assign(T * K, 0.f); ws->vv.assign(T * V, 0.f);
  ws->X.assign(NT * BT * BT, 0.f); ws->Afull.assign(NT * BT * BT, 0.f);
  ws->Aqk.assign(NT * BT * BT, 0.f);
  ws->w.assign(T * K, 0.f); ws->u.assign(T * V, 0.f);
  ws->vcorr.assign(T * V, 0.f);
  ws->Sentry.assign((NT + 1) * K * V, 0.f);

  // ---- pre-stage: l2norm, beta sigmoid, gate activation ----
  for (int t = 0; t < T; ++t) {
    float sq = 0.f, sk = 0.f;
    for (int d = 0; d < K; ++d) { float a = q_raw[t * K + d]; sq += a * a; }
    for (int d = 0; d < K; ++d) { float a = k_raw[t * K + d]; sk += a * a; }
    float rq = 1.0f / std::sqrt(sq + L2_EPS);
    float rk = 1.0f / std::sqrt(sk + L2_EPS);
    ws->rq[t] = rq; ws->rk[t] = rk;
    for (int d = 0; d < K; ++d) {
      float qn = q_raw[t * K + d] * rq;
      float kn = k_raw[t * K + d] * rk;
      ws->qn[t * K + d] = qn;
      ws->kn[t * K + d] = kn;
      ws->qs[t * K + d] = qn * scale;
      float x = g_raw[t * K + d] + dt_bias_h[d];
      ws->ga[t * K + d] = -aexp * softplusf(x);
    }
    ws->beta_s[t] = sigmoidf(beta_raw[t]);
    for (int vd = 0; vd < V; ++vd) ws->vv[t * V + vd] = v_in[t * V + vd];
  }
  // cumsum of ga within each chunk -> gc
  for (int n = 0; n < NT; ++n) {
    for (int d = 0; d < K; ++d) {
      float acc = 0.f;
      for (int c = 0; c < BT; ++c) {
        int t = n * BT + c;
        acc += ws->ga[t * K + d];
        ws->gc[t * K + d] = acc;
      }
    }
  }

  // ---- per-chunk WY / UT transform ----
  for (int n = 0; n < NT; ++n) {
    float* X = &ws->X[n * BT * BT];
    float* Af = &ws->Afull[n * BT * BT];
    const int base = n * BT;
    // Araw (strict lower) stored directly into X as starting matrix; X holds
    // the running inverse during forward substitution.
    for (int c = 0; c < BT; ++c) {
      for (int i = 0; i < BT; ++i) X[c * BT + i] = 0.f;
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float inner = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = std::exp(ws->gc[tc * K + d] - ws->gc[ti * K + d]);
          inner += ws->kn[tc * K + d] * f * ws->kn[ti * K + d];
        }
        X[c * BT + i] = -ws->beta_s[tc] * inner;  // Araw
      }
    }
    // forward substitution: X becomes (I - Araw)^{-1} strict-lower part.
    for (int c = 1; c < BT; ++c) {
      for (int j = 0; j < c; ++j) {
        float acc = X[c * BT + j];  // Araw[c,j]
        for (int m = j + 1; m < c; ++m) acc += X[c * BT + m] * X[m * BT + j];
        X[c * BT + j] = acc;
      }
    }
    // Afull[c,i] = (X[c,i] + delta) * beta_s[i]
    for (int c = 0; c < BT; ++c) {
      for (int i = 0; i < BT; ++i) {
        float xci = X[c * BT + i] + (c == i ? 1.0f : 0.0f);
        Af[c * BT + i] = xci * ws->beta_s[base + i];
      }
    }
    // w = Afull @ (exp(gc) * kn) ; u = Afull @ v
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float acc = 0.f;
        for (int i = 0; i < BT; ++i) {
          int ti = base + i;
          float kg = std::exp(ws->gc[ti * K + d]) * ws->kn[ti * K + d];
          acc += Af[c * BT + i] * kg;
        }
        ws->w[tc * K + d] = acc;
      }
      for (int vd = 0; vd < V; ++vd) {
        float acc = 0.f;
        for (int i = 0; i < BT; ++i)
          acc += Af[c * BT + i] * ws->vv[(base + i) * V + vd];
        ws->u[tc * V + vd] = acc;
      }
    }
  }

  // ---- inter-chunk state recurrence + output ----
  std::vector<float> S(K * V, 0.f);
  for (int i = 0; i < K * V; ++i) S[i] = h0 ? h0[i] : 0.f;
  for (int kv = 0; kv < K * V; ++kv) ws->Sentry[0 * K * V + kv] = S[kv];

  for (int n = 0; n < NT; ++n) {
    const int base = n * BT;
    float* Aqk = &ws->Aqk[n * BT * BT];
    // Aqk[c,j] for c>=j
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float acc = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = std::exp(ws->gc[tc * K + d] - ws->gc[tj * K + d]);
          acc += ws->qs[tc * K + d] * f * ws->kn[tj * K + d];
        }
        Aqk[c * BT + j] = acc;
      }
    }
    // vcorr = u - w @ S
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float acc = ws->u[tc * V + vd];
        for (int d = 0; d < K; ++d) acc -= ws->w[tc * K + d] * S[d * V + vd];
        ws->vcorr[tc * V + vd] = acc;
      }
    }
    // o = (qs*exp(gc)) @ S + Aqk @ vcorr
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float acc = 0.f;
        for (int d = 0; d < K; ++d)
          acc += ws->qs[tc * K + d] * std::exp(ws->gc[tc * K + d]) * S[d * V + vd];
        for (int j = 0; j <= c; ++j)
          acc += Aqk[c * BT + j] * ws->vcorr[(base + j) * V + vd];
        o_out[tc * V + vd] = acc;
      }
    }
    // S update
    const int tlast = base + BT - 1;
    std::vector<float> Snew(K * V, 0.f);
    for (int d = 0; d < K; ++d) {
      float glast = ws->gc[tlast * K + d];
      float EL = std::exp(glast);
      for (int vd = 0; vd < V; ++vd) {
        float acc = S[d * V + vd] * EL;
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = std::exp(glast - ws->gc[tc * K + d]) * ws->kn[tc * K + d];
          acc += P * ws->vcorr[tc * V + vd];
        }
        Snew[d * V + vd] = acc;
      }
    }
    S.swap(Snew);
    for (int kv = 0; kv < K * V; ++kv) ws->Sentry[(n + 1) * K * V + kv] = S[kv];
  }
  for (int kv = 0; kv < K * V; ++kv) fs_out[kv] = S[kv];
}

// Backward for a single (b,h). Accumulates grads into the d* output buffers
// (which are head-local). dA_log_h / ddt_bias_h are accumulated.
void backward_bh(
    const float* q_raw, const float* k_raw,
    float A_log_h, const float* dt_bias_h,
    const float* h0, float scale, int T, int K, int V, int BT,
    const float* do_in,   // [T,V]
    const float* dht,     // [K,V] grad wrt final state
    const Workspace* ws,
    float* dq_raw, float* dk_raw, float* dv_out, float* dg_raw,
    float* dbeta_raw, float* dA_log_h, float* ddt_bias_h, float* dh0_out) {
  const int NT = T / BT;
  const float aexp = std::exp(A_log_h);

  // head-local accumulators
  std::vector<float> dgc(T * K, 0.f), dqs(T * K, 0.f), dkn(T * K, 0.f);
  std::vector<float> dqn(T * K, 0.f), dbeta_s(T, 0.f), dga(T * K, 0.f);
  std::vector<float> dv(T * V, 0.f);

  // dS flowing backward, init from dht (grad of final state)
  std::vector<float> dS(K * V, 0.f);
  for (int i = 0; i < K * V; ++i) dS[i] = dht ? dht[i] : 0.f;

  for (int n = NT - 1; n >= 0; --n) {
    const int base = n * BT;
    const float* Aqk = &ws->Aqk[n * BT * BT];
    const float* Af = &ws->Afull[n * BT * BT];
    const float* X = &ws->X[n * BT * BT];
    const float* S = &ws->Sentry[n * K * V];  // S_entry of chunk n
    const int tlast = base + BT - 1;

    std::vector<float> dvcorr(BT * V, 0.f);
    std::vector<float> dAqk(BT * BT, 0.f);
    std::vector<float> dQE(BT * K, 0.f);      // grad wrt (qs*exp(gc))
    std::vector<float> dP(BT * K, 0.f);       // grad wrt P[c,d]
    std::vector<float> dEL(K, 0.f);           // grad wrt EL[d]
    std::vector<float> dS_entry(K * V, 0.f);

    // ---- adjoint of S update (R3): S_new = S*EL + sum_c P[c]⊗vcorr[c] ----
    // incoming dS is grad wrt S_new
    for (int d = 0; d < K; ++d) {
      for (int vd = 0; vd < V; ++vd) {
        float g = dS[d * V + vd];
        float EL = std::exp(ws->gc[tlast * K + d]);
        dS_entry[d * V + vd] += g * EL;
        dEL[d] += g * S[d * V + vd];
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = std::exp(ws->gc[tlast * K + d] - ws->gc[tc * K + d]) * ws->kn[tc * K + d];
          dvcorr[c * V + vd] += P * g;
          dP[c * K + d] += g * ws->vcorr[tc * V + vd];
        }
      }
    }
    // ---- adjoint of output (R2): o = (qs*E)@S + Aqk@vcorr ----
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float god = do_in[tc * V + vd];
        for (int d = 0; d < K; ++d) {
          dQE[c * K + d] += god * S[d * V + vd];
          dS_entry[d * V + vd] += ws->qs[tc * K + d] * std::exp(ws->gc[tc * K + d]) * god;
        }
        for (int j = 0; j <= c; ++j) {
          dAqk[c * BT + j] += god * ws->vcorr[(base + j) * V + vd];
          dvcorr[j * V + vd] += Aqk[c * BT + j] * god;
        }
      }
    }
    // ---- adjoint of vcorr (R1): vcorr = u - w@S ----
    std::vector<float> du(BT * V, 0.f), dw(BT * K, 0.f);
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float g = dvcorr[c * V + vd];
        du[c * V + vd] += g;
        for (int d = 0; d < K; ++d) {
          dw[c * K + d] += -g * S[d * V + vd];
          dS_entry[d * V + vd] += -ws->w[tc * K + d] * g;
        }
      }
    }
    // ---- adjoint of P[c,d] = exp(glast-gc[c,d])*kn[c,d] ----
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float factor = std::exp(ws->gc[tlast * K + d] - ws->gc[tc * K + d]);
        float P = factor * ws->kn[tc * K + d];
        float g = dP[c * K + d];
        dkn[tc * K + d] += g * factor;
        dgc[tlast * K + d] += g * P;
        dgc[tc * K + d] += -g * P;
      }
    }
    // ---- adjoint of EL[d] = exp(gc[tlast,d]) ----
    for (int d = 0; d < K; ++d)
      dgc[tlast * K + d] += dEL[d] * std::exp(ws->gc[tlast * K + d]);

    // ---- adjoint of Aqk[c,j] = sum_d qs[c,d]*exp(gc[c]-gc[j])*kn[j,d] ----
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float g = dAqk[c * BT + j];
        if (g == 0.f) continue;
        for (int d = 0; d < K; ++d) {
          float f = std::exp(ws->gc[tc * K + d] - ws->gc[tj * K + d]);
          float term = ws->qs[tc * K + d] * f * ws->kn[tj * K + d];
          dqs[tc * K + d] += g * f * ws->kn[tj * K + d];
          dkn[tj * K + d] += g * ws->qs[tc * K + d] * f;
          dgc[tc * K + d] += g * term;
          dgc[tj * K + d] += -g * term;
        }
      }
    }
    // ---- adjoint of dQE: (qs*E) ----
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float E = std::exp(ws->gc[tc * K + d]);
        float g = dQE[c * K + d];
        dqs[tc * K + d] += g * E;
        dgc[tc * K + d] += g * ws->qs[tc * K + d] * E;
      }
    }

    // ---- adjoint of w = Afull @ kg_decay, u = Afull @ v ----
    std::vector<float> dAfull(BT * BT, 0.f);
    std::vector<float> dkg(BT * K, 0.f);  // grad wrt kg_decay[i,d]
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float gwd = dw[c * K + d];
        if (gwd == 0.f) continue;
        for (int i = 0; i < BT; ++i) {
          int ti = base + i;
          float kg = std::exp(ws->gc[ti * K + d]) * ws->kn[ti * K + d];
          dAfull[c * BT + i] += gwd * kg;
          dkg[i * K + d] += gwd * Af[c * BT + i];
        }
      }
      for (int vd = 0; vd < V; ++vd) {
        float gud = du[c * V + vd];
        for (int i = 0; i < BT; ++i) {
          dAfull[c * BT + i] += gud * ws->vv[(base + i) * V + vd];
          dv[(base + i) * V + vd] += gud * Af[c * BT + i];
        }
      }
    }
    // ---- adjoint of kg_decay[i,d] = exp(gc[i,d])*kn[i,d] ----
    for (int i = 0; i < BT; ++i) {
      int ti = base + i;
      for (int d = 0; d < K; ++d) {
        float E = std::exp(ws->gc[ti * K + d]);
        float g = dkg[i * K + d];
        dkn[ti * K + d] += g * E;
        dgc[ti * K + d] += g * ws->kn[ti * K + d] * E;  // = g*kg_decay
      }
    }
    // ---- adjoint of Afull[c,i] = X[c,i]*beta_s[i] (+ diag) ----
    std::vector<float> dX(BT * BT, 0.f);
    for (int c = 0; c < BT; ++c) {
      for (int i = 0; i < BT; ++i) {
        float xci = X[c * BT + i] + (c == i ? 1.0f : 0.0f);
        float g = dAfull[c * BT + i];
        dbeta_s[base + i] += g * xci;
        dX[c * BT + i] += g * ws->beta_s[base + i];
      }
    }
    // ---- matrix-inverse VJP: X=(I-Araw)^{-1}; dAraw = Xt @ dX @ Xt ----
    // Build full X (with unit diagonal) Xf.
    std::vector<float> Xf(BT * BT, 0.f);
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i)
        Xf[c * BT + i] = X[c * BT + i] + (c == i ? 1.0f : 0.0f);
    // tmp = Xf^T @ dX  -> [BT,BT]
    std::vector<float> tmp(BT * BT, 0.f);
    for (int a = 0; a < BT; ++a)
      for (int b = 0; b < BT; ++b) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += Xf[m * BT + a] * dX[m * BT + b];
        tmp[a * BT + b] = acc;
      }
    // dAraw = tmp @ Xf^T
    std::vector<float> dAraw(BT * BT, 0.f);
    for (int a = 0; a < BT; ++a)
      for (int b = 0; b < BT; ++b) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += tmp[a * BT + m] * Xf[b * BT + m];
        dAraw[a * BT + b] = acc;
      }
    // ---- adjoint of Araw[c,i] = -beta_s[c]*inner[c,i], c>i ----
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float g = dAraw[c * BT + i];
        // recompute inner
        float inner = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = std::exp(ws->gc[tc * K + d] - ws->gc[ti * K + d]);
          inner += ws->kn[tc * K + d] * f * ws->kn[ti * K + d];
        }
        dbeta_s[tc] += g * (-inner);
        float dinner = g * (-ws->beta_s[tc]);
        for (int d = 0; d < K; ++d) {
          float f = std::exp(ws->gc[tc * K + d] - ws->gc[ti * K + d]);
          float term = ws->kn[tc * K + d] * f * ws->kn[ti * K + d];
          dkn[tc * K + d] += dinner * f * ws->kn[ti * K + d];
          dkn[ti * K + d] += dinner * ws->kn[tc * K + d] * f;
          dgc[tc * K + d] += dinner * term;
          dgc[ti * K + d] += -dinner * term;
        }
      }
    }
    // pass dS_entry to previous chunk
    dS.swap(dS_entry);
  }
  // dS now holds grad wrt S_entry of chunk 0 == grad wrt h0
  for (int i = 0; i < K * V; ++i) dh0_out[i] = dS[i];

  // ---- adjoint of qs = qn*scale ----
  for (int t = 0; t < T; ++t)
    for (int d = 0; d < K; ++d) dqn[t * K + d] += dqs[t * K + d] * scale;

  // ---- adjoint of gc = cumsum(ga): reverse cumsum ----
  for (int n = 0; n < NT; ++n) {
    for (int d = 0; d < K; ++d) {
      float acc = 0.f;
      for (int c = BT - 1; c >= 0; --c) {
        int t = n * BT + c;
        acc += dgc[t * K + d];
        dga[t * K + d] = acc;
      }
    }
  }
  // ---- adjoint of ga = -aexp*softplus(graw+dt_bias) ----
  // ga = -aexp*softplus(x); softplus(x) = -ga/aexp; sigmoid(x) = 1-exp(-sp).
  float dA_acc = 0.f;
  for (int t = 0; t < T; ++t) {
    for (int d = 0; d < K; ++d) {
      float ga = ws->ga[t * K + d];
      // sp = -ga/aexp ; x = inverse-softplus not needed; sigmoid(x) derived:
      // ga = -aexp*softplus(x) -> softplus(x) = -ga/aexp
      // d softplus = sigmoid(x); need sigmoid(x). sigmoid(x)=1-exp(-softplus(x)).
      float sp = -ga / aexp;
      float sig = 1.0f - std::exp(-sp);  // sigmoid(x)
      float dxin = dga[t * K + d] * (-aexp) * sig;
      dg_raw[t * K + d] = dxin;
      ddt_bias_h[d] += dxin;
      dA_acc += dga[t * K + d] * ga;  // d/dA_log: ga
    }
  }
  *dA_log_h += dA_acc;

  // ---- adjoint of beta_s = sigmoid(beta_raw) ----
  for (int t = 0; t < T; ++t) {
    float b = ws->beta_s[t];
    dbeta_raw[t] = dbeta_s[t] * b * (1.0f - b);
  }

  // ---- adjoint of l2norm for q and k ----
  for (int t = 0; t < T; ++t) {
    float rq = ws->rq[t], rk = ws->rk[t];
    float sdq = 0.f, sdk = 0.f;
    for (int d = 0; d < K; ++d) {
      sdq += dqn[t * K + d] * ws->qn[t * K + d];
      sdk += dkn[t * K + d] * ws->kn[t * K + d];
    }
    for (int d = 0; d < K; ++d) {
      dq_raw[t * K + d] = dqn[t * K + d] * rq - sdq * ws->qn[t * K + d] * rq;
      dk_raw[t * K + d] = dkn[t * K + d] * rk - sdk * ws->kn[t * K + d] * rk;
    }
  }
  // copy dv
  for (int i = 0; i < T * V; ++i) dv_out[i] = dv[i];
}

}  // namespace

// ---------------- Python-facing entry points ----------------

std::vector<torch::Tensor> kda_chunk_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor g, torch::Tensor beta,
    torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size) {
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);

  const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3);
  const int Vd = v.size(3);
  const int BT = chunk_size;

  auto o = torch::zeros({B, T, H, Vd}, torch::kFloat32);
  auto fs = torch::zeros({B, H, K, Vd}, torch::kFloat32);

  const float* qp = q.data_ptr<float>();
  const float* kp = k.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* gp = g.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  const float* alp = A_log.data_ptr<float>();
  const float* dtp = dt_bias.data_ptr<float>();
  const float* h0p = initial_state.data_ptr<float>();
  float* op = o.data_ptr<float>();
  float* fsp = fs.data_ptr<float>();

  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H; ++h) {
      // gather this head's data into contiguous [T,*] buffers
      std::vector<float> qh(T * K), kh(T * K), vh(T * Vd), gh(T * K), bh(T);
      for (int t = 0; t < T; ++t) {
        for (int d = 0; d < K; ++d) {
          int idx = ((b * T + t) * H + h) * K + d;
          qh[t * K + d] = qp[idx];
          kh[t * K + d] = kp[idx];
          gh[t * K + d] = gp[idx];
        }
        for (int vd = 0; vd < Vd; ++vd)
          vh[t * Vd + vd] = vp[((b * T + t) * H + h) * Vd + vd];
        bh[t] = bp[(b * T + t) * H + h];
      }
      std::vector<float> oh(T * Vd), fsh(K * Vd);
      Workspace ws;
      forward_bh(qh.data(), kh.data(), vh.data(), gh.data(), bh.data(),
                 alp[h], dtp + h * K, h0p + (b * H + h) * K * Vd,
                 (float)scale, T, K, Vd, BT, oh.data(), fsh.data(), &ws);
      for (int t = 0; t < T; ++t)
        for (int vd = 0; vd < Vd; ++vd)
          op[((b * T + t) * H + h) * Vd + vd] = oh[t * Vd + vd];
      for (int i = 0; i < K * Vd; ++i)
        fsp[(b * H + h) * K * Vd + i] = fsh[i];
    }
  }
  return {o, fs};
}

std::vector<torch::Tensor> kda_chunk_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor g, torch::Tensor beta,
    torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size,
    torch::Tensor do_, torch::Tensor dht) {
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);
  do_ = do_.contiguous().to(torch::kFloat32);
  dht = dht.contiguous().to(torch::kFloat32);

  const int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3);
  const int Vd = v.size(3);
  const int BT = chunk_size;

  auto dq = torch::zeros_like(q);
  auto dk = torch::zeros_like(k);
  auto dv = torch::zeros_like(v);
  auto dg = torch::zeros_like(g);
  auto dbeta = torch::zeros_like(beta);
  auto dA_log = torch::zeros_like(A_log);
  auto ddt_bias = torch::zeros_like(dt_bias);
  auto dh0 = torch::zeros_like(initial_state);

  const float* qp = q.data_ptr<float>();
  const float* kp = k.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* gp = g.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  const float* alp = A_log.data_ptr<float>();
  const float* dtp = dt_bias.data_ptr<float>();
  const float* h0p = initial_state.data_ptr<float>();
  const float* dop = do_.data_ptr<float>();
  const float* dhtp = dht.data_ptr<float>();

  float* dqp = dq.data_ptr<float>();
  float* dkp = dk.data_ptr<float>();
  float* dvp = dv.data_ptr<float>();
  float* dgp = dg.data_ptr<float>();
  float* dbp = dbeta.data_ptr<float>();
  float* dalp = dA_log.data_ptr<float>();
  float* ddtp = ddt_bias.data_ptr<float>();
  float* dh0p = dh0.data_ptr<float>();

  for (int b = 0; b < B; ++b) {
    for (int h = 0; h < H; ++h) {
      std::vector<float> qh(T * K), kh(T * K), vh(T * Vd), gh(T * K), bh(T),
          doh(T * Vd);
      for (int t = 0; t < T; ++t) {
        for (int d = 0; d < K; ++d) {
          int idx = ((b * T + t) * H + h) * K + d;
          qh[t * K + d] = qp[idx];
          kh[t * K + d] = kp[idx];
          gh[t * K + d] = gp[idx];
        }
        for (int vd = 0; vd < Vd; ++vd) {
          vh[t * Vd + vd] = vp[((b * T + t) * H + h) * Vd + vd];
          doh[t * Vd + vd] = dop[((b * T + t) * H + h) * Vd + vd];
        }
        bh[t] = bp[(b * T + t) * H + h];
      }
      std::vector<float> oh(T * Vd), fsh(K * Vd);
      Workspace ws;
      forward_bh(qh.data(), kh.data(), vh.data(), gh.data(), bh.data(),
                 alp[h], dtp + h * K, h0p + (b * H + h) * K * Vd,
                 (float)scale, T, K, Vd, BT, oh.data(), fsh.data(), &ws);

      std::vector<float> dqh(T * K, 0.f), dkh(T * K, 0.f), dvh(T * Vd, 0.f),
          dgh(T * K, 0.f), dbh(T, 0.f), dh0h(K * Vd, 0.f),
          ddth(K, 0.f);
      float dAlogh = 0.f;
      backward_bh(qh.data(), kh.data(), alp[h], dtp + h * K,
                  h0p + (b * H + h) * K * Vd, (float)scale, T, K, Vd, BT,
                  doh.data(), dhtp + (b * H + h) * K * Vd, &ws,
                  dqh.data(), dkh.data(), dvh.data(), dgh.data(), dbh.data(),
                  &dAlogh, ddth.data(), dh0h.data());

      for (int t = 0; t < T; ++t) {
        for (int d = 0; d < K; ++d) {
          int idx = ((b * T + t) * H + h) * K + d;
          dqp[idx] = dqh[t * K + d];
          dkp[idx] = dkh[t * K + d];
          dgp[idx] = dgh[t * K + d];
        }
        for (int vd = 0; vd < Vd; ++vd)
          dvp[((b * T + t) * H + h) * Vd + vd] = dvh[t * Vd + vd];
        dbp[(b * T + t) * H + h] = dbh[t];
      }
      for (int i = 0; i < K * Vd; ++i)
        dh0p[(b * H + h) * K * Vd + i] = dh0h[i];
      dalp[h] += dAlogh;
      for (int d = 0; d < K; ++d) ddtp[h * K + d] += ddth[d];
    }
  }
  return {dq, dk, dv, dg, dbeta, dA_log, ddt_bias, dh0};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &kda_chunk_fwd, "KDA chunk forward (CPU)");
  m.def("bwd", &kda_chunk_bwd, "KDA chunk backward (CPU)");
}
```

### 2.1.2 cuda 版本

KDA chunk 的 CUDA 参考实现（fp32），逐 stage 对应 CPU 参考实现，每个 stage 单独 launch 一个 kernel。

线程排布：一个per (batch, head)只分配一个线程去计算所有chunk

```cpp
// KDA chunk reference implementation (CUDA, fp32).
//
// Stage-by-stage port mirroring the CPU reference (kda_chunk_cpu.cpp). Each
// stage is a separate kernel launched in sequence; every kernel uses one thread
// per (batch, head) so the body is a direct transcription of the CPU loops.
// Per-head intermediates live in global scratch buffers (allocated by the host
// dispatcher) to avoid large per-thread local memory.
//
// Assumes HV == H, fixed sequence length, fp32 throughout.

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

namespace {

constexpr float L2_EPS = 1e-6f;

__device__ inline float softplusf(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}
__device__ inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// inputs: q/k/g [B,T,H,K], v/o/do/dv [B,T,H,V], beta [B,T,H],
//         h0/fs/dht/dh0 [B,H,K,V] == [BH,K,V], A_log [H], dt_bias [H*K]
__device__ inline int iTK(int bh, int t, int d, int T, int K) { return bh * T * K + t * K + d; }
__device__ inline int iTV(int bh, int t, int vd, int T, int V) { return bh * T * V + t * V + vd; }
__device__ inline int inTK(int b, int t, int h, int d, int T, int H, int K) {
  return ((b * T + t) * H + h) * K + d;
}
__device__ inline int inTV(int b, int t, int h, int vd, int T, int H, int V) {
  return ((b * T + t) * H + h) * V + vd;
}

// ================= FORWARD =================

__global__ void k_pre(
    const float* q_raw, const float* k_raw, const float* g_raw,
    const float* beta_raw, const float* A_log, const float* dt_bias,
    float* qn, float* kn, float* qs, float* rq, float* rk, float* beta_s,
    float* ga, float* gc, float scale, int B, int T, int H, int K, int BT) {
  int bh = blockIdx.x * blockDim.x + threadIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H, NT = T / BT;
  float aexp = expf(A_log[h]);
  for (int t = 0; t < T; ++t) {
    float sq = 0.f, sk = 0.f;
    for (int d = 0; d < K; ++d) {
      float a = q_raw[inTK(b, t, h, d, T, H, K)]; sq += a * a;
      float c = k_raw[inTK(b, t, h, d, T, H, K)]; sk += c * c;
    }
    float r_q = rsqrtf(sq + L2_EPS), r_k = rsqrtf(sk + L2_EPS);
    rq[bh * T + t] = r_q; rk[bh * T + t] = r_k;
    for (int d = 0; d < K; ++d) {
      float qv = q_raw[inTK(b, t, h, d, T, H, K)] * r_q;
      float kv = k_raw[inTK(b, t, h, d, T, H, K)] * r_k;
      qn[iTK(bh, t, d, T, K)] = qv;
      kn[iTK(bh, t, d, T, K)] = kv;
      qs[iTK(bh, t, d, T, K)] = qv * scale;
      float x = g_raw[inTK(b, t, h, d, T, H, K)] + dt_bias[h * K + d];
      ga[iTK(bh, t, d, T, K)] = -aexp * softplusf(x);
    }
    beta_s[bh * T + t] = sigmoidf(beta_raw[(b * T + t) * H + h]);
  }
  for (int n = 0; n < NT; ++n)
    for (int d = 0; d < K; ++d) {
      float acc = 0.f;
      for (int c = 0; c < BT; ++c) {
        int t = n * BT + c;
        acc += ga[iTK(bh, t, d, T, K)];
        gc[iTK(bh, t, d, T, K)] = acc;
      }
    }
}

__global__ void k_wy(
    const float* v_in, const float* kn, const float* gc, const float* beta_s,
    float* X, float* Afull, float* w, float* u,
    int B, int T, int H, int K, int V, int BT) {
  int bh = blockIdx.x * blockDim.x + threadIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H, NT = T / BT;
  for (int n = 0; n < NT; ++n) {
    float* Xn = X + (bh * NT + n) * BT * BT;
    float* Af = Afull + (bh * NT + n) * BT * BT;
    int base = n * BT;
    for (int c = 0; c < BT * BT; ++c) Xn[c] = 0.f;
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float inner = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          inner += kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
        }
        Xn[c * BT + i] = -beta_s[bh * T + tc] * inner;
      }
    }
    for (int c = 1; c < BT; ++c)
      for (int j = 0; j < c; ++j) {
        float acc = Xn[c * BT + j];
        for (int m = j + 1; m < c; ++m) acc += Xn[c * BT + m] * Xn[m * BT + j];
        Xn[c * BT + j] = acc;
      }
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i) {
        float xci = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
        Af[c * BT + i] = xci * beta_s[bh * T + base + i];
      }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float acc = 0.f;
        for (int i = 0; i < BT; ++i) {
          int ti = base + i;
          float kg = expf(gc[iTK(bh, ti, d, T, K)]) * kn[iTK(bh, ti, d, T, K)];
          acc += Af[c * BT + i] * kg;
        }
        w[iTK(bh, tc, d, T, K)] = acc;
      }
      for (int vd = 0; vd < V; ++vd) {
        float acc = 0.f;
        for (int i = 0; i < BT; ++i)
          acc += Af[c * BT + i] * v_in[inTV(b, base + i, h, vd, T, H, V)];
        u[iTV(bh, tc, vd, T, V)] = acc;
      }
    }
  }
}

__global__ void k_recur(
    const float* qs, const float* kn, const float* gc, const float* w,
    const float* u, const float* h0,
    float* Aqk, float* vcorr, float* Sentry, float* o_out, float* fs_out,
    int B, int T, int H, int K, int V, int BT) {
  int bh = blockIdx.x * blockDim.x + threadIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H, NT = T / BT;
  float* Se = Sentry + bh * (NT + 1) * K * V;
  for (int i = 0; i < K * V; ++i) Se[i] = h0[bh * K * V + i];
  for (int n = 0; n < NT; ++n) {
    int base = n * BT;
    float* S = Se + n * K * V;
    float* Snew = Se + (n + 1) * K * V;
    float* Aq = Aqk + (bh * NT + n) * BT * BT;
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float acc = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, tj, d, T, K)]);
          acc += qs[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, tj, d, T, K)];
        }
        Aq[c * BT + j] = acc;
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float acc = u[iTV(bh, tc, vd, T, V)];
        for (int d = 0; d < K; ++d) acc -= w[iTK(bh, tc, d, T, K)] * S[d * V + vd];
        vcorr[iTV(bh, tc, vd, T, V)] = acc;
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float acc = 0.f;
        for (int d = 0; d < K; ++d)
          acc += qs[iTK(bh, tc, d, T, K)] * expf(gc[iTK(bh, tc, d, T, K)]) * S[d * V + vd];
        for (int j = 0; j <= c; ++j)
          acc += Aq[c * BT + j] * vcorr[iTV(bh, base + j, vd, T, V)];
        o_out[inTV(b, tc, h, vd, T, H, V)] = acc;
      }
    }
    int tlast = base + BT - 1;
    for (int d = 0; d < K; ++d) {
      float glast = gc[iTK(bh, tlast, d, T, K)], EL = expf(glast);
      for (int vd = 0; vd < V; ++vd) {
        float acc = S[d * V + vd] * EL;
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = expf(glast - gc[iTK(bh, tc, d, T, K)]) * kn[iTK(bh, tc, d, T, K)];
          acc += P * vcorr[iTV(bh, tc, vd, T, V)];
        }
        Snew[d * V + vd] = acc;
      }
    }
  }
  for (int i = 0; i < K * V; ++i) fs_out[bh * K * V + i] = Se[NT * K * V + i];
}

// ================= BACKWARD =================

struct BwdScratch {
  float *dgc, *dqs, *dkn, *dbeta_s;
  float *dS, *dS_entry, *dEL;
  float *dvcorr, *du;
  float *dAqk, *dAfull, *dX, *Xf, *tmp, *dAraw;
  float *dQE, *dP, *dw, *dkg;
};

__global__ void k_bwd_recur(
    const float* qs, const float* kn, const float* gc, const float* v_in,
    const float* w, const float* Afull, const float* X, const float* Aqk,
    const float* vcorr, const float* Sentry, const float* beta_s,
    const float* do_in, const float* dht,
    BwdScratch sc, float* dv_out, float* dh0_out,
    int B, int T, int H, int K, int V, int BT) {
  int bh = blockIdx.x * blockDim.x + threadIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H, NT = T / BT;

  // dgc/dqs/dkn use the global base + iTK(bh,...) convention (matching
  // k_bwd_pre); do NOT pre-offset by bh*T*K or the iTK index double-counts it.
  float* dgc = sc.dgc;
  float* dqs = sc.dqs;
  float* dkn = sc.dkn;
  float* dbeta_s = sc.dbeta_s + bh * T;
  float* dS = sc.dS + bh * K * V;
  float* dS_entry = sc.dS_entry + bh * K * V;
  float* dEL = sc.dEL + bh * K;
  float* dvcorr = sc.dvcorr + bh * BT * V;
  float* du = sc.du + bh * BT * V;
  float* dAqk = sc.dAqk + bh * BT * BT;
  float* dAfull = sc.dAfull + bh * BT * BT;
  float* dX = sc.dX + bh * BT * BT;
  float* Xf = sc.Xf + bh * BT * BT;
  float* tmpm = sc.tmp + bh * BT * BT;
  float* dAraw = sc.dAraw + bh * BT * BT;
  float* dQE = sc.dQE + bh * BT * K;
  float* dP = sc.dP + bh * BT * K;
  float* dw = sc.dw + bh * BT * K;
  float* dkg = sc.dkg + bh * BT * K;

  for (int i = 0; i < T * K; ++i) {
    int idx = bh * T * K + i;
    dgc[idx] = 0.f; dqs[idx] = 0.f; dkn[idx] = 0.f;
  }
  for (int i = 0; i < T; ++i) dbeta_s[i] = 0.f;
  for (int t = 0; t < T; ++t)
    for (int vd = 0; vd < V; ++vd) dv_out[inTV(b, t, h, vd, T, H, V)] = 0.f;
  for (int i = 0; i < K * V; ++i) dS[i] = dht[bh * K * V + i];

  const float* Sentry_bh = Sentry + bh * (NT + 1) * K * V;

  for (int n = NT - 1; n >= 0; --n) {
    int base = n * BT, tlast = base + BT - 1;
    const float* Aq = Aqk + (bh * NT + n) * BT * BT;
    const float* Af = Afull + (bh * NT + n) * BT * BT;
    const float* Xn = X + (bh * NT + n) * BT * BT;
    const float* S = Sentry_bh + n * K * V;

    for (int i = 0; i < BT * V; ++i) { dvcorr[i] = 0.f; du[i] = 0.f; }
    for (int i = 0; i < BT * BT; ++i) { dAqk[i] = 0.f; dAfull[i] = 0.f; dX[i] = 0.f; }
    for (int i = 0; i < BT * K; ++i) { dQE[i] = 0.f; dP[i] = 0.f; dw[i] = 0.f; dkg[i] = 0.f; }
    for (int i = 0; i < K; ++i) dEL[i] = 0.f;
    for (int i = 0; i < K * V; ++i) dS_entry[i] = 0.f;

    // R3
    for (int d = 0; d < K; ++d) {
      float EL = expf(gc[iTK(bh, tlast, d, T, K)]);
      for (int vd = 0; vd < V; ++vd) {
        float g = dS[d * V + vd];
        dS_entry[d * V + vd] += g * EL;
        dEL[d] += g * S[d * V + vd];
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = expf(gc[iTK(bh, tlast, d, T, K)] - gc[iTK(bh, tc, d, T, K)]) * kn[iTK(bh, tc, d, T, K)];
          dvcorr[c * V + vd] += P * g;
          dP[c * K + d] += g * vcorr[iTV(bh, tc, vd, T, V)];
        }
      }
    }
    // R2
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float god = do_in[inTV(b, tc, h, vd, T, H, V)];
        for (int d = 0; d < K; ++d) {
          dQE[c * K + d] += god * S[d * V + vd];
          dS_entry[d * V + vd] += qs[iTK(bh, tc, d, T, K)] * expf(gc[iTK(bh, tc, d, T, K)]) * god;
        }
        for (int j = 0; j <= c; ++j) {
          dAqk[c * BT + j] += god * vcorr[iTV(bh, base + j, vd, T, V)];
          dvcorr[j * V + vd] += Aq[c * BT + j] * god;
        }
      }
    }
    // R1
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float g = dvcorr[c * V + vd];
        du[c * V + vd] += g;
        for (int d = 0; d < K; ++d) {
          dw[c * K + d] += -g * S[d * V + vd];
          dS_entry[d * V + vd] += -w[iTK(bh, tc, d, T, K)] * g;
        }
      }
    }
    // adjoint P
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float factor = expf(gc[iTK(bh, tlast, d, T, K)] - gc[iTK(bh, tc, d, T, K)]);
        float P = factor * kn[iTK(bh, tc, d, T, K)];
        float g = dP[c * K + d];
        dkn[iTK(bh, tc, d, T, K)] += g * factor;
        dgc[iTK(bh, tlast, d, T, K)] += g * P;
        dgc[iTK(bh, tc, d, T, K)] += -g * P;
      }
    }
    // adjoint EL
    for (int d = 0; d < K; ++d)
      dgc[iTK(bh, tlast, d, T, K)] += dEL[d] * expf(gc[iTK(bh, tlast, d, T, K)]);
    // adjoint Aqk
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float g = dAqk[c * BT + j];
        if (g == 0.f) continue;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, tj, d, T, K)]);
          float term = qs[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, tj, d, T, K)];
          dqs[iTK(bh, tc, d, T, K)] += g * f * kn[iTK(bh, tj, d, T, K)];
          dkn[iTK(bh, tj, d, T, K)] += g * qs[iTK(bh, tc, d, T, K)] * f;
          dgc[iTK(bh, tc, d, T, K)] += g * term;
          dgc[iTK(bh, tj, d, T, K)] += -g * term;
        }
      }
    }
    // adjoint dQE
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float E = expf(gc[iTK(bh, tc, d, T, K)]);
        float g = dQE[c * K + d];
        dqs[iTK(bh, tc, d, T, K)] += g * E;
        dgc[iTK(bh, tc, d, T, K)] += g * qs[iTK(bh, tc, d, T, K)] * E;
      }
    }
    // adjoint w=Af@kg, u=Af@v
    for (int c = 0; c < BT; ++c) {
      for (int d = 0; d < K; ++d) {
        float gwd = dw[c * K + d];
        if (gwd != 0.f)
          for (int i = 0; i < BT; ++i) {
            int ti = base + i;
            float kg = expf(gc[iTK(bh, ti, d, T, K)]) * kn[iTK(bh, ti, d, T, K)];
            dAfull[c * BT + i] += gwd * kg;
            dkg[i * K + d] += gwd * Af[c * BT + i];
          }
      }
      for (int vd = 0; vd < V; ++vd) {
        float gud = du[c * V + vd];
        for (int i = 0; i < BT; ++i) {
          dAfull[c * BT + i] += gud * v_in[inTV(b, base + i, h, vd, T, H, V)];
          dv_out[inTV(b, base + i, h, vd, T, H, V)] += gud * Af[c * BT + i];
        }
      }
    }
    // adjoint kg_decay
    for (int i = 0; i < BT; ++i) {
      int ti = base + i;
      for (int d = 0; d < K; ++d) {
        float E = expf(gc[iTK(bh, ti, d, T, K)]);
        float g = dkg[i * K + d];
        dkn[iTK(bh, ti, d, T, K)] += g * E;
        dgc[iTK(bh, ti, d, T, K)] += g * kn[iTK(bh, ti, d, T, K)] * E;
      }
    }
    // adjoint Afull = X*beta (+diag)
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i) {
        float xci = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
        float g = dAfull[c * BT + i];
        dbeta_s[base + i] += g * xci;
        dX[c * BT + i] = g * beta_s[bh * T + base + i];
      }
    // matrix-inverse VJP: dAraw = Xf^T @ dX @ Xf^T
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i)
        Xf[c * BT + i] = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
    for (int a = 0; a < BT; ++a)
      for (int bb = 0; bb < BT; ++bb) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += Xf[m * BT + a] * dX[m * BT + bb];
        tmpm[a * BT + bb] = acc;
      }
    for (int a = 0; a < BT; ++a)
      for (int bb = 0; bb < BT; ++bb) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += tmpm[a * BT + m] * Xf[bb * BT + m];
        dAraw[a * BT + bb] = acc;
      }
    // adjoint Araw[c,i] = -beta_s[c]*inner (c>i)
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float g = dAraw[c * BT + i];
        float inner = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          inner += kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
        }
        dbeta_s[tc] += g * (-inner);
        float dinner = g * (-beta_s[bh * T + tc]);
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          float term = kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
          dkn[iTK(bh, tc, d, T, K)] += dinner * f * kn[iTK(bh, ti, d, T, K)];
          dkn[iTK(bh, ti, d, T, K)] += dinner * kn[iTK(bh, tc, d, T, K)] * f;
          dgc[iTK(bh, tc, d, T, K)] += dinner * term;
          dgc[iTK(bh, ti, d, T, K)] += -dinner * term;
        }
      }
    }
    for (int i = 0; i < K * V; ++i) dS[i] = dS_entry[i];
  }
  for (int i = 0; i < K * V; ++i) dh0_out[bh * K * V + i] = dS[i];
}

__global__ void k_bwd_pre(
    const float* q_raw, const float* k_raw, const float* qn, const float* kn,
    const float* rq, const float* rk, const float* beta_s, const float* ga,
    const float* A_log,
    const float* dgc, const float* dqs, const float* dkn, const float* dbeta_s,
    float* dq_raw, float* dk_raw, float* dg_raw, float* dbeta_raw,
    float* dA_log, float* ddt_bias, float scale,
    int B, int T, int H, int K, int BT) {
  int bh = blockIdx.x * blockDim.x + threadIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H, NT = T / BT;
  float aexp = expf(A_log[h]);

  // reverse cumsum of dgc -> dga, then gate bwd
  float dA_acc = 0.f;
  for (int n = 0; n < NT; ++n)
    for (int d = 0; d < K; ++d) {
      float acc = 0.f;
      for (int c = BT - 1; c >= 0; --c) {
        int t = n * BT + c;
        acc += dgc[iTK(bh, t, d, T, K)];
        // dga = acc ; gate bwd
        float gav = ga[iTK(bh, t, d, T, K)];
        float sp = -gav / aexp;
        float sig = 1.0f - expf(-sp);
        float dxin = acc * (-aexp) * sig;
        dg_raw[inTK(b, t, h, d, T, H, K)] = dxin;
        atomicAdd(&ddt_bias[h * K + d], dxin);
        dA_acc += acc * gav;
      }
    }
  atomicAdd(&dA_log[h], dA_acc);

  // beta bwd
  for (int t = 0; t < T; ++t) {
    float be = beta_s[bh * T + t];
    dbeta_raw[(b * T + t) * H + h] = dbeta_s[bh * T + t] * be * (1.0f - be);
  }

  // l2norm bwd for q (dqn = dqs*scale) and k (dkn from recur)
  for (int t = 0; t < T; ++t) {
    float r_q = rq[bh * T + t], r_k = rk[bh * T + t];
    float sdq = 0.f, sdk = 0.f;
    for (int d = 0; d < K; ++d) {
      float dqn = dqs[iTK(bh, t, d, T, K)] * scale;
      sdq += dqn * qn[iTK(bh, t, d, T, K)];
      sdk += dkn[iTK(bh, t, d, T, K)] * kn[iTK(bh, t, d, T, K)];
    }
    for (int d = 0; d < K; ++d) {
      float dqn = dqs[iTK(bh, t, d, T, K)] * scale;
      dq_raw[inTK(b, t, h, d, T, H, K)] = dqn * r_q - sdq * qn[iTK(bh, t, d, T, K)] * r_q;
      dk_raw[inTK(b, t, h, d, T, H, K)] =
          dkn[iTK(bh, t, d, T, K)] * r_k - sdk * kn[iTK(bh, t, d, T, K)] * r_k;
    }
  }
}

// ---------------- host launchers ----------------

static inline float* fp(torch::Tensor& t) { return t.data_ptr<float>(); }

}  // namespace

std::vector<torch::Tensor> kda_cuda_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size) {
  auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);

  int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
  int BT = chunk_size, NT = T / BT, BH = B * H;

  auto o = torch::zeros({B, T, H, V}, opt);
  auto fs = torch::zeros({B, H, K, V}, opt);
  auto qn = torch::zeros({BH, T, K}, opt), kn = torch::zeros({BH, T, K}, opt);
  auto qs = torch::zeros({BH, T, K}, opt), ga = torch::zeros({BH, T, K}, opt);
  auto gc = torch::zeros({BH, T, K}, opt);
  auto rq = torch::zeros({BH, T}, opt), rk = torch::zeros({BH, T}, opt);
  auto beta_s = torch::zeros({BH, T}, opt);
  auto X = torch::zeros({BH, NT, BT, BT}, opt);
  auto Afull = torch::zeros({BH, NT, BT, BT}, opt);
  auto Aqk = torch::zeros({BH, NT, BT, BT}, opt);
  auto w = torch::zeros({BH, T, K}, opt), u = torch::zeros({BH, T, V}, opt);
  auto vcorr = torch::zeros({BH, T, V}, opt);
  auto Sentry = torch::zeros({BH, NT + 1, K, V}, opt);

  int threads = 64, blocks = (BH + threads - 1) / threads;
  k_pre<<<blocks, threads>>>(fp(q), fp(k), fp(g), fp(beta), fp(A_log),
      fp(dt_bias), fp(qn), fp(kn), fp(qs), fp(rq), fp(rk), fp(beta_s),
      fp(ga), fp(gc), (float)scale, B, T, H, K, BT);
  k_wy<<<blocks, threads>>>(fp(v), fp(kn), fp(gc), fp(beta_s), fp(X),
      fp(Afull), fp(w), fp(u), B, T, H, K, V, BT);
  k_recur<<<blocks, threads>>>(fp(qs), fp(kn), fp(gc), fp(w), fp(u),
      fp(initial_state), fp(Aqk), fp(vcorr), fp(Sentry), fp(o), fp(fs),
      B, T, H, K, V, BT);
  cudaDeviceSynchronize();
  return {o, fs};
}

std::vector<torch::Tensor> kda_cuda_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size,
    torch::Tensor do_, torch::Tensor dht) {
  auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);
  do_ = do_.contiguous().to(torch::kFloat32);
  dht = dht.contiguous().to(torch::kFloat32);

  int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
  int BT = chunk_size, NT = T / BT, BH = B * H;

  // forward scratch (recompute)
  auto qn = torch::zeros({BH, T, K}, opt), kn = torch::zeros({BH, T, K}, opt);
  auto qs = torch::zeros({BH, T, K}, opt), ga = torch::zeros({BH, T, K}, opt);
  auto gc = torch::zeros({BH, T, K}, opt);
  auto rq = torch::zeros({BH, T}, opt), rk = torch::zeros({BH, T}, opt);
  auto beta_s = torch::zeros({BH, T}, opt);
  auto X = torch::zeros({BH, NT, BT, BT}, opt);
  auto Afull = torch::zeros({BH, NT, BT, BT}, opt);
  auto Aqk = torch::zeros({BH, NT, BT, BT}, opt);
  auto w = torch::zeros({BH, T, K}, opt), u = torch::zeros({BH, T, V}, opt);
  auto vcorr = torch::zeros({BH, T, V}, opt);
  auto Sentry = torch::zeros({BH, NT + 1, K, V}, opt);
  auto o = torch::zeros({B, T, H, V}, opt), fs = torch::zeros({B, H, K, V}, opt);

  int threads = 64, blocks = (BH + threads - 1) / threads;
  k_pre<<<blocks, threads>>>(fp(q), fp(k), fp(g), fp(beta), fp(A_log),
      fp(dt_bias), fp(qn), fp(kn), fp(qs), fp(rq), fp(rk), fp(beta_s),
      fp(ga), fp(gc), (float)scale, B, T, H, K, BT);
  k_wy<<<blocks, threads>>>(fp(v), fp(kn), fp(gc), fp(beta_s), fp(X),
      fp(Afull), fp(w), fp(u), B, T, H, K, V, BT);
  k_recur<<<blocks, threads>>>(fp(qs), fp(kn), fp(gc), fp(w), fp(u),
      fp(initial_state), fp(Aqk), fp(vcorr), fp(Sentry), fp(o), fp(fs),
      B, T, H, K, V, BT);

  // outputs
  auto dq = torch::zeros_like(q), dk = torch::zeros_like(k);
  auto dv = torch::zeros_like(v), dgr = torch::zeros_like(g);
  auto dbeta = torch::zeros_like(beta);
  auto dA_log = torch::zeros_like(A_log), ddt_bias = torch::zeros_like(dt_bias);
  auto dh0 = torch::zeros_like(initial_state);

  // backward scratch
  BwdScratch sc;
  auto s_dgc = torch::zeros({BH, T, K}, opt); sc.dgc = fp(s_dgc);
  auto s_dqs = torch::zeros({BH, T, K}, opt); sc.dqs = fp(s_dqs);
  auto s_dkn = torch::zeros({BH, T, K}, opt); sc.dkn = fp(s_dkn);
  auto s_dbeta_s = torch::zeros({BH, T}, opt); sc.dbeta_s = fp(s_dbeta_s);
  auto s_dS = torch::zeros({BH, K, V}, opt); sc.dS = fp(s_dS);
  auto s_dS_entry = torch::zeros({BH, K, V}, opt); sc.dS_entry = fp(s_dS_entry);
  auto s_dEL = torch::zeros({BH, K}, opt); sc.dEL = fp(s_dEL);
  auto s_dvcorr = torch::zeros({BH, BT, V}, opt); sc.dvcorr = fp(s_dvcorr);
  auto s_du = torch::zeros({BH, BT, V}, opt); sc.du = fp(s_du);
  auto s_dAqk = torch::zeros({BH, BT, BT}, opt); sc.dAqk = fp(s_dAqk);
  auto s_dAfull = torch::zeros({BH, BT, BT}, opt); sc.dAfull = fp(s_dAfull);
  auto s_dX = torch::zeros({BH, BT, BT}, opt); sc.dX = fp(s_dX);
  auto s_Xf = torch::zeros({BH, BT, BT}, opt); sc.Xf = fp(s_Xf);
  auto s_tmp = torch::zeros({BH, BT, BT}, opt); sc.tmp = fp(s_tmp);
  auto s_dAraw = torch::zeros({BH, BT, BT}, opt); sc.dAraw = fp(s_dAraw);
  auto s_dQE = torch::zeros({BH, BT, K}, opt); sc.dQE = fp(s_dQE);
  auto s_dP = torch::zeros({BH, BT, K}, opt); sc.dP = fp(s_dP);
  auto s_dw = torch::zeros({BH, BT, K}, opt); sc.dw = fp(s_dw);
  auto s_dkg = torch::zeros({BH, BT, K}, opt); sc.dkg = fp(s_dkg);

  k_bwd_recur<<<blocks, threads>>>(fp(qs), fp(kn), fp(gc), fp(v), fp(w),
      fp(Afull), fp(X), fp(Aqk), fp(vcorr), fp(Sentry), fp(beta_s),
      fp(do_), fp(dht), sc, fp(dv), fp(dh0), B, T, H, K, V, BT);
  k_bwd_pre<<<blocks, threads>>>(fp(q), fp(k), fp(qn), fp(kn), fp(rq), fp(rk),
      fp(beta_s), fp(ga), fp(A_log), sc.dgc, sc.dqs, sc.dkn, sc.dbeta_s,
      fp(dq), fp(dk), fp(dgr), fp(dbeta), fp(dA_log), fp(ddt_bias),
      (float)scale, B, T, H, K, BT);
  cudaDeviceSynchronize();
  return {dq, dk, dv, dgr, dbeta, dA_log, ddt_bias, dh0};
}
```

# 3 优化 1

一种直接的优化是：k_pre、k_wy都是chunk间独立的，那么可以一个block处理一个per (batch, head)，block内的每个线程处理一个chunk。k_recur里的Aq也是chunk独立的，剩余部分chunk有依赖，只能按照当前单线程处理。

```c++
// KDA chunk reference (CUDA, fp32) — chunk-parallel optimized variant.
//
// Optimization over kda_chunk_cuda.cu (which used one thread per (batch,head)):
//   grid  = B*H blocks, one block per (batch, head)
//   block = NT threads, one thread per chunk
//
// Stage dependency analysis:
//   * k_pre : per-time work (l2norm/beta/gate) is time-independent and the
//             cumsum is within-chunk only  -> chunks independent -> thread/chunk.
//   * k_wy  : each chunk's WY/UT transform depends only on that chunk's data
//             -> chunks independent -> thread/chunk.
//   * k_recur: Aqk[n] depends only on chunk n (parallel), but vcorr/o and the
//             S recurrence carry state across chunks -> all threads compute
//             their Aqk in parallel, __syncthreads(), then thread 0 runs the
//             serial chunk sweep.
//   * k_bwd_pre : reverse-cumsum/gate/beta/l2norm are per-chunk independent
//             -> thread/chunk (atomicAdd into dA_log/ddt_bias).
//   * k_bwd_recur : the reverse sweep carries dS backward across chunks
//             -> inherently serial -> thread 0 only.
//
// Assumes HV == H, fixed sequence length, fp32 throughout.

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

namespace {

constexpr float L2_EPS = 1e-6f;

__device__ inline float softplusf(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}
__device__ inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ inline int iTK(int bh, int t, int d, int T, int K) { return bh * T * K + t * K + d; }
__device__ inline int iTV(int bh, int t, int vd, int T, int V) { return bh * T * V + t * V + vd; }
__device__ inline int inTK(int b, int t, int h, int d, int T, int H, int K) {
  return ((b * T + t) * H + h) * K + d;
}
__device__ inline int inTV(int b, int t, int h, int vd, int T, int H, int V) {
  return ((b * T + t) * H + h) * V + vd;
}

// ================= FORWARD =================

// grid = B*H, block = NT threads (thread n owns chunk n).
__global__ void k_pre_opt(
    const float* q_raw, const float* k_raw, const float* g_raw,
    const float* beta_raw, const float* A_log, const float* dt_bias,
    float* qn, float* kn, float* qs, float* rq, float* rk, float* beta_s,
    float* ga, float* gc, float scale, int B, int T, int H, int K, int BT, int NT) {
  int bh = blockIdx.x, n = threadIdx.x;
  if (bh >= B * H || n >= NT) return;
  int b = bh / H, h = bh % H;
  float aexp = expf(A_log[h]);
  int base = n * BT;
  for (int c = 0; c < BT; ++c) {
    int t = base + c;
    float sq = 0.f, sk = 0.f;
    for (int d = 0; d < K; ++d) {
      float a = q_raw[inTK(b, t, h, d, T, H, K)]; sq += a * a;
      float cc = k_raw[inTK(b, t, h, d, T, H, K)]; sk += cc * cc;
    }
    float r_q = rsqrtf(sq + L2_EPS), r_k = rsqrtf(sk + L2_EPS);
    rq[bh * T + t] = r_q; rk[bh * T + t] = r_k;
    for (int d = 0; d < K; ++d) {
      float qv = q_raw[inTK(b, t, h, d, T, H, K)] * r_q;
      float kv = k_raw[inTK(b, t, h, d, T, H, K)] * r_k;
      qn[iTK(bh, t, d, T, K)] = qv;
      kn[iTK(bh, t, d, T, K)] = kv;
      qs[iTK(bh, t, d, T, K)] = qv * scale;
      float x = g_raw[inTK(b, t, h, d, T, H, K)] + dt_bias[h * K + d];
      ga[iTK(bh, t, d, T, K)] = -aexp * softplusf(x);
    }
    beta_s[bh * T + t] = sigmoidf(beta_raw[(b * T + t) * H + h]);
  }
  for (int d = 0; d < K; ++d) {
    float acc = 0.f;
    for (int c = 0; c < BT; ++c) {
      int t = base + c;
      acc += ga[iTK(bh, t, d, T, K)];
      gc[iTK(bh, t, d, T, K)] = acc;
    }
  }
}

__global__ void k_wy_opt(
    const float* v_in, const float* kn, const float* gc, const float* beta_s,
    float* X, float* Afull, float* w, float* u,
    int B, int T, int H, int K, int V, int BT, int NT) {
  int bh = blockIdx.x, n = threadIdx.x;
  if (bh >= B * H || n >= NT) return;
  int b = bh / H, h = bh % H;
  float* Xn = X + (bh * NT + n) * BT * BT;
  float* Af = Afull + (bh * NT + n) * BT * BT;
  int base = n * BT;
  for (int c = 0; c < BT * BT; ++c) Xn[c] = 0.f;
  for (int c = 0; c < BT; ++c) {
    int tc = base + c;
    for (int i = 0; i < c; ++i) {
      int ti = base + i;
      float inner = 0.f;
      for (int d = 0; d < K; ++d) {
        float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
        inner += kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
      }
      Xn[c * BT + i] = -beta_s[bh * T + tc] * inner;
    }
  }
  for (int c = 1; c < BT; ++c)
    for (int j = 0; j < c; ++j) {
      float acc = Xn[c * BT + j];
      for (int m = j + 1; m < c; ++m) acc += Xn[c * BT + m] * Xn[m * BT + j];
      Xn[c * BT + j] = acc;
    }
  for (int c = 0; c < BT; ++c)
    for (int i = 0; i < BT; ++i) {
      float xci = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
      Af[c * BT + i] = xci * beta_s[bh * T + base + i];
    }
  for (int c = 0; c < BT; ++c) {
    int tc = base + c;
    for (int d = 0; d < K; ++d) {
      float acc = 0.f;
      for (int i = 0; i < BT; ++i) {
        int ti = base + i;
        float kg = expf(gc[iTK(bh, ti, d, T, K)]) * kn[iTK(bh, ti, d, T, K)];
        acc += Af[c * BT + i] * kg;
      }
      w[iTK(bh, tc, d, T, K)] = acc;
    }
    for (int vd = 0; vd < V; ++vd) {
      float acc = 0.f;
      for (int i = 0; i < BT; ++i)
        acc += Af[c * BT + i] * v_in[inTV(b, base + i, h, vd, T, H, V)];
      u[iTV(bh, tc, vd, T, V)] = acc;
    }
  }
}

// block = NT threads: thread n computes Aqk[n] (parallel), then thread 0 runs
// the serial recurrence over chunks.
__global__ void k_recur_opt(
    const float* qs, const float* kn, const float* gc, const float* w,
    const float* u, const float* h0,
    float* Aqk, float* vcorr, float* Sentry, float* o_out, float* fs_out,
    int B, int T, int H, int K, int V, int BT, int NT) {
  int bh = blockIdx.x, n = threadIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H;
  // parallel: each thread builds Aqk for its chunk
  if (n < NT) {
    int base = n * BT;
    float* Aq = Aqk + (bh * NT + n) * BT * BT;
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float acc = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, tj, d, T, K)]);
          acc += qs[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, tj, d, T, K)];
        }
        Aq[c * BT + j] = acc;
      }
    }
  }
  __syncthreads();
  if (n != 0) return;
  // serial recurrence (thread 0)
  float* Se = Sentry + bh * (NT + 1) * K * V;
  for (int i = 0; i < K * V; ++i) Se[i] = h0[bh * K * V + i];
  for (int nn = 0; nn < NT; ++nn) {
    int base = nn * BT;
    float* S = Se + nn * K * V;
    float* Snew = Se + (nn + 1) * K * V;
    const float* Aq = Aqk + (bh * NT + nn) * BT * BT;
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float acc = u[iTV(bh, tc, vd, T, V)];
        for (int d = 0; d < K; ++d) acc -= w[iTK(bh, tc, d, T, K)] * S[d * V + vd];
        vcorr[iTV(bh, tc, vd, T, V)] = acc;
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float acc = 0.f;
        for (int d = 0; d < K; ++d)
          acc += qs[iTK(bh, tc, d, T, K)] * expf(gc[iTK(bh, tc, d, T, K)]) * S[d * V + vd];
        for (int j = 0; j <= c; ++j)
          acc += Aq[c * BT + j] * vcorr[iTV(bh, base + j, vd, T, V)];
        o_out[inTV(b, tc, h, vd, T, H, V)] = acc;
      }
    }
    int tlast = base + BT - 1;
    for (int d = 0; d < K; ++d) {
      float glast = gc[iTK(bh, tlast, d, T, K)], EL = expf(glast);
      for (int vd = 0; vd < V; ++vd) {
        float acc = S[d * V + vd] * EL;
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = expf(glast - gc[iTK(bh, tc, d, T, K)]) * kn[iTK(bh, tc, d, T, K)];
          acc += P * vcorr[iTV(bh, tc, vd, T, V)];
        }
        Snew[d * V + vd] = acc;
      }
    }
  }
  for (int i = 0; i < K * V; ++i) fs_out[bh * K * V + i] = Se[NT * K * V + i];
}

// ================= BACKWARD =================

struct BwdScratch {
  float *dgc, *dqs, *dkn, *dbeta_s;
  float *dS, *dS_entry, *dEL;
  float *dvcorr, *du;
  float *dAqk, *dAfull, *dX, *Xf, *tmp, *dAraw;
  float *dQE, *dP, *dw, *dkg;
};

// serial reverse sweep (thread 0). Carries dS across chunks.
__global__ void k_bwd_recur_opt(
    const float* qs, const float* kn, const float* gc, const float* v_in,
    const float* w, const float* Afull, const float* X, const float* Aqk,
    const float* vcorr, const float* Sentry, const float* beta_s,
    const float* do_in, const float* dht,
    BwdScratch sc, float* dv_out, float* dh0_out,
    int B, int T, int H, int K, int V, int BT) {
  int bh = blockIdx.x;
  if (bh >= B * H || threadIdx.x != 0) return;
  int b = bh / H, h = bh % H, NT = T / BT;

  float* dgc = sc.dgc;
  float* dqs = sc.dqs;
  float* dkn = sc.dkn;
  float* dbeta_s = sc.dbeta_s + bh * T;
  float* dS = sc.dS + bh * K * V;
  float* dS_entry = sc.dS_entry + bh * K * V;
  float* dEL = sc.dEL + bh * K;
  float* dvcorr = sc.dvcorr + bh * BT * V;
  float* du = sc.du + bh * BT * V;
  float* dAqk = sc.dAqk + bh * BT * BT;
  float* dAfull = sc.dAfull + bh * BT * BT;
  float* dX = sc.dX + bh * BT * BT;
  float* Xf = sc.Xf + bh * BT * BT;
  float* tmpm = sc.tmp + bh * BT * BT;
  float* dAraw = sc.dAraw + bh * BT * BT;
  float* dQE = sc.dQE + bh * BT * K;
  float* dP = sc.dP + bh * BT * K;
  float* dw = sc.dw + bh * BT * K;
  float* dkg = sc.dkg + bh * BT * K;

  for (int i = 0; i < T * K; ++i) {
    int idx = bh * T * K + i;
    dgc[idx] = 0.f; dqs[idx] = 0.f; dkn[idx] = 0.f;
  }
  for (int i = 0; i < T; ++i) dbeta_s[i] = 0.f;
  for (int t = 0; t < T; ++t)
    for (int vd = 0; vd < V; ++vd) dv_out[inTV(b, t, h, vd, T, H, V)] = 0.f;
  for (int i = 0; i < K * V; ++i) dS[i] = dht[bh * K * V + i];

  const float* Sentry_bh = Sentry + bh * (NT + 1) * K * V;

  for (int n = NT - 1; n >= 0; --n) {
    int base = n * BT, tlast = base + BT - 1;
    const float* Aq = Aqk + (bh * NT + n) * BT * BT;
    const float* Af = Afull + (bh * NT + n) * BT * BT;
    const float* Xn = X + (bh * NT + n) * BT * BT;
    const float* S = Sentry_bh + n * K * V;

    for (int i = 0; i < BT * V; ++i) { dvcorr[i] = 0.f; du[i] = 0.f; }
    for (int i = 0; i < BT * BT; ++i) { dAqk[i] = 0.f; dAfull[i] = 0.f; dX[i] = 0.f; }
    for (int i = 0; i < BT * K; ++i) { dQE[i] = 0.f; dP[i] = 0.f; dw[i] = 0.f; dkg[i] = 0.f; }
    for (int i = 0; i < K; ++i) dEL[i] = 0.f;
    for (int i = 0; i < K * V; ++i) dS_entry[i] = 0.f;

    for (int d = 0; d < K; ++d) {
      float EL = expf(gc[iTK(bh, tlast, d, T, K)]);
      for (int vd = 0; vd < V; ++vd) {
        float g = dS[d * V + vd];
        dS_entry[d * V + vd] += g * EL;
        dEL[d] += g * S[d * V + vd];
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = expf(gc[iTK(bh, tlast, d, T, K)] - gc[iTK(bh, tc, d, T, K)]) * kn[iTK(bh, tc, d, T, K)];
          dvcorr[c * V + vd] += P * g;
          dP[c * K + d] += g * vcorr[iTV(bh, tc, vd, T, V)];
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float god = do_in[inTV(b, tc, h, vd, T, H, V)];
        for (int d = 0; d < K; ++d) {
          dQE[c * K + d] += god * S[d * V + vd];
          dS_entry[d * V + vd] += qs[iTK(bh, tc, d, T, K)] * expf(gc[iTK(bh, tc, d, T, K)]) * god;
        }
        for (int j = 0; j <= c; ++j) {
          dAqk[c * BT + j] += god * vcorr[iTV(bh, base + j, vd, T, V)];
          dvcorr[j * V + vd] += Aq[c * BT + j] * god;
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float g = dvcorr[c * V + vd];
        du[c * V + vd] += g;
        for (int d = 0; d < K; ++d) {
          dw[c * K + d] += -g * S[d * V + vd];
          dS_entry[d * V + vd] += -w[iTK(bh, tc, d, T, K)] * g;
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float factor = expf(gc[iTK(bh, tlast, d, T, K)] - gc[iTK(bh, tc, d, T, K)]);
        float P = factor * kn[iTK(bh, tc, d, T, K)];
        float g = dP[c * K + d];
        dkn[iTK(bh, tc, d, T, K)] += g * factor;
        dgc[iTK(bh, tlast, d, T, K)] += g * P;
        dgc[iTK(bh, tc, d, T, K)] += -g * P;
      }
    }
    for (int d = 0; d < K; ++d)
      dgc[iTK(bh, tlast, d, T, K)] += dEL[d] * expf(gc[iTK(bh, tlast, d, T, K)]);
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float g = dAqk[c * BT + j];
        if (g == 0.f) continue;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, tj, d, T, K)]);
          float term = qs[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, tj, d, T, K)];
          dqs[iTK(bh, tc, d, T, K)] += g * f * kn[iTK(bh, tj, d, T, K)];
          dkn[iTK(bh, tj, d, T, K)] += g * qs[iTK(bh, tc, d, T, K)] * f;
          dgc[iTK(bh, tc, d, T, K)] += g * term;
          dgc[iTK(bh, tj, d, T, K)] += -g * term;
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float E = expf(gc[iTK(bh, tc, d, T, K)]);
        float g = dQE[c * K + d];
        dqs[iTK(bh, tc, d, T, K)] += g * E;
        dgc[iTK(bh, tc, d, T, K)] += g * qs[iTK(bh, tc, d, T, K)] * E;
      }
    }
    for (int c = 0; c < BT; ++c) {
      for (int d = 0; d < K; ++d) {
        float gwd = dw[c * K + d];
        if (gwd != 0.f)
          for (int i = 0; i < BT; ++i) {
            int ti = base + i;
            float kg = expf(gc[iTK(bh, ti, d, T, K)]) * kn[iTK(bh, ti, d, T, K)];
            dAfull[c * BT + i] += gwd * kg;
            dkg[i * K + d] += gwd * Af[c * BT + i];
          }
      }
      for (int vd = 0; vd < V; ++vd) {
        float gud = du[c * V + vd];
        for (int i = 0; i < BT; ++i) {
          dAfull[c * BT + i] += gud * v_in[inTV(b, base + i, h, vd, T, H, V)];
          dv_out[inTV(b, base + i, h, vd, T, H, V)] += gud * Af[c * BT + i];
        }
      }
    }
    for (int i = 0; i < BT; ++i) {
      int ti = base + i;
      for (int d = 0; d < K; ++d) {
        float E = expf(gc[iTK(bh, ti, d, T, K)]);
        float g = dkg[i * K + d];
        dkn[iTK(bh, ti, d, T, K)] += g * E;
        dgc[iTK(bh, ti, d, T, K)] += g * kn[iTK(bh, ti, d, T, K)] * E;
      }
    }
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i) {
        float xci = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
        float g = dAfull[c * BT + i];
        dbeta_s[base + i] += g * xci;
        dX[c * BT + i] = g * beta_s[bh * T + base + i];
      }
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i)
        Xf[c * BT + i] = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
    for (int a = 0; a < BT; ++a)
      for (int bb = 0; bb < BT; ++bb) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += Xf[m * BT + a] * dX[m * BT + bb];
        tmpm[a * BT + bb] = acc;
      }
    for (int a = 0; a < BT; ++a)
      for (int bb = 0; bb < BT; ++bb) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += tmpm[a * BT + m] * Xf[bb * BT + m];
        dAraw[a * BT + bb] = acc;
      }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float g = dAraw[c * BT + i];
        float inner = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          inner += kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
        }
        dbeta_s[tc] += g * (-inner);
        float dinner = g * (-beta_s[bh * T + tc]);
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          float term = kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
          dkn[iTK(bh, tc, d, T, K)] += dinner * f * kn[iTK(bh, ti, d, T, K)];
          dkn[iTK(bh, ti, d, T, K)] += dinner * kn[iTK(bh, tc, d, T, K)] * f;
          dgc[iTK(bh, tc, d, T, K)] += dinner * term;
          dgc[iTK(bh, ti, d, T, K)] += -dinner * term;
        }
      }
    }
    for (int i = 0; i < K * V; ++i) dS[i] = dS_entry[i];
  }
  for (int i = 0; i < K * V; ++i) dh0_out[bh * K * V + i] = dS[i];
}

// per-chunk independent: thread n owns chunk n.
__global__ void k_bwd_pre_opt(
    const float* q_raw, const float* k_raw, const float* qn, const float* kn,
    const float* rq, const float* rk, const float* beta_s, const float* ga,
    const float* A_log,
    const float* dgc, const float* dqs, const float* dkn, const float* dbeta_s,
    float* dq_raw, float* dk_raw, float* dg_raw, float* dbeta_raw,
    float* dA_log, float* ddt_bias, float scale,
    int B, int T, int H, int K, int BT, int NT) {
  int bh = blockIdx.x, n = threadIdx.x;
  if (bh >= B * H || n >= NT) return;
  int b = bh / H, h = bh % H;
  float aexp = expf(A_log[h]);
  int base = n * BT;

  float dA_acc = 0.f;
  for (int d = 0; d < K; ++d) {
    float acc = 0.f;
    for (int c = BT - 1; c >= 0; --c) {
      int t = base + c;
      acc += dgc[iTK(bh, t, d, T, K)];
      float gav = ga[iTK(bh, t, d, T, K)];
      float sp = -gav / aexp;
      float sig = 1.0f - expf(-sp);
      float dxin = acc * (-aexp) * sig;
      dg_raw[inTK(b, t, h, d, T, H, K)] = dxin;
      atomicAdd(&ddt_bias[h * K + d], dxin);
      dA_acc += acc * gav;
    }
  }
  atomicAdd(&dA_log[h], dA_acc);

  for (int c = 0; c < BT; ++c) {
    int t = base + c;
    float be = beta_s[bh * T + t];
    dbeta_raw[(b * T + t) * H + h] = dbeta_s[bh * T + t] * be * (1.0f - be);
  }

  for (int c = 0; c < BT; ++c) {
    int t = base + c;
    float r_q = rq[bh * T + t], r_k = rk[bh * T + t];
    float sdq = 0.f, sdk = 0.f;
    for (int d = 0; d < K; ++d) {
      float dqn = dqs[iTK(bh, t, d, T, K)] * scale;
      sdq += dqn * qn[iTK(bh, t, d, T, K)];
      sdk += dkn[iTK(bh, t, d, T, K)] * kn[iTK(bh, t, d, T, K)];
    }
    for (int d = 0; d < K; ++d) {
      float dqn = dqs[iTK(bh, t, d, T, K)] * scale;
      dq_raw[inTK(b, t, h, d, T, H, K)] = dqn * r_q - sdq * qn[iTK(bh, t, d, T, K)] * r_q;
      dk_raw[inTK(b, t, h, d, T, H, K)] =
          dkn[iTK(bh, t, d, T, K)] * r_k - sdk * kn[iTK(bh, t, d, T, K)] * r_k;
    }
  }
}

static inline float* fp(torch::Tensor& t) { return t.data_ptr<float>(); }

}  // namespace

std::vector<torch::Tensor> kda_cuda_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size) {
  auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);

  int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
  int BT = chunk_size, NT = T / BT, BH = B * H;

  auto o = torch::zeros({B, T, H, V}, opt);
  auto fs = torch::zeros({B, H, K, V}, opt);
  auto qn = torch::zeros({BH, T, K}, opt), kn = torch::zeros({BH, T, K}, opt);
  auto qs = torch::zeros({BH, T, K}, opt), ga = torch::zeros({BH, T, K}, opt);
  auto gc = torch::zeros({BH, T, K}, opt);
  auto rq = torch::zeros({BH, T}, opt), rk = torch::zeros({BH, T}, opt);
  auto beta_s = torch::zeros({BH, T}, opt);
  auto X = torch::zeros({BH, NT, BT, BT}, opt);
  auto Afull = torch::zeros({BH, NT, BT, BT}, opt);
  auto Aqk = torch::zeros({BH, NT, BT, BT}, opt);
  auto w = torch::zeros({BH, T, K}, opt), u = torch::zeros({BH, T, V}, opt);
  auto vcorr = torch::zeros({BH, T, V}, opt);
  auto Sentry = torch::zeros({BH, NT + 1, K, V}, opt);

  dim3 grid(BH), block(NT);
  k_pre_opt<<<grid, block>>>(fp(q), fp(k), fp(g), fp(beta), fp(A_log),
      fp(dt_bias), fp(qn), fp(kn), fp(qs), fp(rq), fp(rk), fp(beta_s),
      fp(ga), fp(gc), (float)scale, B, T, H, K, BT, NT);
  k_wy_opt<<<grid, block>>>(fp(v), fp(kn), fp(gc), fp(beta_s), fp(X),
      fp(Afull), fp(w), fp(u), B, T, H, K, V, BT, NT);
  k_recur_opt<<<grid, block>>>(fp(qs), fp(kn), fp(gc), fp(w), fp(u),
      fp(initial_state), fp(Aqk), fp(vcorr), fp(Sentry), fp(o), fp(fs),
      B, T, H, K, V, BT, NT);
  cudaDeviceSynchronize();
  return {o, fs};
}

std::vector<torch::Tensor> kda_cuda_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size,
    torch::Tensor do_, torch::Tensor dht) {
  auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);
  do_ = do_.contiguous().to(torch::kFloat32);
  dht = dht.contiguous().to(torch::kFloat32);

  int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
  int BT = chunk_size, NT = T / BT, BH = B * H;

  auto qn = torch::zeros({BH, T, K}, opt), kn = torch::zeros({BH, T, K}, opt);
  auto qs = torch::zeros({BH, T, K}, opt), ga = torch::zeros({BH, T, K}, opt);
  auto gc = torch::zeros({BH, T, K}, opt);
  auto rq = torch::zeros({BH, T}, opt), rk = torch::zeros({BH, T}, opt);
  auto beta_s = torch::zeros({BH, T}, opt);
  auto X = torch::zeros({BH, NT, BT, BT}, opt);
  auto Afull = torch::zeros({BH, NT, BT, BT}, opt);
  auto Aqk = torch::zeros({BH, NT, BT, BT}, opt);
  auto w = torch::zeros({BH, T, K}, opt), u = torch::zeros({BH, T, V}, opt);
  auto vcorr = torch::zeros({BH, T, V}, opt);
  auto Sentry = torch::zeros({BH, NT + 1, K, V}, opt);
  auto o = torch::zeros({B, T, H, V}, opt), fs = torch::zeros({B, H, K, V}, opt);

  dim3 grid(BH), block(NT);
  k_pre_opt<<<grid, block>>>(fp(q), fp(k), fp(g), fp(beta), fp(A_log),
      fp(dt_bias), fp(qn), fp(kn), fp(qs), fp(rq), fp(rk), fp(beta_s),
      fp(ga), fp(gc), (float)scale, B, T, H, K, BT, NT);
  k_wy_opt<<<grid, block>>>(fp(v), fp(kn), fp(gc), fp(beta_s), fp(X),
      fp(Afull), fp(w), fp(u), B, T, H, K, V, BT, NT);
  k_recur_opt<<<grid, block>>>(fp(qs), fp(kn), fp(gc), fp(w), fp(u),
      fp(initial_state), fp(Aqk), fp(vcorr), fp(Sentry), fp(o), fp(fs),
      B, T, H, K, V, BT, NT);

  auto dq = torch::zeros_like(q), dk = torch::zeros_like(k);
  auto dv = torch::zeros_like(v), dgr = torch::zeros_like(g);
  auto dbeta = torch::zeros_like(beta);
  auto dA_log = torch::zeros_like(A_log), ddt_bias = torch::zeros_like(dt_bias);
  auto dh0 = torch::zeros_like(initial_state);

  BwdScratch sc;
  auto s_dgc = torch::zeros({BH, T, K}, opt); sc.dgc = fp(s_dgc);
  auto s_dqs = torch::zeros({BH, T, K}, opt); sc.dqs = fp(s_dqs);
  auto s_dkn = torch::zeros({BH, T, K}, opt); sc.dkn = fp(s_dkn);
  auto s_dbeta_s = torch::zeros({BH, T}, opt); sc.dbeta_s = fp(s_dbeta_s);
  auto s_dS = torch::zeros({BH, K, V}, opt); sc.dS = fp(s_dS);
  auto s_dS_entry = torch::zeros({BH, K, V}, opt); sc.dS_entry = fp(s_dS_entry);
  auto s_dEL = torch::zeros({BH, K}, opt); sc.dEL = fp(s_dEL);
  auto s_dvcorr = torch::zeros({BH, BT, V}, opt); sc.dvcorr = fp(s_dvcorr);
  auto s_du = torch::zeros({BH, BT, V}, opt); sc.du = fp(s_du);
  auto s_dAqk = torch::zeros({BH, BT, BT}, opt); sc.dAqk = fp(s_dAqk);
  auto s_dAfull = torch::zeros({BH, BT, BT}, opt); sc.dAfull = fp(s_dAfull);
  auto s_dX = torch::zeros({BH, BT, BT}, opt); sc.dX = fp(s_dX);
  auto s_Xf = torch::zeros({BH, BT, BT}, opt); sc.Xf = fp(s_Xf);
  auto s_tmp = torch::zeros({BH, BT, BT}, opt); sc.tmp = fp(s_tmp);
  auto s_dAraw = torch::zeros({BH, BT, BT}, opt); sc.dAraw = fp(s_dAraw);
  auto s_dQE = torch::zeros({BH, BT, K}, opt); sc.dQE = fp(s_dQE);
  auto s_dP = torch::zeros({BH, BT, K}, opt); sc.dP = fp(s_dP);
  auto s_dw = torch::zeros({BH, BT, K}, opt); sc.dw = fp(s_dw);
  auto s_dkg = torch::zeros({BH, BT, K}, opt); sc.dkg = fp(s_dkg);

  k_bwd_recur_opt<<<grid, block>>>(fp(qs), fp(kn), fp(gc), fp(v), fp(w),
      fp(Afull), fp(X), fp(Aqk), fp(vcorr), fp(Sentry), fp(beta_s),
      fp(do_), fp(dht), sc, fp(dv), fp(dh0), B, T, H, K, V, BT);
  k_bwd_pre_opt<<<grid, block>>>(fp(q), fp(k), fp(qn), fp(kn), fp(rq), fp(rk),
      fp(beta_s), fp(ga), fp(A_log), sc.dgc, sc.dqs, sc.dkn, sc.dbeta_s,
      fp(dq), fp(dk), fp(dgr), fp(dbeta), fp(dA_log), fp(ddt_bias),
      (float)scale, B, T, H, K, BT, NT);
  cudaDeviceSynchronize();
  return {dq, dk, dv, dgr, dbeta, dA_log, ddt_bias, dh0};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &kda_cuda_fwd, "KDA chunk forward (CUDA, chunk-parallel)");
  m.def("bwd", &kda_cuda_bwd, "KDA chunk backward (CUDA, chunk-parallel)");
}
```

# 4 优化 2

k_pre、k_wy都是chunk间独立的，那么可以一个block处理一个per (batch, head)，block内的每个warp（32线程）处理一个chunk，chunk内K或者V维度分块（K/warp），BT维度不分，warp依次处理每K/V维度的个分块，warp内线程顺序处理即可。k_recur，有chunk依赖，用一个block处理一个chunk，block内每个线程处理一个k/v维度，block直接串行。

```c++
// KDA chunk reference (CUDA, fp32) — warp/block-parallel optimized variant (v2).
//
// Over v1 (kda_chunk_cuda_opt.cu, 1 thread/chunk):
//   * k_pre / k_wy / k_recur_aqk : grid = B*H blocks; one WARP (32 lanes) per
//     chunk (warps stride over chunks). Lanes split the feature dim (K or V);
//     BT is looped. K-reductions use warp-shuffle. -> 32x more threads/chunk,
//     coalesced loads.
//   * k_recur_seq : one BLOCK per (batch,head); thread = one v-dim (vd). The
//     block loops chunks SERIALLY (the S carry stays in the block), threads
//     parallelize the K/V inner loops. NOTE: CUDA does not order blocks, so the
//     chunk dependency is serialized *inside* one block, not across blocks.
//   * backward : same structure as v1 (chunk-parallel k_bwd_pre; serial
//     k_bwd_recur on thread 0, since dS carries backward across chunks).
//
// Assumes HV == H, fixed length, fp32, chunk_size BT <= 64.

#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

namespace {

constexpr float L2_EPS = 1e-6f;

__device__ inline float softplusf(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return expf(x);
  return log1pf(expf(x));
}
__device__ inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ inline float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ inline int iTK(int bh, int t, int d, int T, int K) { return bh * T * K + t * K + d; }
__device__ inline int iTV(int bh, int t, int vd, int T, int V) { return bh * T * V + t * V + vd; }
__device__ inline int inTK(int b, int t, int h, int d, int T, int H, int K) {
  return ((b * T + t) * H + h) * K + d;
}
__device__ inline int inTV(int b, int t, int h, int vd, int T, int H, int V) {
  return ((b * T + t) * H + h) * V + vd;
}

// ================= FORWARD =================

// grid = B*H ; block = nwarps*32 ; warp w owns chunks {w, w+nwarps, ...}.
__global__ void k_pre_v2(
    const float* q_raw, const float* k_raw, const float* g_raw,
    const float* beta_raw, const float* A_log, const float* dt_bias,
    float* qn, float* kn, float* qs, float* rq, float* rk, float* beta_s,
    float* ga, float* gc, float scale, int B, int T, int H, int K, int BT, int NT) {
  int bh = blockIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  float aexp = expf(A_log[h]);
  for (int n = warp; n < NT; n += nwarps) {
    int base = n * BT;
    for (int c = 0; c < BT; ++c) {
      int t = base + c;
      float sq = 0.f, sk = 0.f;
      for (int d = lane; d < K; d += 32) {
        float a = q_raw[inTK(b, t, h, d, T, H, K)]; sq += a * a;
        float cc = k_raw[inTK(b, t, h, d, T, H, K)]; sk += cc * cc;
      }
      sq = warp_sum(sq); sk = warp_sum(sk);
      float r_q = rsqrtf(sq + L2_EPS), r_k = rsqrtf(sk + L2_EPS);
      if (lane == 0) { rq[bh * T + t] = r_q; rk[bh * T + t] = r_k; }
      for (int d = lane; d < K; d += 32) {
        float qv = q_raw[inTK(b, t, h, d, T, H, K)] * r_q;
        float kv = k_raw[inTK(b, t, h, d, T, H, K)] * r_k;
        qn[iTK(bh, t, d, T, K)] = qv;
        kn[iTK(bh, t, d, T, K)] = kv;
        qs[iTK(bh, t, d, T, K)] = qv * scale;
        float x = g_raw[inTK(b, t, h, d, T, H, K)] + dt_bias[h * K + d];
        ga[iTK(bh, t, d, T, K)] = -aexp * softplusf(x);
      }
      if (lane == 0) beta_s[bh * T + t] = sigmoidf(beta_raw[(b * T + t) * H + h]);
    }
    for (int d = lane; d < K; d += 32) {
      float acc = 0.f;
      for (int c = 0; c < BT; ++c) {
        int t = base + c;
        acc += ga[iTK(bh, t, d, T, K)];
        gc[iTK(bh, t, d, T, K)] = acc;
      }
    }
  }
}

// warp per chunk. K-reductions over lanes; triangular inverse parallel over j
// (rows sequential) using register snapshot to avoid intra-row races (BT<=64).
__global__ void k_wy_v2(
    const float* v_in, const float* kn, const float* gc, const float* beta_s,
    float* X, float* Afull, float* w, float* u,
    int B, int T, int H, int K, int V, int BT, int NT) {
  int bh = blockIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  for (int n = warp; n < NT; n += nwarps) {
    float* Xn = X + (bh * NT + n) * BT * BT;
    float* Af = Afull + (bh * NT + n) * BT * BT;
    int base = n * BT;
    for (int idx = lane; idx < BT * BT; idx += 32) Xn[idx] = 0.f;
    __syncwarp();
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float inner = 0.f;
        for (int d = lane; d < K; d += 32) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          inner += kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
        }
        inner = warp_sum(inner);
        if (lane == 0) Xn[c * BT + i] = -beta_s[bh * T + tc] * inner;
      }
    }
    __syncwarp();
    // forward substitution: rows c sequential; lanes own j (and j+32).
    for (int c = 1; c < BT; ++c) {
      int j0 = lane, j1 = lane + 32;
      float a0 = 0.f, a1 = 0.f;
      if (j0 < c) {
        a0 = Xn[c * BT + j0];
        for (int m = j0 + 1; m < c; ++m) a0 += Xn[c * BT + m] * Xn[m * BT + j0];
      }
      if (j1 < c) {
        a1 = Xn[c * BT + j1];
        for (int m = j1 + 1; m < c; ++m) a1 += Xn[c * BT + m] * Xn[m * BT + j1];
      }
      __syncwarp();
      if (j0 < c) Xn[c * BT + j0] = a0;
      if (j1 < c) Xn[c * BT + j1] = a1;
      __syncwarp();
    }
    for (int idx = lane; idx < BT * BT; idx += 32) {
      int c = idx / BT, i = idx % BT;
      float xci = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
      Af[idx] = xci * beta_s[bh * T + base + i];
    }
    __syncwarp();
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = lane; d < K; d += 32) {
        float acc = 0.f;
        for (int i = 0; i < BT; ++i) {
          int ti = base + i;
          float kg = expf(gc[iTK(bh, ti, d, T, K)]) * kn[iTK(bh, ti, d, T, K)];
          acc += Af[c * BT + i] * kg;
        }
        w[iTK(bh, tc, d, T, K)] = acc;
      }
      for (int vd = lane; vd < V; vd += 32) {
        float acc = 0.f;
        for (int i = 0; i < BT; ++i)
          acc += Af[c * BT + i] * v_in[inTV(b, base + i, h, vd, T, H, V)];
        u[iTV(bh, tc, vd, T, V)] = acc;
      }
    }
  }
}

// warp per chunk: Aqk[c,j] = sum_d qs*exp(gc[c]-gc[j])*kn (j<=c).
__global__ void k_aqk_v2(
    const float* qs, const float* kn, const float* gc, float* Aqk,
    int B, int T, int H, int K, int BT, int NT) {
  int bh = blockIdx.x;
  if (bh >= B * H) return;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
  for (int n = warp; n < NT; n += nwarps) {
    int base = n * BT;
    float* Aq = Aqk + (bh * NT + n) * BT * BT;
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float acc = 0.f;
        for (int d = lane; d < K; d += 32) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, tj, d, T, K)]);
          acc += qs[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, tj, d, T, K)];
        }
        acc = warp_sum(acc);
        if (lane == 0) Aq[c * BT + j] = acc;
      }
    }
  }
}

// one block per (b,h); thread = vd. Loops chunks serially (S carry in block).
__global__ void k_recur_seq_v2(
    const float* qs, const float* kn, const float* gc, const float* w,
    const float* u, const float* h0, const float* Aqk,
    float* vcorr, float* Sentry, float* o_out, float* fs_out,
    int B, int T, int H, int K, int V, int BT, int NT) {
  int bh = blockIdx.x;
  if (bh >= B * H) return;
  int b = bh / H, h = bh % H, vd = threadIdx.x;
  float* Se = Sentry + bh * (NT + 1) * K * V;
  if (vd < V)
    for (int d = 0; d < K; ++d) Se[d * V + vd] = h0[bh * K * V + d * V + vd];
  __syncthreads();
  for (int n = 0; n < NT; ++n) {
    int base = n * BT;
    float* S = Se + n * K * V;
    float* Snew = Se + (n + 1) * K * V;
    const float* Aq = Aqk + (bh * NT + n) * BT * BT;
    if (vd < V)
      for (int c = 0; c < BT; ++c) {
        int tc = base + c;
        float acc = u[iTV(bh, tc, vd, T, V)];
        for (int d = 0; d < K; ++d) acc -= w[iTK(bh, tc, d, T, K)] * S[d * V + vd];
        vcorr[iTV(bh, tc, vd, T, V)] = acc;
      }
    __syncthreads();
    if (vd < V)
      for (int c = 0; c < BT; ++c) {
        int tc = base + c;
        float acc = 0.f;
        for (int d = 0; d < K; ++d)
          acc += qs[iTK(bh, tc, d, T, K)] * expf(gc[iTK(bh, tc, d, T, K)]) * S[d * V + vd];
        for (int j = 0; j <= c; ++j)
          acc += Aq[c * BT + j] * vcorr[iTV(bh, base + j, vd, T, V)];
        o_out[inTV(b, tc, h, vd, T, H, V)] = acc;
      }
    int tlast = base + BT - 1;
    if (vd < V)
      for (int d = 0; d < K; ++d) {
        float glast = gc[iTK(bh, tlast, d, T, K)], EL = expf(glast);
        float acc = S[d * V + vd] * EL;
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = expf(glast - gc[iTK(bh, tc, d, T, K)]) * kn[iTK(bh, tc, d, T, K)];
          acc += P * vcorr[iTV(bh, tc, vd, T, V)];
        }
        Snew[d * V + vd] = acc;
      }
    __syncthreads();
  }
  if (vd < V)
    for (int d = 0; d < K; ++d) fs_out[bh * K * V + d * V + vd] = Se[NT * K * V + d * V + vd];
}

// ================= BACKWARD (same structure as v1) =================

struct BwdScratch {
  float *dgc, *dqs, *dkn, *dbeta_s;
  float *dS, *dS_entry, *dEL;
  float *dvcorr, *du;
  float *dAqk, *dAfull, *dX, *Xf, *tmp, *dAraw;
  float *dQE, *dP, *dw, *dkg;
};

// serial reverse sweep (thread 0). Carries dS across chunks.
__global__ void k_bwd_recur_v2(
    const float* qs, const float* kn, const float* gc, const float* v_in,
    const float* w, const float* Afull, const float* X, const float* Aqk,
    const float* vcorr, const float* Sentry, const float* beta_s,
    const float* do_in, const float* dht,
    BwdScratch sc, float* dv_out, float* dh0_out,
    int B, int T, int H, int K, int V, int BT) {
  int bh = blockIdx.x;
  if (bh >= B * H || threadIdx.x != 0) return;
  int b = bh / H, h = bh % H, NT = T / BT;

  float* dgc = sc.dgc;
  float* dqs = sc.dqs;
  float* dkn = sc.dkn;
  float* dbeta_s = sc.dbeta_s + bh * T;
  float* dS = sc.dS + bh * K * V;
  float* dS_entry = sc.dS_entry + bh * K * V;
  float* dEL = sc.dEL + bh * K;
  float* dvcorr = sc.dvcorr + bh * BT * V;
  float* du = sc.du + bh * BT * V;
  float* dAqk = sc.dAqk + bh * BT * BT;
  float* dAfull = sc.dAfull + bh * BT * BT;
  float* dX = sc.dX + bh * BT * BT;
  float* Xf = sc.Xf + bh * BT * BT;
  float* tmpm = sc.tmp + bh * BT * BT;
  float* dAraw = sc.dAraw + bh * BT * BT;
  float* dQE = sc.dQE + bh * BT * K;
  float* dP = sc.dP + bh * BT * K;
  float* dw = sc.dw + bh * BT * K;
  float* dkg = sc.dkg + bh * BT * K;

  for (int i = 0; i < T * K; ++i) {
    int idx = bh * T * K + i;
    dgc[idx] = 0.f; dqs[idx] = 0.f; dkn[idx] = 0.f;
  }
  for (int i = 0; i < T; ++i) dbeta_s[i] = 0.f;
  for (int t = 0; t < T; ++t)
    for (int vd = 0; vd < V; ++vd) dv_out[inTV(b, t, h, vd, T, H, V)] = 0.f;
  for (int i = 0; i < K * V; ++i) dS[i] = dht[bh * K * V + i];

  const float* Sentry_bh = Sentry + bh * (NT + 1) * K * V;

  for (int n = NT - 1; n >= 0; --n) {
    int base = n * BT, tlast = base + BT - 1;
    const float* Aq = Aqk + (bh * NT + n) * BT * BT;
    const float* Af = Afull + (bh * NT + n) * BT * BT;
    const float* Xn = X + (bh * NT + n) * BT * BT;
    const float* S = Sentry_bh + n * K * V;

    for (int i = 0; i < BT * V; ++i) { dvcorr[i] = 0.f; du[i] = 0.f; }
    for (int i = 0; i < BT * BT; ++i) { dAqk[i] = 0.f; dAfull[i] = 0.f; dX[i] = 0.f; }
    for (int i = 0; i < BT * K; ++i) { dQE[i] = 0.f; dP[i] = 0.f; dw[i] = 0.f; dkg[i] = 0.f; }
    for (int i = 0; i < K; ++i) dEL[i] = 0.f;
    for (int i = 0; i < K * V; ++i) dS_entry[i] = 0.f;

    for (int d = 0; d < K; ++d) {
      float EL = expf(gc[iTK(bh, tlast, d, T, K)]);
      for (int vd = 0; vd < V; ++vd) {
        float g = dS[d * V + vd];
        dS_entry[d * V + vd] += g * EL;
        dEL[d] += g * S[d * V + vd];
        for (int c = 0; c < BT; ++c) {
          int tc = base + c;
          float P = expf(gc[iTK(bh, tlast, d, T, K)] - gc[iTK(bh, tc, d, T, K)]) * kn[iTK(bh, tc, d, T, K)];
          dvcorr[c * V + vd] += P * g;
          dP[c * K + d] += g * vcorr[iTV(bh, tc, vd, T, V)];
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float god = do_in[inTV(b, tc, h, vd, T, H, V)];
        for (int d = 0; d < K; ++d) {
          dQE[c * K + d] += god * S[d * V + vd];
          dS_entry[d * V + vd] += qs[iTK(bh, tc, d, T, K)] * expf(gc[iTK(bh, tc, d, T, K)]) * god;
        }
        for (int j = 0; j <= c; ++j) {
          dAqk[c * BT + j] += god * vcorr[iTV(bh, base + j, vd, T, V)];
          dvcorr[j * V + vd] += Aq[c * BT + j] * god;
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int vd = 0; vd < V; ++vd) {
        float g = dvcorr[c * V + vd];
        du[c * V + vd] += g;
        for (int d = 0; d < K; ++d) {
          dw[c * K + d] += -g * S[d * V + vd];
          dS_entry[d * V + vd] += -w[iTK(bh, tc, d, T, K)] * g;
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float factor = expf(gc[iTK(bh, tlast, d, T, K)] - gc[iTK(bh, tc, d, T, K)]);
        float P = factor * kn[iTK(bh, tc, d, T, K)];
        float g = dP[c * K + d];
        dkn[iTK(bh, tc, d, T, K)] += g * factor;
        dgc[iTK(bh, tlast, d, T, K)] += g * P;
        dgc[iTK(bh, tc, d, T, K)] += -g * P;
      }
    }
    for (int d = 0; d < K; ++d)
      dgc[iTK(bh, tlast, d, T, K)] += dEL[d] * expf(gc[iTK(bh, tlast, d, T, K)]);
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int j = 0; j <= c; ++j) {
        int tj = base + j;
        float g = dAqk[c * BT + j];
        if (g == 0.f) continue;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, tj, d, T, K)]);
          float term = qs[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, tj, d, T, K)];
          dqs[iTK(bh, tc, d, T, K)] += g * f * kn[iTK(bh, tj, d, T, K)];
          dkn[iTK(bh, tj, d, T, K)] += g * qs[iTK(bh, tc, d, T, K)] * f;
          dgc[iTK(bh, tc, d, T, K)] += g * term;
          dgc[iTK(bh, tj, d, T, K)] += -g * term;
        }
      }
    }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int d = 0; d < K; ++d) {
        float E = expf(gc[iTK(bh, tc, d, T, K)]);
        float g = dQE[c * K + d];
        dqs[iTK(bh, tc, d, T, K)] += g * E;
        dgc[iTK(bh, tc, d, T, K)] += g * qs[iTK(bh, tc, d, T, K)] * E;
      }
    }
    for (int c = 0; c < BT; ++c) {
      for (int d = 0; d < K; ++d) {
        float gwd = dw[c * K + d];
        if (gwd != 0.f)
          for (int i = 0; i < BT; ++i) {
            int ti = base + i;
            float kg = expf(gc[iTK(bh, ti, d, T, K)]) * kn[iTK(bh, ti, d, T, K)];
            dAfull[c * BT + i] += gwd * kg;
            dkg[i * K + d] += gwd * Af[c * BT + i];
          }
      }
      for (int vd = 0; vd < V; ++vd) {
        float gud = du[c * V + vd];
        for (int i = 0; i < BT; ++i) {
          dAfull[c * BT + i] += gud * v_in[inTV(b, base + i, h, vd, T, H, V)];
          dv_out[inTV(b, base + i, h, vd, T, H, V)] += gud * Af[c * BT + i];
        }
      }
    }
    for (int i = 0; i < BT; ++i) {
      int ti = base + i;
      for (int d = 0; d < K; ++d) {
        float E = expf(gc[iTK(bh, ti, d, T, K)]);
        float g = dkg[i * K + d];
        dkn[iTK(bh, ti, d, T, K)] += g * E;
        dgc[iTK(bh, ti, d, T, K)] += g * kn[iTK(bh, ti, d, T, K)] * E;
      }
    }
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i) {
        float xci = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
        float g = dAfull[c * BT + i];
        dbeta_s[base + i] += g * xci;
        dX[c * BT + i] = g * beta_s[bh * T + base + i];
      }
    for (int c = 0; c < BT; ++c)
      for (int i = 0; i < BT; ++i)
        Xf[c * BT + i] = Xn[c * BT + i] + (c == i ? 1.0f : 0.0f);
    for (int a = 0; a < BT; ++a)
      for (int bb = 0; bb < BT; ++bb) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += Xf[m * BT + a] * dX[m * BT + bb];
        tmpm[a * BT + bb] = acc;
      }
    for (int a = 0; a < BT; ++a)
      for (int bb = 0; bb < BT; ++bb) {
        float acc = 0.f;
        for (int m = 0; m < BT; ++m) acc += tmpm[a * BT + m] * Xf[bb * BT + m];
        dAraw[a * BT + bb] = acc;
      }
    for (int c = 0; c < BT; ++c) {
      int tc = base + c;
      for (int i = 0; i < c; ++i) {
        int ti = base + i;
        float g = dAraw[c * BT + i];
        float inner = 0.f;
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          inner += kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
        }
        dbeta_s[tc] += g * (-inner);
        float dinner = g * (-beta_s[bh * T + tc]);
        for (int d = 0; d < K; ++d) {
          float f = expf(gc[iTK(bh, tc, d, T, K)] - gc[iTK(bh, ti, d, T, K)]);
          float term = kn[iTK(bh, tc, d, T, K)] * f * kn[iTK(bh, ti, d, T, K)];
          dkn[iTK(bh, tc, d, T, K)] += dinner * f * kn[iTK(bh, ti, d, T, K)];
          dkn[iTK(bh, ti, d, T, K)] += dinner * kn[iTK(bh, tc, d, T, K)] * f;
          dgc[iTK(bh, tc, d, T, K)] += dinner * term;
          dgc[iTK(bh, ti, d, T, K)] += -dinner * term;
        }
      }
    }
    for (int i = 0; i < K * V; ++i) dS[i] = dS_entry[i];
  }
  for (int i = 0; i < K * V; ++i) dh0_out[bh * K * V + i] = dS[i];
}

// per-chunk independent: thread n owns chunk n.
__global__ void k_bwd_pre_v2(
    const float* q_raw, const float* k_raw, const float* qn, const float* kn,
    const float* rq, const float* rk, const float* beta_s, const float* ga,
    const float* A_log,
    const float* dgc, const float* dqs, const float* dkn, const float* dbeta_s,
    float* dq_raw, float* dk_raw, float* dg_raw, float* dbeta_raw,
    float* dA_log, float* ddt_bias, float scale,
    int B, int T, int H, int K, int BT, int NT) {
  int bh = blockIdx.x, n = threadIdx.x;
  if (bh >= B * H || n >= NT) return;
  int b = bh / H, h = bh % H;
  float aexp = expf(A_log[h]);
  int base = n * BT;

  float dA_acc = 0.f;
  for (int d = 0; d < K; ++d) {
    float acc = 0.f;
    for (int c = BT - 1; c >= 0; --c) {
      int t = base + c;
      acc += dgc[iTK(bh, t, d, T, K)];
      float gav = ga[iTK(bh, t, d, T, K)];
      float sp = -gav / aexp;
      float sig = 1.0f - expf(-sp);
      float dxin = acc * (-aexp) * sig;
      dg_raw[inTK(b, t, h, d, T, H, K)] = dxin;
      atomicAdd(&ddt_bias[h * K + d], dxin);
      dA_acc += acc * gav;
    }
  }
  atomicAdd(&dA_log[h], dA_acc);

  for (int c = 0; c < BT; ++c) {
    int t = base + c;
    float be = beta_s[bh * T + t];
    dbeta_raw[(b * T + t) * H + h] = dbeta_s[bh * T + t] * be * (1.0f - be);
  }

  for (int c = 0; c < BT; ++c) {
    int t = base + c;
    float r_q = rq[bh * T + t], r_k = rk[bh * T + t];
    float sdq = 0.f, sdk = 0.f;
    for (int d = 0; d < K; ++d) {
      float dqn = dqs[iTK(bh, t, d, T, K)] * scale;
      sdq += dqn * qn[iTK(bh, t, d, T, K)];
      sdk += dkn[iTK(bh, t, d, T, K)] * kn[iTK(bh, t, d, T, K)];
    }
    for (int d = 0; d < K; ++d) {
      float dqn = dqs[iTK(bh, t, d, T, K)] * scale;
      dq_raw[inTK(b, t, h, d, T, H, K)] = dqn * r_q - sdq * qn[iTK(bh, t, d, T, K)] * r_q;
      dk_raw[inTK(b, t, h, d, T, H, K)] =
          dkn[iTK(bh, t, d, T, K)] * r_k - sdk * kn[iTK(bh, t, d, T, K)] * r_k;
    }
  }
}

static inline float* fp(torch::Tensor& t) { return t.data_ptr<float>(); }

}  // namespace

// ---------------- host launchers ----------------

static int fwd_block_threads(int NT) {
  int warps = NT < 32 ? NT : 32;  // up to 32 warps; warps stride over chunks
  if (warps < 1) warps = 1;
  return warps * 32;
}

std::vector<torch::Tensor> kda_cuda_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size) {
  auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);

  int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
  int BT = chunk_size, NT = T / BT, BH = B * H;

  auto o = torch::zeros({B, T, H, V}, opt);
  auto fs = torch::zeros({B, H, K, V}, opt);
  auto qn = torch::zeros({BH, T, K}, opt), kn = torch::zeros({BH, T, K}, opt);
  auto qs = torch::zeros({BH, T, K}, opt), ga = torch::zeros({BH, T, K}, opt);
  auto gc = torch::zeros({BH, T, K}, opt);
  auto rq = torch::zeros({BH, T}, opt), rk = torch::zeros({BH, T}, opt);
  auto beta_s = torch::zeros({BH, T}, opt);
  auto X = torch::zeros({BH, NT, BT, BT}, opt);
  auto Afull = torch::zeros({BH, NT, BT, BT}, opt);
  auto Aqk = torch::zeros({BH, NT, BT, BT}, opt);
  auto w = torch::zeros({BH, T, K}, opt), u = torch::zeros({BH, T, V}, opt);
  auto vcorr = torch::zeros({BH, T, V}, opt);
  auto Sentry = torch::zeros({BH, NT + 1, K, V}, opt);

  int wth = fwd_block_threads(NT);
  k_pre_v2<<<BH, wth>>>(fp(q), fp(k), fp(g), fp(beta), fp(A_log),
      fp(dt_bias), fp(qn), fp(kn), fp(qs), fp(rq), fp(rk), fp(beta_s),
      fp(ga), fp(gc), (float)scale, B, T, H, K, BT, NT);
  k_wy_v2<<<BH, wth>>>(fp(v), fp(kn), fp(gc), fp(beta_s), fp(X),
      fp(Afull), fp(w), fp(u), B, T, H, K, V, BT, NT);
  k_aqk_v2<<<BH, wth>>>(fp(qs), fp(kn), fp(gc), fp(Aqk), B, T, H, K, BT, NT);
  k_recur_seq_v2<<<BH, V>>>(fp(qs), fp(kn), fp(gc), fp(w), fp(u),
      fp(initial_state), fp(Aqk), fp(vcorr), fp(Sentry), fp(o), fp(fs),
      B, T, H, K, V, BT, NT);
  cudaDeviceSynchronize();
  return {o, fs};
}

std::vector<torch::Tensor> kda_cuda_bwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g,
    torch::Tensor beta, torch::Tensor A_log, torch::Tensor dt_bias,
    double scale, torch::Tensor initial_state, int64_t chunk_size,
    torch::Tensor do_, torch::Tensor dht) {
  auto opt = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
  q = q.contiguous().to(torch::kFloat32);
  k = k.contiguous().to(torch::kFloat32);
  v = v.contiguous().to(torch::kFloat32);
  g = g.contiguous().to(torch::kFloat32);
  beta = beta.contiguous().to(torch::kFloat32);
  A_log = A_log.contiguous().to(torch::kFloat32);
  dt_bias = dt_bias.contiguous().to(torch::kFloat32);
  initial_state = initial_state.contiguous().to(torch::kFloat32);
  do_ = do_.contiguous().to(torch::kFloat32);
  dht = dht.contiguous().to(torch::kFloat32);

  int B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3), V = v.size(3);
  int BT = chunk_size, NT = T / BT, BH = B * H;

  auto qn = torch::zeros({BH, T, K}, opt), kn = torch::zeros({BH, T, K}, opt);
  auto qs = torch::zeros({BH, T, K}, opt), ga = torch::zeros({BH, T, K}, opt);
  auto gc = torch::zeros({BH, T, K}, opt);
  auto rq = torch::zeros({BH, T}, opt), rk = torch::zeros({BH, T}, opt);
  auto beta_s = torch::zeros({BH, T}, opt);
  auto X = torch::zeros({BH, NT, BT, BT}, opt);
  auto Afull = torch::zeros({BH, NT, BT, BT}, opt);
  auto Aqk = torch::zeros({BH, NT, BT, BT}, opt);
  auto w = torch::zeros({BH, T, K}, opt), u = torch::zeros({BH, T, V}, opt);
  auto vcorr = torch::zeros({BH, T, V}, opt);
  auto Sentry = torch::zeros({BH, NT + 1, K, V}, opt);
  auto o = torch::zeros({B, T, H, V}, opt), fs = torch::zeros({B, H, K, V}, opt);

  int wth = fwd_block_threads(NT);
  k_pre_v2<<<BH, wth>>>(fp(q), fp(k), fp(g), fp(beta), fp(A_log),
      fp(dt_bias), fp(qn), fp(kn), fp(qs), fp(rq), fp(rk), fp(beta_s),
      fp(ga), fp(gc), (float)scale, B, T, H, K, BT, NT);
  k_wy_v2<<<BH, wth>>>(fp(v), fp(kn), fp(gc), fp(beta_s), fp(X),
      fp(Afull), fp(w), fp(u), B, T, H, K, V, BT, NT);
  k_aqk_v2<<<BH, wth>>>(fp(qs), fp(kn), fp(gc), fp(Aqk), B, T, H, K, BT, NT);
  k_recur_seq_v2<<<BH, V>>>(fp(qs), fp(kn), fp(gc), fp(w), fp(u),
      fp(initial_state), fp(Aqk), fp(vcorr), fp(Sentry), fp(o), fp(fs),
      B, T, H, K, V, BT, NT);

  auto dq = torch::zeros_like(q), dk = torch::zeros_like(k);
  auto dv = torch::zeros_like(v), dgr = torch::zeros_like(g);
  auto dbeta = torch::zeros_like(beta);
  auto dA_log = torch::zeros_like(A_log), ddt_bias = torch::zeros_like(dt_bias);
  auto dh0 = torch::zeros_like(initial_state);

  BwdScratch sc;
  auto s_dgc = torch::zeros({BH, T, K}, opt); sc.dgc = fp(s_dgc);
  auto s_dqs = torch::zeros({BH, T, K}, opt); sc.dqs = fp(s_dqs);
  auto s_dkn = torch::zeros({BH, T, K}, opt); sc.dkn = fp(s_dkn);
  auto s_dbeta_s = torch::zeros({BH, T}, opt); sc.dbeta_s = fp(s_dbeta_s);
  auto s_dS = torch::zeros({BH, K, V}, opt); sc.dS = fp(s_dS);
  auto s_dS_entry = torch::zeros({BH, K, V}, opt); sc.dS_entry = fp(s_dS_entry);
  auto s_dEL = torch::zeros({BH, K}, opt); sc.dEL = fp(s_dEL);
  auto s_dvcorr = torch::zeros({BH, BT, V}, opt); sc.dvcorr = fp(s_dvcorr);
  auto s_du = torch::zeros({BH, BT, V}, opt); sc.du = fp(s_du);
  auto s_dAqk = torch::zeros({BH, BT, BT}, opt); sc.dAqk = fp(s_dAqk);
  auto s_dAfull = torch::zeros({BH, BT, BT}, opt); sc.dAfull = fp(s_dAfull);
  auto s_dX = torch::zeros({BH, BT, BT}, opt); sc.dX = fp(s_dX);
  auto s_Xf = torch::zeros({BH, BT, BT}, opt); sc.Xf = fp(s_Xf);
  auto s_tmp = torch::zeros({BH, BT, BT}, opt); sc.tmp = fp(s_tmp);
  auto s_dAraw = torch::zeros({BH, BT, BT}, opt); sc.dAraw = fp(s_dAraw);
  auto s_dQE = torch::zeros({BH, BT, K}, opt); sc.dQE = fp(s_dQE);
  auto s_dP = torch::zeros({BH, BT, K}, opt); sc.dP = fp(s_dP);
  auto s_dw = torch::zeros({BH, BT, K}, opt); sc.dw = fp(s_dw);
  auto s_dkg = torch::zeros({BH, BT, K}, opt); sc.dkg = fp(s_dkg);

  k_bwd_recur_v2<<<BH, 32>>>(fp(qs), fp(kn), fp(gc), fp(v), fp(w),
      fp(Afull), fp(X), fp(Aqk), fp(vcorr), fp(Sentry), fp(beta_s),
      fp(do_), fp(dht), sc, fp(dv), fp(dh0), B, T, H, K, V, BT);
  k_bwd_pre_v2<<<BH, NT>>>(fp(q), fp(k), fp(qn), fp(kn), fp(rq), fp(rk),
      fp(beta_s), fp(ga), fp(A_log), sc.dgc, sc.dqs, sc.dkn, sc.dbeta_s,
      fp(dq), fp(dk), fp(dgr), fp(dbeta), fp(dA_log), fp(ddt_bias),
      (float)scale, B, T, H, K, BT, NT);
  cudaDeviceSynchronize();
  return {dq, dk, dv, dgr, dbeta, dA_log, ddt_bias, dh0};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &kda_cuda_fwd, "KDA chunk forward (CUDA v2, warp/block-parallel)");
  m.def("bwd", &kda_cuda_bwd, "KDA chunk backward (CUDA v2)");
}
```

实现要点

核心 Kernel 设计

`k_pre` / `k_wy` / `k_aqk`

- **Grid**: `B×H` 个 block
- **Warp 调度**: 一个 warp 处理一个 chunk，warps 跨 chunk 步进
- **Lane 分工**: lane 切分 K/V 维度
- **BT 循环**: 块内串行处理时间步

**关键优化**:
- K-reduction (L2 norm、Araw 内积、Aqk 内积) 使用 `__shfl_xor` warp-shuffle 归约
- Global load 沿 lane 连续 → **合并访存**
- **WY 三角求逆**: 行 `c` 串行，但行内对 `j` 并行。已证明行内各 `j` 互不依赖，只需将整行快照进寄存器再写回即可避免竞争。`BT ≤ 64` 时每 lane 最多处理 2 个 `j`

**`k_recur_seq`**

- **调度策略**: 一个 block 处理一个 `(b, h)` 对
- **线程映射**: 每个 thread = 一个 vd (维度 V)，即 block 包含 V 个线程
- **串行递推**: block 内串行遍历所有 chunk (S 进位保留在 block 内部)
- **并行内循环**: 线程并行执行 K/V 内层循环，子步间使用 `__syncthreads` 同步

> **⚠️ 重要说明**: CUDA 中不同 block 之间没有执行顺序保证，因此不能依赖"一个 block 处理一个 chunk、blocks 串行执行"的假设。正确做法是将 chunk 依赖的串行化放在单个 `(b, h)` 的 block 内部，语义等价且安全。

# 5 测试结果

**测试环境**: H20-3e, FP32, K=V=64, B=2, H=4

**Forward 耗时 (ms)**:

| Shape          | Triton | v1 (1thr/bh) | v1 (chunk-par) | **v2 (warp/blk)** |
| -------------- | ------ | ------------ | -------------- | ----------------- |
| T=128 (NT=2)   | 0.97   | 192.6        | 61.7           | **2.77**          |
| T=512 (NT=8)   | 0.97   | 650          | 197            | **6.58**          |
| T=2048 (NT=32) | 0.95   | 2491         | 739            | **21.8**          |

**性能提升**:
- 比 v1 (1thr/bh) 快 **70–115×**
- 比 v1 (chunk-par) 快 **22–34×**
- 相比 Triton: T=128 时差距仅 **2.8×**

## 结论

1. **两点判断正确且有效**:
   - Warp 切分特征维 → 合并访存 + shuffle 归约，解决了 `k_pre`/`k_wy` 的并行度瓶颈
   - Block 内按 K/V 维并行、chunk 串行 → 解决了 recurrence 中 thread-0 串行的大瓶颈

2. **当前瓶颈**: Forward 仍受跨 chunk 串行递推限制 (需串行处理 NT 个 chunk)，因此 T 越大，与 Triton 的相对差距略有增大。

