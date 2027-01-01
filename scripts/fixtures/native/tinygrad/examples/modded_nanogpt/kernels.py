"""Custom RDNA3/RDNA4/CDNA3 HIP kernels for Modded-NanoGPT in tinygrad via Tensor.custom_kernel.

All kernels compile in-process via tinygrad's HIPCompiler (comgr) with zero external tools.
Kernels:
  1. flash_attn_rdna3: WMMA/MFMA BF16 & FP8 FlashAttention-2 (fwd + bwd) with causal, sliding window,
     document boundaries (doc_id), mixed (d_qk, d_v) in {(64,64), (64,128), (128,128)}, and dynamic scale.
  2. fused_lm_head_ce_fp8: Fused FP8/BF16 LM head + 23*sigmoid((z+5)/7.5) softcap + CE + MTP + Prefix loss.
  3. ngram_embed_lookup_v2 & ngram_sparse_adam: Sparse hashed bigram+trigram embedding + row-RMS lazy-replay Adam.
  4. FP8/BF16 GEMM, fused MLP, packed ANVIL orthogonalization, and direct xGMI/P2P collectives.
"""
from __future__ import annotations
import functools, os
from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import UOp, Ops, KernelInfo
from tinygrad.runtime.support.compiler_amd import HIPCompiler
try:
  from examples.modded_nanogpt.cdna3 import (
    cdna3_gemm_nt_fp8_code, cdna3_gemm_nt_fp8_256x256_code,
    cdna3_gemm_nn_fp8_code,
    cdna3_gemm_tn_fp8_code, cdna3_gemm_tn_fp8_256x256_code,
    cdna3_gemm_nt_bf16_code, cdna3_gemm_nt_bf16_32x32_code, cdna3_gemm_nn_bf16_code, cdna3_gemm_nn_bf16_32x32_code,
    cdna3_gemm_tn_bf16_code, cdna3_gemm_tn_bf16_32x32_code,
    cdna3_bgemm_nt_bf16_code, cdna3_bgemm_nn_bf16_code, cdna3_bgemm_tn_bf16_code,
    cdna3_bgemm_nt_multi_code, cdna3_bgemm_nn_multi_code,
    cdna3_fa_fwd_code, cdna3_fa_bwd_dq_code, cdna3_fa_bwd_dkv_code,
    cdna3_qph_p1_code, cdna3_qph_p2_code, cdna3_fa_bwd_pre_bf8_code,
    cdna3_fa_fwd_fp8_v2_code, cdna3_fa_bwd_dq_fp8_v2_code, cdna3_fa_bwd_dkv_fp8_v2_code,
  )
except ImportError:
  from cdna3 import (
    cdna3_gemm_nt_fp8_code, cdna3_gemm_nt_fp8_256x256_code,
    cdna3_gemm_nn_fp8_code,
    cdna3_gemm_tn_fp8_code, cdna3_gemm_tn_fp8_256x256_code,
    cdna3_gemm_nt_bf16_code, cdna3_gemm_nt_bf16_32x32_code, cdna3_gemm_nn_bf16_code, cdna3_gemm_nn_bf16_32x32_code,
    cdna3_gemm_tn_bf16_code, cdna3_gemm_tn_bf16_32x32_code,
    cdna3_bgemm_nt_bf16_code, cdna3_bgemm_nn_bf16_code, cdna3_bgemm_tn_bf16_code,
    cdna3_bgemm_nt_multi_code, cdna3_bgemm_nn_multi_code,
    cdna3_fa_fwd_code, cdna3_fa_bwd_dq_code, cdna3_fa_bwd_dkv_code,
    cdna3_qph_p1_code, cdna3_qph_p2_code, cdna3_fa_bwd_pre_bf8_code,
    cdna3_fa_fwd_fp8_v2_code, cdna3_fa_bwd_dq_fp8_v2_code, cdna3_fa_bwd_dkv_fp8_v2_code,
  )

def _is_cdna3(arch: str) -> bool: return arch.startswith(("gfx94", "gfx95"))
def _has_fp8(arch: str) -> bool: return arch.startswith(("gfx12", "gfx94", "gfx95"))

def _sharded_empty(shape: tuple[int, ...], ref: Tensor, dtype=None) -> Tensor:
  dtype = dtype or ref.dtype
  if not isinstance(ref.device, tuple):
    return Tensor.empty(*shape, dtype=dtype, device=ref.device)
  axis = ref.uop.axis
  if axis is None:
    return Tensor.empty(*shape, dtype=dtype, device=ref.device)
  local_shape = tuple(s // len(ref.device) if i == axis else s for i, s in enumerate(shape))
  return Tensor(Tensor.empty(*local_shape, dtype=dtype, device=ref.device).uop.unshard(axis), dtype=dtype, device=ref.device)

def _sharded_zeros(shape: tuple[int, ...], ref: Tensor, dtype=None) -> Tensor:
  dtype = dtype or ref.dtype
  if not isinstance(ref.device, tuple) or ref.uop.axis is None:
    return Tensor.zeros(*shape, dtype=dtype, device=ref.device).contiguous()
  axis = ref.uop.axis
  local_shape = tuple(s // len(ref.device) if i == axis else s for i, s in enumerate(shape))
  return Tensor(Tensor.zeros(*local_shape, dtype=dtype, device=ref.device).contiguous().uop.unshard(axis), dtype=dtype, device=ref.device)

@functools.cache
def _compile_hip_lib(arch: str, code: str) -> bytes:
  return HIPCompiler(arch).compile_cached(code)

_W64_BPERMUTE_HELPER = """__attribute__((device)) static inline int _w64_bpermute(int s, int v) {
  return __builtin_amdgcn_ds_bpermute(s + ((__builtin_amdgcn_workitem_id_x() & 32) << 2), v);
}
"""

def _compile_hip_uop(name: str, code: str, arch: str, bufs: tuple[UOp, ...],
                     gsz: tuple[int, ...], lsz: tuple[int, ...], p2p: bool = False) -> UOp:
  if arch.startswith("gfx9") and "/*CDNA3_NATIVE*/" not in code and "__builtin_amdgcn_ds_bpermute(" in code:
    code = _W64_BPERMUTE_HELPER + code.replace("__builtin_amdgcn_ds_bpermute(", "_w64_bpermute(")
  specials = [UOp.special(l, f"lidx{i}") for i, l in enumerate(lsz)] + [UOp.special(g, f"gidx{i}") for i, g in enumerate(gsz)]
  sink = UOp.sink(*(b.base for b in bufs), *specials, arg=KernelInfo(name=name, p2p=p2p))
  lib = _compile_hip_lib(arch, code)
  return UOp(Ops.PROGRAM, src=(sink, UOp(Ops.LINEAR, src=(*sink.src, sink)), UOp(Ops.SOURCE, arg=code), UOp(Ops.BINARY, arg=lib)))

# =============================================================================
# 1. RDNA3 WMMA FlashAttention-2 (Causal + Sliding Window + Document Boundaries)
# =============================================================================
# Layout: q (B, T, H, D_QK), k (B, T, H, D_QK), v (B, T, H, D_V), doc_ids (B, T) int32
# Note: T must be a multiple of 64. D_QK in {64, 128}, D_V in {64, 128}.
# Each workgroup processes 64 query tokens (4 wave32s x 16 tokens) for one (b, h).
# Inside each wave32:
#   wmma(A, B, C) computes C = A @ B^T (16x16x16), where:
#     fa[k] = A[lane%16, k], fb[k] = B[lane%16, k]
#     fc[i] = C[(lane/16) + 2*i, lane%16] for i in 0..7
# So for S = K @ Q^T (16x16): lane l holds q_tok = l%16, k_tok = (l/16) + 2*i (i=0..7)!
# Lanes q and q+16 hold all 16 scores for query q -> 1 __shfl_xor(16) for row max/sum!

_FA_COMMON_HEADER = r"""
typedef short bf16_16 __attribute__((ext_vector_type(16)));
typedef short bf16_8 __attribute__((ext_vector_type(8)));
typedef float fp32_8 __attribute__((ext_vector_type(8)));
typedef unsigned int uint2_v __attribute__((ext_vector_type(2)));
typedef int int2_t __attribute__((ext_vector_type(2)));
typedef int int4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));

__attribute__((device)) static inline float bf16_to_f32(short x) {
  unsigned int u = ((unsigned int)(unsigned short)x) << 16;
  return __builtin_bit_cast(float, u);
}
__attribute__((device)) static inline short f32_to_bf16(float x) {
  unsigned int u = __builtin_bit_cast(unsigned int, x);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (short)(u >> 16);
}
__attribute__((device)) static inline float shfl_xor16(float v) {
  int lane = __builtin_amdgcn_workitem_id_x() & 31;
  int src = (lane ^ 16) * 4;
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, v)));
}
__attribute__((device)) static inline int shfl_xor16_i(int v) {
  int lane = __builtin_amdgcn_workitem_id_x() & 31;
  int src = (lane ^ 16) * 4;
  return __builtin_amdgcn_ds_bpermute(src, v);
}
__attribute__((device)) static inline float fast_exp2(float x) {
  return __builtin_amdgcn_exp2f(x);
}
__attribute__((device)) static inline float shfl_xor32_f(float v, int lane, int off) {
#if defined(__GFX9__)
  if (off == 16) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
  if (off == 8)  return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
  if (off == 4)  return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
  if (off == 2)  return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x081f));
  if (off == 1)  return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x041f));
#endif
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ off) * 4, __builtin_bit_cast(int, v)));
}
"""

_FA_FP8_HELPERS = r"""
__attribute__((device)) static inline float _cl_fp8(float v) { return (v > 440.0f) ? 440.0f : ((v < -440.0f) ? -440.0f : v); }
__attribute__((device)) static inline float _cl_bf8(float v) { return (v > 50000.0f) ? 50000.0f : ((v < -50000.0f) ? -50000.0f : v); }
__attribute__((device)) static inline unsigned int pack4_bf16_fp8(int2_t v, float inv_s) {
  const short *s = (const short *)&v;
  unsigned int u = __builtin_amdgcn_cvt_pk_fp8_f32(_cl_fp8(bf16_to_f32(s[0]) * inv_s), _cl_fp8(bf16_to_f32(s[1]) * inv_s), 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(_cl_fp8(bf16_to_f32(s[2]) * inv_s), _cl_fp8(bf16_to_f32(s[3]) * inv_s), u, true);
}
__attribute__((device)) static inline unsigned int pack4_bf16_bf8(int2_t v, float inv_s) {
  const short *s = (const short *)&v;
  unsigned int u = __builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(bf16_to_f32(s[0]) * inv_s), _cl_bf8(bf16_to_f32(s[1]) * inv_s), 0, false);
  return __builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(bf16_to_f32(s[2]) * inv_s), _cl_bf8(bf16_to_f32(s[3]) * inv_s), u, true);
}
__attribute__((device)) static inline unsigned int pack4_f32_fp8(float a, float b, float c, float d, float inv_s) {
  unsigned int u = __builtin_amdgcn_cvt_pk_fp8_f32(_cl_fp8(a * inv_s), _cl_fp8(b * inv_s), 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(_cl_fp8(c * inv_s), _cl_fp8(d * inv_s), u, true);
}
__attribute__((device)) static inline unsigned int pack4_f32_bf8(float a, float b, float c, float d, float inv_s) {
  unsigned int u = __builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(a * inv_s), _cl_bf8(b * inv_s), 0, false);
  return __builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(c * inv_s), _cl_bf8(d * inv_s), u, true);
}
"""

def _r4_qkv_sc_p1_code(B: int, T: int, H: int, D_QK: int, D_V: int, n_blk: int = 32) -> str:
  return _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void r4_qkv_sc_p1(float *part, const short *Q, const short *K, const short *V) {{
  int idx = __builtin_amdgcn_workgroup_id_x();
  int blk = __builtin_amdgcn_workgroup_id_y();
  int tid = __builtin_amdgcn_workitem_id_x();
  int nbh = {B * H};
  int which = idx / nbh;
  int bh = idx - which * nbh;
  int b = bh / {H}; int h = bh - b * {H};
  const short *X = (which == 0) ? Q : ((which == 1) ? K : V);
  int D = (which == 2) ? {D_V} : {D_QK};
  int stride_t = {H} * D;
  int t_per = ({T} + {n_blk} - 1) / {n_blk};
  int t0 = blk * t_per;
  int t1 = t0 + t_per; if (t1 > {T}) t1 = {T};
  int d8 = D >> 3;
  int n_vec = (t1 - t0) * d8;
  const short *base = X + ((long)b * {T} + t0) * stride_t + h * D;
  float mx = 0.0f;
  for (int i = tid; i < n_vec; i += 256) {{
    int dt = i / d8; int c8 = i - dt * d8;
    int4_t v = *((const int4_t *)(base + (long)dt * stride_t + c8 * 8));
    const short *s = (const short *)&v;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float f = __builtin_fabsf(bf16_to_f32(s[k]));
      if (f > mx) mx = f;
    }}
  }}
  int lane = tid & 31; int warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ off) * 4, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared)) float sm[8];
  if (lane == 0) sm[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float m = sm[0];
    #pragma unroll
    for (int w = 1; w < 8; w++) if (sm[w] > m) m = sm[w];
    part[idx * {n_blk} + blk] = m;
  }}
}}
"""

def _r4_head_sc_p1_code(B: int, T: int, H: int, D: int, n_blk: int = 32) -> str:
  return _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void r4_head_sc_p1(float *part, const short *X) {{
  int bh = __builtin_amdgcn_workgroup_id_x();
  int blk = __builtin_amdgcn_workgroup_id_y();
  int tid = __builtin_amdgcn_workitem_id_x();
  int b = bh / {H}; int h = bh - b * {H};
  int stride_t = {H * D};
  int t_per = ({T} + {n_blk} - 1) / {n_blk};
  int t0 = blk * t_per;
  int t1 = t0 + t_per; if (t1 > {T}) t1 = {T};
  int d8 = {D // 8};
  int n_vec = (t1 - t0) * d8;
  const short *base = X + ((long)b * {T} + t0) * stride_t + h * {D};
  float mx = 0.0f;
  for (int i = tid; i < n_vec; i += 256) {{
    int dt = i / d8; int c8 = i - dt * d8;
    int4_t v = *((const int4_t *)(base + (long)dt * stride_t + c8 * 8));
    const short *s = (const short *)&v;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float f = __builtin_fabsf(bf16_to_f32(s[k]));
      if (f > mx) mx = f;
    }}
  }}
  int lane = tid & 31; int warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ off) * 4, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared)) float sm[8];
  if (lane == 0) sm[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float m = sm[0];
    #pragma unroll
    for (int w = 1; w < 8; w++) if (sm[w] > m) m = sm[w];
    part[bh * {n_blk} + blk] = m;
  }}
}}
"""

def _r4_head_sc_p2_code(N_heads: int, n_blk: int = 32) -> str:
  assert n_blk == 32
  return f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(32, 32)))
void r4_head_sc_p2(float *sc, const float *part) {{
  int idx = __builtin_amdgcn_workgroup_id_x();
  int lane = __builtin_amdgcn_workitem_id_x();
  float mx = part[idx * 32 + lane];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ off) * 4, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  if (lane == 0) {{
    float s = mx * (1.0f / 400.0f);
    sc[idx] = (s > 1e-12f) ? s : 1e-12f;
  }}
}}
"""

def _fa_fwd_fp8_code(B: int, T: int, H: int, D_QK: int, D_V: int) -> str:
  # RDNA4 per-head dynamic E4M3 FlashAttention-2 Forward with software-pipelined KV loads.
  QK_TILES = D_QK // 16
  V_TILES = D_V // 16
  QK4 = D_QK // 4
  QK8 = D_QK // 8
  V4 = D_V // 4
  NK_I = (32 * QK8 + 255) // 256
  BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
  return _FA_COMMON_HEADER + _FA_FP8_HELPERS + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define QK4 {QK4}
#define QK8 {QK8}
#define V4 {V4}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_fwd_fp8(short *O, float *LSE, const short *Q, const short *K, const short *V,
                const float *qkv_sc, const int *doc_ids, const float *params) {{
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int q_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const float q_sc = qkv_sc[bh];
  const float k_sc = qkv_sc[FA_B * FA_H + bh];
  const float v_sc = qkv_sc[2 * FA_B * FA_H + bh];
  const float q_inv = 1.0f / q_sc;
  const float k_inv = 1.0f / k_sc;
  const float v_inv = 1.0f / v_sc;
  const float scale_log2 = params[0] * LOG2E * q_sc * k_sc;
  const int window = (int)params[1];

  const int q_wg_start = q_blk * 128;
  const int q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];

  const int q_stride_t = FA_H * D_QK;
  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * q_stride_t + h * D_QK;
  uint2_v q_reg[QK_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *qp0 = q_ptr + dt * 16 + half * 4;
    q_reg[dt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)qp0), q_inv), pack4_bf16_fp8(*((const int2_t *)(qp0 + 8)), q_inv)}};
  }}

  fp32_8 o_acc[V_TILES];
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) o_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  float m_i = -1e30f;
  float l_i = 0.0f;

  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 32) * 32;
  int kv_end = q_wg_start + 128;

  const int k_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;
  const int *doc_b = doc_ids + b * FA_T;
  const short *K_bh = K + (long)b * FA_T * k_stride_t + h * D_QK;
  const short *V_bh = V + (long)b * FA_T * v_stride_t + h * D_V;
  int doc_wg_min = doc_b[q_wg_start];
  int doc_wg_max = doc_b[q_wg_start + 127];

  __attribute__((shared, aligned(32))) unsigned int s_k[32][QK4 + 1];
  __attribute__((shared, aligned(32))) unsigned int s_vt[D_V][9];
  __attribute__((shared, aligned(16))) int s_doc[32];

  const int v_rg = tid / V4, v_cg = tid - v_rg * V4, v_d4 = v_cg * 4;
  auto find_kv = [&](int pos) -> int {{
    while (pos < kv_end) {{
      if (doc_b[pos + 31] >= doc_wg_min && doc_b[pos] <= doc_wg_max) return pos;
      pos += 32;
    }}
    return kv_end;
  }};

  int kv_pos = find_kv(kv_start);
  if (kv_pos < kv_end) {{
    int ndoc = (tid < 32) ? doc_b[kv_pos + tid] : 0;
    int4_t rk[{NK_I}];
    #pragma unroll
    for (int u = 0; u < {NK_I}; u++) {{
      int idx = tid + u * 256;
      if (idx < 32 * QK8) {{
        int r = idx / QK8, c8 = idx - r * QK8;
        rk[u] = *((const int4_t *)(K_bh + (long)(kv_pos + r) * k_stride_t + c8 * 8));
      }}
    }}
    int2_t rv0={{0,0}}, rv1={{0,0}}, rv2={{0,0}}, rv3={{0,0}};
    if (tid < 8 * V4) {{
      const short *vp = V_bh + (long)(kv_pos + v_rg * 4) * v_stride_t + v_d4;
      rv0 = *((const int2_t *)vp); rv1 = *((const int2_t *)(vp + v_stride_t));
      rv2 = *((const int2_t *)(vp + 2 * v_stride_t)); rv3 = *((const int2_t *)(vp + 3 * v_stride_t));
    }}
    auto store_kv = [&]() {{
      if (tid < 32) s_doc[tid] = ndoc;
      #pragma unroll
      for (int u = 0; u < {NK_I}; u++) {{
        int idx = tid + u * 256;
        if (idx < 32 * QK8) {{
          int r = idx / QK8, c8 = idx - r * QK8;
          const int2_t *p2 = (const int2_t *)&rk[u];
          s_k[r][c8 * 2 + 0] = pack4_bf16_fp8(p2[0], k_inv);
          s_k[r][c8 * 2 + 1] = pack4_bf16_fp8(p2[1], k_inv);
        }}
      }}
      if (tid < 8 * V4) {{
        unsigned int b0 = pack4_bf16_fp8(rv0, v_inv), b1 = pack4_bf16_fp8(rv1, v_inv);
        unsigned int b2 = pack4_bf16_fp8(rv2, v_inv), b3 = pack4_bf16_fp8(rv3, v_inv);
        unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400), a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
        unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400), c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
        s_vt[v_d4 + 0][v_rg] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
        s_vt[v_d4 + 1][v_rg] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
        s_vt[v_d4 + 2][v_rg] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
        s_vt[v_d4 + 3][v_rg] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
      }}
    }};
    store_kv(); {BAR}

    while (kv_pos < kv_end) {{
      int kv_next = find_kv(kv_pos + 32);
      if (kv_next < kv_end) {{
        if (tid < 32) ndoc = doc_b[kv_next + tid];
        #pragma unroll
        for (int u = 0; u < {NK_I}; u++) {{
          int idx = tid + u * 256;
          if (idx < 32 * QK8) {{
            int r = idx / QK8, c8 = idx - r * QK8;
            rk[u] = *((const int4_t *)(K_bh + (long)(kv_next + r) * k_stride_t + c8 * 8));
          }}
        }}
        if (tid < 8 * V4) {{
          const short *vp = V_bh + (long)(kv_next + v_rg * 4) * v_stride_t + v_d4;
          rv0 = *((const int2_t *)vp); rv1 = *((const int2_t *)(vp + v_stride_t));
          rv2 = *((const int2_t *)(vp + 2 * v_stride_t)); rv3 = *((const int2_t *)(vp + 3 * v_stride_t));
        }}
      }}

      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {{
        int base = sub * 16;
        int kv_sub = kv_pos + base;
        int d_first = s_doc[base];
        int d_last  = s_doc[base + 15];
        if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

        fp32_8 s_acc = {{0,0,0,0,0,0,0,0}};
        #pragma unroll
        for (int dt = 0; dt < QK_TILES; dt++) {{
          int ko = dt * 4 + half;
          uint2_v k_reg = {{s_k[base + lane16][ko], s_k[base + lane16][ko + 2]}};
          s_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(k_reg, q_reg[dt], s_acc);
        }}

        bool full_valid = (q_wg_start >= kv_sub + 15) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                          && (window <= 0 || (q_wg_start + 127 - kv_sub < window));
        float tile_max = -1e30f;
        if (full_valid) {{
          #pragma unroll
          for (int i = 0; i < 8; i++) {{
            float val = s_acc[i] * scale_log2;
            s_acc[i] = val;
            if (val > tile_max) tile_max = val;
          }}
        }} else {{
          #pragma unroll
          for (int i = 0; i < 8; i++) {{
            int kl = half * 8 + i;
            int k_idx = kv_sub + kl;
            bool valid = (k_idx <= q_idx) && (s_doc[base + kl] == doc_q);
            if (window > 0) valid = valid && (q_idx - k_idx < window);
            float val = valid ? (s_acc[i] * scale_log2) : -1e30f;
            s_acc[i] = val;
            if (val > tile_max) tile_max = val;
          }}
        }}
        float other_max = shfl_xor16(tile_max);
        if (other_max > tile_max) tile_max = other_max;

        bool has_valid = (tile_max > -1e20f);
        float m_new = (has_valid && tile_max > m_i) ? tile_max : m_i;
        float alpha = (has_valid && m_i > -1e20f) ? fast_exp2(m_i - m_new) : (has_valid ? 0.0f : 1.0f);

        l_i *= alpha;
        #pragma unroll
        for (int vt = 0; vt < V_TILES; vt++) {{
          #pragma unroll
          for (int i = 0; i < 8; i++) o_acc[vt][i] *= alpha;
        }}

        float p_sum = 0.0f;
        float p_vals[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          float p = (has_valid && s_acc[i] > -1e20f) ? fast_exp2(s_acc[i] - m_new) : 0.0f;
          p_vals[i] = p;
          p_sum += p;
        }}
        l_i += p_sum + shfl_xor16(p_sum);
        m_i = m_new;

        float lo[4], hi[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {{
          float send_v = (half == 0) ? p_vals[4 + i] : p_vals[i];
          float recv_v = shfl_xor16(send_v);
          if (half == 0) {{ lo[i] = p_vals[i]; hi[i] = recv_v; }}
          else           {{ lo[i] = recv_v;    hi[i] = p_vals[4 + i]; }}
        }}
        uint2_v p_reg = {{pack4_f32_fp8(lo[0], lo[1], lo[2], lo[3], 256.0f), pack4_f32_fp8(hi[0], hi[1], hi[2], hi[3], 256.0f)}};

        int vko = sub * 4 + half;
        #pragma unroll
        for (int vt = 0; vt < V_TILES; vt++) {{
          int dcol = vt * 16 + lane16;
          uint2_v v_reg = {{s_vt[dcol][vko], s_vt[dcol][vko + 2]}};
          o_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v_reg, p_reg, o_acc[vt]);
        }}
      }}
      if (kv_next < kv_end) {{ {BAR} store_kv(); {BAR} }}
      kv_pos = kv_next;
    }}
  }}

  float inv_l = (l_i > 0.0f) ? (v_sc / (256.0f * l_i)) : 0.0f;
  if (half == 0) {{
    LSE[((long)b * FA_H + h) * FA_T + q_idx] = (l_i > 0.0f) ? (m_i + __builtin_amdgcn_logf(l_i)) : -1e30f;
  }}
  short *o_ptr = O + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(o_acc[vt][i] * inv_l);
    *((int4_t *)(o_ptr + vt * 16 + half * 8)) = vo;
  }}
}}
"""

def _fa_bwd_dq_fp8_code(B: int, T: int, H: int, D_QK: int, D_V: int) -> str:
  QK_TILES = D_QK // 16
  V_TILES = D_V // 16
  QK4 = D_QK // 4
  V4 = D_V // 4
  V8 = D_V // 8
  NV_I = (32 * V8 + 255) // 256
  BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
  return _FA_COMMON_HEADER + _FA_FP8_HELPERS + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define QK4 {QK4}
#define V4 {V4}
#define V8 {V8}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dq_fp8(short *dQ, const short *Q, const short *K, const short *V, const short *dO,
                   const float *qkv_sc, const float *do_sc_p,
                   const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int q_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const float q_sc = qkv_sc[bh];
  const float k_sc = qkv_sc[FA_B * FA_H + bh];
  const float v_sc = qkv_sc[2 * FA_B * FA_H + bh];
  const float do_sc = do_sc_p[bh];
  const float q_inv = 1.0f / q_sc;
  const float k_inv = 1.0f / k_sc;
  const float v_inv = 1.0f / v_sc;
  const float do_inv = 1.0f / do_sc;
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E * q_sc * k_sc;
  const float dp_sc = do_sc * v_sc;
  const float ds_inv = (do_sc > 1e-20f) ? (1.0f / do_sc) : 0.0f;
  const float dq_sc = scale * k_sc * do_sc;
  const int window = (int)params[1];

  const int q_wg_start = q_blk * 128;
  const int q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];
  const float lse_q = LSE[((long)b * FA_H + h) * FA_T + q_idx];
  const float d_q = D_vec[((long)b * FA_H + h) * FA_T + q_idx];

  const int qk_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  const short *do_ptr = dO + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  uint2_v q_reg[QK_TILES], do_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = q_ptr + dt * 16 + half * 4;
    q_reg[dt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)p), q_inv), pack4_bf16_fp8(*((const int2_t *)(p + 8)), q_inv)}};
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = do_ptr + vt * 16 + half * 4;
    do_reg[vt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)p), do_inv), pack4_bf16_fp8(*((const int2_t *)(p + 8)), do_inv)}};
  }}

  fp32_8 dq_acc[QK_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dq_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 32) * 32;
  int kv_end = q_wg_start + 128;

  const int *doc_b = doc_ids + b * FA_T;
  const short *K_bh = K + (long)b * FA_T * qk_stride_t + h * D_QK;
  const short *V_bh = V + (long)b * FA_T * v_stride_t + h * D_V;
  int doc_wg_min = doc_b[q_wg_start];
  int doc_wg_max = doc_b[q_wg_start + 127];

  __attribute__((shared, aligned(32))) unsigned int s_k[32][QK4 + 1];
  __attribute__((shared, aligned(32))) unsigned int s_kt[D_QK][9];
  __attribute__((shared, aligned(32))) unsigned int s_v[32][V4 + 1];
  __attribute__((shared, aligned(16))) int s_doc[32];

  const int k_rg = tid / QK4, k_cg = tid - k_rg * QK4, k_d4 = k_cg * 4;
  auto find_kv = [&](int pos) -> int {{
    while (pos < kv_end) {{
      if (doc_b[pos + 31] >= doc_wg_min && doc_b[pos] <= doc_wg_max) return pos;
      pos += 32;
    }}
    return kv_end;
  }};

  int kv_pos = find_kv(kv_start);
  if (kv_pos < kv_end) {{
    int ndoc = (tid < 32) ? doc_b[kv_pos + tid] : 0;
    int2_t rk0={{0,0}}, rk1={{0,0}}, rk2={{0,0}}, rk3={{0,0}};
    if (tid < 8 * QK4) {{
      const short *kp = K_bh + (long)(kv_pos + k_rg * 4) * qk_stride_t + k_d4;
      rk0 = *((const int2_t *)kp); rk1 = *((const int2_t *)(kp + qk_stride_t));
      rk2 = *((const int2_t *)(kp + 2 * qk_stride_t)); rk3 = *((const int2_t *)(kp + 3 * qk_stride_t));
    }}
    int4_t rv[{NV_I}];
    #pragma unroll
    for (int u = 0; u < {NV_I}; u++) {{
      int idx = tid + u * 256;
      if (idx < 32 * V8) {{
        int r = idx / V8, c8 = idx - r * V8;
        rv[u] = *((const int4_t *)(V_bh + (long)(kv_pos + r) * v_stride_t + c8 * 8));
      }}
    }}
    auto store_kv = [&]() {{
      if (tid < 32) s_doc[tid] = ndoc;
      if (tid < 8 * QK4) {{
        unsigned int b0 = pack4_bf16_fp8(rk0, k_inv), b1 = pack4_bf16_fp8(rk1, k_inv);
        unsigned int b2 = pack4_bf16_fp8(rk2, k_inv), b3 = pack4_bf16_fp8(rk3, k_inv);
        s_k[k_rg * 4 + 0][k_cg] = b0; s_k[k_rg * 4 + 1][k_cg] = b1;
        s_k[k_rg * 4 + 2][k_cg] = b2; s_k[k_rg * 4 + 3][k_cg] = b3;
        unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400), a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
        unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400), c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
        s_kt[k_d4 + 0][k_rg] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
        s_kt[k_d4 + 1][k_rg] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
        s_kt[k_d4 + 2][k_rg] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
        s_kt[k_d4 + 3][k_rg] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
      }}
      #pragma unroll
      for (int u = 0; u < {NV_I}; u++) {{
        int idx = tid + u * 256;
        if (idx < 32 * V8) {{
          int r = idx / V8, c8 = idx - r * V8;
          const int2_t *p2 = (const int2_t *)&rv[u];
          s_v[r][c8 * 2 + 0] = pack4_bf16_fp8(p2[0], v_inv);
          s_v[r][c8 * 2 + 1] = pack4_bf16_fp8(p2[1], v_inv);
        }}
      }}
    }};
    store_kv(); {BAR}

    while (kv_pos < kv_end) {{
      int kv_next = find_kv(kv_pos + 32);
      if (kv_next < kv_end) {{
        if (tid < 32) ndoc = doc_b[kv_next + tid];
        if (tid < 8 * QK4) {{
          const short *kp = K_bh + (long)(kv_next + k_rg * 4) * qk_stride_t + k_d4;
          rk0 = *((const int2_t *)kp); rk1 = *((const int2_t *)(kp + qk_stride_t));
          rk2 = *((const int2_t *)(kp + 2 * qk_stride_t)); rk3 = *((const int2_t *)(kp + 3 * qk_stride_t));
        }}
        #pragma unroll
        for (int u = 0; u < {NV_I}; u++) {{
          int idx = tid + u * 256;
          if (idx < 32 * V8) {{
            int r = idx / V8, c8 = idx - r * V8;
            rv[u] = *((const int4_t *)(V_bh + (long)(kv_next + r) * v_stride_t + c8 * 8));
          }}
        }}
      }}

      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {{
        int base = sub * 16;
        int kv_sub = kv_pos + base;
        int d_first = s_doc[base];
        int d_last  = s_doc[base + 15];
        if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

        fp32_8 s_acc = {{0,0,0,0,0,0,0,0}};
        #pragma unroll
        for (int dt = 0; dt < QK_TILES; dt++) {{
          int ko = dt * 4 + half;
          uint2_v k_reg = {{s_k[base + lane16][ko], s_k[base + lane16][ko + 2]}};
          s_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(k_reg, q_reg[dt], s_acc);
        }}
        fp32_8 dp_acc = {{0,0,0,0,0,0,0,0}};
        #pragma unroll
        for (int vt = 0; vt < V_TILES; vt++) {{
          int vo = vt * 4 + half;
          uint2_v v_reg = {{s_v[base + lane16][vo], s_v[base + lane16][vo + 2]}};
          dp_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v_reg, do_reg[vt], dp_acc);
        }}

        bool full_valid = (q_wg_start >= kv_sub + 15) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                          && (window <= 0 || (q_wg_start + 127 - kv_sub < window));
        float ds_vals[8];
        if (full_valid) {{
          #pragma unroll
          for (int i = 0; i < 8; i++) {{
            float p = fast_exp2(s_acc[i] * scale_log2 - lse_q);
            ds_vals[i] = p * (dp_acc[i] * dp_sc - d_q);
          }}
        }} else {{
          #pragma unroll
          for (int i = 0; i < 8; i++) {{
            int kl = half * 8 + i;
            int k_idx = kv_sub + kl;
            bool valid = (k_idx <= q_idx) && (s_doc[base + kl] == doc_q);
            if (window > 0) valid = valid && (q_idx - k_idx < window);
            if (valid && lse_q > -1e20f) {{
              float p = fast_exp2(s_acc[i] * scale_log2 - lse_q);
              ds_vals[i] = p * (dp_acc[i] * dp_sc - d_q);
            }} else {{
              ds_vals[i] = 0.0f;
            }}
          }}
        }}

        float lo[4], hi[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {{
          float send_v = (half == 0) ? ds_vals[4 + i] : ds_vals[i];
          float recv_v = shfl_xor16(send_v);
          if (half == 0) {{ lo[i] = ds_vals[i]; hi[i] = recv_v; }}
          else           {{ lo[i] = recv_v;     hi[i] = ds_vals[4 + i]; }}
        }}
        uint2_v ds_reg = {{pack4_f32_bf8(lo[0], lo[1], lo[2], lo[3], ds_inv), pack4_f32_bf8(hi[0], hi[1], hi[2], hi[3], ds_inv)}};

        int kto = sub * 4 + half;
        #pragma unroll
        for (int dt = 0; dt < QK_TILES; dt++) {{
          int dcol = dt * 16 + lane16;
          uint2_v kt_reg = {{s_kt[dcol][kto], s_kt[dcol][kto + 2]}};
          dq_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(kt_reg, ds_reg, dq_acc[dt]);
        }}
      }}
      if (kv_next < kv_end) {{ {BAR} store_kv(); {BAR} }}
      kv_pos = kv_next;
    }}
  }}

  short *dq_ptr = dQ + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dq_acc[dt][i] * dq_sc);
    *((int4_t *)(dq_ptr + dt * 16 + half * 8)) = vo;
  }}
}}
"""

def _fa_bwd_dkv_fp8_code(B: int, T: int, H: int, D_QK: int, D_V: int) -> str:
  QK_TILES = D_QK // 16
  V_TILES = D_V // 16
  QK4 = D_QK // 4
  V4 = D_V // 4
  if D_QK == 64:
    BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
    return _FA_COMMON_HEADER + _FA_FP8_HELPERS + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define QK4 {QK4}
#define V4 {V4}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dkv_fp8(short *dK, short *dV, const short *Q, const short *K, const short *V, const short *dO,
                    const float *qkv_sc, const float *do_sc_p,
                    const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5; const int lane = tid & 31; const int lane16 = lane & 15; const int half = lane >> 4;
  const int kv_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H; const int h = bh - b * FA_H;

  const float q_sc = qkv_sc[bh], k_sc = qkv_sc[FA_B * FA_H + bh], v_sc = qkv_sc[2 * FA_B * FA_H + bh], do_sc = do_sc_p[bh];
  const float q_inv = 1.0f / q_sc, k_inv = 1.0f / k_sc, v_inv = 1.0f / v_sc, do_inv = 1.0f / do_sc;
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E * q_sc * k_sc;
  const float dp_sc = do_sc * v_sc;
  const float ds_inv = (do_sc > 1e-20f) ? (1.0f / do_sc) : 0.0f;
  const float dk_sc = scale * q_sc * do_sc;
  const float dv_sc = do_sc * (1.0f / 256.0f);
  const int window = (int)params[1];

  const int kv_wg_start = kv_blk * 128;
  const int k_idx = kv_wg_start + warp * 16 + lane16;
  const int doc_k = doc_ids[b * FA_T + k_idx];
  const int qk_stride_t = FA_H * D_QK, v_stride_t = FA_H * D_V;

  const short *k_ptr = K + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  const short *v_ptr = V + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  uint2_v k_reg[QK_TILES], v_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = k_ptr + dt * 16 + half * 4;
    k_reg[dt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)p), k_inv), pack4_bf16_fp8(*((const int2_t *)(p + 8)), k_inv)}};
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = v_ptr + vt * 16 + half * 4;
    v_reg[vt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)p), v_inv), pack4_bf16_fp8(*((const int2_t *)(p + 8)), v_inv)}};
  }}

  fp32_8 dk_acc[QK_TILES], dv_acc[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dk_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) dv_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  int q_start = kv_wg_start;
  int q_end = (window > 0) ? (kv_wg_start + 128 + window) : FA_T;
  if (q_end > FA_T) q_end = FA_T;
  q_end = ((q_end + 31) / 32) * 32;
  if (q_end > FA_T) q_end = FA_T;

  const int *doc_b = doc_ids + b * FA_T;
  const float *LSE_bh = LSE + ((long)b * FA_H + h) * FA_T;
  const float *D_bh = D_vec + ((long)b * FA_H + h) * FA_T;
  const short *Q_bh = Q + (long)b * FA_T * qk_stride_t + h * D_QK;
  const short *dO_bh = dO + (long)b * FA_T * v_stride_t + h * D_V;
  int doc_wg_min = doc_b[kv_wg_start], doc_wg_max = doc_b[kv_wg_start + 127];

  __attribute__((shared, aligned(32))) unsigned int s_q[32][QK4 + 1];
  __attribute__((shared, aligned(32))) unsigned int s_qt[D_QK][9];
  __attribute__((shared, aligned(32))) unsigned int s_do[32][V4 + 1];
  __attribute__((shared, aligned(32))) unsigned int s_dot[D_V][9];
  __attribute__((shared, aligned(16))) float s_lse[32], s_d[32];
  __attribute__((shared, aligned(16))) int s_doc[32];

  const int q_rg = tid / QK4, q_cg = tid - q_rg * QK4, q_d4 = q_cg * 4;
  const int do_rg = tid / V4, do_cg = tid - do_rg * V4, do_d4 = do_cg * 4;
  auto find_q = [&](int pos) -> int {{
    while (pos < q_end) {{
      if (doc_b[pos + 31] >= doc_wg_min && doc_b[pos] <= doc_wg_max) return pos;
      pos += 32;
    }}
    return q_end;
  }};

  int q_pos = find_q(q_start);
  if (q_pos < q_end) {{
    int ndoc = 0; float nlse = 0.0f, nd = 0.0f;
    if (tid < 32) {{ ndoc = doc_b[q_pos + tid]; nlse = LSE_bh[q_pos + tid]; nd = D_bh[q_pos + tid]; }}
    int2_t rq0={{0,0}}, rq1={{0,0}}, rq2={{0,0}}, rq3={{0,0}};
    int2_t rd0={{0,0}}, rd1={{0,0}}, rd2={{0,0}}, rd3={{0,0}};
    if (tid < 8 * QK4) {{
      const short *qp = Q_bh + (long)(q_pos + q_rg * 4) * qk_stride_t + q_d4;
      rq0 = *((const int2_t *)qp); rq1 = *((const int2_t *)(qp + qk_stride_t));
      rq2 = *((const int2_t *)(qp + 2 * qk_stride_t)); rq3 = *((const int2_t *)(qp + 3 * qk_stride_t));
    }}
    if (tid < 8 * V4) {{
      const short *dp = dO_bh + (long)(q_pos + do_rg * 4) * v_stride_t + do_d4;
      rd0 = *((const int2_t *)dp); rd1 = *((const int2_t *)(dp + v_stride_t));
      rd2 = *((const int2_t *)(dp + 2 * v_stride_t)); rd3 = *((const int2_t *)(dp + 3 * v_stride_t));
    }}
    auto store_qdo = [&]() {{
      if (tid < 32) {{ s_doc[tid] = ndoc; s_lse[tid] = nlse; s_d[tid] = nd; }}
      if (tid < 8 * QK4) {{
        unsigned int b0 = pack4_bf16_fp8(rq0, q_inv), b1 = pack4_bf16_fp8(rq1, q_inv);
        unsigned int b2 = pack4_bf16_fp8(rq2, q_inv), b3 = pack4_bf16_fp8(rq3, q_inv);
        s_q[q_rg * 4 + 0][q_cg] = b0; s_q[q_rg * 4 + 1][q_cg] = b1;
        s_q[q_rg * 4 + 2][q_cg] = b2; s_q[q_rg * 4 + 3][q_cg] = b3;
        unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400), a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
        unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400), c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
        s_qt[q_d4 + 0][q_rg] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
        s_qt[q_d4 + 1][q_rg] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
        s_qt[q_d4 + 2][q_rg] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
        s_qt[q_d4 + 3][q_rg] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
      }}
      if (tid < 8 * V4) {{
        unsigned int b0 = pack4_bf16_fp8(rd0, do_inv), b1 = pack4_bf16_fp8(rd1, do_inv);
        unsigned int b2 = pack4_bf16_fp8(rd2, do_inv), b3 = pack4_bf16_fp8(rd3, do_inv);
        s_do[do_rg * 4 + 0][do_cg] = b0; s_do[do_rg * 4 + 1][do_cg] = b1;
        s_do[do_rg * 4 + 2][do_cg] = b2; s_do[do_rg * 4 + 3][do_cg] = b3;
        unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400), a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
        unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400), c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
        s_dot[do_d4 + 0][do_rg] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
        s_dot[do_d4 + 1][do_rg] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
        s_dot[do_d4 + 2][do_rg] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
        s_dot[do_d4 + 3][do_rg] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
      }}
    }};
    store_qdo(); {BAR}

    while (q_pos < q_end) {{
      int q_next = find_q(q_pos + 32);
      if (q_next < q_end) {{
        if (tid < 32) {{ ndoc = doc_b[q_next + tid]; nlse = LSE_bh[q_next + tid]; nd = D_bh[q_next + tid]; }}
        if (tid < 8 * QK4) {{
          const short *qp = Q_bh + (long)(q_next + q_rg * 4) * qk_stride_t + q_d4;
          rq0 = *((const int2_t *)qp); rq1 = *((const int2_t *)(qp + qk_stride_t));
          rq2 = *((const int2_t *)(qp + 2 * qk_stride_t)); rq3 = *((const int2_t *)(qp + 3 * qk_stride_t));
        }}
        if (tid < 8 * V4) {{
          const short *dp = dO_bh + (long)(q_next + do_rg * 4) * v_stride_t + do_d4;
          rd0 = *((const int2_t *)dp); rd1 = *((const int2_t *)(dp + v_stride_t));
          rd2 = *((const int2_t *)(dp + 2 * v_stride_t)); rd3 = *((const int2_t *)(dp + 3 * v_stride_t));
        }}
      }}
      #pragma unroll
      for (int sub = 0; sub < 2; sub++) {{
        int base = sub * 16; int q_sub = q_pos + base;
        int d_first = s_doc[base], d_last = s_doc[base + 15];
        if (d_last < doc_wg_min || d_first > doc_wg_max) continue;
        fp32_8 st_acc = {{0,0,0,0,0,0,0,0}};
        #pragma unroll
        for (int dt = 0; dt < QK_TILES; dt++) {{
          int ko = dt * 4 + half;
          uint2_v q_r = {{s_q[base + lane16][ko], s_q[base + lane16][ko + 2]}};
          st_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(q_r, k_reg[dt], st_acc);
        }}
        fp32_8 dpt_acc = {{0,0,0,0,0,0,0,0}};
        #pragma unroll
        for (int vt = 0; vt < V_TILES; vt++) {{
          int vo = vt * 4 + half;
          uint2_v do_r = {{s_do[base + lane16][vo], s_do[base + lane16][vo + 2]}};
          dpt_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(do_r, v_reg[vt], dpt_acc);
        }}
        bool full_valid = (q_sub >= kv_wg_start + 127) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                          && (window <= 0 || (q_sub + 15 - kv_wg_start < window));
        float p_vals[8], ds_vals[8];
        if (full_valid) {{
          #pragma unroll
          for (int i = 0; i < 8; i++) {{
            int qi_local = base + half * 8 + i;
            float p = fast_exp2(st_acc[i] * scale_log2 - s_lse[qi_local]);
            p_vals[i] = p; ds_vals[i] = p * (dpt_acc[i] * dp_sc - s_d[qi_local]);
          }}
        }} else {{
          #pragma unroll
          for (int i = 0; i < 8; i++) {{
            int qi_off = half * 8 + i, qi_local = base + qi_off, q_idx = q_sub + qi_off;
            bool valid = (k_idx <= q_idx) && (s_doc[qi_local] == doc_k);
            if (window > 0) valid = valid && (q_idx - k_idx < window);
            float lse_q = s_lse[qi_local];
            if (valid && lse_q > -1e20f) {{
              float p = fast_exp2(st_acc[i] * scale_log2 - lse_q);
              p_vals[i] = p; ds_vals[i] = p * (dpt_acc[i] * dp_sc - s_d[qi_local]);
            }} else {{ p_vals[i] = 0.0f; ds_vals[i] = 0.0f; }}
          }}
        }}
        float plo[4], phi[4], dlo[4], dhi[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {{
          float sp = (half == 0) ? p_vals[4 + i] : p_vals[i];
          float sds = (half == 0) ? ds_vals[4 + i] : ds_vals[i];
          float rp = shfl_xor16(sp), rds = shfl_xor16(sds);
          if (half == 0) {{ plo[i] = p_vals[i]; phi[i] = rp; dlo[i] = ds_vals[i]; dhi[i] = rds; }}
          else           {{ plo[i] = rp; phi[i] = p_vals[4 + i]; dlo[i] = rds; dhi[i] = ds_vals[4 + i]; }}
        }}
        uint2_v pt_reg  = {{pack4_f32_fp8(plo[0], plo[1], plo[2], plo[3], 256.0f), pack4_f32_fp8(phi[0], phi[1], phi[2], phi[3], 256.0f)}};
        uint2_v dst_reg = {{pack4_f32_bf8(dlo[0], dlo[1], dlo[2], dlo[3], ds_inv), pack4_f32_bf8(dhi[0], dhi[1], dhi[2], dhi[3], ds_inv)}};
        int tko = sub * 4 + half;
        #pragma unroll
        for (int vt = 0; vt < V_TILES; vt++) {{
          int dcol = vt * 16 + lane16;
          uint2_v dot_r = {{s_dot[dcol][tko], s_dot[dcol][tko + 2]}};
          dv_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(dot_r, pt_reg, dv_acc[vt]);
        }}
        #pragma unroll
        for (int dt = 0; dt < QK_TILES; dt++) {{
          int dcol = dt * 16 + lane16;
          uint2_v qt_r = {{s_qt[dcol][tko], s_qt[dcol][tko + 2]}};
          dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(qt_r, dst_reg, dk_acc[dt]);
        }}
      }}
      if (q_next < q_end) {{ {BAR} store_qdo(); {BAR} }}
      q_pos = q_next;
    }}
  }}
  short *dk_ptr = dK + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dk_acc[dt][i] * dk_sc);
    *((int4_t *)(dk_ptr + dt * 16 + half * 8)) = vo;
  }}
  short *dv_ptr = dV + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dv_acc[vt][i] * dv_sc);
    *((int4_t *)(dv_ptr + vt * 16 + half * 8)) = vo;
  }}
}}
"""
  return _FA_COMMON_HEADER + _FA_FP8_HELPERS + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define QK4 {QK4}
#define V4 {V4}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dkv_fp8(short *dK, short *dV, const short *Q, const short *K, const short *V, const short *dO,
                    const float *qkv_sc, const float *do_sc_p,
                    const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int kv_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const float q_sc = qkv_sc[bh];
  const float k_sc = qkv_sc[FA_B * FA_H + bh];
  const float v_sc = qkv_sc[2 * FA_B * FA_H + bh];
  const float do_sc = do_sc_p[bh];
  const float q_inv = 1.0f / q_sc;
  const float k_inv = 1.0f / k_sc;
  const float v_inv = 1.0f / v_sc;
  const float do_inv = 1.0f / do_sc;
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E * q_sc * k_sc;
  const float dp_sc = do_sc * v_sc;
  const float ds_inv = (do_sc > 1e-20f) ? (1.0f / do_sc) : 0.0f;
  const float dk_sc = scale * q_sc * do_sc;
  const float dv_sc = do_sc * (1.0f / 256.0f);
  const int window = (int)params[1];

  const int kv_wg_start = kv_blk * 128;
  const int k_idx = kv_wg_start + warp * 16 + lane16;
  const int doc_k = doc_ids[b * FA_T + k_idx];

  const int qk_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  const short *k_ptr = K + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  const short *v_ptr = V + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  uint2_v k_reg[QK_TILES], v_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = k_ptr + dt * 16 + half * 4;
    k_reg[dt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)p), k_inv), pack4_bf16_fp8(*((const int2_t *)(p + 8)), k_inv)}};
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = v_ptr + vt * 16 + half * 4;
    v_reg[vt] = (uint2_v){{pack4_bf16_fp8(*((const int2_t *)p), v_inv), pack4_bf16_fp8(*((const int2_t *)(p + 8)), v_inv)}};
  }}

  fp32_8 dk_acc[QK_TILES], dv_acc[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dk_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) dv_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  int q_start = kv_wg_start;
  int q_end = (window > 0) ? (kv_wg_start + 128 + window) : FA_T;
  if (q_end > FA_T) q_end = FA_T;
  q_end = ((q_end + 31) / 32) * 32;
  if (q_end > FA_T) q_end = FA_T;

  int doc_wg_min = doc_ids[b * FA_T + kv_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + kv_wg_start + 127];

  __attribute__((shared, aligned(32))) unsigned int s_q[32][QK4 + 1];
  __attribute__((shared, aligned(32))) unsigned int s_qt[D_QK][9];
  __attribute__((shared, aligned(32))) unsigned int s_do[32][V4 + 1];
  __attribute__((shared, aligned(32))) unsigned int s_dot[D_V][9];
  __attribute__((shared, aligned(16))) float s_lse[32];
  __attribute__((shared, aligned(16))) float s_d[32];
  __attribute__((shared, aligned(16))) int s_doc[32];

  for (int q_pos = q_start; q_pos < q_end; q_pos += 32) {{
    int d_first32 = doc_ids[b * FA_T + q_pos];
    int d_last32  = doc_ids[b * FA_T + q_pos + 31];
    if (d_last32 < doc_wg_min || d_first32 > doc_wg_max) continue;

    if (tid < 32) {{
      s_doc[tid] = doc_ids[b * FA_T + q_pos + tid];
      s_lse[tid] = LSE[((long)b * FA_H + h) * FA_T + q_pos + tid];
      s_d[tid]   = D_vec[((long)b * FA_H + h) * FA_T + q_pos + tid];
    }}
    if (tid < 8 * QK4) {{
      int rg = tid / QK4; int cg = tid - rg * QK4; int d4 = cg * 4;
      const short *qp = Q + ((long)b * FA_T + q_pos + rg * 4) * qk_stride_t + h * D_QK + d4;
      unsigned int b0 = pack4_bf16_fp8(*((const int2_t *)(qp + (long)0 * qk_stride_t)), q_inv);
      unsigned int b1 = pack4_bf16_fp8(*((const int2_t *)(qp + (long)1 * qk_stride_t)), q_inv);
      unsigned int b2 = pack4_bf16_fp8(*((const int2_t *)(qp + (long)2 * qk_stride_t)), q_inv);
      unsigned int b3 = pack4_bf16_fp8(*((const int2_t *)(qp + (long)3 * qk_stride_t)), q_inv);
      s_q[rg * 4 + 0][cg] = b0; s_q[rg * 4 + 1][cg] = b1; s_q[rg * 4 + 2][cg] = b2; s_q[rg * 4 + 3][cg] = b3;
      unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400);
      unsigned int a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
      unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400);
      unsigned int c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
      s_qt[d4 + 0][rg] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
      s_qt[d4 + 1][rg] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
      s_qt[d4 + 2][rg] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
      s_qt[d4 + 3][rg] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
    }}
    if (tid < 8 * V4) {{
      int rg = tid / V4; int cg = tid - rg * V4; int d4 = cg * 4;
      const short *dop = dO + ((long)b * FA_T + q_pos + rg * 4) * v_stride_t + h * D_V + d4;
      unsigned int b0 = pack4_bf16_fp8(*((const int2_t *)(dop + (long)0 * v_stride_t)), do_inv);
      unsigned int b1 = pack4_bf16_fp8(*((const int2_t *)(dop + (long)1 * v_stride_t)), do_inv);
      unsigned int b2 = pack4_bf16_fp8(*((const int2_t *)(dop + (long)2 * v_stride_t)), do_inv);
      unsigned int b3 = pack4_bf16_fp8(*((const int2_t *)(dop + (long)3 * v_stride_t)), do_inv);
      s_do[rg * 4 + 0][cg] = b0; s_do[rg * 4 + 1][cg] = b1; s_do[rg * 4 + 2][cg] = b2; s_do[rg * 4 + 3][cg] = b3;
      unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400);
      unsigned int a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
      unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400);
      unsigned int c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
      s_dot[d4 + 0][rg] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
      s_dot[d4 + 1][rg] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
      s_dot[d4 + 2][rg] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
      s_dot[d4 + 3][rg] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {{
      int base = sub * 16;
      int q_sub = q_pos + base;
      int d_first = s_doc[base];
      int d_last  = s_doc[base + 15];
      if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

      fp32_8 st_acc = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        int ko = dt * 4 + half;
        uint2_v q_r = {{s_q[base + lane16][ko], s_q[base + lane16][ko + 2]}};
        st_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(q_r, k_reg[dt], st_acc);
      }}
      fp32_8 dpt_acc = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        int vo = vt * 4 + half;
        uint2_v do_r = {{s_do[base + lane16][vo], s_do[base + lane16][vo + 2]}};
        dpt_acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(do_r, v_reg[vt], dpt_acc);
      }}

      bool full_valid = (q_sub >= kv_wg_start + 127) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                        && (window <= 0 || (q_sub + 15 - kv_wg_start < window));
      float p_vals[8], ds_vals[8];
      if (full_valid) {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int qi_local = base + half * 8 + i;
          float p = fast_exp2(st_acc[i] * scale_log2 - s_lse[qi_local]);
          p_vals[i] = p;
          ds_vals[i] = p * (dpt_acc[i] * dp_sc - s_d[qi_local]);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int qi_off = half * 8 + i;
          int qi_local = base + qi_off;
          int q_idx = q_sub + qi_off;
          bool valid = (k_idx <= q_idx) && (s_doc[qi_local] == doc_k);
          if (window > 0) valid = valid && (q_idx - k_idx < window);
          float lse_q = s_lse[qi_local];
          if (valid && lse_q > -1e20f) {{
            float p = fast_exp2(st_acc[i] * scale_log2 - lse_q);
            p_vals[i] = p;
            ds_vals[i] = p * (dpt_acc[i] * dp_sc - s_d[qi_local]);
          }} else {{
            p_vals[i] = 0.0f;
            ds_vals[i] = 0.0f;
          }}
        }}
      }}

      float plo[4], phi[4], dlo[4], dhi[4];
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        float sp = (half == 0) ? p_vals[4 + i] : p_vals[i];
        float sds = (half == 0) ? ds_vals[4 + i] : ds_vals[i];
        float rp = shfl_xor16(sp);
        float rds = shfl_xor16(sds);
        if (half == 0) {{ plo[i] = p_vals[i]; phi[i] = rp; dlo[i] = ds_vals[i]; dhi[i] = rds; }}
        else           {{ plo[i] = rp; phi[i] = p_vals[4 + i]; dlo[i] = rds; dhi[i] = ds_vals[4 + i]; }}
      }}
      uint2_v pt_reg  = {{pack4_f32_fp8(plo[0], plo[1], plo[2], plo[3], 256.0f), pack4_f32_fp8(phi[0], phi[1], phi[2], phi[3], 256.0f)}};
      uint2_v dst_reg = {{pack4_f32_bf8(dlo[0], dlo[1], dlo[2], dlo[3], ds_inv), pack4_f32_bf8(dhi[0], dhi[1], dhi[2], dhi[3], ds_inv)}};

      int tko = sub * 4 + half;
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        int dcol = vt * 16 + lane16;
        uint2_v dot_r = {{s_dot[dcol][tko], s_dot[dcol][tko + 2]}};
        dv_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(dot_r, pt_reg, dv_acc[vt]);
      }}
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        int dcol = dt * 16 + lane16;
        uint2_v qt_r = {{s_qt[dcol][tko], s_qt[dcol][tko + 2]}};
        dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_bf8_w32_gfx12(qt_r, dst_reg, dk_acc[dt]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  short *dk_ptr = dK + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dk_acc[dt][i] * dk_sc);
    *((int4_t *)(dk_ptr + dt * 16 + half * 8)) = vo;
  }}
  short *dv_ptr = dV + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dv_acc[vt][i] * dv_sc);
    *((int4_t *)(dv_ptr + vt * 16 + half * 8)) = vo;
  }}
}}
"""

def _fa_fwd_code(B: int, T: int, H: int, D_QK: int, D_V: int, rdna4: bool = False) -> str:
  # 8 waves (256 threads), 128 Q tokens per WG, 16 KV tokens per tile in LDS
  QK_TILES = D_QK // 16
  V_TILES = D_V // 16
  if rdna4:
    NK_LD = max(1, (32 * D_QK + 256 * 8 - 1) // (256 * 8))
    NV_LD = max(1, (32 * D_V + 256 * 8 - 1) // (256 * 8))
    BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
    return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f
typedef int int4_t __attribute__((ext_vector_type(4)));
__attribute__((device)) static inline unsigned int _fa_pack2_bf16(float a, float b) {{
  return (unsigned int)(unsigned short)f32_to_bf16(a) | ((unsigned int)(unsigned short)f32_to_bf16(b) << 16);
}}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_fwd(short *O, float *LSE, const short *Q, const short *K, const short *V,
            const int *doc_ids, const float *params) {{
  const float scale_log2 = params[0] * LOG2E;
  const int window = (int)params[1];

  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int q_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const int q_wg_start = q_blk * 128;
  const int q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];

  const int q_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;
  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * q_stride_t + h * D_QK;
  bf16_8 q_reg[QK_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *qp0 = q_ptr + dt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)qp0), v1 = *((const int2_t *)(qp0 + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ q_reg[dt][k] = s0[k]; q_reg[dt][k + 4] = s1[k]; }}
  }}

  fp32_8 o_acc[V_TILES];
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) o_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  float m_i = -1e30f;
  float l_i = 0.0f;

  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 32) * 32;
  int kv_end = q_wg_start + 128;

  int doc_wg_min = doc_ids[b * FA_T + q_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + q_wg_start + 127];

  __attribute__((shared, aligned(16))) short s_k[32][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_vt[D_V][36];
  __attribute__((shared, aligned(16))) int s_doc[32];

  const short *K_bh = K + (long)b * FA_T * q_stride_t + h * D_QK;
  const short *V_bh = V + (long)b * FA_T * v_stride_t + h * D_V;
  const int *doc_b = doc_ids + b * FA_T;

  int kv_pos = kv_start;
  while (kv_pos < kv_end && (doc_b[kv_pos + 31] < doc_wg_min || doc_b[kv_pos] > doc_wg_max)) kv_pos += 32;
  if (kv_pos < kv_end) {{
    int4_t nk[{NK_LD}], nv[{NV_LD}];
    int ndoc = (tid < 32) ? doc_b[kv_pos + tid] : 0;
    #pragma unroll
    for (int u = 0; u < {NK_LD}; u++) {{
      int idx = (tid + u * 256) * 8;
      if (idx < 32 * D_QK) {{ int r = idx / D_QK; int c = idx - r * D_QK; nk[u] = *((const int4_t *)(K_bh + (long)(kv_pos + r) * q_stride_t + c)); }}
    }}
    #pragma unroll
    for (int u = 0; u < {NV_LD}; u++) {{
      int idx = (tid + u * 256) * 8;
      if (idx < 32 * D_V) {{ int r = idx / D_V; int c = idx - r * D_V; nv[u] = *((const int4_t *)(V_bh + (long)(kv_pos + r) * v_stride_t + c)); }}
    }}
    if (tid < 32) s_doc[tid] = ndoc;
    #pragma unroll
    for (int u = 0; u < {NK_LD}; u++) {{
      int idx = (tid + u * 256) * 8;
      if (idx < 32 * D_QK) {{ int r = idx / D_QK; int c = idx - r * D_QK; *((int4_t *)&s_k[r][c]) = nk[u]; }}
    }}
    #pragma unroll
    for (int u = 0; u < {NV_LD}; u++) {{
      int idx = (tid + u * 256) * 8;
      if (idx < 32 * D_V) {{
        int r = idx / D_V; int c = idx - r * D_V; const short *sv = (const short *)&nv[u];
        #pragma unroll
        for (int q = 0; q < 8; q++) s_vt[c + q][r] = sv[q];
      }}
    }}
    {BAR}

    while (kv_pos < kv_end) {{
      int kv_next = kv_pos + 32;
      while (kv_next < kv_end && (doc_b[kv_next + 31] < doc_wg_min || doc_b[kv_next] > doc_wg_max)) kv_next += 32;
      if (kv_next < kv_end) {{
        if (tid < 32) ndoc = doc_b[kv_next + tid];
        #pragma unroll
        for (int u = 0; u < {NK_LD}; u++) {{
          int idx = (tid + u * 256) * 8;
          if (idx < 32 * D_QK) {{ int r = idx / D_QK; int c = idx - r * D_QK; nk[u] = *((const int4_t *)(K_bh + (long)(kv_next + r) * q_stride_t + c)); }}
        }}
        #pragma unroll
        for (int u = 0; u < {NV_LD}; u++) {{
          int idx = (tid + u * 256) * 8;
          if (idx < 32 * D_V) {{ int r = idx / D_V; int c = idx - r * D_V; nv[u] = *((const int4_t *)(V_bh + (long)(kv_next + r) * v_stride_t + c)); }}
        }}
      }}

      fp32_8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 k0, k1;
        const short *sk0 = &s_k[lane16][dt * 16 + half * 4];
        int2_t a0 = *((const int2_t *)sk0), a1 = *((const int2_t *)(sk0 + 8));
        const short *sa0 = (const short *)&a0, *sa1 = (const short *)&a1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ k0[k] = sa0[k]; k0[k + 4] = sa1[k]; }}
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k0, q_reg[dt], s0);
        const short *sk1 = &s_k[16 + lane16][dt * 16 + half * 4];
        int2_t b0 = *((const int2_t *)sk1), b1 = *((const int2_t *)(sk1 + 8));
        const short *sb0 = (const short *)&b0, *sb1 = (const short *)&b1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ k1[k] = sb0[k]; k1[k + 4] = sb1[k]; }}
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k1, q_reg[dt], s1);
      }}

      int d_first = s_doc[0], d_last = s_doc[31];
      bool full_valid = (q_wg_start >= kv_pos + 31) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                        && (window <= 0 || (q_wg_start + 127 - kv_pos < window));
      float tile_max = -1e30f;
      if (full_valid) {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          float v0 = s0[i] * scale_log2; s0[i] = v0; if (v0 > tile_max) tile_max = v0;
          float v1 = s1[i] * scale_log2; s1[i] = v1; if (v1 > tile_max) tile_max = v1;
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int kl0 = half * 8 + i; int ki0 = kv_pos + kl0;
          bool ok0 = (ki0 <= q_idx) && (s_doc[kl0] == doc_q) && (window <= 0 || q_idx - ki0 < window);
          float v0 = ok0 ? (s0[i] * scale_log2) : -1e30f; s0[i] = v0; if (v0 > tile_max) tile_max = v0;
          int kl1 = 16 + kl0; int ki1 = kv_pos + kl1;
          bool ok1 = (ki1 <= q_idx) && (s_doc[kl1] == doc_q) && (window <= 0 || q_idx - ki1 < window);
          float v1 = ok1 ? (s1[i] * scale_log2) : -1e30f; s1[i] = v1; if (v1 > tile_max) tile_max = v1;
        }}
      }}
      float om = shfl_xor16(tile_max); if (om > tile_max) tile_max = om;
      bool has_valid = (tile_max > -1e20f);
      float m_new = (has_valid && tile_max > m_i) ? tile_max : m_i;
      float alpha = (has_valid && m_i > -1e20f) ? fast_exp2(m_i - m_new) : (has_valid ? 0.0f : 1.0f);
      l_i *= alpha;
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) o_acc[vt] *= alpha;

      float p_sum = 0.0f;
      float p0v[8], p1v[8];
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        float q0 = (has_valid && s0[i] > -1e20f) ? fast_exp2(s0[i] - m_new) : 0.0f;
        float q1 = (has_valid && s1[i] > -1e20f) ? fast_exp2(s1[i] - m_new) : 0.0f;
        p0v[i] = q0; p1v[i] = q1; p_sum += q0 + q1;
      }}
      l_i += p_sum + shfl_xor16(p_sum);
      m_i = m_new;

      bf16_8 p0_reg, p1_reg;
      #pragma unroll
      for (int g = 0; g < 2; g++) {{
        int i0 = g * 2;
        unsigned int lo0 = _fa_pack2_bf16(p0v[i0], p0v[i0 + 1]);
        unsigned int hi0 = _fa_pack2_bf16(p0v[4 + i0], p0v[5 + i0]);
        unsigned int lo1 = _fa_pack2_bf16(p1v[i0], p1v[i0 + 1]);
        unsigned int hi1 = _fa_pack2_bf16(p1v[4 + i0], p1v[5 + i0]);
        unsigned int rp0 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hi0 : lo0));
        unsigned int rp1 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hi1 : lo1));
        unsigned int a0 = (half == 0) ? lo0 : rp0;
        unsigned int b0 = (half == 0) ? rp0 : hi0;
        unsigned int a1 = (half == 0) ? lo1 : rp1;
        unsigned int b1 = (half == 0) ? rp1 : hi1;
        p0_reg[i0] = (short)(a0 & 0xFFFF); p0_reg[i0 + 1] = (short)(a0 >> 16);
        p0_reg[4 + i0] = (short)(b0 & 0xFFFF); p0_reg[5 + i0] = (short)(b0 >> 16);
        p1_reg[i0] = (short)(a1 & 0xFFFF); p1_reg[i0 + 1] = (short)(a1 >> 16);
        p1_reg[4 + i0] = (short)(b1 & 0xFFFF); p1_reg[5 + i0] = (short)(b1 >> 16);
      }}

      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 v0;
        const short *sv0 = &s_vt[vt * 16 + lane16][half * 4];
        int2_t x0 = *((const int2_t *)sv0), x1 = *((const int2_t *)(sv0 + 8));
        const short *sx0 = (const short *)&x0, *sx1 = (const short *)&x1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ v0[k] = sx0[k]; v0[k + 4] = sx1[k]; }}
        o_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v0, p0_reg, o_acc[vt]);
      }}
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 v1;
        const short *sv1 = &s_vt[vt * 16 + lane16][16 + half * 4];
        int2_t y0 = *((const int2_t *)sv1), y1 = *((const int2_t *)(sv1 + 8));
        const short *sy0 = (const short *)&y0, *sy1 = (const short *)&y1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ v1[k] = sy0[k]; v1[k + 4] = sy1[k]; }}
        o_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v1, p1_reg, o_acc[vt]);
      }}

      if (kv_next < kv_end) {{
        {BAR}
        if (tid < 32) s_doc[tid] = ndoc;
        #pragma unroll
        for (int u = 0; u < {NK_LD}; u++) {{
          int idx = (tid + u * 256) * 8;
          if (idx < 32 * D_QK) {{ int r = idx / D_QK; int c = idx - r * D_QK; *((int4_t *)&s_k[r][c]) = nk[u]; }}
        }}
        #pragma unroll
        for (int u = 0; u < {NV_LD}; u++) {{
          int idx = (tid + u * 256) * 8;
          if (idx < 32 * D_V) {{
            int r = idx / D_V; int c = idx - r * D_V; const short *sv = (const short *)&nv[u];
            #pragma unroll
            for (int q = 0; q < 8; q++) s_vt[c + q][r] = sv[q];
          }}
        }}
        {BAR}
      }}
      kv_pos = kv_next;
    }}
  }}

  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  if (half == 0) {{
    LSE[((long)b * FA_H + h) * FA_T + q_idx] = (l_i > 0.0f) ? (m_i + __builtin_amdgcn_logf(l_i)) : -1e30f;
  }}
  short *o_ptr = O + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(o_acc[vt][i] * inv_l);
    *((int4_t *)(o_ptr + vt * 16 + half * 8)) = vo;
  }}
}}
"""
  return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_fwd(short *O, float *LSE, const short *Q, const short *K, const short *V,
            const int *doc_ids, const float *params) {{
  // params[0] = softmax_scale, params[1] = window_size (as float)
  const float scale_log2 = params[0] * LOG2E;
  const int window = (int)params[1];

  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4; // 0 or 1

  const int q_blk = __builtin_amdgcn_workgroup_id_x(); // 0 .. T/128 - 1
  const int bh = __builtin_amdgcn_workgroup_id_y();    // 0 .. B*H - 1
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const int q_wg_start = q_blk * 128;
  const int q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];

  // Load Q[q_idx, 0..D_QK-1] into registers (bf16_16 x QK_TILES)
  const int q_stride_t = FA_H * D_QK;
  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * q_stride_t + h * D_QK;
  bf16_16 q_reg[QK_TILES];
  for (int dt = 0; dt < QK_TILES; dt++) {{
    for (int k = 0; k < 16; k++) q_reg[dt][k] = q_ptr[dt * 16 + k];
  }}

  fp32_8 o_acc[V_TILES];
  for (int vt = 0; vt < V_TILES; vt++) o_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  float m_i = -1e30f;
  float l_i = 0.0f;

  // Compute KV tile range for this WG: [kv_start, kv_end)
  // Tokens in WG have q in [q_wg_start, q_wg_start + 127].
  // Causal: kv <= q_wg_start + 127. Window: kv > q_wg_start - window (if window > 0).
  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 16) * 16;
  int kv_end = q_wg_start + 128;

  // Quick doc_id range skip: doc_ids are monotonic non-decreasing within each sequence!
  int doc_wg_min = doc_ids[b * FA_T + q_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + q_wg_start + 127];

  typedef int int4_t __attribute__((ext_vector_type(4)));
  __attribute__((shared, aligned(16))) short s_k[16][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_v[16][D_V + 8];
  __attribute__((shared, aligned(16))) int s_doc[16];

  const int k_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  for (int kv_pos = kv_start; kv_pos < kv_end; kv_pos += 16) {{
    int d_first = doc_ids[b * FA_T + kv_pos];
    int d_last  = doc_ids[b * FA_T + kv_pos + 15];
    if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

    if (tid < 16) s_doc[tid] = doc_ids[b * FA_T + kv_pos + tid];
    for (int idx = tid * 8; idx < 16 * D_QK; idx += 256 * 8) {{
      int r = idx / D_QK; int c = idx - r * D_QK;
      const short *kp = K + ((long)b * FA_T + kv_pos + r) * k_stride_t + h * D_QK + c;
      *((int4_t *)&s_k[r][c]) = *((const int4_t *)kp);
    }}
    for (int idx = tid * 8; idx < 16 * D_V; idx += 256 * 8) {{
      int r = idx / D_V; int c = idx - r * D_V;
      const short *vp = V + ((long)b * FA_T + kv_pos + r) * v_stride_t + h * D_V + c;
      *((int4_t *)&s_v[r][c]) = *((const int4_t *)vp);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    fp32_8 s_acc = {{0,0,0,0,0,0,0,0}};
    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_16 k_reg = *((const bf16_16 *)&s_k[lane16][dt * 16]);
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k_reg, q_reg[dt], s_acc);
    }}

    bool full_valid = (q_wg_start >= kv_pos + 15) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                      && (window <= 0 || (q_wg_start + 127 - kv_pos < window));
    float tile_max = -1e30f;
    if (full_valid) {{
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        float val = s_acc[i] * scale_log2;
        s_acc[i] = val;
        if (val > tile_max) tile_max = val;
      }}
    }} else {{
      for (int i = 0; i < 8; i++) {{
        int k_idx = kv_pos + half + 2 * i;
        bool valid = (k_idx <= q_idx) && (s_doc[half + 2 * i] == doc_q);
        if (window > 0) valid = valid && (q_idx - k_idx < window);
        float val = valid ? (s_acc[i] * scale_log2) : -1e30f;
        s_acc[i] = val;
        if (val > tile_max) tile_max = val;
      }}
    }}
    float other_max = shfl_xor16(tile_max);
    if (other_max > tile_max) tile_max = other_max;

    bool has_valid = (tile_max > -1e20f);
    float m_new = (has_valid && tile_max > m_i) ? tile_max : m_i;
    float alpha = (has_valid && m_i > -1e20f) ? fast_exp2(m_i - m_new) : (has_valid ? 0.0f : 1.0f);

    l_i *= alpha;
    for (int vt = 0; vt < V_TILES; vt++) {{
      for (int i = 0; i < 8; i++) o_acc[vt][i] *= alpha;
    }}

    float p_sum = 0.0f;
    float p_vals[8];
    for (int i = 0; i < 8; i++) {{
      float p = (has_valid && s_acc[i] > -1e20f) ? fast_exp2(s_acc[i] - m_new) : 0.0f;
      p_vals[i] = p;
      p_sum += p;
    }}
    l_i += p_sum + shfl_xor16(p_sum);
    m_i = m_new;

    bf16_16 p_reg;
    for (int i = 0; i < 8; i++) {{
      float other_p = shfl_xor16(p_vals[i]);
      if (half == 0) {{
        p_reg[2 * i]     = f32_to_bf16(p_vals[i]);
        p_reg[2 * i + 1] = f32_to_bf16(other_p);
      }} else {{
        p_reg[2 * i]     = f32_to_bf16(other_p);
        p_reg[2 * i + 1] = f32_to_bf16(p_vals[i]);
      }}
    }}

    for (int vt = 0; vt < V_TILES; vt++) {{
      bf16_16 v_reg;
      for (int k = 0; k < 16; k++) v_reg[k] = s_v[k][vt * 16 + lane16];
      o_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v_reg, p_reg, o_acc[vt]);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  // Normalize O and write out
  float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  // Store LSE in log2 domain: m_i + log2(l_i)
  if (half == 0) {{
    LSE[((long)b * FA_H + h) * FA_T + q_idx] = (l_i > 0.0f) ? (m_i + __builtin_amdgcn_logf(l_i)) : -1e30f;
  }}
  short *o_ptr = O + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  for (int vt = 0; vt < V_TILES; vt++) {{
    for (int i = 0; i < 8; i++) {{
      int d = vt * 16 + half + 2 * i;
      o_ptr[d] = f32_to_bf16(o_acc[vt][i] * inv_l);
    }}
  }}
}}
"""

def _fa_bwd_pre_code(B: int, T: int, H: int, D_V: int) -> str:
  # Warp-coalesced D[b, h, t] = sum_d O[b, t, h, d] * dO[b, t, h, d] (fp32):
  # Each lane loads 1 int4_t (8 BF16s = 16 bytes) -> 16 lanes/row for D_V=128 (2 rows/warp), 8 lanes/row for D_V=64 (4 rows/warp)!
  assert D_V in (64, 128)
  lanes_per_row = D_V // 8
  rows_per_wg = 256 // lanes_per_row
  red_init = lanes_per_row // 2
  return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_V {D_V}
#define LPR {lanes_per_row}
#define RPW {rows_per_wg}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_pre(float *D_out, const short *O, const short *dO) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31;
  int row_in_wg = tid / LPR;
  int sub = tid & (LPR - 1);
  int idx = __builtin_amdgcn_workgroup_id_x() * RPW + row_in_wg;
  int total = FA_B * FA_T * FA_H;
  if (idx >= total) return;
  const int4_t *op = (const int4_t *)(O + (long)idx * D_V);
  const int4_t *dop = (const int4_t *)(dO + (long)idx * D_V);
  int4_t vo = op[sub], vdo = dop[sub];
  const short *so = (const short *)&vo, *sdo = (const short *)&vdo;
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; i++) acc += bf16_to_f32(so[i]) * bf16_to_f32(sdo[i]);
  #pragma unroll
  for (int off = {red_init}; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    acc += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc)));
  }}
  if (sub == 0) {{
    int h = idx % FA_H;
    int bt = idx / FA_H;
    int t = bt % FA_T;
    int b = bt / FA_T;
    D_out[((long)b * FA_H + h) * FA_T + t] = acc;
  }}
}}
"""

def _fa_bwd_dq_code(B: int, T: int, H: int, D_QK: int, D_V: int, rdna4: bool = False) -> str:
  # Each WG handles 128 Q tokens (8 waves x 16), loops over causal + window KV tiles, ZERO atomics!
  QK_TILES = D_QK // 16
  V_TILES = D_V // 16
  if rdna4 and D_QK >= 128:
    NK_LD = max(1, (32 * D_QK + 256 * 8 - 1) // (256 * 8))
    NV_LD = max(1, (32 * D_V + 256 * 8 - 1) // (256 * 8))
    BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
    return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f
typedef int int4_t __attribute__((ext_vector_type(4)));
__attribute__((device)) static inline unsigned int _fa_pack2_bf16(float a, float b) {{
  return (unsigned int)(unsigned short)f32_to_bf16(a) | ((unsigned int)(unsigned short)f32_to_bf16(b) << 16);
}}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dq(short *dQ, const short *Q, const short *K, const short *V, const short *dO,
               const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const float scale = params[0], scale_log2 = scale * LOG2E;
  const int window = (int)params[1];
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5, lane = tid & 31, lane16 = lane & 15, half = lane >> 4;
  const int q_blk = __builtin_amdgcn_workgroup_id_x(), bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H, h = bh - b * FA_H;
  const int q_wg_start = q_blk * 128, q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];
  const float lse_q = LSE[((long)b * FA_H + h) * FA_T + q_idx];
  const float d_q   = D_vec[((long)b * FA_H + h) * FA_T + q_idx];
  const int qk_stride_t = FA_H * D_QK, v_stride_t = FA_H * D_V;
  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  const short *do_ptr = dO + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  bf16_8 q_reg[QK_TILES], do_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = q_ptr + dt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ q_reg[dt][k] = s0[k]; q_reg[dt][4 + k] = s1[k]; }}
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = do_ptr + vt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ do_reg[vt][k] = s0[k]; do_reg[vt][4 + k] = s1[k]; }}
  }}
  fp32_8 dq_acc[QK_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dq_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 32) * 32;
  int kv_end = q_wg_start + 128;
  int doc_wg_min = doc_ids[b * FA_T + q_wg_start], doc_wg_max = doc_ids[b * FA_T + q_wg_start + 127];

  __attribute__((shared, aligned(16))) short s_k[32][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_kt[D_QK][36];
  __attribute__((shared, aligned(16))) short s_v[32][D_V + 8];
  __attribute__((shared, aligned(16))) int s_doc[32];
  const short *K_bh = K + (long)b * FA_T * qk_stride_t + h * D_QK;
  const short *V_bh = V + (long)b * FA_T * v_stride_t + h * D_V;
  const int *doc_b = doc_ids + b * FA_T;

  int kv_pos = kv_start;
  while (kv_pos < kv_end && (doc_b[kv_pos + 31] < doc_wg_min || doc_b[kv_pos] > doc_wg_max)) kv_pos += 32;
  if (kv_pos < kv_end) {{
    int4_t nk[{NK_LD}], nv[{NV_LD}];
    int ndoc = (tid < 32) ? doc_b[kv_pos + tid] : 0;
    #pragma unroll
    for (int u = 0; u < {NK_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; nk[u] = *((const int4_t *)(K_bh + (long)(kv_pos + r) * qk_stride_t + c)); }} }}
    #pragma unroll
    for (int u = 0; u < {NV_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; nv[u] = *((const int4_t *)(V_bh + (long)(kv_pos + r) * v_stride_t + c)); }} }}
    if (tid < 32) s_doc[tid] = ndoc;
    #pragma unroll
    for (int u = 0; u < {NK_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; *((int4_t *)&s_k[r][c]) = nk[u]; const short *sk = (const short *)&nk[u];
      #pragma unroll
      for (int q = 0; q < 8; q++) s_kt[c + q][r] = sk[q]; }} }}
    #pragma unroll
    for (int u = 0; u < {NV_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; *((int4_t *)&s_v[r][c]) = nv[u]; }} }}
    {BAR}

    while (kv_pos < kv_end) {{
      int kv_next = kv_pos + 32;
      while (kv_next < kv_end && (doc_b[kv_next + 31] < doc_wg_min || doc_b[kv_next] > doc_wg_max)) kv_next += 32;
      if (kv_next < kv_end) {{
        if (tid < 32) ndoc = doc_b[kv_next + tid];
        #pragma unroll
        for (int u = 0; u < {NK_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; nk[u] = *((const int4_t *)(K_bh + (long)(kv_next + r) * qk_stride_t + c)); }} }}
        #pragma unroll
        for (int u = 0; u < {NV_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; nv[u] = *((const int4_t *)(V_bh + (long)(kv_next + r) * v_stride_t + c)); }} }}
      }}

      fp32_8 s0 = {{0,0,0,0,0,0,0,0}}, s1 = {{0,0,0,0,0,0,0,0}};
      fp32_8 dp0 = {{0,0,0,0,0,0,0,0}}, dp1 = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 k0, k1;
        const short *p0 = &s_k[lane16][dt * 16 + half * 4];
        int2_t a0 = *((const int2_t *)p0), a1 = *((const int2_t *)(p0 + 8));
        const short *sa0 = (const short *)&a0, *sa1 = (const short *)&a1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ k0[k] = sa0[k]; k0[4 + k] = sa1[k]; }}
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k0, q_reg[dt], s0);
        const short *p1 = &s_k[16 + lane16][dt * 16 + half * 4];
        int2_t b0 = *((const int2_t *)p1), b1 = *((const int2_t *)(p1 + 8));
        const short *sb0 = (const short *)&b0, *sb1 = (const short *)&b1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ k1[k] = sb0[k]; k1[4 + k] = sb1[k]; }}
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k1, q_reg[dt], s1);
      }}
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 v0, v1;
        const short *p0 = &s_v[lane16][vt * 16 + half * 4];
        int2_t a0 = *((const int2_t *)p0), a1 = *((const int2_t *)(p0 + 8));
        const short *sa0 = (const short *)&a0, *sa1 = (const short *)&a1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ v0[k] = sa0[k]; v0[4 + k] = sa1[k]; }}
        dp0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v0, do_reg[vt], dp0);
        const short *p1 = &s_v[16 + lane16][vt * 16 + half * 4];
        int2_t b0 = *((const int2_t *)p1), b1 = *((const int2_t *)(p1 + 8));
        const short *sb0 = (const short *)&b0, *sb1 = (const short *)&b1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ v1[k] = sb0[k]; v1[4 + k] = sb1[k]; }}
        dp1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v1, do_reg[vt], dp1);
      }}

      int d_first = s_doc[0], d_last = s_doc[31];
      bool full_valid = (q_wg_start >= kv_pos + 31) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                        && (window <= 0 || (q_wg_start + 127 - kv_pos < window));
      float d0v[8], d1v[8];
      if (full_valid) {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          d0v[i] = fast_exp2(s0[i] * scale_log2 - lse_q) * (dp0[i] - d_q);
          d1v[i] = fast_exp2(s1[i] * scale_log2 - lse_q) * (dp1[i] - d_q);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int kl0 = half * 8 + i; int ki0 = kv_pos + kl0;
          bool ok0 = (ki0 <= q_idx) && (s_doc[kl0] == doc_q) && (lse_q > -1e20f) && (window <= 0 || q_idx - ki0 < window);
          d0v[i] = ok0 ? (fast_exp2(s0[i] * scale_log2 - lse_q) * (dp0[i] - d_q)) : 0.0f;
          int kl1 = 16 + kl0; int ki1 = kv_pos + kl1;
          bool ok1 = (ki1 <= q_idx) && (s_doc[kl1] == doc_q) && (lse_q > -1e20f) && (window <= 0 || q_idx - ki1 < window);
          d1v[i] = ok1 ? (fast_exp2(s1[i] * scale_log2 - lse_q) * (dp1[i] - d_q)) : 0.0f;
        }}
      }}

      bf16_8 ds0_reg, ds1_reg;
      #pragma unroll
      for (int g = 0; g < 2; g++) {{
        int i0 = g * 2;
        unsigned int lo0 = _fa_pack2_bf16(d0v[i0], d0v[i0 + 1]), hi0 = _fa_pack2_bf16(d0v[4 + i0], d0v[5 + i0]);
        unsigned int lo1 = _fa_pack2_bf16(d1v[i0], d1v[i0 + 1]), hi1 = _fa_pack2_bf16(d1v[4 + i0], d1v[5 + i0]);
        unsigned int r0 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hi0 : lo0));
        unsigned int r1 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hi1 : lo1));
        unsigned int a0 = (half == 0) ? lo0 : r0, b0 = (half == 0) ? r0 : hi0;
        unsigned int a1 = (half == 0) ? lo1 : r1, b1 = (half == 0) ? r1 : hi1;
        ds0_reg[i0] = (short)(a0 & 0xFFFF); ds0_reg[i0 + 1] = (short)(a0 >> 16);
        ds0_reg[4 + i0] = (short)(b0 & 0xFFFF); ds0_reg[5 + i0] = (short)(b0 >> 16);
        ds1_reg[i0] = (short)(a1 & 0xFFFF); ds1_reg[i0 + 1] = (short)(a1 >> 16);
        ds1_reg[4 + i0] = (short)(b1 & 0xFFFF); ds1_reg[5 + i0] = (short)(b1 >> 16);
      }}

      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 kt0;
        const short *p = &s_kt[dt * 16 + lane16][half * 4];
        int2_t x0 = *((const int2_t *)p), x1 = *((const int2_t *)(p + 8));
        const short *sx0 = (const short *)&x0, *sx1 = (const short *)&x1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ kt0[k] = sx0[k]; kt0[4 + k] = sx1[k]; }}
        dq_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kt0, ds0_reg, dq_acc[dt]);
      }}
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 kt1;
        const short *p = &s_kt[dt * 16 + lane16][16 + half * 4];
        int2_t y0 = *((const int2_t *)p), y1 = *((const int2_t *)(p + 8));
        const short *sy0 = (const short *)&y0, *sy1 = (const short *)&y1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ kt1[k] = sy0[k]; kt1[4 + k] = sy1[k]; }}
        dq_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kt1, ds1_reg, dq_acc[dt]);
      }}

      if (kv_next < kv_end) {{
        {BAR}
        if (tid < 32) s_doc[tid] = ndoc;
        #pragma unroll
        for (int u = 0; u < {NK_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; *((int4_t *)&s_k[r][c]) = nk[u]; const short *sk = (const short *)&nk[u];
          #pragma unroll
          for (int q = 0; q < 8; q++) s_kt[c + q][r] = sk[q]; }} }}
        #pragma unroll
        for (int u = 0; u < {NV_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; *((int4_t *)&s_v[r][c]) = nv[u]; }} }}
        {BAR}
      }}
      kv_pos = kv_next;
    }}
  }}
  short *dq_ptr = dQ + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dq_acc[dt][i] * scale);
    *((int4_t *)(dq_ptr + dt * 16 + half * 8)) = vo;
  }}
}}
"""
  if rdna4:
    return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dq(short *dQ, const short *Q, const short *K, const short *V, const short *dO,
               const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E;
  const int window = (int)params[1];

  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int q_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const int q_wg_start = q_blk * 128;
  const int q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];
  const float lse_q = LSE[((long)b * FA_H + h) * FA_T + q_idx];
  const float d_q = D_vec[((long)b * FA_H + h) * FA_T + q_idx];

  const int qk_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  const short *do_ptr = dO + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  bf16_8 q_reg[QK_TILES], do_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = q_ptr + dt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ q_reg[dt][k] = s0[k]; q_reg[dt][4 + k] = s1[k]; }}
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = do_ptr + vt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ do_reg[vt][k] = s0[k]; do_reg[vt][4 + k] = s1[k]; }}
  }}

  fp32_8 dq_acc[QK_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dq_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 32) * 32;
  int kv_end = q_wg_start + 128;

  int doc_wg_min = doc_ids[b * FA_T + q_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + q_wg_start + 127];

  typedef int int4_t __attribute__((ext_vector_type(4)));
  __attribute__((shared, aligned(16))) short s_k[32][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_kt[D_QK][36];
  __attribute__((shared, aligned(16))) short s_v[32][D_V + 8];
  __attribute__((shared, aligned(16))) int s_doc[32];

  for (int kv_pos = kv_start; kv_pos < kv_end; kv_pos += 32) {{
    int d_first32 = doc_ids[b * FA_T + kv_pos];
    int d_last32  = doc_ids[b * FA_T + kv_pos + 31];
    if (d_last32 < doc_wg_min || d_first32 > doc_wg_max) continue;

    if (tid < 32) s_doc[tid] = doc_ids[b * FA_T + kv_pos + tid];
    #pragma unroll
    for (int idx = tid * 8; idx < 32 * D_QK; idx += 256 * 8) {{
      int r = idx / D_QK; int c = idx - r * D_QK;
      const short *kp = K + ((long)b * FA_T + kv_pos + r) * qk_stride_t + h * D_QK + c;
      int4_t kv = *((const int4_t *)kp);
      *((int4_t *)&s_k[r][c]) = kv;
      const short *sk = (const short *)&kv;
      #pragma unroll
      for (int q = 0; q < 8; q++) s_kt[c + q][r] = sk[q];
    }}
    #pragma unroll
    for (int idx = tid * 8; idx < 32 * D_V; idx += 256 * 8) {{
      int r = idx / D_V; int c = idx - r * D_V;
      const short *vp = V + ((long)b * FA_T + kv_pos + r) * v_stride_t + h * D_V + c;
      *((int4_t *)&s_v[r][c]) = *((const int4_t *)vp);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int sub = 0; sub < 2; sub++) {{
      int base = sub * 16;
      int kv_sub = kv_pos + base;
      int d_first = s_doc[base];
      int d_last  = s_doc[base + 15];
      if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

      fp32_8 s_acc = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 k_reg;
        const short *sk = &s_k[base + lane16][dt * 16 + half * 4];
        int2_t kv0 = *((const int2_t *)sk), kv1 = *((const int2_t *)(sk + 8));
        const short *ks0 = (const short *)&kv0, *ks1 = (const short *)&kv1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ k_reg[k] = ks0[k]; k_reg[4 + k] = ks1[k]; }}
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(k_reg, q_reg[dt], s_acc);
      }}
      fp32_8 dp_acc = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 v_reg;
        const short *sv = &s_v[base + lane16][vt * 16 + half * 4];
        int2_t vv0 = *((const int2_t *)sv), vv1 = *((const int2_t *)(sv + 8));
        const short *vs0 = (const short *)&vv0, *vs1 = (const short *)&vv1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ v_reg[k] = vs0[k]; v_reg[4 + k] = vs1[k]; }}
        dp_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(v_reg, do_reg[vt], dp_acc);
      }}

      bool full_valid = (q_wg_start >= kv_sub + 15) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                        && (window <= 0 || (q_wg_start + 127 - kv_sub < window));
      float ds_vals[8];
      if (full_valid) {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          float p = fast_exp2(s_acc[i] * scale_log2 - lse_q);
          ds_vals[i] = p * (dp_acc[i] - d_q);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int kl = half * 8 + i;
          int k_idx = kv_sub + kl;
          bool valid = (k_idx <= q_idx) && (s_doc[base + kl] == doc_q);
          if (window > 0) valid = valid && (q_idx - k_idx < window);
          if (valid && lse_q > -1e20f) {{
            float p = fast_exp2(s_acc[i] * scale_log2 - lse_q);
            ds_vals[i] = p * (dp_acc[i] - d_q);
          }} else {{
            ds_vals[i] = 0.0f;
          }}
        }}
      }}

      bf16_8 ds_reg;
      #pragma unroll
      for (int i = 0; i < 4; i++) {{
        float send_v = (half == 0) ? ds_vals[4 + i] : ds_vals[i];
        float recv_v = shfl_xor16(send_v);
        if (half == 0) {{
          ds_reg[i]     = f32_to_bf16(ds_vals[i]);
          ds_reg[4 + i] = f32_to_bf16(recv_v);
        }} else {{
          ds_reg[i]     = f32_to_bf16(recv_v);
          ds_reg[4 + i] = f32_to_bf16(ds_vals[4 + i]);
        }}
      }}

      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 kt_reg;
        const short *skt = &s_kt[dt * 16 + lane16][base + half * 4];
        int2_t kv0 = *((const int2_t *)skt), kv1 = *((const int2_t *)(skt + 8));
        const short *ks0 = (const short *)&kv0, *ks1 = (const short *)&kv1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ kt_reg[k] = ks0[k]; kt_reg[4 + k] = ks1[k]; }}
        dq_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(kt_reg, ds_reg, dq_acc[dt]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  short *dq_ptr = dQ + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dq_acc[dt][i] * scale);
    *((int4_t *)(dq_ptr + dt * 16 + half * 8)) = vo;
  }}
}}
"""
  return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dq(short *dQ, const short *Q, const short *K, const short *V, const short *dO,
               const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E;
  const int window = (int)params[1];

  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int q_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const int q_wg_start = q_blk * 128;
  const int q_idx = q_wg_start + warp * 16 + lane16;
  const int doc_q = doc_ids[b * FA_T + q_idx];
  const float lse_q = LSE[((long)b * FA_H + h) * FA_T + q_idx];
  const float d_q = D_vec[((long)b * FA_H + h) * FA_T + q_idx];

  const int qk_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  const short *q_ptr = Q + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  const short *do_ptr = dO + ((long)b * FA_T + q_idx) * v_stride_t + h * D_V;
  bf16_16 q_reg[QK_TILES], do_reg[V_TILES];
  for (int dt = 0; dt < QK_TILES; dt++)
    for (int k = 0; k < 16; k++) q_reg[dt][k] = q_ptr[dt * 16 + k];
  for (int vt = 0; vt < V_TILES; vt++)
    for (int k = 0; k < 16; k++) do_reg[vt][k] = do_ptr[vt * 16 + k];

  fp32_8 dq_acc[QK_TILES];
  for (int dt = 0; dt < QK_TILES; dt++) dq_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  int kv_start = (window > 0) ? (q_wg_start - window) : 0;
  if (kv_start < 0) kv_start = 0;
  kv_start = (kv_start / 16) * 16;
  int kv_end = q_wg_start + 128;

  int doc_wg_min = doc_ids[b * FA_T + q_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + q_wg_start + 127];

  typedef int int4_t __attribute__((ext_vector_type(4)));
  __attribute__((shared, aligned(16))) short s_k[16][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_v[16][D_V + 8];
  __attribute__((shared, aligned(16))) int s_doc[16];

  for (int kv_pos = kv_start; kv_pos < kv_end; kv_pos += 16) {{
    int d_first = doc_ids[b * FA_T + kv_pos];
    int d_last  = doc_ids[b * FA_T + kv_pos + 15];
    if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

    if (tid < 16) s_doc[tid] = doc_ids[b * FA_T + kv_pos + tid];
    for (int idx = tid * 8; idx < 16 * D_QK; idx += 256 * 8) {{
      int r = idx / D_QK; int c = idx - r * D_QK;
      const short *kp = K + ((long)b * FA_T + kv_pos + r) * qk_stride_t + h * D_QK + c;
      *((int4_t *)&s_k[r][c]) = *((const int4_t *)kp);
    }}
    for (int idx = tid * 8; idx < 16 * D_V; idx += 256 * 8) {{
      int r = idx / D_V; int c = idx - r * D_V;
      const short *vp = V + ((long)b * FA_T + kv_pos + r) * v_stride_t + h * D_V + c;
      *((int4_t *)&s_v[r][c]) = *((const int4_t *)vp);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    fp32_8 s_acc = {{0,0,0,0,0,0,0,0}};
    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_16 k_reg = *((const bf16_16 *)&s_k[lane16][dt * 16]);
      s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k_reg, q_reg[dt], s_acc);
    }}
    fp32_8 dp_acc = {{0,0,0,0,0,0,0,0}};
    for (int vt = 0; vt < V_TILES; vt++) {{
      bf16_16 v_reg = *((const bf16_16 *)&s_v[lane16][vt * 16]);
      dp_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v_reg, do_reg[vt], dp_acc);
    }}

    bool full_valid = (q_wg_start >= kv_pos + 15) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                      && (window <= 0 || (q_wg_start + 127 - kv_pos < window));
    float ds_vals[8];
    if (full_valid) {{
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        float p = fast_exp2(s_acc[i] * scale_log2 - lse_q);
        ds_vals[i] = p * (dp_acc[i] - d_q);
      }}
    }} else {{
      for (int i = 0; i < 8; i++) {{
        int k_idx = kv_pos + half + 2 * i;
        bool valid = (k_idx <= q_idx) && (s_doc[half + 2 * i] == doc_q);
        if (window > 0) valid = valid && (q_idx - k_idx < window);
        if (valid && lse_q > -1e20f) {{
          float p = fast_exp2(s_acc[i] * scale_log2 - lse_q);
          ds_vals[i] = p * (dp_acc[i] - d_q);
        }} else {{
          ds_vals[i] = 0.0f;
        }}
      }}
    }}

    bf16_16 ds_reg;
    for (int i = 0; i < 8; i++) {{
      float other_ds = shfl_xor16(ds_vals[i]);
      if (half == 0) {{
        ds_reg[2 * i]     = f32_to_bf16(ds_vals[i]);
        ds_reg[2 * i + 1] = f32_to_bf16(other_ds);
      }} else {{
        ds_reg[2 * i]     = f32_to_bf16(other_ds);
        ds_reg[2 * i + 1] = f32_to_bf16(ds_vals[i]);
      }}
    }}

    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_16 kt_reg;
      for (int k = 0; k < 16; k++) kt_reg[k] = s_k[k][dt * 16 + lane16];
      dq_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(kt_reg, ds_reg, dq_acc[dt]);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  short *dq_ptr = dQ + ((long)b * FA_T + q_idx) * qk_stride_t + h * D_QK;
  for (int dt = 0; dt < QK_TILES; dt++) {{
    for (int i = 0; i < 8; i++) {{
      int d = dt * 16 + half + 2 * i;
      dq_ptr[d] = f32_to_bf16(dq_acc[dt][i] * scale);
    }}
  }}
}}
"""

def _fa_bwd_dkv_code(B: int, T: int, H: int, D_QK: int, D_V: int, rdna4: bool = False) -> str:
  # Each WG handles 128 KV tokens (8 waves x 16), loops over causal + window Q tiles, ZERO atomics!
  QK_TILES = D_QK // 16
  V_TILES = D_V // 16
  if rdna4 and (D_QK == 128 or D_V == 128):
    NQ_LD = max(1, (32 * D_QK + 256 * 8 - 1) // (256 * 8))
    NDO_LD = max(1, (32 * D_V + 256 * 8 - 1) // (256 * 8))
    BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
__attribute__((device)) static inline unsigned int _fa_p2_bf16(float a, float b) {{
  return (unsigned int)(unsigned short)f32_to_bf16(a) | ((unsigned int)(unsigned short)f32_to_bf16(b) << 16);
}}
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dkv(short *dK, short *dV, const short *Q, const short *K, const short *V, const short *dO,
                const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const float scale = params[0], scale_log2 = scale * LOG2E;
  const int window = (int)params[1];
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5, lane = tid & 31, lane16 = lane & 15, half = lane >> 4;
  const int kv_blk = __builtin_amdgcn_workgroup_id_x(), bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H, h = bh - b * FA_H;
  const int kv_wg_start = kv_blk * 128, k_idx = kv_wg_start + warp * 16 + lane16;
  const int doc_k = doc_ids[b * FA_T + k_idx];
  const int qk_stride_t = FA_H * D_QK, v_stride_t = FA_H * D_V;
  const short *k_ptr = K + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  const short *v_ptr = V + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  bf16_8 k_reg[QK_TILES], v_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = k_ptr + dt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ k_reg[dt][k] = s0[k]; k_reg[dt][4 + k] = s1[k]; }}
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = v_ptr + vt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ v_reg[vt][k] = s0[k]; v_reg[vt][4 + k] = s1[k]; }}
  }}
  fp32_8 dk_acc[QK_TILES], dv_acc[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dk_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) dv_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  int q_start = kv_wg_start;
  int q_end = (window > 0) ? (kv_wg_start + 128 + window) : FA_T;
  if (q_end > FA_T) q_end = FA_T;
  q_end = ((q_end + 31) / 32) * 32;
  if (q_end > FA_T) q_end = FA_T;
  int doc_wg_min = doc_ids[b * FA_T + kv_wg_start], doc_wg_max = doc_ids[b * FA_T + kv_wg_start + 127];

  __attribute__((shared, aligned(16))) short s_q[32][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_do[32][D_V + 8];
  __attribute__((shared, aligned(16))) short s_qt[D_QK][36];
  __attribute__((shared, aligned(16))) short s_dot[D_V][36];
  __attribute__((shared, aligned(16))) float s_lse[32];
  __attribute__((shared, aligned(16))) float s_d[32];
  __attribute__((shared, aligned(16))) int s_doc[32];
  const short *Q_bh = Q + (long)b * FA_T * qk_stride_t + h * D_QK;
  const short *dO_bh = dO + (long)b * FA_T * v_stride_t + h * D_V;
  const float *LSE_bh = LSE + ((long)b * FA_H + h) * FA_T;
  const float *D_bh = D_vec + ((long)b * FA_H + h) * FA_T;
  const int *doc_b = doc_ids + b * FA_T;

  int q_pos = q_start;
  while (q_pos < q_end && (doc_b[q_pos + 31] < doc_wg_min || doc_b[q_pos] > doc_wg_max)) q_pos += 32;
  if (q_pos < q_end) {{
    int4_t nq[{NQ_LD}], ndo[{NDO_LD}];
    int ndoc = 0; float nlse = 0.0f, nd = 0.0f;
    if (tid < 32) {{ ndoc = doc_b[q_pos + tid]; nlse = LSE_bh[q_pos + tid]; nd = D_bh[q_pos + tid]; }}
    #pragma unroll
    for (int u = 0; u < {NQ_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; nq[u] = *((const int4_t *)(Q_bh + (long)(q_pos + r) * qk_stride_t + c)); }} }}
    #pragma unroll
    for (int u = 0; u < {NDO_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; ndo[u] = *((const int4_t *)(dO_bh + (long)(q_pos + r) * v_stride_t + c)); }} }}
    if (tid < 32) {{ s_doc[tid] = ndoc; s_lse[tid] = nlse; s_d[tid] = nd; }}
    #pragma unroll
    for (int u = 0; u < {NQ_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; *((int4_t *)&s_q[r][c]) = nq[u]; const short *sq = (const short *)&nq[u];
      #pragma unroll
      for (int q = 0; q < 8; q++) s_qt[c + q][r] = sq[q]; }} }}
    #pragma unroll
    for (int u = 0; u < {NDO_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; *((int4_t *)&s_do[r][c]) = ndo[u]; const short *sdo = (const short *)&ndo[u];
      #pragma unroll
      for (int q = 0; q < 8; q++) s_dot[c + q][r] = sdo[q]; }} }}
    {BAR}

    while (q_pos < q_end) {{
      int q_next = q_pos + 32;
      while (q_next < q_end && (doc_b[q_next + 31] < doc_wg_min || doc_b[q_next] > doc_wg_max)) q_next += 32;
      if (q_next < q_end) {{
        if (tid < 32) {{ ndoc = doc_b[q_next + tid]; nlse = LSE_bh[q_next + tid]; nd = D_bh[q_next + tid]; }}
        #pragma unroll
        for (int u = 0; u < {NQ_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; nq[u] = *((const int4_t *)(Q_bh + (long)(q_next + r) * qk_stride_t + c)); }} }}
        #pragma unroll
        for (int u = 0; u < {NDO_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; ndo[u] = *((const int4_t *)(dO_bh + (long)(q_next + r) * v_stride_t + c)); }} }}
      }}

      fp32_8 st0 = {{0,0,0,0,0,0,0,0}}, st1 = {{0,0,0,0,0,0,0,0}};
      fp32_8 dpt0 = {{0,0,0,0,0,0,0,0}}, dpt1 = {{0,0,0,0,0,0,0,0}};
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 q0, q1;
        const short *p0 = &s_q[lane16][dt * 16 + half * 4];
        int2_t a0 = *((const int2_t *)p0), a1 = *((const int2_t *)(p0 + 8));
        const short *sa0 = (const short *)&a0, *sa1 = (const short *)&a1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ q0[k] = sa0[k]; q0[4 + k] = sa1[k]; }}
        st0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q0, k_reg[dt], st0);
        const short *p1 = &s_q[16 + lane16][dt * 16 + half * 4];
        int2_t b0 = *((const int2_t *)p1), b1 = *((const int2_t *)(p1 + 8));
        const short *sb0 = (const short *)&b0, *sb1 = (const short *)&b1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ q1[k] = sb0[k]; q1[4 + k] = sb1[k]; }}
        st1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q1, k_reg[dt], st1);
      }}
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 do0, do1;
        const short *p0 = &s_do[lane16][vt * 16 + half * 4];
        int2_t a0 = *((const int2_t *)p0), a1 = *((const int2_t *)(p0 + 8));
        const short *sa0 = (const short *)&a0, *sa1 = (const short *)&a1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ do0[k] = sa0[k]; do0[4 + k] = sa1[k]; }}
        dpt0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(do0, v_reg[vt], dpt0);
        const short *p1 = &s_do[16 + lane16][vt * 16 + half * 4];
        int2_t b0 = *((const int2_t *)p1), b1 = *((const int2_t *)(p1 + 8));
        const short *sb0 = (const short *)&b0, *sb1 = (const short *)&b1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ do1[k] = sb0[k]; do1[4 + k] = sb1[k]; }}
        dpt1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(do1, v_reg[vt], dpt1);
      }}

      int d_first = s_doc[0], d_last = s_doc[31];
      bool full_valid = (q_pos >= kv_wg_start + 127) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                        && (window <= 0 || (q_pos + 31 - kv_wg_start < window));
      float p0v[8], d0v[8], p1v[8], d1v[8];
      if (full_valid) {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int ql0 = half * 8 + i;
          float p0 = fast_exp2(st0[i] * scale_log2 - s_lse[ql0]);
          p0v[i] = p0; d0v[i] = p0 * (dpt0[i] - s_d[ql0]);
          int ql1 = 16 + ql0;
          float p1 = fast_exp2(st1[i] * scale_log2 - s_lse[ql1]);
          p1v[i] = p1; d1v[i] = p1 * (dpt1[i] - s_d[ql1]);
        }}
      }} else {{
        #pragma unroll
        for (int i = 0; i < 8; i++) {{
          int ql0 = half * 8 + i; int qi0 = q_pos + ql0; float lse0 = s_lse[ql0];
          bool ok0 = (k_idx <= qi0) && (s_doc[ql0] == doc_k) && (lse0 > -1e20f) && (window <= 0 || qi0 - k_idx < window);
          if (ok0) {{ float p0 = fast_exp2(st0[i] * scale_log2 - lse0); p0v[i] = p0; d0v[i] = p0 * (dpt0[i] - s_d[ql0]); }}
          else {{ p0v[i] = 0.0f; d0v[i] = 0.0f; }}
          int ql1 = 16 + ql0; int qi1 = q_pos + ql1; float lse1 = s_lse[ql1];
          bool ok1 = (k_idx <= qi1) && (s_doc[ql1] == doc_k) && (lse1 > -1e20f) && (window <= 0 || qi1 - k_idx < window);
          if (ok1) {{ float p1 = fast_exp2(st1[i] * scale_log2 - lse1); p1v[i] = p1; d1v[i] = p1 * (dpt1[i] - s_d[ql1]); }}
          else {{ p1v[i] = 0.0f; d1v[i] = 0.0f; }}
        }}
      }}

      bf16_8 pt0, dst0, pt1, dst1;
      #pragma unroll
      for (int g = 0; g < 2; g++) {{
        int i0 = g * 2;
        unsigned int lp0 = _fa_p2_bf16(p0v[i0], p0v[i0+1]), hp0 = _fa_p2_bf16(p0v[4+i0], p0v[5+i0]);
        unsigned int ld0 = _fa_p2_bf16(d0v[i0], d0v[i0+1]), hd0 = _fa_p2_bf16(d0v[4+i0], d0v[5+i0]);
        unsigned int lp1 = _fa_p2_bf16(p1v[i0], p1v[i0+1]), hp1 = _fa_p2_bf16(p1v[4+i0], p1v[5+i0]);
        unsigned int ld1 = _fa_p2_bf16(d1v[i0], d1v[i0+1]), hd1 = _fa_p2_bf16(d1v[4+i0], d1v[5+i0]);
        unsigned int rp0 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hp0 : lp0));
        unsigned int rd0 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hd0 : ld0));
        unsigned int rp1 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hp1 : lp1));
        unsigned int rd1 = (unsigned int)shfl_xor16_i((int)((half == 0) ? hd1 : ld1));
        unsigned int ap0 = (half == 0) ? lp0 : rp0, bp0 = (half == 0) ? rp0 : hp0;
        unsigned int ad0 = (half == 0) ? ld0 : rd0, bd0 = (half == 0) ? rd0 : hd0;
        unsigned int ap1 = (half == 0) ? lp1 : rp1, bp1 = (half == 0) ? rp1 : hp1;
        unsigned int ad1 = (half == 0) ? ld1 : rd1, bd1 = (half == 0) ? rd1 : hd1;
        pt0[i0] = (short)(ap0 & 0xFFFF); pt0[i0+1] = (short)(ap0 >> 16); pt0[4+i0] = (short)(bp0 & 0xFFFF); pt0[5+i0] = (short)(bp0 >> 16);
        dst0[i0] = (short)(ad0 & 0xFFFF); dst0[i0+1] = (short)(ad0 >> 16); dst0[4+i0] = (short)(bd0 & 0xFFFF); dst0[5+i0] = (short)(bd0 >> 16);
        pt1[i0] = (short)(ap1 & 0xFFFF); pt1[i0+1] = (short)(ap1 >> 16); pt1[4+i0] = (short)(bp1 & 0xFFFF); pt1[5+i0] = (short)(bp1 >> 16);
        dst1[i0] = (short)(ad1 & 0xFFFF); dst1[i0+1] = (short)(ad1 >> 16); dst1[4+i0] = (short)(bd1 & 0xFFFF); dst1[5+i0] = (short)(bd1 >> 16);
      }}

      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 r0;
        const short *p = &s_dot[vt * 16 + lane16][half * 4];
        int2_t x0 = *((const int2_t *)p), x1 = *((const int2_t *)(p + 8));
        const short *sx0 = (const short *)&x0, *sx1 = (const short *)&x1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ r0[k] = sx0[k]; r0[4 + k] = sx1[k]; }}
        dv_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(r0, pt0, dv_acc[vt]);
      }}
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 r0;
        const short *p = &s_qt[dt * 16 + lane16][half * 4];
        int2_t x0 = *((const int2_t *)p), x1 = *((const int2_t *)(p + 8));
        const short *sx0 = (const short *)&x0, *sx1 = (const short *)&x1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ r0[k] = sx0[k]; r0[4 + k] = sx1[k]; }}
        dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(r0, dst0, dk_acc[dt]);
      }}
      #pragma unroll
      for (int vt = 0; vt < V_TILES; vt++) {{
        bf16_8 r1;
        const short *p = &s_dot[vt * 16 + lane16][16 + half * 4];
        int2_t x0 = *((const int2_t *)p), x1 = *((const int2_t *)(p + 8));
        const short *sx0 = (const short *)&x0, *sx1 = (const short *)&x1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ r1[k] = sx0[k]; r1[4 + k] = sx1[k]; }}
        dv_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(r1, pt1, dv_acc[vt]);
      }}
      #pragma unroll
      for (int dt = 0; dt < QK_TILES; dt++) {{
        bf16_8 r1;
        const short *p = &s_qt[dt * 16 + lane16][16 + half * 4];
        int2_t x0 = *((const int2_t *)p), x1 = *((const int2_t *)(p + 8));
        const short *sx0 = (const short *)&x0, *sx1 = (const short *)&x1;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ r1[k] = sx0[k]; r1[4 + k] = sx1[k]; }}
        dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(r1, dst1, dk_acc[dt]);
      }}

      if (q_next < q_end) {{
        {BAR}
        if (tid < 32) {{ s_doc[tid] = ndoc; s_lse[tid] = nlse; s_d[tid] = nd; }}
        #pragma unroll
        for (int u = 0; u < {NQ_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_QK) {{ int r = idx / D_QK, c = idx - r * D_QK; *((int4_t *)&s_q[r][c]) = nq[u]; const short *sq = (const short *)&nq[u];
          #pragma unroll
          for (int q = 0; q < 8; q++) s_qt[c + q][r] = sq[q]; }} }}
        #pragma unroll
        for (int u = 0; u < {NDO_LD}; u++) {{ int idx = (tid + u * 256) * 8; if (idx < 32 * D_V) {{ int r = idx / D_V, c = idx - r * D_V; *((int4_t *)&s_do[r][c]) = ndo[u]; const short *sdo = (const short *)&ndo[u];
          #pragma unroll
          for (int q = 0; q < 8; q++) s_dot[c + q][r] = sdo[q]; }} }}
        {BAR}
      }}
      q_pos = q_next;
    }}
  }}
  short *dk_ptr = dK + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dk_acc[dt][i] * scale);
    *((int4_t *)(dk_ptr + dt * 16 + half * 8)) = vo;
  }}
  short *dv_ptr = dV + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dv_acc[vt][i]);
    *((int4_t *)(dv_ptr + vt * 16 + half * 8)) = vo;
  }}
}}
"""
  if rdna4:
    use_256 = (D_QK == 128 or D_V == 128)
    wg_th = 256 if use_256 else 128
    kv_blk = 128 if use_256 else 64
    return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({wg_th}, {wg_th})))
void fa_bwd_dkv(short *dK, short *dV, const short *Q, const short *K, const short *V, const short *dO,
                const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E;
  const int window = (int)params[1];

  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int kv_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const int kv_wg_start = kv_blk * {kv_blk};
  const int k_idx = kv_wg_start + warp * 16 + lane16;
  const int doc_k = doc_ids[b * FA_T + k_idx];

  const int qk_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  const short *k_ptr = K + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  const short *v_ptr = V + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  bf16_8 k_reg[QK_TILES], v_reg[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    const short *p = k_ptr + dt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ k_reg[dt][k] = s0[k]; k_reg[dt][4 + k] = s1[k]; }}
  }}
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    const short *p = v_ptr + vt * 16 + half * 4;
    int2_t v0 = *((const int2_t *)p), v1 = *((const int2_t *)(p + 8));
    const short *s0 = (const short *)&v0, *s1 = (const short *)&v1;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{ v_reg[vt][k] = s0[k]; v_reg[vt][4 + k] = s1[k]; }}
  }}

  fp32_8 dk_acc[QK_TILES], dv_acc[V_TILES];
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) dk_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) dv_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  int q_start = kv_wg_start;
  int q_end = (window > 0) ? (kv_wg_start + {kv_blk} + window) : FA_T;
  if (q_end > FA_T) q_end = FA_T;
  q_end = ((q_end + 15) / 16) * 16;
  if (q_end > FA_T) q_end = FA_T;

  int doc_wg_min = doc_ids[b * FA_T + kv_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + kv_wg_start + {kv_blk - 1}];

  typedef int int4_t __attribute__((ext_vector_type(4)));
  __attribute__((shared, aligned(16))) short s_q[16][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_do[16][D_V + 8];
  __attribute__((shared, aligned(16))) short s_qt[D_QK][20];
  __attribute__((shared, aligned(16))) short s_dot[D_V][20];
  __attribute__((shared, aligned(16))) float s_lse[16];
  __attribute__((shared, aligned(16))) float s_d[16];
  __attribute__((shared, aligned(16))) int s_doc[16];

  for (int q_pos = q_start; q_pos < q_end; q_pos += 16) {{
    int d_first = doc_ids[b * FA_T + q_pos];
    int d_last  = doc_ids[b * FA_T + q_pos + 15];
    if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

    if (tid < 16) {{
      s_doc[tid] = doc_ids[b * FA_T + q_pos + tid];
      s_lse[tid] = LSE[((long)b * FA_H + h) * FA_T + q_pos + tid];
      s_d[tid]   = D_vec[((long)b * FA_H + h) * FA_T + q_pos + tid];
    }}
    #pragma unroll
    for (int idx = tid * 8; idx < 16 * D_QK; idx += {wg_th} * 8) {{
      int r = idx / D_QK; int c = idx - r * D_QK;
      const short *qp = Q + ((long)b * FA_T + q_pos + r) * qk_stride_t + h * D_QK + c;
      int4_t qv = *((const int4_t *)qp);
      *((int4_t *)&s_q[r][c]) = qv;
      const short *sq = (const short *)&qv;
      #pragma unroll
      for (int q = 0; q < 8; q++) s_qt[c + q][r] = sq[q];
    }}
    #pragma unroll
    for (int idx = tid * 8; idx < 16 * D_V; idx += {wg_th} * 8) {{
      int r = idx / D_V; int c = idx - r * D_V;
      const short *dop = dO + ((long)b * FA_T + q_pos + r) * v_stride_t + h * D_V + c;
      int4_t dov = *((const int4_t *)dop);
      *((int4_t *)&s_do[r][c]) = dov;
      const short *sdo = (const short *)&dov;
      #pragma unroll
      for (int q = 0; q < 8; q++) s_dot[c + q][r] = sdo[q];
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    fp32_8 st_acc = {{0,0,0,0,0,0,0,0}};
    #pragma unroll
    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_8 q_r;
      const short *sq = &s_q[lane16][dt * 16 + half * 4];
      int2_t qv0 = *((const int2_t *)sq), qv1 = *((const int2_t *)(sq + 8));
      const short *qs0 = (const short *)&qv0, *qs1 = (const short *)&qv1;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{ q_r[k] = qs0[k]; q_r[4 + k] = qs1[k]; }}
      st_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q_r, k_reg[dt], st_acc);
    }}
    fp32_8 dpt_acc = {{0,0,0,0,0,0,0,0}};
    #pragma unroll
    for (int vt = 0; vt < V_TILES; vt++) {{
      bf16_8 do_r;
      const short *sdo = &s_do[lane16][vt * 16 + half * 4];
      int2_t dv0 = *((const int2_t *)sdo), dv1 = *((const int2_t *)(sdo + 8));
      const short *ds0 = (const short *)&dv0, *ds1 = (const short *)&dv1;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{ do_r[k] = ds0[k]; do_r[4 + k] = ds1[k]; }}
      dpt_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(do_r, v_reg[vt], dpt_acc);
    }}

    bool full_valid = (q_pos >= kv_wg_start + {kv_blk - 1}) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                      && (window <= 0 || (q_pos + 15 - kv_wg_start < window));
    float p_vals[8], ds_vals[8];
    if (full_valid) {{
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        int qi_local = half * 8 + i;
        float p = fast_exp2(st_acc[i] * scale_log2 - s_lse[qi_local]);
        p_vals[i] = p;
        ds_vals[i] = p * (dpt_acc[i] - s_d[qi_local]);
      }}
    }} else {{
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        int qi_local = half * 8 + i;
        int q_idx = q_pos + qi_local;
        bool valid = (k_idx <= q_idx) && (s_doc[qi_local] == doc_k);
        if (window > 0) valid = valid && (q_idx - k_idx < window);
        float lse_q = s_lse[qi_local];
        if (valid && lse_q > -1e20f) {{
          float p = fast_exp2(st_acc[i] * scale_log2 - lse_q);
          p_vals[i] = p;
          ds_vals[i] = p * (dpt_acc[i] - s_d[qi_local]);
        }} else {{
          p_vals[i] = 0.0f;
          ds_vals[i] = 0.0f;
        }}
      }}
    }}

    bf16_8 pt_reg, dst_reg;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      float sp = (half == 0) ? p_vals[4 + i] : p_vals[i];
      float sds = (half == 0) ? ds_vals[4 + i] : ds_vals[i];
      float rp = shfl_xor16(sp);
      float rds = shfl_xor16(sds);
      if (half == 0) {{
        pt_reg[i]      = f32_to_bf16(p_vals[i]);
        pt_reg[4 + i]  = f32_to_bf16(rp);
        dst_reg[i]     = f32_to_bf16(ds_vals[i]);
        dst_reg[4 + i] = f32_to_bf16(rds);
      }} else {{
        pt_reg[i]      = f32_to_bf16(rp);
        pt_reg[4 + i]  = f32_to_bf16(p_vals[4 + i]);
        dst_reg[i]     = f32_to_bf16(rds);
        dst_reg[4 + i] = f32_to_bf16(ds_vals[4 + i]);
      }}
    }}

    #pragma unroll
    for (int vt = 0; vt < V_TILES; vt++) {{
      bf16_8 dot_r;
      const short *sdot = &s_dot[vt * 16 + lane16][half * 4];
      int2_t v0 = *((const int2_t *)sdot), v1 = *((const int2_t *)(sdot + 8));
      const short *ds0 = (const short *)&v0, *ds1 = (const short *)&v1;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{ dot_r[k] = ds0[k]; dot_r[4 + k] = ds1[k]; }}
      dv_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(dot_r, pt_reg, dv_acc[vt]);
    }}
    #pragma unroll
    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_8 qt_r;
      const short *sqt = &s_qt[dt * 16 + lane16][half * 4];
      int2_t v0 = *((const int2_t *)sqt), v1 = *((const int2_t *)(sqt + 8));
      const short *qs0 = (const short *)&v0, *qs1 = (const short *)&v1;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{ qt_r[k] = qs0[k]; qt_r[4 + k] = qs1[k]; }}
      dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qt_r, dst_reg, dk_acc[dt]);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  short *dk_ptr = dK + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  #pragma unroll
  for (int dt = 0; dt < QK_TILES; dt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dk_acc[dt][i] * scale);
    *((int4_t *)(dk_ptr + dt * 16 + half * 8)) = vo;
  }}
  short *dv_ptr = dV + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  #pragma unroll
  for (int vt = 0; vt < V_TILES; vt++) {{
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(dv_acc[vt][i]);
    *((int4_t *)(dv_ptr + vt * 16 + half * 8)) = vo;
  }}
}}
"""
  return _FA_COMMON_HEADER + f"""
#define FA_B {B}
#define FA_T {T}
#define FA_H {H}
#define D_QK {D_QK}
#define D_V {D_V}
#define QK_TILES {QK_TILES}
#define V_TILES {V_TILES}
#define LOG2E 1.4426950408889634f

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fa_bwd_dkv(short *dK, short *dV, const short *Q, const short *K, const short *V, const short *dO,
                const float *LSE, const float *D_vec, const int *doc_ids, const float *params) {{
  const float scale = params[0];
  const float scale_log2 = scale * LOG2E;
  const int window = (int)params[1];

  const int tid = __builtin_amdgcn_workitem_id_x();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int half = lane >> 4;

  const int kv_blk = __builtin_amdgcn_workgroup_id_x();
  const int bh = __builtin_amdgcn_workgroup_id_y();
  const int b = bh / FA_H;
  const int h = bh - b * FA_H;

  const int kv_wg_start = kv_blk * 128;
  const int k_idx = kv_wg_start + warp * 16 + lane16;
  const int doc_k = doc_ids[b * FA_T + k_idx];

  const int qk_stride_t = FA_H * D_QK;
  const int v_stride_t = FA_H * D_V;

  const short *k_ptr = K + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  const short *v_ptr = V + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  bf16_16 k_reg[QK_TILES], v_reg[V_TILES];
  for (int dt = 0; dt < QK_TILES; dt++)
    for (int k = 0; k < 16; k++) k_reg[dt][k] = k_ptr[dt * 16 + k];
  for (int vt = 0; vt < V_TILES; vt++)
    for (int k = 0; k < 16; k++) v_reg[vt][k] = v_ptr[vt * 16 + k];

  fp32_8 dk_acc[QK_TILES], dv_acc[V_TILES];
  for (int dt = 0; dt < QK_TILES; dt++) dk_acc[dt] = (fp32_8){{0,0,0,0,0,0,0,0}};
  for (int vt = 0; vt < V_TILES; vt++) dv_acc[vt] = (fp32_8){{0,0,0,0,0,0,0,0}};

  // Q tiles that can attend to [kv_wg_start, kv_wg_start + 127]:
  int q_start = kv_wg_start;
  int q_end = (window > 0) ? (kv_wg_start + 128 + window) : FA_T;
  if (q_end > FA_T) q_end = FA_T;
  q_end = ((q_end + 15) / 16) * 16;
  if (q_end > FA_T) q_end = FA_T;

  int doc_wg_min = doc_ids[b * FA_T + kv_wg_start];
  int doc_wg_max = doc_ids[b * FA_T + kv_wg_start + 127];

  typedef int int4_t __attribute__((ext_vector_type(4)));
  __attribute__((shared, aligned(16))) short s_q[16][D_QK + 8];
  __attribute__((shared, aligned(16))) short s_do[16][D_V + 8];
  __attribute__((shared, aligned(16))) float s_lse[16];
  __attribute__((shared, aligned(16))) float s_d[16];
  __attribute__((shared, aligned(16))) int s_doc[16];

  for (int q_pos = q_start; q_pos < q_end; q_pos += 16) {{
    int d_first = doc_ids[b * FA_T + q_pos];
    int d_last  = doc_ids[b * FA_T + q_pos + 15];
    if (d_last < doc_wg_min || d_first > doc_wg_max) continue;

    if (tid < 16) {{
      s_doc[tid] = doc_ids[b * FA_T + q_pos + tid];
      s_lse[tid] = LSE[((long)b * FA_H + h) * FA_T + q_pos + tid];
      s_d[tid]   = D_vec[((long)b * FA_H + h) * FA_T + q_pos + tid];
    }}
    for (int idx = tid * 8; idx < 16 * D_QK; idx += 256 * 8) {{
      int r = idx / D_QK; int c = idx - r * D_QK;
      const short *qp = Q + ((long)b * FA_T + q_pos + r) * qk_stride_t + h * D_QK + c;
      *((int4_t *)&s_q[r][c]) = *((const int4_t *)qp);
    }}
    for (int idx = tid * 8; idx < 16 * D_V; idx += 256 * 8) {{
      int r = idx / D_V; int c = idx - r * D_V;
      const short *dop = dO + ((long)b * FA_T + q_pos + r) * v_stride_t + h * D_V + c;
      *((int4_t *)&s_do[r][c]) = *((const int4_t *)dop);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    fp32_8 st_acc = {{0,0,0,0,0,0,0,0}};
    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_16 q_r = *((const bf16_16 *)&s_q[lane16][dt * 16]);
      st_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_r, k_reg[dt], st_acc);
    }}
    fp32_8 dpt_acc = {{0,0,0,0,0,0,0,0}};
    for (int vt = 0; vt < V_TILES; vt++) {{
      bf16_16 do_r = *((const bf16_16 *)&s_do[lane16][vt * 16]);
      dpt_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(do_r, v_reg[vt], dpt_acc);
    }}

    bool full_valid = (q_pos >= kv_wg_start + 127) && (doc_wg_min == doc_wg_max) && (d_first == doc_wg_min) && (d_last == doc_wg_max)
                      && (window <= 0 || (q_pos + 15 - kv_wg_start < window));
    float p_vals[8], ds_vals[8];
    if (full_valid) {{
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        int qi_local = half + 2 * i;
        float p = fast_exp2(st_acc[i] * scale_log2 - s_lse[qi_local]);
        p_vals[i] = p;
        ds_vals[i] = p * (dpt_acc[i] - s_d[qi_local]);
      }}
    }} else {{
      for (int i = 0; i < 8; i++) {{
        int qi_local = half + 2 * i;
        int q_idx = q_pos + qi_local;
        bool valid = (k_idx <= q_idx) && (s_doc[qi_local] == doc_k);
        if (window > 0) valid = valid && (q_idx - k_idx < window);
        float lse_q = s_lse[qi_local];
        if (valid && lse_q > -1e20f) {{
          float p = fast_exp2(st_acc[i] * scale_log2 - lse_q);
          p_vals[i] = p;
          ds_vals[i] = p * (dpt_acc[i] - s_d[qi_local]);
        }} else {{
          p_vals[i] = 0.0f;
          ds_vals[i] = 0.0f;
        }}
      }}
    }}

    bf16_16 pt_reg, dst_reg;
    for (int i = 0; i < 8; i++) {{
      float other_p = shfl_xor16(p_vals[i]);
      float other_ds = shfl_xor16(ds_vals[i]);
      if (half == 0) {{
        pt_reg[2 * i]      = f32_to_bf16(p_vals[i]);
        pt_reg[2 * i + 1]  = f32_to_bf16(other_p);
        dst_reg[2 * i]     = f32_to_bf16(ds_vals[i]);
        dst_reg[2 * i + 1] = f32_to_bf16(other_ds);
      }} else {{
        pt_reg[2 * i]      = f32_to_bf16(other_p);
        pt_reg[2 * i + 1]  = f32_to_bf16(p_vals[i]);
        dst_reg[2 * i]     = f32_to_bf16(other_ds);
        dst_reg[2 * i + 1] = f32_to_bf16(ds_vals[i]);
      }}
    }}

    for (int vt = 0; vt < V_TILES; vt++) {{
      bf16_16 dot_r;
      for (int k = 0; k < 16; k++) dot_r[k] = s_do[k][vt * 16 + lane16];
      dv_acc[vt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(dot_r, pt_reg, dv_acc[vt]);
    }}
    for (int dt = 0; dt < QK_TILES; dt++) {{
      bf16_16 qt_r;
      for (int k = 0; k < 16; k++) qt_r[k] = s_q[k][dt * 16 + lane16];
      dk_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qt_r, dst_reg, dk_acc[dt]);
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  short *dk_ptr = dK + ((long)b * FA_T + k_idx) * qk_stride_t + h * D_QK;
  for (int dt = 0; dt < QK_TILES; dt++) {{
    for (int i = 0; i < 8; i++) {{
      int d = dt * 16 + half + 2 * i;
      dk_ptr[d] = f32_to_bf16(dk_acc[dt][i] * scale);
    }}
  }}
  short *dv_ptr = dV + ((long)b * FA_T + k_idx) * v_stride_t + h * D_V;
  for (int vt = 0; vt < V_TILES; vt++) {{
    for (int i = 0; i < 8; i++) {{
      int d = vt * 16 + half + 2 * i;
      dv_ptr[d] = f32_to_bf16(dv_acc[vt][i]);
    }}
  }}
}}
"""

def _r4_qkv_sc_p1_prg(part:UOp, q:UOp, k:UOp, v:UOp, arch:str, B:int, T:int, H:int, D_QK:int, D_V:int, n_blk:int = 32):
  return _compile_hip_uop(f"r4_qkvscp1_{B}_{T}_{H}_{D_QK}_{D_V}_{n_blk}", _r4_qkv_sc_p1_code(B, T, H, D_QK, D_V, n_blk), arch,
                          (part, q, k, v), (3 * B * H, n_blk), (256,))

def _r4_head_sc_p1_prg(part:UOp, x:UOp, arch:str, B:int, T:int, H:int, D:int, n_blk:int = 32):
  return _compile_hip_uop(f"r4_hscp1_{B}_{T}_{H}_{D}_{n_blk}", _r4_head_sc_p1_code(B, T, H, D, n_blk), arch,
                          (part, x), (B * H, n_blk), (256,))

def _r4_head_sc_p2_prg(sc:UOp, part:UOp, arch:str, N_heads:int, n_blk:int = 32):
  return _compile_hip_uop(f"r4_hscp2_{N_heads}_{n_blk}", _r4_head_sc_p2_code(N_heads, n_blk), arch,
                          (sc, part), (N_heads,), (32,))

def _fa_fwd_fp8_r4_prg(o:UOp, lse:UOp, q:UOp, k:UOp, v:UOp, qkv_sc:UOp, doc_ids:UOp, params:UOp,
                       arch:str, B:int, T:int, H:int, D_QK:int, D_V:int):
  return _compile_hip_uop(f"fa_fwd_f8d_{B}_{T}_{H}_{D_QK}_{D_V}", _fa_fwd_fp8_code(B, T, H, D_QK, D_V), arch,
                          (o, lse, q, k, v, qkv_sc, doc_ids, params), (T // 128, B * H), (256,))

def _fa_bwd_dq_fp8_r4_prg(dq:UOp, q:UOp, k:UOp, v:UOp, do:UOp, qkv_sc:UOp, do_sc:UOp, lse:UOp, d_vec:UOp, doc_ids:UOp, params:UOp,
                          arch:str, B:int, T:int, H:int, D_QK:int, D_V:int):
  return _compile_hip_uop(f"fa_bwd_dq_f8d_{B}_{T}_{H}_{D_QK}_{D_V}", _fa_bwd_dq_fp8_code(B, T, H, D_QK, D_V), arch,
                          (dq, q, k, v, do, qkv_sc, do_sc, lse, d_vec, doc_ids, params), (T // 128, B * H), (256,))

def _fa_bwd_dkv_fp8_r4_prg(dk:UOp, dv:UOp, q:UOp, k:UOp, v:UOp, do:UOp, qkv_sc:UOp, do_sc:UOp, lse:UOp, d_vec:UOp, doc_ids:UOp, params:UOp,
                           arch:str, B:int, T:int, H:int, D_QK:int, D_V:int):
  return _compile_hip_uop(f"fa_bwd_dkv_f8d_{B}_{T}_{H}_{D_QK}_{D_V}", _fa_bwd_dkv_fp8_code(B, T, H, D_QK, D_V), arch,
                          (dk, dv, q, k, v, do, qkv_sc, do_sc, lse, d_vec, doc_ids, params), (T // 128, B * H), (256,))

def _fa_fwd_prg(o:UOp, lse:UOp, q:UOp, k:UOp, v:UOp, doc_ids:UOp, params:UOp,
                arch:str, B:int, T:int, H:int, D_QK:int, D_V:int, use_fp8:bool = False):
  if _is_cdna3(arch):
    n_thr = 512 if T % 128 == 0 else 256
    q_wg = 128 if n_thr == 512 else 64
    return _compile_hip_uop(f"fa_fwd_c3x_{n_thr}_{B}_{T}_{H}_{D_QK}_{D_V}", cdna3_fa_fwd_code(B, T, H, D_QK, D_V, n_thr=n_thr), arch,
                            (o, lse, q, k, v, doc_ids, params), ((T // q_wg) * B * H,), (n_thr,))
  code = _fa_fwd_code(B, T, H, D_QK, D_V, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"fa_fwd8_{B}_{T}_{H}_{D_QK}_{D_V}", code, arch,
                          (o, lse, q, k, v, doc_ids, params), (T // 128, B * H), (256,))

def _fa_bwd_pre_prg(d_vec:UOp, o:UOp, do:UOp, arch:str, B:int, T:int, H:int, D_V:int):
  code = _fa_bwd_pre_code(B, T, H, D_V)
  total = B * T * H
  rpw = 256 // (D_V // 8)
  return _compile_hip_uop(f"fa_bwd_prev_{B}_{T}_{H}_{D_V}", code, arch,
                          (d_vec, o, do), ((total + rpw - 1) // rpw,), (256,))

def _fa_bwd_dq_prg(dq:UOp, q:UOp, k:UOp, v:UOp, do:UOp, lse:UOp, d_vec:UOp, doc_ids:UOp, params:UOp,
                   arch:str, B:int, T:int, H:int, D_QK:int, D_V:int, use_fp8:bool = False):
  if _is_cdna3(arch):
    n_thr = 512 if T % 128 == 0 else 256
    q_wg = 128 if n_thr == 512 else 64
    return _compile_hip_uop(f"fa_bwd_dq_c3x_{n_thr}_{B}_{T}_{H}_{D_QK}_{D_V}", cdna3_fa_bwd_dq_code(B, T, H, D_QK, D_V, n_thr=n_thr), arch,
                            (dq, q, k, v, do, lse, d_vec, doc_ids, params), ((T // q_wg) * B * H,), (n_thr,))
  if use_fp8:
    code = _fa_bwd_dq_fp8_code(B, T, H, D_QK, D_V)
    return _compile_hip_uop(f"fa_bwd_dq_f8_{B}_{T}_{H}_{D_QK}_{D_V}", code, arch,
                            (dq, q, k, v, do, lse, d_vec, doc_ids, params), (T // 128, B * H), (256,))
  code = _fa_bwd_dq_code(B, T, H, D_QK, D_V, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"fa_bwd_dqv2_{B}_{T}_{H}_{D_QK}_{D_V}", code, arch,
                          (dq, q, k, v, do, lse, d_vec, doc_ids, params), (T // 128, B * H), (256,))

def _fa_bwd_dkv_prg(dk:UOp, dv:UOp, q:UOp, k:UOp, v:UOp, do:UOp, lse:UOp, d_vec:UOp, doc_ids:UOp, params:UOp,
                    arch:str, B:int, T:int, H:int, D_QK:int, D_V:int, use_fp8:bool = False):
  if _is_cdna3(arch):
    n_thr = 512 if T % 128 == 0 else 256
    kv_wg = 128 if n_thr == 512 else 64
    return _compile_hip_uop(f"fa_bwd_dkv_c3x_{n_thr}_{B}_{T}_{H}_{D_QK}_{D_V}", cdna3_fa_bwd_dkv_code(B, T, H, D_QK, D_V, n_thr=n_thr), arch,
                            (dk, dv, q, k, v, do, lse, d_vec, doc_ids, params), ((T // kv_wg) * B * H,), (n_thr,))
  if use_fp8:
    code = _fa_bwd_dkv_fp8_code(B, T, H, D_QK, D_V)
    return _compile_hip_uop(f"fa_bwd_dkv_f8_{B}_{T}_{H}_{D_QK}_{D_V}", code, arch,
                            (dk, dv, q, k, v, do, lse, d_vec, doc_ids, params), (T // 128, B * H), (256,))
  is_r4 = arch.startswith("gfx12")
  code = _fa_bwd_dkv_code(B, T, H, D_QK, D_V, rdna4=is_r4)
  use_256 = (not is_r4) or (D_QK == 128) or (D_V == 128)
  return _compile_hip_uop(f"fa_bwd_dkvv2_{B}_{T}_{H}_{D_QK}_{D_V}", code, arch,
                          (dk, dv, q, k, v, do, lse, d_vec, doc_ids, params),
                          (T // (128 if use_256 else 64), B * H), (256 if use_256 else 128,))

def _c3_qph_p1_prg(part:UOp, x:UOp, arch:str, B:int, T:int, H:int, D:int, n_blk:int = 64):
  return _compile_hip_uop(f"c3_qphp1_{B}_{T}_{H}_{D}_{n_blk}", cdna3_qph_p1_code(B, T, H, D, n_blk), arch,
                          (part, x), (B * H, n_blk), (256,))

def _c3_qph_p2_prg(y:UOp, sc:UOp, x:UOp, part:UOp, arch:str, B:int, T:int, H:int, D:int, n_blk:int = 64, is_bf8:bool = False, n_part:int | None = None):
  np = n_blk if n_part is None else n_part
  return _compile_hip_uop(f"c3_qphp2_{int(is_bf8)}_{B}_{T}_{H}_{D}_{n_blk}_{np}", cdna3_qph_p2_code(B, T, H, D, n_blk, is_bf8, np), arch,
                          (y, sc, x, part), (B * H, n_blk), (256,))

def _c3_fa_bwd_pre_bf8_prg(d_vec:UOp, do_bf8:UOp, do_sc:UOp, o:UOp, do:UOp, arch:str, B:int, T:int, H:int, D_V:int, inv_s:float = 4194304.0):
  rpw = 256 // (D_V // 8)
  return _compile_hip_uop(f"fa_pre_c3b8_{int(inv_s)}_{B}_{T}_{H}_{D_V}", cdna3_fa_bwd_pre_bf8_code(B, T, H, D_V, inv_s), arch,
                          (d_vec, do_bf8, do_sc, o, do), ((B * T * H + rpw - 1) // rpw,), (256,))

def _c3_fa_fwd_fp8_v2_prg(o:UOp, lse:UOp, qf:UOp, kf:UOp, vf:UOp, qs:UOp, ks:UOp, vs:UOp, doc_ids:UOp, params:UOp,
                          *extra_deps:UOp, arch:str, B:int, T:int, H:int, D_QK:int, D_V:int):
  return _compile_hip_uop(f"fa_fwd_c3f8v2_{B}_{T}_{H}_{D_QK}_{D_V}", cdna3_fa_fwd_fp8_v2_code(B, T, H, D_QK, D_V), arch,
                          (o, lse, qf, kf, vf, qs, ks, vs, doc_ids, params), ((T // 128) * B * H,), (512,))

def _c3_fa_bwd_dq_fp8_v2_prg(dq:UOp, qf:UOp, kf:UOp, vf:UOp, dof:UOp, qs:UOp, ks:UOp, vs:UOp, dos:UOp,
                             lse:UOp, d_vec:UOp, doc_ids:UOp, params:UOp, arch:str, B:int, T:int, H:int, D_QK:int, D_V:int, do_bf8:bool = False):
  return _compile_hip_uop(f"fa_dq_c3f8v2_{int(do_bf8)}_{B}_{T}_{H}_{D_QK}_{D_V}", cdna3_fa_bwd_dq_fp8_v2_code(B, T, H, D_QK, D_V, do_bf8=do_bf8), arch,
                          (dq, qf, kf, vf, dof, qs, ks, vs, dos, lse, d_vec, doc_ids, params), ((T // 128) * B * H,), (512,))

def _c3_fa_bwd_dkv_fp8_v2_prg(dk:UOp, dv:UOp, qf:UOp, kf:UOp, vf:UOp, dof:UOp, qs:UOp, ks:UOp, vs:UOp, dos:UOp,
                              lse:UOp, d_vec:UOp, doc_ids:UOp, params:UOp, arch:str, B:int, T:int, H:int, D_QK:int, D_V:int, do_bf8:bool = False):
  return _compile_hip_uop(f"fa_dkv_c3f8v2_{int(do_bf8)}_{B}_{T}_{H}_{D_QK}_{D_V}", cdna3_fa_bwd_dkv_fp8_v2_code(B, T, H, D_QK, D_V, do_bf8=do_bf8), arch,
                          (dk, dv, qf, kf, vf, dof, qs, ks, vs, dos, lse, d_vec, doc_ids, params), ((T // 128) * B * H,), (512,))

def flash_attn_rdna3(q: Tensor, k: Tensor, v: Tensor, doc_ids: Tensor, params: Tensor, fp8: bool = True,
                     qk_meta: tuple[Tensor, Tensor, int] | None = None,
                     dqk_box: list[tuple[Tensor, Tensor]] | None = None) -> Tensor:
  """RDNA3/4/CDNA3 WMMA/MFMA BF16/FP8 FlashAttention-2 with causal, sliding window, and document masking.

  q: (B, T, H, D_QK) bf16 (or uint8 E4M3 when qk_meta is provided on CDNA3)
  k: (B, T, H, D_QK) bf16 (or uint8 E4M3 when qk_meta is provided on CDNA3)
  v: (B, T, H, D_V)  bf16
  doc_ids: (B, T) int32 (monotonic non-decreasing per sequence)
  params: (2,) fp32 on same device: [softmax_scale, window_size] (window_size <= 0 means full causal)
  """
  B, T, H, D_QK = q.shape
  D_V = v.shape[3]
  assert T % 64 == 0, f"T={T} must be multiple of 64"
  assert D_QK in (64, 128) and D_V in (64, 128)
  if qk_meta is not None:
    assert q.dtype == dtypes.uint8 and k.dtype == dtypes.uint8 and v.dtype == dtypes.bfloat16
  else:
    assert q.dtype == dtypes.bfloat16 and k.dtype == dtypes.bfloat16 and v.dtype == dtypes.bfloat16

  q, k, v, doc_ids = q.contiguous(), k.contiguous(), v.contiguous(), doc_ids.contiguous()
  ndev = len(q.device) if isinstance(q.device, tuple) else 1
  B_local = B // ndev if isinstance(q.device, tuple) and q.uop.axis == 0 else B
  single_dev = q.device[0] if isinstance(q.device, tuple) else q.device
  arch = Device[single_dev].renderer.target.arch

  if _is_cdna3(arch) and fp8 and T % 128 == 0 and os.environ.get("CDNA3_FA_FP8_V2", "1") != "0":
    nb = 64
    def _qph(x: Tensor, D_x: int, is_bf8: bool = False) -> tuple[Tensor, Tensor]:
      pt = _sharded_empty((B, H * nb), x, dtype=dtypes.float32)
      pt = Tensor.custom_kernel(pt, x, fxn=functools.partial(_c3_qph_p1_prg, arch=arch, B=B_local, T=T, H=H, D=D_x, n_blk=nb))[0]
      yf = _sharded_empty(x.shape, x, dtype=dtypes.uint8)
      ys = _sharded_empty((B, H), x, dtype=dtypes.float32)
      yf, ys = Tensor.custom_kernel(yf, ys, x, pt,
        fxn=functools.partial(_c3_qph_p2_prg, arch=arch, B=B_local, T=T, H=H, D=D_x, n_blk=nb, is_bf8=is_bf8))[:2]
      return yf, ys
    if qk_meta is not None:
      qk_sc, v_part, v_npart = qk_meta
      qf, qs, kf, ks = q, qk_sc, k, qk_sc
      vf = _sharded_empty(v.shape, v, dtype=dtypes.uint8)
      vs = _sharded_empty((B, H), v, dtype=dtypes.float32)
      vf, vs = Tensor.custom_kernel(vf, vs, v, v_part,
        fxn=functools.partial(_c3_qph_p2_prg, arch=arch, B=B_local, T=T, H=H, D=D_V, n_blk=nb, is_bf8=False, n_part=v_npart))[:2]
    else:
      qf, qs = _qph(q, D_QK)
      kf, ks = _qph(k, D_QK)
      vf, vs = _qph(v, D_V)
    o = _sharded_empty((B, T, H, D_V), v, dtype=dtypes.bfloat16)
    lse = _sharded_empty((B, H, T), q, dtype=dtypes.float32)
    use_do_bf8 = os.environ.get("CDNA3_FA_DO_BF8", "1") != "0"

    def grad_fxn_c3f8(dou: UOp, ker: UOp):
      do = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      o_t = Tensor(ker.src[1].after(ker), device=ker.src[1].device)
      lse_t = Tensor(ker.src[2].after(ker), device=ker.src[2].device)
      qf_t = Tensor(ker.src[3], device=ker.src[3].device)
      kf_t = Tensor(ker.src[4], device=ker.src[4].device)
      vf_t = Tensor(ker.src[5], device=ker.src[5].device)
      qs_t = Tensor(ker.src[6], device=ker.src[6].device)
      ks_t = Tensor(ker.src[7], device=ker.src[7].device)
      vs_t = Tensor(ker.src[8], device=ker.src[8].device)
      doc_t = Tensor(ker.src[9], device=ker.src[9].device)
      par_t = Tensor(ker.src[10], device=ker.src[10].device)

      d_vec = _sharded_empty((B, H, T), qf_t, dtype=dtypes.float32)
      if use_do_bf8:
        inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
        dof = _sharded_empty(do.shape, do, dtype=dtypes.uint8)
        dos = _sharded_empty((B, H), do, dtype=dtypes.float32)
        d_vec, dof, dos = Tensor.custom_kernel(d_vec, dof, dos, o_t, do,
          fxn=functools.partial(_c3_fa_bwd_pre_bf8_prg, arch=arch, B=B_local, T=T, H=H, D_V=D_V, inv_s=inv_s))[:3]
      else:
        d_vec = Tensor.custom_kernel(d_vec, o_t, do,
          fxn=functools.partial(_fa_bwd_pre_prg, arch=arch, B=B_local, T=T, H=H, D_V=D_V))[0]
        dof, dos = _qph(do, D_V, is_bf8=False)

      dq = _sharded_empty((B, T, H, D_QK), qf_t, dtype=dtypes.bfloat16)
      dq = Tensor.custom_kernel(dq, qf_t, kf_t, vf_t, dof, qs_t, ks_t, vs_t, dos, lse_t, d_vec, doc_t, par_t,
        fxn=functools.partial(_c3_fa_bwd_dq_fp8_v2_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V, do_bf8=use_do_bf8))[0]

      dk = _sharded_empty((B, T, H, D_QK), kf_t, dtype=dtypes.bfloat16)
      dv = _sharded_empty((B, T, H, D_V), vf_t, dtype=dtypes.bfloat16)
      dk, dv = Tensor.custom_kernel(dk, dv, qf_t, kf_t, vf_t, dof, qs_t, ks_t, vs_t, dos, lse_t, d_vec, doc_t, par_t,
        fxn=functools.partial(_c3_fa_bwd_dkv_fp8_v2_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V, do_bf8=use_do_bf8))[:2]
      if dqk_box is not None:
        dqk_box.append((dq, dk))
        return None, None, None, None, None, None, None, None, None, None, dv.uop
      return None, None, None, None, None, None, None, None, None, None, dq.uop, dk.uop, dv.uop

    extra_deps = (v,) if dqk_box is not None else (q, k, v)
    return Tensor.custom_kernel(o, lse, qf, kf, vf, qs, ks, vs, doc_ids, params, *extra_deps,
      fxn=functools.partial(_c3_fa_fwd_fp8_v2_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V),
      grad_fxn=grad_fxn_c3f8)[0]

  fa_fp8_mode = os.environ.get("FA_FP8", "1") if (fp8 and arch.startswith("gfx12")) else "0"
  use_fp8_fwd = (fa_fp8_mode == "1")
  use_fp8_bwd = (fa_fp8_mode in ("1", "2"))

  o = _sharded_empty((B, T, H, D_V), v, dtype=dtypes.bfloat16)
  lse = _sharded_empty((B, H, T), q, dtype=dtypes.float32)

  if use_fp8_fwd or use_fp8_bwd:
    nb = 32
    pt_qkv = _sharded_empty((B, 3 * H * nb), q, dtype=dtypes.float32)
    pt_qkv = Tensor.custom_kernel(pt_qkv, q, k, v,
      fxn=functools.partial(_r4_qkv_sc_p1_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V, n_blk=nb))[0]
    qkv_sc = _sharded_empty((B, 3 * H), q, dtype=dtypes.float32)
    qkv_sc = Tensor.custom_kernel(qkv_sc, pt_qkv,
      fxn=functools.partial(_r4_head_sc_p2_prg, arch=arch, N_heads=3 * B_local * H, n_blk=nb))[0]

    def grad_fxn_r4f8(dou: UOp, ker: UOp):
      do = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      o_t = Tensor(ker.src[1].after(ker), device=ker.src[1].device)
      lse_t = Tensor(ker.src[2].after(ker), device=ker.src[2].device)
      q_t = Tensor(ker.src[3], device=ker.src[3].device)
      k_t = Tensor(ker.src[4], device=ker.src[4].device)
      v_t = Tensor(ker.src[5], device=ker.src[5].device)
      sc_t = Tensor(ker.src[6], device=ker.src[6].device)
      doc_t = Tensor(ker.src[7], device=ker.src[7].device)
      par_t = Tensor(ker.src[8], device=ker.src[8].device)

      d_vec = _sharded_empty((B, H, T), q_t, dtype=dtypes.float32)
      d_vec = Tensor.custom_kernel(d_vec, o_t, do,
        fxn=functools.partial(_fa_bwd_pre_prg, arch=arch, B=B_local, T=T, H=H, D_V=D_V))[0]

      pt_do = _sharded_empty((B, H * nb), do, dtype=dtypes.float32)
      pt_do = Tensor.custom_kernel(pt_do, do,
        fxn=functools.partial(_r4_head_sc_p1_prg, arch=arch, B=B_local, T=T, H=H, D=D_V, n_blk=nb))[0]
      do_sc = _sharded_empty((B, H), do, dtype=dtypes.float32)
      do_sc = Tensor.custom_kernel(do_sc, pt_do,
        fxn=functools.partial(_r4_head_sc_p2_prg, arch=arch, N_heads=B_local * H, n_blk=nb))[0]

      dq = _sharded_empty((B, T, H, D_QK), q_t, dtype=dtypes.bfloat16)
      dq = Tensor.custom_kernel(dq, q_t, k_t, v_t, do, sc_t, do_sc, lse_t, d_vec, doc_t, par_t,
        fxn=functools.partial(_fa_bwd_dq_fp8_r4_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V))[0]

      dk = _sharded_empty((B, T, H, D_QK), k_t, dtype=dtypes.bfloat16)
      dv = _sharded_empty((B, T, H, D_V), v_t, dtype=dtypes.bfloat16)
      dk, dv = Tensor.custom_kernel(dk, dv, q_t, k_t, v_t, do, sc_t, do_sc, lse_t, d_vec, doc_t, par_t,
        fxn=functools.partial(_fa_bwd_dkv_fp8_r4_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V))[:2]

      return None, None, dq.uop, dk.uop, dv.uop, None, None, None

    if use_fp8_fwd:
      return Tensor.custom_kernel(o, lse, q, k, v, qkv_sc, doc_ids, params,
        fxn=functools.partial(_fa_fwd_fp8_r4_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V),
        grad_fxn=grad_fxn_r4f8)[0]
    else:
      def _fa_fwd_bf16_with_sc(o_u:UOp, lse_u:UOp, q_u:UOp, k_u:UOp, v_u:UOp, _sc_u:UOp, doc_u:UOp, par_u:UOp,
                               arch:str, B:int, T:int, H:int, D_QK:int, D_V:int):
        return _fa_fwd_prg(o_u, lse_u, q_u, k_u, v_u, doc_u, par_u, arch=arch, B=B, T=T, H=H, D_QK=D_QK, D_V=D_V, use_fp8=False)
      return Tensor.custom_kernel(o, lse, q, k, v, qkv_sc, doc_ids, params,
        fxn=functools.partial(_fa_fwd_bf16_with_sc, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V),
        grad_fxn=grad_fxn_r4f8)[0]

  def grad_fxn(dou: UOp, ker: UOp):
    do = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    o_t = Tensor(ker.src[1].after(ker), device=ker.src[1].device)
    lse_t = Tensor(ker.src[2].after(ker), device=ker.src[2].device)
    q_t = Tensor(ker.src[3], device=ker.src[3].device)
    k_t = Tensor(ker.src[4], device=ker.src[4].device)
    v_t = Tensor(ker.src[5], device=ker.src[5].device)
    doc_t = Tensor(ker.src[6], device=ker.src[6].device)
    par_t = Tensor(ker.src[7], device=ker.src[7].device)

    d_vec = _sharded_empty((B, H, T), q_t, dtype=dtypes.float32)
    d_vec = Tensor.custom_kernel(d_vec, o_t, do,
      fxn=functools.partial(_fa_bwd_pre_prg, arch=arch, B=B_local, T=T, H=H, D_V=D_V))[0]

    dq = _sharded_empty((B, T, H, D_QK), q_t, dtype=dtypes.bfloat16)
    dq = Tensor.custom_kernel(dq, q_t, k_t, v_t, do, lse_t, d_vec, doc_t, par_t,
      fxn=functools.partial(_fa_bwd_dq_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V, use_fp8=False))[0]

    dk = _sharded_empty((B, T, H, D_QK), k_t, dtype=dtypes.bfloat16)
    dv = _sharded_empty((B, T, H, D_V), v_t, dtype=dtypes.bfloat16)
    dk, dv = Tensor.custom_kernel(dk, dv, q_t, k_t, v_t, do, lse_t, d_vec, doc_t, par_t,
      fxn=functools.partial(_fa_bwd_dkv_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V, use_fp8=False))[:2]

    return None, None, dq.uop, dk.uop, dv.uop, None, None

  o_out = Tensor.custom_kernel(o, lse, q, k, v, doc_ids, params,
    fxn=functools.partial(_fa_fwd_prg, arch=arch, B=B_local, T=T, H=H, D_QK=D_QK, D_V=D_V, use_fp8=False),
    grad_fxn=grad_fxn)[0]
  return o_out

# =============================================================================
# 2. Fused Softcapped Cross-Entropy + MTP + Prefix Loss (Forward + Backward)
# =============================================================================
# Computes in ONE kernel (one workgroup of 256 threads per token row t in 0..T-1):
#   softcap(z) = 23 * sigmoid((z + 5) / 7.5)
#   loss[t] = sum_{k=0}^{2} w_mtp[k] * CE(softcap(logits[t]), targets[t+k])
#           + w_prefix * CE(softcap(logits[t]), prefix_targets[t])   (if prefix_targets[t] >= 0)
# And simultaneously writes dlogits[t, :] (bf16) = d(loss_mean)/d(logits[t, :])!
# Uses fixed-max LSE (softcap is bounded in (0, 23], so max=23.0 is exact and overflow-free!),
# needing ONLY 2 passes over the row (Pass 1: sum exp(sc - 23) + target logits; Pass 2: write dlogits)!

def _fused_ce_code(T: int, P: int, out_e5m2: bool = False, dyn_p: bool = False, is_c3: bool = False) -> str:
  assert P % 8 == 0
  # Register-cached single-pass CE for ALL P <= 50304 (BOTH static and dyn_p, CDNA3 & RDNA4!):
  # Uses bf16 e_reg (full fp32 exponent range!) + fp16 s_reg -> only 8 VGPRs per iter (56 VGPRs at P=50304, n_thr=1024 -> ZERO spills!)
  use_regcache = (P <= (24576 if is_c3 else 50304) and P % 8 == 0)
  if is_c3 and use_regcache:
    n_thr = 1024 if (dyn_p or P > 14336) else 512
  elif is_c3 and not use_regcache:
    n_thr = 256
  elif P > 24576 and not is_c3:
    n_thr = 1024
  else:
    n_thr = 512 if (use_regcache and (dyn_p or P > 14336)) else (256 if (not dyn_p and P <= 14336) else 512)
  max_it = (P + n_thr * 8 - 1) // (n_thr * 8)
  use_bf16_ereg = (use_regcache and (P > 24576 or max_it > 3))
  use_lds = (not use_regcache) and (not dyn_p) and (P <= 14336)
  use_ereg = (not use_regcache) and (not dyn_p) and (P <= 14336 and P % 2048 == 0)
  n_it = P // 2048
  lds_decl = f"  __attribute__((shared, aligned(16))) __fp16 s_sig[{P}];\n" if use_lds else ""
  ereg_decl = ((f"  int4_t s_reg[{max_it}];\n  int4_t e_reg[{max_it}];\n" if use_bf16_ereg
                else f"  int4_t s_reg[{max_it}];\n  float e_reg[{max_it}][8];\n") if use_regcache
               else (f"  float e_reg[{n_it}][8];\n" if use_ereg else ""))
  get_sc_body = (
    "return 23.0f * (float)s_sig[idx];"
    if use_lds else
    "float z = bf16_to_f32(row_in[idx]); float s = __builtin_amdgcn_rcpf(1.0f + fast_exp2(-(z + 5.0f) * inv_75 * log2e)); return 23.0f * s;"
  )
  pass1_store = (
    ("""      int4_t vs_h, ve_b; __fp16 *sh = (__fp16 *)&vs_h; short *eb = (short *)&ve_b;
      #pragma unroll
      for (int i = 0; i < 8; i++) { sh[i] = (__fp16)sv[i]; eb[i] = f32_to_bf16(ev_tmp[i]); }
      s_reg[it] = vs_h; e_reg[it] = ve_b;""" if use_bf16_ereg else
     """      int4_t vs_h; __fp16 *sh = (__fp16 *)&vs_h;
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[i] = (__fp16)sv[i];
      s_reg[it] = vs_h;""")
    if use_regcache else (
      """      int4_t vs_h; __fp16 *sh = (__fp16 *)&vs_h;
      #pragma unroll
      for (int i = 0; i < 8; i++) sh[i] = (__fp16)sv[i];
      ((int4_t *)s_sig)[c8] = vs_h;"""
      if use_lds else ""
    )
  )
  pass2_load = (
    ("""    int4_t vs_h = s_reg[it], ve_b = e_reg[it];
    const __fp16 *sh = (const __fp16 *)&vs_h;
    const short *eb = (const short *)&ve_b;
    float sv[8], ev_v[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { sv[i] = (float)sh[i]; ev_v[i] = bf16_to_f32(eb[i]); }""" if use_bf16_ereg else
     """    int4_t vs_h = s_reg[it];
    const __fp16 *sh = (const __fp16 *)&vs_h;
    float sv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) sv[i] = (float)sh[i];""")
    if use_regcache else (
      """    int4_t vs_h = ((const int4_t *)s_sig)[c8];
    const __fp16 *sh = (const __fp16 *)&vs_h;
    float sv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) sv[i] = (float)sh[i];"""
      if use_lds else
      """    int4_t vz = ((const int4_t *)row_in)[c8];
    const short *sz = (const short *)&vz;
    float sv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      float z = bf16_to_f32(sz[i]);
      sv[i] = __builtin_amdgcn_rcpf(1.0f + fast_exp2(-(z + 5.0f) * inv_75 * log2e));
    }"""
    )
  )
  sig_args = (
    """    float *loss_out, unsigned char *dlogits, float *dy_sc,
    const short *logits, const int *targets, const int *prefix_targets,
    const float *loss_weights, const float *cand_meta"""
    if out_e5m2 else
    """    float *loss_out, short *dlogits,
    const short *logits, const int *targets, const int *prefix_targets,
    const float *loss_weights, const float *cand_meta"""
  )
  row_out_decl = (
    "  unsigned char *row_out = dlogits + (long)row * CE_P;\n  if (row == 0 && tid == 0) dy_sc[0] = grad_scale * (1.0f / 4096.0f);"
    if out_e5m2 else
    "  short *row_out = dlogits + (long)row * CE_P;"
  )
  p2_p_expr = (
    ("float p = ev_v[i] * inv_sum;" if use_bf16_ereg else "float p = e_reg[it][i] * inv_sum;")
    if (use_regcache or use_ereg) else
    "float sc_eff = 23.0f * s + ((c >= n_pos) ? log_q : 0.0f);\n      float p = fast_exp2((sc_eff - max_sc) * log2e) * inv_sum;"
  )
  p2_loop_hdr = (
    f"  #pragma unroll\n  for (int it = 0; it < {max_it}; it++) {{\n    int c8 = tid + it * {n_thr};\n    if (c8 >= p_act8) break;"
    if use_regcache else (
      f"  #pragma unroll\n  for (int it = 0; it < {n_it}; it++) {{\n    int c8 = tid + it * 256;"
      if use_ereg else
      f"  for (int c8 = tid; c8 < p_act8; c8 += {n_thr}) {{"
    )
  )
  pass2_body = (
    """  // Pass 2: vectorized 64-bit uint2_v store of E5M2 dlogits (unscaled * 4096 -> ZERO underflow & ZERO clamp!)
  const float dsc_c = (23.0f / 7.5f) * 4096.0f;
""" + p2_loop_hdr + "\n" + pass2_load + """
    int c0 = c8 * 8;
    float gv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int c = c0 + i;
      float s = sv[i];
      """ + p2_p_expr + """
      float g = w_sum * p;
      if (c == t0) g -= w0;
      if (c == t1) g -= w1;
      if (c == t2) g -= w2;
      if (c == tp) g -= wp;
      float v = g * dsc_c * s * (1.0f - s);
      if (v > 50000.0f) v = 50000.0f; else if (v < -50000.0f) v = -50000.0f;
      gv[i] = v;
    }
    unsigned int u0 = __builtin_amdgcn_cvt_pk_bf8_f32(gv[0], gv[1], 0, false);
    u0 = __builtin_amdgcn_cvt_pk_bf8_f32(gv[2], gv[3], u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_bf8_f32(gv[4], gv[5], 0, false);
    u1 = __builtin_amdgcn_cvt_pk_bf8_f32(gv[6], gv[7], u1, true);
    ((uint2_v *)row_out)[c8] = (uint2_v){u0, u1};
  }"""
    if out_e5m2 else
    """  // Pass 2: vectorized 128-bit int4_t store of dlogits
  const float dsc_c = (23.0f / 7.5f) * grad_scale;
""" + p2_loop_hdr + "\n" + pass2_load + """
    int c0 = c8 * 8;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      int c = c0 + i;
      float s = sv[i];
      """ + p2_p_expr + """
      float g = w_sum * p;
      if (c == t0) g -= w0;
      if (c == t1) g -= w1;
      if (c == t2) g -= w2;
      if (c == tp) g -= wp;
      so[i] = f32_to_bf16(g * dsc_c * s * (1.0f - s));
    }
    ((int4_t *)row_out)[c8] = vo;
  }"""
  )
  p1_loop_hdr = (
    f"  #pragma unroll\n  for (int it = 0; it < {max_it}; it++) {{\n    int c8 = tid + it * {n_thr};\n    if (c8 >= p_act8) break;"
    if use_regcache else (
      f"  #pragma unroll\n  for (int it = 0; it < {n_it}; it++) {{\n    int c8 = tid + it * 256;"
      if use_ereg else
      f"  for (int c8 = tid; c8 < p_act8; c8 += {n_thr}) {{"
    )
  )
  p1_ev_decl = "    float sv[8], ev_tmp[8];" if use_bf16_ereg else "    float sv[8];"
  p1_e_save = ("ev_tmp[i] = ev;" if use_bf16_ereg else "e_reg[it][i] = ev;") if (use_regcache or use_ereg) else ""
  w_sz = 64 if is_c3 else 32
  w_shift = 6 if is_c3 else 5
  w_mask = 63 if is_c3 else 31
  w_off0 = 32 if is_c3 else 16
  hdr_pfx = "/*CDNA3_NATIVE*/\n" if is_c3 else ""
  return hdr_pfx + _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define CE_T {T}
#define CE_P {P}
#define CE_P8 {P // 8}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fused_softcapped_ce_fwd_bwd(
{sig_args}) {{
  // loss_weights: [w0, w1, w2, w_prefix, inv_T_scale]
  // cand_meta: [n_pos, log_q] -> adds log_q to negative columns c >= n_pos when log_q != 0
  const int row = __builtin_amdgcn_workgroup_id_x();
  const int tid = __builtin_amdgcn_workitem_id_x();
  const int lane = tid & {w_mask};
  const int warp = tid >> {w_shift};

  const int t0 = targets[row];
  const float w0 = (t0 >= 0) ? loss_weights[0] : 0.0f;
  const int t1 = (row + 1 < CE_T) ? targets[row + 1] : -1;
  const float w1 = (t1 >= 0) ? loss_weights[1] : 0.0f;
  const int t2 = (row + 2 < CE_T) ? targets[row + 2] : -1;
  const float w2 = (t2 >= 0) ? loss_weights[2] : 0.0f;
  const int tp = prefix_targets[row];
  const float wp = (tp >= 0) ? loss_weights[3] : 0.0f;
  const float grad_scale = loss_weights[4];
  const float w_sum = w0 + w1 + w2 + wp;

  const int n_pos = (int)cand_meta[0];
  const float log_q = cand_meta[1];
  const int p_act = {"(int)cand_meta[2]" if dyn_p else "CE_P"};
  const int p_act8 = p_act >> 3;
  const float max_sc = 23.0f + log_q;

  const short *row_in = logits + (long)row * CE_P;
{row_out_decl}
{lds_decl}{ereg_decl}
  // Pass 1: vectorized 128-bit int4_t load + accumulate sum(exp(sc_eff - max_sc))
  float local_sum = 0.0f;
  const float inv_75 = 1.0f / 7.5f;
  const float log2e = 1.4426950408889634f;
{p1_loop_hdr}
    int4_t vz = ((const int4_t *)row_in)[c8];
    const short *sz = (const short *)&vz;
    int c0 = c8 * 8;
{p1_ev_decl}
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float z = bf16_to_f32(sz[i]);
      float s = __builtin_amdgcn_rcpf(1.0f + fast_exp2(-(z + 5.0f) * inv_75 * log2e));
      sv[i] = s;
      float sc_eff = 23.0f * s + (((c0 + i) >= n_pos) ? log_q : 0.0f);
      float ev = fast_exp2((sc_eff - max_sc) * log2e);
      {p1_e_save}
      local_sum += ev;
    }}
{pass1_store}
  }}
  #pragma unroll
  for (int off = {w_off0}; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    local_sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, local_sum)));
  }}
  __attribute__((shared, aligned(16))) float s_warp[{n_thr // w_sz}];
  if (lane == 0) s_warp[warp] = local_sum;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float sum_exp = 0.0f;
  #pragma unroll
  for (int w = 0; w < {n_thr // w_sz}; w++) sum_exp += s_warp[w];
  float inv_sum = 1.0f / sum_exp;
  float lse = max_sc + __builtin_amdgcn_logf(sum_exp) * 0.6931471805599453f;

  // Thread 0 computes scalar loss for this row
  if (tid == 0) {{
    auto get_sc = [&](int idx) -> float {{ {get_sc_body} }};
    float l = (w0 > 0.0f) ? (w0 * (lse - get_sc(t0))) : 0.0f;
    if (w1 > 0.0f && t1 >= 0) l += w1 * (lse - get_sc(t1));
    if (w2 > 0.0f && t2 >= 0) l += w2 * (lse - get_sc(t2));
    if (wp > 0.0f) l += wp * (lse - get_sc(tp));
    loss_out[row] = l;
  }}

{pass2_body}
}}
"""

def _fused_ce_nthr(P: int, is_c3: bool, dyn_p: bool = False) -> int:
  if is_c3:
    if P > 24576: return 256
    return 1024 if (dyn_p or P > 14336) else 512
  if P > 24576: return 1024
  return 512 if (dyn_p or P > 14336) else 256

def _fused_ce_prg(loss_out:UOp, dlogits:UOp, logits:UOp, targets:UOp, prefix_targets:UOp, weights:UOp,
                  cand_meta:UOp, arch:str, T:int, P:int):
  is_c3 = _is_cdna3(arch)
  n_thr = _fused_ce_nthr(P, is_c3)
  code = _fused_ce_code(T, P, out_e5m2=False, is_c3=is_c3)
  return _compile_hip_uop(f"fused_cev2_{T}_{P}_{n_thr}", code, arch,
                          (loss_out, dlogits, logits, targets, prefix_targets, weights, cand_meta), (T,), (n_thr,))

def _fused_ce_e5m2_lm_prg(loss_out:UOp, dy_bf8:UOp, dy_sc:UOp, logits:UOp, targets:UOp, prefix_targets:UOp,
                          weights:UOp, cand_meta:UOp, _h:UOp, _w:UOp, _hf:UOp, _wf:UOp, _hs:UOp, _ws:UOp,
                          arch:str, T:int, P:int, dyn_p:bool = False):
  is_c3 = _is_cdna3(arch)
  n_thr = _fused_ce_nthr(P, is_c3, dyn_p=dyn_p)
  code = _fused_ce_code(T, P, out_e5m2=True, dyn_p=dyn_p, is_c3=is_c3)
  return _compile_hip_uop(f"fused_cev2_e5{'d' if dyn_p else ''}_{T}_{P}_{n_thr}", code, arch,
                          (loss_out, dy_bf8, dy_sc, logits, targets, prefix_targets, weights, cand_meta), (T,), (n_thr,))

def _fused_ce_e5m2_lm_sink_prg(loss_out:UOp, dy_bf8:UOp, dy_sc:UOp, logits:UOp, targets:UOp, prefix_targets:UOp,
                               weights:UOp, cand_meta:UOp, _h:UOp, _w:UOp, _hf:UOp, _wf:UOp, _hs:UOp, _ws:UOp,
                               _sink:UOp, arch:str, T:int, P:int):
  is_c3 = _is_cdna3(arch)
  n_thr = _fused_ce_nthr(P, is_c3)
  code = _fused_ce_code(T, P, out_e5m2=True, is_c3=is_c3)
  return _compile_hip_uop(f"fused_cev2_e5_{T}_{P}_{n_thr}", code, arch,
                          (loss_out, dy_bf8, dy_sc, logits, targets, prefix_targets, weights, cand_meta), (T,), (n_thr,))

def fused_softcapped_ce(logits: Tensor, targets: Tensor, prefix_targets: Tensor, loss_weights: Tensor,
                        cand_meta: Tensor) -> Tensor:
  """Fused softcapped CE + MTP + Prefix loss with exact Log-Q importance-weighted sampled softmax!
  cand_meta: (W, 2) fp32 sharded axis 0: [n_pos, log_q] per GPU.
  """
  T_total, P = logits.shape
  ndev = len(logits.device) if isinstance(logits.device, tuple) else 1
  T_local = T_total // ndev if isinstance(logits.device, tuple) and logits.uop.axis == 0 else T_total
  single_dev = logits.device[0] if isinstance(logits.device, tuple) else logits.device
  arch = Device[single_dev].renderer.target.arch

  logits, targets, prefix_targets = logits.contiguous(), targets.contiguous(), prefix_targets.contiguous()
  loss_out = _sharded_empty((T_total,), targets, dtype=dtypes.float32)
  dlogits = _sharded_empty((T_total, P), logits, dtype=dtypes.bfloat16)

  def grad_fxn(dloss_u: UOp, ker: UOp):
    dlogits_t = ker.src[2].after(ker)
    return None, None, dlogits_t, None, None, None, None

  loss_per_tok = Tensor.custom_kernel(loss_out, dlogits, logits, targets, prefix_targets, loss_weights, cand_meta.contiguous(),
    fxn=functools.partial(_fused_ce_prg, arch=arch, T=T_local, P=P), grad_fxn=grad_fxn)[0]
  return loss_per_tok.mean()

# =============================================================================
# 3. Sparse Hashed N-gram Table Kernels (Embed Fwd/Bwd, Gather, Scatter-Add, Lazy Row-RMS Adam)
# =============================================================================
# Supports arbitrary (N_rows, D=768) bf16 tables with zero dense gradient allocation!

def _ngram_embed_fwd_code(T: int, D: int, n_ch: int = 2) -> str:
  assert D % 8 == 0
  n_thr = min(256, D // 8)
  d8 = D // 8
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define NG_T {T}
#define NG_D8 {d8}
#define NG_THR {n_thr}
#define NG_CH {n_ch}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void ngram_embed_fwd(short *out, const short *cache, const int *slots,
                     const short *sign_pool, const int *sign_ids) {{
  int row = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  const int4_t *c_ptrs[NG_CH];
  const int4_t *p_ptrs[NG_CH];
  #pragma unroll
  for (int c = 0; c < NG_CH; c++) {{
    c_ptrs[c] = (const int4_t *)cache + (long)slots[c * NG_T + row] * NG_D8;
    p_ptrs[c] = (const int4_t *)sign_pool + (long)sign_ids[c * NG_T + row] * NG_D8;
  }}
  int4_t *o_ptr = (int4_t *)out + (long)row * NG_D8;
  for (int d8 = tid; d8 < NG_D8; d8 += NG_THR) {{
    float acc[8] = {{0,0,0,0,0,0,0,0}};
    #pragma unroll
    for (int c = 0; c < NG_CH; c++) {{
      int4_t vc = c_ptrs[c][d8];
      int4_t vp = p_ptrs[c][d8];
      const short *sc = (const short *)&vc;
      const short *sp = (const short *)&vp;
      #pragma unroll
      for (int k = 0; k < 8; k++) acc[k] += bf16_to_f32(sc[k]) * bf16_to_f32(sp[k]);
    }}
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int k = 0; k < 8; k++) so[k] = f32_to_bf16(acc[k]);
    o_ptr[d8] = vo;
  }}
}}
"""

def _ngram_embed_bwd_code(T: int, D: int, n_ch: int = 2) -> str:
  # Atomically adds signed dout into fp32 grad_per_slot[slot, d]!
  # Runs once per backward step; grad_per_slot is zeroed at start of each update cycle.
  return _FA_COMMON_HEADER + f"""
#define NG_T {T}
#define NG_D {D}
#define NG_CH {n_ch}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void ngram_embed_bwd(float *grad_per_slot, const short *dout, const int *slots,
                     const short *sign_pool, const int *sign_ids) {{
  int row = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  const short *do_ptr = dout + (long)row * NG_D;
  const short *p_ptrs[NG_CH];
  float *g_ptrs[NG_CH];
  #pragma unroll
  for (int c = 0; c < NG_CH; c++) {{
    p_ptrs[c] = sign_pool + (long)sign_ids[c * NG_T + row] * NG_D;
    g_ptrs[c] = grad_per_slot + (long)slots[c * NG_T + row] * NG_D;
  }}
  for (int d = tid; d < NG_D; d += 256) {{
    float g = bf16_to_f32(do_ptr[d]);
    #pragma unroll
    for (int c = 0; c < NG_CH; c++) __atomic_fetch_add(&g_ptrs[c][d], g * bf16_to_f32(p_ptrs[c][d]), __ATOMIC_RELAXED);
  }}
}}
"""

def _row_gather_i8_code(D: int) -> str:
  # Vectorized INT8 + per-row fp32 scale gather -> bf16 (2x smaller n-gram table -> fits 84M-120M rows!)
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RG_D8 {D // 8}
#define RG_THR {n_thr}
#define RG_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void row_gather_i8(short *out, const signed char *table, const float *row_scales, const int *ids, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int n = meta[0];
  int dst_off = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int r = ids[i];
  float sc = row_scales[r];
  const uint2_v *src = (const uint2_v *)table + (long)r * RG_D8;
  int4_t *dst = (int4_t *)out + (long)(dst_off + i) * RG_D8;
  #pragma unroll
  for (int j = 0; j < RG_V8; j++) {{
    uint2_v vq = src[j * RG_THR + tid];
    const signed char *sq = (const signed char *)&vq;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int k = 0; k < 8; k++) so[k] = f32_to_bf16((float)sq[k] * sc);
    dst[j * RG_THR + tid] = vo;
  }}
}}
"""

def _ngram_sparse_adam_i8_code(D: int, grid_x: int = 0) -> str:
  # Lazy beta2 replay + row-RMS Adam + cautious WD on INT8 per-row quantized n-gram table!
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_warps = n_thr // 32
  n_v8 = (D // 8) // n_thr
  loop_hdr = (f"  for (int i = __builtin_amdgcn_workgroup_id_x(); i < n; i += {grid_x}) {{" if grid_x > 0
              else "  int i = __builtin_amdgcn_workgroup_id_x();\n  if (i >= n) return; {")
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define NA_D {D}
#define NA_D8 {D // 8}
#define NA_THR {n_thr}
#define NA_WARPS {n_warps}
#define NA_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void ngram_sparse_adam_i8(signed char *shard, float *row_scales, float *exp_avg_sq, int *last_event,
                          const int *local_ids, short *grads, const float *beta2_hist,
                          const float *hparams) {{
  int n = (int)hparams[0];
  int event_idx = (int)hparams[1];
  float lr = hparams[2];
  float wd = hparams[3];
  float eps = hparams[4];
  float beta2 = hparams[5];

  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31;
  int warp = tid >> 5;
  __attribute__((shared, aligned(16))) float s_sq[NA_WARPS];
  __attribute__((shared, aligned(16))) float s_inv_denom;
  __attribute__((shared, aligned(16))) float s_inv_sc;
  const int4_t z4 = (int4_t){{0, 0, 0, 0}};
  float decay = lr * lr * wd;
{loop_hdr}
  int row = local_ids[i];

  int4_t *g_ptr = (int4_t *)grads + (long)i * NA_D8;
  uint2_v *w_ptr = (uint2_v *)shard + (long)row * NA_D8;

  float gv[NA_V8][8];
  float sq = 0.0f;
  #pragma unroll
  for (int j = 0; j < NA_V8; j++) {{
    int4_t vg = g_ptr[j * NA_THR + tid];
    g_ptr[j * NA_THR + tid] = z4;
    const short *sg = (const short *)&vg;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float g = bf16_to_f32(sg[k]);
      gv[j][k] = g;
      sq += g * g;
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += shfl_xor32_f(sq, lane, off);
  if (lane == 0) s_sq[warp] = sq;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

  if (tid == 0) {{
    float mean_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NA_WARPS; w++) mean_sq += s_sq[w];
    mean_sq *= (1.0f / (float)NA_D);
    int prev_ev = last_event[row];
    float v = exp_avg_sq[row];
    if (prev_ev + 1 < event_idx) {{
      v *= fast_exp2(beta2_hist[event_idx - 1] - beta2_hist[prev_ev]);
    }}
    v = beta2 * v + (1.0f - beta2) * mean_sq;
    exp_avg_sq[row] = v;
    last_event[row] = event_idx;
    float b2_pow = fast_exp2(beta2_hist[event_idx]);
    float denom = __builtin_sqrtf(v / (1.0f - b2_pow + 1e-12f)) + eps;
    s_inv_denom = 1.0f / denom;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_denom = s_inv_denom;
  float old_sc = row_scales[row];

  float wv[NA_V8][8];
  float amax = 0.0f;
  #pragma unroll
  for (int j = 0; j < NA_V8; j++) {{
    uint2_v vq = w_ptr[j * NA_THR + tid];
    const signed char *sqc = (const signed char *)&vq;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float w = (float)sqc[k] * old_sc;
      float upd = gv[j][k] * inv_denom;
      if (upd * w > 0.0f) w -= decay * w;
      w -= lr * upd;
      wv[j][k] = w;
      float aw = (w < 0.0f) ? -w : w;
      if (aw > amax) amax = aw;
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, amax)));
    if (o > amax) amax = o;
  }}
  if (lane == 0) s_sq[warp] = amax;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < NA_WARPS; w++) if (s_sq[w] > m) m = s_sq[w];
    row_scales[row] = m * (1.0f / 127.0f);
    s_inv_sc = (m > 1e-12f) ? (127.0f / m) : 0.0f;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_sc = s_inv_sc;
  #pragma unroll
  for (int j = 0; j < NA_V8; j++) {{
    uint2_v vo; signed char *so = (signed char *)&vo;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float qf = wv[j][k] * inv_sc;
      int qi = (int)(qf + (qf >= 0.0f ? 0.5f : -0.5f));
      if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
      so[k] = (signed char)qi;
    }}
      w_ptr[j * NA_THR + tid] = vo;
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
}}
"""

def _row_gather_bf16_code(D: int) -> str:
  # Vectorized 128-bit gather: out[dst_off + i] = table[ids[i]] for i in 0..n_rows-1
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RG_D8 {D // 8}
#define RG_THR {n_thr}
#define RG_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void row_gather_bf16(short *out, const short *table, const int *ids, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int n = meta[0];
  int dst_off = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int r = ids[i];
  const int4_t *src = (const int4_t *)table + (long)r * RG_D8;
  int4_t *dst = (int4_t *)out + (long)(dst_off + i) * RG_D8;
  #pragma unroll
  for (int j = 0; j < RG_V8; j++) dst[j * RG_THR + tid] = src[j * RG_THR + tid];
}}
"""

def _ngram_sparse_adam_code(D: int) -> str:
  # Lazy beta2 replay + row-RMS Adam (beta1=0, 1 fp32 second moment per row) + cautious WD!
  # Vectorized 128-bit BF16 grads (in-place zeroed) + BF16 shard weights!
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_warps = n_thr // 32
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define NA_D {D}
#define NA_D8 {D // 8}
#define NA_THR {n_thr}
#define NA_WARPS {n_warps}
#define NA_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void ngram_sparse_adam(short *shard, float *exp_avg_sq, int *last_event,
                       const int *local_ids, short *grads, const float *beta2_hist,
                       const float *hparams) {{
  // hparams: [n_rows, event_idx, lr, wd, eps, beta2]
  int i = __builtin_amdgcn_workgroup_id_x();
  int n = (int)hparams[0];
  if (i >= n) return;
  int event_idx = (int)hparams[1];
  float lr = hparams[2];
  float wd = hparams[3];
  float eps = hparams[4];
  float beta2 = hparams[5];

  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31;
  int warp = tid >> 5;
  int row = local_ids[i];

  int4_t *g_ptr = (int4_t *)grads + (long)i * NA_D8;
  int4_t *w_ptr = (int4_t *)shard + (long)row * NA_D8;

  // Load BF16 grads into registers, zero in-place, and compute row mean squared gradient
  float gv[NA_V8][8];
  float sq = 0.0f;
  const int4_t z4 = (int4_t){{0, 0, 0, 0}};
  #pragma unroll
  for (int j = 0; j < NA_V8; j++) {{
    int4_t vg = g_ptr[j * NA_THR + tid];
    g_ptr[j * NA_THR + tid] = z4;
    const short *sg = (const short *)&vg;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float g = bf16_to_f32(sg[k]);
      gv[j][k] = g;
      sq += g * g;
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += shfl_xor32_f(sq, lane, off);
  __attribute__((shared, aligned(16))) float s_sq[NA_WARPS];
  __attribute__((shared, aligned(16))) float s_inv_denom;
  if (lane == 0) s_sq[warp] = sq;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

  if (tid == 0) {{
    float mean_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NA_WARPS; w++) mean_sq += s_sq[w];
    mean_sq *= (1.0f / (float)NA_D);
    int prev_ev = last_event[row];
    float v = exp_avg_sq[row];
    if (prev_ev + 1 < event_idx) {{
      v *= fast_exp2(beta2_hist[event_idx - 1] - beta2_hist[prev_ev]);
    }}
    v = beta2 * v + (1.0f - beta2) * mean_sq;
    exp_avg_sq[row] = v;
    last_event[row] = event_idx;
    float b2_pow = fast_exp2(beta2_hist[event_idx]);
    float denom = __builtin_sqrtf(v / (1.0f - b2_pow + 1e-12f)) + eps;
    s_inv_denom = 1.0f / denom;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_denom = s_inv_denom;
  float decay = lr * lr * wd;

  #pragma unroll
  for (int j = 0; j < NA_V8; j++) {{
    int4_t vw = w_ptr[j * NA_THR + tid];
    short *sw = (short *)&vw;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float w = bf16_to_f32(sw[k]);
      float upd = gv[j][k] * inv_denom;
      if (upd * w > 0.0f) w -= decay * w;
      w -= lr * upd;
      sw[k] = f32_to_bf16(w);
    }}
    w_ptr[j * NA_THR + tid] = vw;
  }}
}}
"""

def _ngram_fwd_prg(out:UOp, cache:UOp, slots:UOp, sign_pool:UOp, sign_ids:UOp, arch:str, T:int, D:int, n_ch:int = 2):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"ngram_fwdv_{T}_{D}_{n_ch}", _ngram_embed_fwd_code(T, D, n_ch), arch,
                          (out, cache, slots, sign_pool, sign_ids), (T,), (n_thr,))

def _ngram_bwd_prg(grad_slot:UOp, dout:UOp, slots:UOp, sign_pool:UOp, sign_ids:UOp, arch:str, T:int, D:int, n_ch:int = 2):
  return _compile_hip_uop(f"ngram_bwd_{T}_{D}_{n_ch}", _ngram_embed_bwd_code(T, D, n_ch), arch,
                          (grad_slot, dout, slots, sign_pool, sign_ids), (T,), (256,))

def _row_scatter_add_code(D: int) -> str:
  # Vectorized 128-bit BF16 add: dst[dst_ids[i]] += src[i] (dst_ids strictly unique per round -> zero atomics!)
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RS_D8 {D // 8}
#define RS_THR {n_thr}
#define RS_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void row_scatter_add_bf16_bf16(short *dst, const short *src, const int *dst_ids, const int *n_rows_ptr) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int n = n_rows_ptr[0];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int r = dst_ids[i];
  const int4_t *sp = (const int4_t *)src + (long)i * RS_D8;
  int4_t *dp = (int4_t *)dst + (long)r * RS_D8;
  #pragma unroll
  for (int j = 0; j < RS_V8; j++) {{
    int4_t vs = sp[j * RS_THR + tid];
    int4_t vd = dp[j * RS_THR + tid];
    const short *ss = (const short *)&vs;
    short *sd = (short *)&vd;
    #pragma unroll
    for (int k = 0; k < 8; k++) sd[k] = f32_to_bf16(bf16_to_f32(sd[k]) + bf16_to_f32(ss[k]));
    dp[j * RS_THR + tid] = vd;
  }}
}}
"""

def _row_gather_f32_to_bf16_code(D: int) -> str:
  # Vectorized 128-bit BF16 slice + in-place zero: dst[0..n-1] = src[start..start+n-1]; src[...] = 0
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RG_D8 {D // 8}
#define RG_THR {n_thr}
#define RG_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void slice_bf16_zero(short *dst, short *src, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int start = meta[0];
  int n = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int4_t *sp = (int4_t *)src + (long)(start + i) * RG_D8;
  int4_t *dp = (int4_t *)dst + (long)i * RG_D8;
  const int4_t z4 = (int4_t){{0, 0, 0, 0}};
  #pragma unroll
  for (int j = 0; j < RG_V8; j++) {{
    dp[j * RG_THR + tid] = sp[j * RG_THR + tid];
    sp[j * RG_THR + tid] = z4;
  }}
}}
"""

def _row_copy_into_cache_code(D: int) -> str:
  # Vectorized 128-bit copy: cache[start..start+n-1] = src[0..n-1]
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RC_D8 {D // 8}
#define RC_THR {n_thr}
#define RC_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void copy_into_cache_bf16(short *cache, const short *src, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int start = meta[0];
  int n = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  const int4_t *sp = (const int4_t *)src + (long)i * RC_D8;
  int4_t *dp = (int4_t *)cache + (long)(start + i) * RC_D8;
  #pragma unroll
  for (int j = 0; j < RC_V8; j++) dp[j * RC_THR + tid] = sp[j * RC_THR + tid];
}}
"""

def _row_gather_i8_prg(out:UOp, table:UOp, row_scales:UOp, ids:UOp, n_rows:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"row_gather_i8_{max_n}_{D}", _row_gather_i8_code(D), arch,
                          (out, table, row_scales, ids, n_rows), (max_n,), (n_thr,))

def _ngram_adam_i8_prg(shard:UOp, row_scales:UOp, exp_avg_sq:UOp, last_event:UOp, local_ids:UOp, grads:UOp,
                       beta2_hist:UOp, hparams:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  if _is_cdna3(arch):
    gx = min(max_n, 4096)
    return _compile_hip_uop(f"ngram_adam_i8p_{gx}_{D}", _ngram_sparse_adam_i8_code(D, grid_x=gx), arch,
                            (shard, row_scales, exp_avg_sq, last_event, local_ids, grads, beta2_hist, hparams), (gx,), (n_thr,))
  return _compile_hip_uop(f"ngram_adam_i8_{max_n}_{D}", _ngram_sparse_adam_i8_code(D), arch,
                          (shard, row_scales, exp_avg_sq, last_event, local_ids, grads, beta2_hist, hparams), (max_n,), (n_thr,))

def _row_gather_bf16_prg(out:UOp, table:UOp, ids:UOp, n_rows:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"row_gather_bf16v_{max_n}_{D}", _row_gather_bf16_code(D), arch,
                          (out, table, ids, n_rows), (max_n,), (n_thr,))

def _row_scatter_add_prg(dst:UOp, src:UOp, dst_ids:UOp, n_rows:UOp, arch:str, max_n:int, D:int, p2p:bool=False):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"row_scatter_add_bf16_{max_n}_{D}", _row_scatter_add_code(D), arch,
                          (dst, src, dst_ids, n_rows), (max_n,), (n_thr,), p2p=p2p)

def _slice_f32_bf16_prg(dst:UOp, src:UOp, meta:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"slice_bf16z_{max_n}_{D}", _row_gather_f32_to_bf16_code(D), arch,
                          (dst, src, meta), (max_n,), (n_thr,))

def _copy_cache_prg(cache:UOp, src:UOp, meta:UOp, arch:str, max_n:int, D:int, p2p:bool=False):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"copy_cache_bf16v_{max_n}_{D}", _row_copy_into_cache_code(D), arch,
                          (cache, src, meta), (max_n,), (n_thr,), p2p=p2p)

def _ngram_adam_prg(shard:UOp, exp_avg_sq:UOp, last_event:UOp, local_ids:UOp, grads:UOp,
                    beta2_hist:UOp, hparams:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"ngram_adam_bf16_{max_n}_{D}", _ngram_sparse_adam_code(D), arch,
                          (shard, exp_avg_sq, last_event, local_ids, grads, beta2_hist, hparams), (max_n,), (n_thr,))

def _row_gather_pack_i8_code(D: int) -> str:
  # Gather INT8 row + fp32 scale into packed (D+16)-byte P2P buffer (2x less P2P traffic than BF16!)
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
#define RP_D {D}
#define RP_STRIDE {D + 16}
#define RP_D8 {D // 8}
#define RP_THR {n_thr}
#define RP_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void row_gather_pack_i8(signed char *out, const signed char *table, const float *row_scales, const int *ids, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int n = meta[0];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int r = ids[i];
  const uint2_v *src = (const uint2_v *)table + (long)r * RP_D8;
  signed char *dst_row = out + (long)i * RP_STRIDE;
  uint2_v *dst = (uint2_v *)dst_row;
  #pragma unroll
  for (int j = 0; j < RP_V8; j++) dst[j * RP_THR + tid] = src[j * RP_THR + tid];
  if (tid == 0) *(float *)(dst_row + RP_D) = row_scales[r];
}}
"""

def _copy_cache_unpack_i8_code(D: int) -> str:
  # Unpack (D+16)-byte INT8+scale P2P buffer directly into BF16 cache[start..start+n-1]
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define CU_D {D}
#define CU_STRIDE {D + 16}
#define CU_D8 {D // 8}
#define CU_THR {n_thr}
#define CU_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void copy_cache_unpack_i8(short *cache, const signed char *src, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int start = meta[0];
  int n = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  const signed char *src_row = src + (long)i * CU_STRIDE;
  float sc = *(const float *)(src_row + CU_D);
  const uint2_v *sq = (const uint2_v *)src_row;
  int4_t *dp = (int4_t *)cache + (long)(start + i) * CU_D8;
  #pragma unroll
  for (int j = 0; j < CU_V8; j++) {{
    uint2_v vq = sq[j * CU_THR + tid];
    const signed char *qc = (const signed char *)&vq;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int k = 0; k < 8; k++) so[k] = f32_to_bf16((float)qc[k] * sc);
    dp[j * CU_THR + tid] = vo;
  }}
}}
"""

def _slice_quant_i8_zero_code(D: int) -> str:
  # Slice BF16 grad[start..start+n-1], zero in-place, quantize per-row to packed (D+16)-byte INT8+scale!
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_warps = n_thr // 32
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define SQ_D {D}
#define SQ_STRIDE {D + 16}
#define SQ_D8 {D // 8}
#define SQ_THR {n_thr}
#define SQ_WARPS {n_warps}
#define SQ_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void slice_quant_i8_zero(signed char *dst, short *src, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int start = meta[0];
  int n = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31;
  int warp = tid >> 5;
  int4_t *sp = (int4_t *)src + (long)(start + i) * SQ_D8;
  const int4_t z4 = (int4_t){{0, 0, 0, 0}};
  float gv[SQ_V8][8];
  float amax = 0.0f;
  #pragma unroll
  for (int j = 0; j < SQ_V8; j++) {{
    int4_t vg = sp[j * SQ_THR + tid];
    sp[j * SQ_THR + tid] = z4;
    const short *sg = (const short *)&vg;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float g = bf16_to_f32(sg[k]);
      gv[j][k] = g;
      float ag = (g < 0.0f) ? -g : g;
      if (ag > amax) amax = ag;
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src_l = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src_l, __builtin_bit_cast(int, amax)));
    if (o > amax) amax = o;
  }}
  __attribute__((shared, aligned(16))) float s_m[SQ_WARPS];
  __attribute__((shared, aligned(16))) float s_inv;
  if (lane == 0) s_m[warp] = amax;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  signed char *dst_row = dst + (long)i * SQ_STRIDE;
  if (tid == 0) {{
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < SQ_WARPS; w++) if (s_m[w] > m) m = s_m[w];
    *(float *)(dst_row + SQ_D) = m * (1.0f / 127.0f);
    s_inv = (m > 1e-12f) ? (127.0f / m) : 0.0f;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_sc = s_inv;
  uint2_v *dp = (uint2_v *)dst_row;
  #pragma unroll
  for (int j = 0; j < SQ_V8; j++) {{
    uint2_v vo; signed char *so = (signed char *)&vo;
    #pragma unroll
    for (int k = 0; k < 8; k++) {{
      float qf = gv[j][k] * inv_sc;
      int qi = (int)(qf + (qf >= 0.0f ? 0.5f : -0.5f));
      if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
      so[k] = (signed char)qi;
    }}
    dp[j * SQ_THR + tid] = vo;
  }}
}}
"""

def _row_scatter_add_unpack_i8_code(D: int) -> str:
  # Unpack (D+16)-byte INT8+scale P2P grad row and accumulate into BF16 owner_grad_buf[dst_ids[i]]
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define SU_D {D}
#define SU_STRIDE {D + 16}
#define SU_D8 {D // 8}
#define SU_THR {n_thr}
#define SU_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void row_scatter_add_unpack_i8(short *dst, const signed char *src, const int *dst_ids, const int *n_rows_ptr) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int n = n_rows_ptr[0];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int r = dst_ids[i];
  const signed char *src_row = src + (long)i * SU_STRIDE;
  float sc = *(const float *)(src_row + SU_D);
  const uint2_v *sq = (const uint2_v *)src_row;
  int4_t *dp = (int4_t *)dst + (long)r * SU_D8;
  #pragma unroll
  for (int j = 0; j < SU_V8; j++) {{
    uint2_v vq = sq[j * SU_THR + tid];
    int4_t vd = dp[j * SU_THR + tid];
    const signed char *qc = (const signed char *)&vq;
    short *sd = (short *)&vd;
    #pragma unroll
    for (int k = 0; k < 8; k++) sd[k] = f32_to_bf16(bf16_to_f32(sd[k]) + (float)qc[k] * sc);
    dp[j * SU_THR + tid] = vd;
  }}
}}
"""

def _row_scatter_add_direct_zero_code(D: int) -> str:
  # Direct local Round-0 scatter-add + zero: dst[dst_ids[i]] += src[start + i]; src[start + i] = 0
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define SD_D8 {D // 8}
#define SD_THR {n_thr}
#define SD_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void row_scatter_add_direct_zero(short *dst, short *src, const int *dst_ids, const int *meta) {{
  int i = __builtin_amdgcn_workgroup_id_x();
  int start = meta[0];
  int n = meta[1];
  if (i >= n) return;
  int tid = __builtin_amdgcn_workitem_id_x();
  int r = dst_ids[i];
  int4_t *sp = (int4_t *)src + (long)(start + i) * SD_D8;
  int4_t *dp = (int4_t *)dst + (long)r * SD_D8;
  const int4_t z4 = (int4_t){{0, 0, 0, 0}};
  #pragma unroll
  for (int j = 0; j < SD_V8; j++) {{
    int4_t vs = sp[j * SD_THR + tid];
    sp[j * SD_THR + tid] = z4;
    int4_t vd = dp[j * SD_THR + tid];
    const short *ss = (const short *)&vs;
    short *sd = (short *)&vd;
    #pragma unroll
    for (int k = 0; k < 8; k++) sd[k] = f32_to_bf16(bf16_to_f32(sd[k]) + bf16_to_f32(ss[k]));
    dp[j * SD_THR + tid] = vd;
  }}
}}
"""

def _row_gather_pack_i8_prg(out:UOp, table:UOp, row_scales:UOp, ids:UOp, meta:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"row_gather_pack_i8_{max_n}_{D}", _row_gather_pack_i8_code(D), arch,
                          (out, table, row_scales, ids, meta), (max_n,), (n_thr,))

def _copy_cache_unpack_i8_prg(cache:UOp, src:UOp, meta:UOp, arch:str, max_n:int, D:int, p2p:bool=False):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"copy_cache_unpack_i8_{max_n}_{D}", _copy_cache_unpack_i8_code(D), arch,
                          (cache, src, meta), (max_n,), (n_thr,), p2p=p2p)

def _slice_quant_i8_zero_prg(dst:UOp, src:UOp, meta:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"slice_quant_i8z_{max_n}_{D}", _slice_quant_i8_zero_code(D), arch,
                          (dst, src, meta), (max_n,), (n_thr,))

def _row_scatter_add_unpack_i8_prg(dst:UOp, src:UOp, dst_ids:UOp, n_rows:UOp, arch:str, max_n:int, D:int, p2p:bool=False):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"row_scatter_add_unpack_i8_{max_n}_{D}", _row_scatter_add_unpack_i8_code(D), arch,
                          (dst, src, dst_ids, n_rows), (max_n,), (n_thr,), p2p=p2p)

def _row_scatter_add_direct_zero_prg(dst:UOp, src:UOp, dst_ids:UOp, meta:UOp, arch:str, max_n:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"row_scatter_add_dirz_{max_n}_{D}", _row_scatter_add_direct_zero_code(D), arch,
                          (dst, src, dst_ids, meta), (max_n,), (n_thr,))

def _ngram_embed_bwd_lb_code(T: int, D: int, n_wg: int = 512, n_ch: int = 2) -> str:
  # Load-balanced atomic-free vectorized 128-bit BF16 n-gram backward (Pass 1).
  # Every WG processes an exact fixed chunk (ZERO heavy-hitter CU stalls!); interior runs RMW grad_per_slot directly,
  # while at-most-2 boundary-crossing runs per WG spill to tiny (2*n_wg, D) fp32 buffer for 10us Pass 2 merge.
  assert D % 256 == 0
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  tot = n_ch * T
  chunk = (tot + n_wg - 1) // n_wg
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));
#define NGS_T {T}
#define NGS_TOT {tot}
#define NGS_D {D}
#define NGS_D8 {D // 8}
#define NGS_D4 {D // 4}
#define NGS_CHUNK {chunk}
#define NGS_THR {n_thr}
#define NGS_V8 {n_v8}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void ngram_embed_bwd_lb_bf16(short *grad_per_slot, int *bnd_slots, float *bnd_vals,
                             const short *dout, const int *slots,
                             const short *sign_pool, const int *sign_ids, const int *order) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int k_start = wg * NGS_CHUNK;
  int k_end = k_start + NGS_CHUNK;
  if (k_end > NGS_TOT) k_end = NGS_TOT;
  if (tid == 0) {{ bnd_slots[wg * 2] = -1; bnd_slots[wg * 2 + 1] = -1; }}
  if (k_start >= k_end) return;

  int first_sl = slots[order[k_start]];
  int last_sl = slots[order[k_end - 1]];
  int first_shared = (k_start > 0 && slots[order[k_start - 1]] == first_sl) ? 1 : 0;
  int last_shared = (k_end < NGS_TOT && slots[order[k_end]] == last_sl) ? 1 : 0;

  float acc[NGS_V8][8];
  #pragma unroll
  for (int j = 0; j < NGS_V8; j++)
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[j][i] = 0.0f;

  auto flush_bnd = [&](int bi, int sl) {{
    float4_t *bp = (float4_t *)bnd_vals + (long)bi * NGS_D4;
    #pragma unroll
    for (int j = 0; j < NGS_V8; j++) {{
      int idx4 = (j * NGS_THR + tid) * 2;
      bp[idx4]     = (float4_t){{acc[j][0], acc[j][1], acc[j][2], acc[j][3]}};
      bp[idx4 + 1] = (float4_t){{acc[j][4], acc[j][5], acc[j][6], acc[j][7]}};
      #pragma unroll
      for (int i = 0; i < 8; i++) acc[j][i] = 0.0f;
    }}
    if (tid == 0) bnd_slots[bi] = sl;
  }};
  auto flush_direct = [&](int sl) {{
    int4_t *gp = (int4_t *)grad_per_slot + (long)sl * NGS_D8;
    #pragma unroll
    for (int j = 0; j < NGS_V8; j++) {{
      int4_t vg = gp[j * NGS_THR + tid];
      short *sg = (short *)&vg;
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        sg[i] = f32_to_bf16(bf16_to_f32(sg[i]) + acc[j][i]);
        acc[j][i] = 0.0f;
      }}
      gp[j * NGS_THR + tid] = vg;
    }}
  }};

  int cur_slot = first_sl;
  int is_first_run = 1;
  for (int k = k_start; k < k_end; k++) {{
    int idx = order[k];
    int sl = slots[idx];
    if (sl != cur_slot) {{
      if (is_first_run && first_shared) flush_bnd(wg * 2, cur_slot);
      else flush_direct(cur_slot);
      cur_slot = sl;
      is_first_run = 0;
    }}
    int tok = idx % NGS_T;
    int sg_id = sign_ids[idx];
    const int4_t *dp = (const int4_t *)dout + (long)tok * NGS_D8;
    const int4_t *sp = (const int4_t *)sign_pool + (long)sg_id * NGS_D8;
    #pragma unroll
    for (int j = 0; j < NGS_V8; j++) {{
      int4_t vd = dp[j * NGS_THR + tid];
      int4_t vs = sp[j * NGS_THR + tid];
      const short *sd = (const short *)&vd;
      const short *ss = (const short *)&vs;
      #pragma unroll
      for (int i = 0; i < 8; i++) acc[j][i] += bf16_to_f32(sd[i]) * bf16_to_f32(ss[i]);
    }}
  }}
  if ((is_first_run && first_shared) || last_shared) {{
    flush_bnd((is_first_run && first_shared) ? (wg * 2) : (wg * 2 + 1), cur_slot);
  }} else {{
    flush_direct(cur_slot);
  }}
}}
"""

def _ngram_bwd_merge_bnd_code(D: int, n_bnd: int) -> str:
  assert D % 64 == 0
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define NGM_D {D}
#define NGM_N {n_bnd}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(64, 64)))
void ngram_bwd_merge_bnd(short *grad_per_slot, const int *bnd_slots, const float *bnd_vals) {{
  int col = __builtin_amdgcn_workgroup_id_x() * 64 + __builtin_amdgcn_workitem_id_x();
  int cur_sl = -1;
  float acc = 0.0f;
  for (int e = 0; e < NGM_N; e++) {{
    int sl = bnd_slots[e];
    if (sl < 0) continue;
    if (sl != cur_sl) {{
      if (cur_sl >= 0) {{
        short *p = grad_per_slot + (long)cur_sl * NGM_D + col;
        *p = f32_to_bf16(bf16_to_f32(*p) + acc);
      }}
      cur_sl = sl;
      acc = 0.0f;
    }}
    acc += bnd_vals[(long)e * NGM_D + col];
  }}
  if (cur_sl >= 0) {{
    short *p = grad_per_slot + (long)cur_sl * NGM_D + col;
    *p = f32_to_bf16(bf16_to_f32(*p) + acc);
  }}
}}
"""

def _ngram_bwd_lb_prg(grad_slot:UOp, bnd_slots:UOp, bnd_vals:UOp, dout:UOp, slots:UOp, sign_pool:UOp, sign_ids:UOp, order:UOp,
                      arch:str, T:int, D:int, n_wg:int, n_ch:int = 2):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"ngram_bwdlb_{T}_{D}_{n_wg}_{n_ch}", _ngram_embed_bwd_lb_code(T, D, n_wg, n_ch), arch,
                          (grad_slot, bnd_slots, bnd_vals, dout, slots, sign_pool, sign_ids, order), (n_wg,), (n_thr,))

def _ngram_bwd_merge_prg(grad_slot:UOp, bnd_slots:UOp, bnd_vals:UOp, arch:str, D:int, n_bnd:int):
  return _compile_hip_uop(f"ngram_bwdm_{D}_{n_bnd}", _ngram_bwd_merge_bnd_code(D, n_bnd), arch,
                          (grad_slot, bnd_slots, bnd_vals), (D // 64,), (64,))

def ngram_embed_lookup_v2(cache: Tensor, slots: Tensor, sign_pool: Tensor, sign_ids: Tensor,
                          grad_per_slot: Tensor | None = None, sink: Tensor | None = None,
                          order: Tensor | None = None, n_ch: int = 2) -> Tensor:
  """Lookup n_ch (2=bigram+trigram, 3=+skip-bigram) rows from per-GPU cache with +-1 sign pool.
  If grad_per_slot & sink (dummy 1-elem param on same device) are provided, backward atomically
  accumulates signed gradients directly into grad_per_slot (fp32) and triggers via sink.grad!
  """
  is_multi = isinstance(slots.device, tuple)
  D = cache.shape[-1]
  T_local = slots.shape[-1] // n_ch
  out_shape = (slots.shape[0], T_local, D) if is_multi else (T_local, D)
  single_dev = slots.device[0] if is_multi else slots.device
  arch = Device[single_dev].renderer.target.arch
  out = _sharded_empty(out_shape, cache, dtype=dtypes.bfloat16)

  if grad_per_slot is None or sink is None:
    return Tensor.custom_kernel(out, cache.contiguous(), slots.contiguous(), sign_pool.contiguous(), sign_ids.contiguous(),
      fxn=functools.partial(_ngram_fwd_prg, arch=arch, T=T_local, D=D, n_ch=n_ch))[0]

  use_sorted = (order is not None and D % 256 == 0)
  def grad_fxn(dou: UOp, ker: UOp):
    dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    slots_t = Tensor(ker.src[3], device=ker.src[3].device)
    sp_t = Tensor(ker.src[4], device=ker.src[4].device)
    sids_t = Tensor(ker.src[5], device=ker.src[5].device)
    if use_sorted:
      ord_t = Tensor(ker.src[7], device=ker.src[7].device)
      n_wg = 512 if T_local >= 16384 else 256
      ndev = len(dout.device) if isinstance(dout.device, tuple) else 1
      bs_sh = (ndev, 2 * n_wg) if is_multi else (2 * n_wg,)
      bv_sh = (ndev, 2 * n_wg, D) if is_multi else (2 * n_wg, D)
      bnd_slots = _sharded_empty(bs_sh, dout, dtype=dtypes.int32)
      bnd_vals = _sharded_empty(bv_sh, dout, dtype=dtypes.float32)
      g1, bs1, bv1 = Tensor.custom_kernel(grad_per_slot, bnd_slots, bnd_vals, dout, slots_t, sp_t, sids_t, ord_t,
        fxn=functools.partial(_ngram_bwd_lb_prg, arch=arch, T=T_local, D=D, n_wg=n_wg, n_ch=n_ch))[:3]
      g_upd = Tensor.custom_kernel(g1, bs1, bv1,
        fxn=functools.partial(_ngram_bwd_merge_prg, arch=arch, D=D, n_bnd=2 * n_wg))[0]
    else:
      g_upd = Tensor.custom_kernel(grad_per_slot, dout, slots_t, sp_t, sids_t,
        fxn=functools.partial(_ngram_bwd_prg, arch=arch, T=T_local, D=D, n_ch=n_ch))[0]
    if isinstance(sink.device, tuple) and sink.uop.axis is not None:
      s_grad = (g_upd.reshape(len(sink.device), -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
    else:
      s_grad = (g_upd.flatten()[:1] * 0.0).reshape(sink.shape).cast(sink.dtype)
    if use_sorted:
      return None, None, None, None, None, s_grad.uop, None
    return None, None, None, None, None, s_grad.uop

  if use_sorted:
    assert order is not None
    return Tensor.custom_kernel(out, cache.contiguous(), slots.contiguous(), sign_pool.contiguous(), sign_ids.contiguous(), sink, order.contiguous(),
      fxn=functools.partial(_ngram_fwd_prg_sink_ord, arch=arch, T=T_local, D=D, n_ch=n_ch), grad_fxn=grad_fxn)[0]
  return Tensor.custom_kernel(out, cache.contiguous(), slots.contiguous(), sign_pool.contiguous(), sign_ids.contiguous(), sink,
    fxn=functools.partial(_ngram_fwd_prg_sink, arch=arch, T=T_local, D=D, n_ch=n_ch), grad_fxn=grad_fxn)[0]

def _ngram_fwd_prg_sink_ord(out:UOp, cache:UOp, slots:UOp, sign_pool:UOp, sign_ids:UOp, _sink:UOp, _ord:UOp, arch:str, T:int, D:int, n_ch:int = 2):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"ngram_fwdv_{T}_{D}_{n_ch}", _ngram_embed_fwd_code(T, D, n_ch), arch,
                          (out, cache, slots, sign_pool, sign_ids), (T,), (n_thr,))

def _ngram_fwd_prg_sink(out:UOp, cache:UOp, slots:UOp, sign_pool:UOp, sign_ids:UOp, _sink:UOp, arch:str, T:int, D:int, n_ch:int = 2):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"ngram_fwdv_{T}_{D}_{n_ch}", _ngram_embed_fwd_code(T, D, n_ch), arch,
                          (out, cache, slots, sign_pool, sign_ids), (T,), (n_thr,))

# =============================================================================
# 4. Fast O(T) Embedding & Unique-Row Gather Kernels (avoiding O(V*T) backward!)
# =============================================================================

def _fast_emb_fwd_code(T: int, D: int, dyn_p: bool = False) -> str:
  assert D % 8 == 0
  n_thr = min(256, D // 8)
  cm_arg = ", const float *cmeta" if dyn_p else ""
  cm_chk = "\n  if (row >= (int)cmeta[2]) return;" if dyn_p else ""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define FE_T {T}
#define FE_D8 {D // 8}
#define FE_THR {n_thr}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_emb_fwd(short *out, const short *weight, const int *ids{cm_arg}) {{
  int row = __builtin_amdgcn_workgroup_id_x();{cm_chk}
  int tid = __builtin_amdgcn_workitem_id_x();
  int idx = ids[row];
  const int4_t *src = (const int4_t *)weight + (long)idx * FE_D8;
  int4_t *dst = (int4_t *)out + (long)row * FE_D8;
  for (int d8 = tid; d8 < FE_D8; d8 += FE_THR) dst[d8] = src[d8];
}}
"""

def _fast_emb_bwd_code(T: int, D: int) -> str:
  return _FA_COMMON_HEADER + f"""
#define FE_T {T}
#define FE_D {D}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_emb_bwd(float *dw_f32, const short *dout, const int *ids) {{
  int row = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int idx = ids[row];
  const short *src = dout + (long)row * FE_D;
  float *dst = dw_f32 + (long)idx * FE_D;
  for (int d = tid; d < FE_D; d += 256) {{
    __atomic_fetch_add(&dst[d], bf16_to_f32(src[d]), __ATOMIC_RELAXED);
  }}
}}
"""

def _fast_unique_scatter_code(P: int, D: int) -> str:
  # Unique row indices (e.g. sampled softmax candidates): ZERO atomics!
  return _FA_COMMON_HEADER + f"""
#define FU_P {P}
#define FU_D {D}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_unique_scatter(short *dw, const short *dout, const int *ids) {{
  int row = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int idx = ids[row];
  const short *src = dout + (long)row * FU_D;
  short *dst = dw + (long)idx * FU_D;
  for (int d = tid; d < FU_D; d += 256) dst[d] = src[d];
}}
"""

def _fast_emb_fwd_prg(out:UOp, weight:UOp, ids:UOp, arch:str, T:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"fast_emb_fwdv_{T}_{D}", _fast_emb_fwd_code(T, D), arch,
                          (out, weight, ids), (T,), (n_thr,))

def _fast_emb_bwd_prg(dw:UOp, dout:UOp, ids:UOp, arch:str, T:int, D:int):
  return _compile_hip_uop(f"fast_emb_bwd_{T}_{D}", _fast_emb_bwd_code(T, D), arch,
                          (dw, dout, ids), (T,), (256,))

def _fast_unique_scatter_prg(dw:UOp, dout:UOp, ids:UOp, arch:str, P:int, D:int):
  return _compile_hip_uop(f"fast_unique_scatter_{P}_{D}", _fast_unique_scatter_code(P, D), arch,
                          (dw, dout, ids), (P,), (256,))

def _fast_emb_bwd_sorted_code(T: int, D: int) -> str:
  # Load-balanced 128-bit vectorized sorted scatter-add:
  # Each WG owns EXACTLY [wg*FE_CHUNK, (wg+1)*FE_CHUNK) -> ZERO Zipf tail latency on frequent tokens!
  # Interior runs (97%+) use ZERO atomics (128-bit float4_t RMW); at most 2 boundary runs/WG use relaxed atomicAdd!
  assert T % 256 == 0 and D % 256 == 0
  n_wg = 256
  chunk = T // n_wg
  n_thr = min(256, D // 8)
  n_v8 = (D // 8) // n_thr
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
typedef float float4_t __attribute__((ext_vector_type(4)));
#define FE_T {T}
#define FE_D {D}
#define FE_D8 {D // 8}
#define FE_D4 {D // 4}
#define FE_CHUNK {chunk}
#define FE_THR {n_thr}
#define FE_V8 {n_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_emb_bwd_sorted(float *dw_f32, const short *dout, const int *ids, const int *order) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int k_start = wg * FE_CHUNK;
  int k_end = k_start + FE_CHUNK;

  int pos0 = order[k_start];
  int first_id = ids[pos0];
  int last_id = ids[order[k_end - 1]];
  bool first_shared = (k_start > 0) && (ids[order[k_start - 1]] == first_id);
  bool last_shared = (k_end < FE_T) && (ids[order[k_end]] == last_id);

  int cur_id = first_id;
  bool cur_shared = first_shared;
  float acc[FE_V8][8];
  const int4_t *s0 = (const int4_t *)dout + (long)pos0 * FE_D8;
  #pragma unroll
  for (int j = 0; j < FE_V8; j++) {{
    int4_t v = s0[j * FE_THR + tid];
    const short *sv = (const short *)&v;
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[j][i] = bf16_to_f32(sv[i]);
  }}

  auto flush_run = [&](int rid, bool use_atomic) {{
    if (use_atomic) {{
      float *dst = dw_f32 + (long)rid * FE_D;
      #pragma unroll
      for (int j = 0; j < FE_V8; j++) {{
        int base = (j * FE_THR + tid) * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) __atomic_fetch_add(&dst[base + i], acc[j][i], __ATOMIC_RELAXED);
      }}
    }} else {{
      float4_t *dst4 = (float4_t *)dw_f32 + (long)rid * FE_D4;
      #pragma unroll
      for (int j = 0; j < FE_V8; j++) {{
        int idx4 = (j * FE_THR + tid) * 2;
        float4_t d0 = dst4[idx4];
        float4_t d1 = dst4[idx4 + 1];
        d0[0] += acc[j][0]; d0[1] += acc[j][1]; d0[2] += acc[j][2]; d0[3] += acc[j][3];
        d1[0] += acc[j][4]; d1[1] += acc[j][5]; d1[2] += acc[j][6]; d1[3] += acc[j][7];
        dst4[idx4] = d0;
        dst4[idx4 + 1] = d1;
      }}
    }}
  }};

  for (int k = k_start + 1; k < k_end; k++) {{
    int pos = order[k];
    int id = ids[pos];
    const int4_t *sp = (const int4_t *)dout + (long)pos * FE_D8;
    if (id == cur_id) {{
      #pragma unroll
      for (int j = 0; j < FE_V8; j++) {{
        int4_t v = sp[j * FE_THR + tid];
        const short *sv = (const short *)&v;
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[j][i] += bf16_to_f32(sv[i]);
      }}
    }} else {{
      flush_run(cur_id, cur_shared);
      cur_id = id;
      cur_shared = false;
      #pragma unroll
      for (int j = 0; j < FE_V8; j++) {{
        int4_t v = sp[j * FE_THR + tid];
        const short *sv = (const short *)&v;
        #pragma unroll
        for (int i = 0; i < 8; i++) acc[j][i] = bf16_to_f32(sv[i]);
      }}
    }}
  }}
  flush_run(cur_id, cur_shared || last_shared);
}}
"""

def _fast_emb_bwd_sorted_c3_code(T: int, D: int, n_wg: int = 512) -> str:
  # CDNA3 native 1-wave64 (64 threads) load-balanced sorted scatter-add with 512 WGs!
  assert T % n_wg == 0 and D % 256 == 0
  chunk = T // n_wg
  n_v4 = (D // 4) // 64
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
typedef int int2_t __attribute__((ext_vector_type(2)));
typedef float float4_t __attribute__((ext_vector_type(4)));
#define FE_T {T}
#define FE_D {D}
#define FE_D4 {D // 4}
#define FE_CHUNK {chunk}
#define FE_V4 {n_v4}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(64, 64)))
void fast_emb_bwd_sorted_c3(float *dw_f32, const short *dout, const int *ids, const int *order) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int k_start = wg * FE_CHUNK;
  int k_end = k_start + FE_CHUNK;

  int pos0 = order[k_start];
  int first_id = ids[pos0];
  int last_id = ids[order[k_end - 1]];
  bool first_shared = (k_start > 0) && (ids[order[k_start - 1]] == first_id);
  bool last_shared = (k_end < FE_T) && (ids[order[k_end]] == last_id);

  int cur_id = first_id;
  bool cur_shared = first_shared;
  float acc[FE_V4][4];
  const int2_t *s0 = (const int2_t *)dout + (long)pos0 * FE_D4;
  #pragma unroll
  for (int j = 0; j < FE_V4; j++) {{
    int2_t v = s0[j * 64 + tid];
    const short *sv = (const short *)&v;
    #pragma unroll
    for (int i = 0; i < 4; i++) acc[j][i] = bf16_to_f32(sv[i]);
  }}

  auto flush_run = [&](int rid, bool use_atomic) {{
    if (use_atomic) {{
      float *dst = dw_f32 + (long)rid * FE_D;
      #pragma unroll
      for (int j = 0; j < FE_V4; j++) {{
        int base = (j * 64 + tid) * 4;
        #pragma unroll
        for (int i = 0; i < 4; i++) __atomic_fetch_add(&dst[base + i], acc[j][i], __ATOMIC_RELAXED);
      }}
    }} else {{
      float4_t *dst4 = (float4_t *)dw_f32 + (long)rid * FE_D4;
      #pragma unroll
      for (int j = 0; j < FE_V4; j++) {{
        int idx4 = j * 64 + tid;
        float4_t d0 = dst4[idx4];
        d0[0] += acc[j][0]; d0[1] += acc[j][1]; d0[2] += acc[j][2]; d0[3] += acc[j][3];
        dst4[idx4] = d0;
      }}
    }}
  }};

  for (int k = k_start + 1; k < k_end; k++) {{
    int pos = order[k];
    int id = ids[pos];
    const int2_t *sp = (const int2_t *)dout + (long)pos * FE_D4;
    if (id == cur_id) {{
      #pragma unroll
      for (int j = 0; j < FE_V4; j++) {{
        int2_t v = sp[j * 64 + tid];
        const short *sv = (const short *)&v;
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[j][i] += bf16_to_f32(sv[i]);
      }}
    }} else {{
      flush_run(cur_id, cur_shared);
      cur_id = id;
      cur_shared = false;
      #pragma unroll
      for (int j = 0; j < FE_V4; j++) {{
        int2_t v = sp[j * 64 + tid];
        const short *sv = (const short *)&v;
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[j][i] = bf16_to_f32(sv[i]);
      }}
    }}
  }}
  flush_run(cur_id, cur_shared || last_shared);
}}
"""

def _fast_emb_bwd_sorted_prg(dw:UOp, dout:UOp, ids:UOp, order:UOp, arch:str, T:int, D:int):
  if _is_cdna3(arch) and D % 256 == 0:
    n_wg = 1024 if (T >= 16384 and T % 1024 == 0) else (512 if T % 512 == 0 else 256)
    if T % n_wg == 0:
      return _compile_hip_uop(f"fast_emb_bwds_c3_{T}_{D}_{n_wg}", _fast_emb_bwd_sorted_c3_code(T, D, n_wg), arch,
                              (dw, dout, ids, order), (n_wg,), (64,))
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"fast_emb_bwds_lb_{T}_{D}", _fast_emb_bwd_sorted_code(T, D), arch,
                          (dw, dout, ids, order), (256,), (n_thr,))

def _fast_emb_fwd_sink_ord_prg(out:UOp, weight:UOp, ids:UOp, _order:UOp, _sink:UOp, arch:str, T:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"fast_emb_fwdv_{T}_{D}", _fast_emb_fwd_code(T, D), arch,
                          (out, weight, ids), (T,), (n_thr,))

def fast_embedding(weight: Tensor, ids: Tensor, grad_acc: Tensor | None = None, sink: Tensor | None = None,
                   order: Tensor | None = None) -> Tensor:
  """O(T) embedding lookup + low-contention fp32 scatter-add backward.
  If grad_acc ((ndev, V, D) fp32 sharded axis 0) and sink ((ndev, 1) fp32 param) are provided,
  backward accumulates directly into local grad_acc with ZERO allreduce during fwd+bwd!
  If order ((ndev, T) int32 argsort(ids)) is provided, uses register-coalescing sorted scatter (64x fewer atomics!).
  """
  V, D = weight.shape
  is_multi = isinstance(ids.device, tuple)
  ndev = len(ids.device) if is_multi else 1
  if is_multi and ids.uop.axis == 0:
    T_local = ids.shape[1]
    out_shape = (ids.shape[0], T_local, D)
  else:
    T_local = ids.numel()
    out_shape = (*ids.shape, D)
  single_dev = ids.device[0] if is_multi else ids.device
  arch = Device[single_dev].renderer.target.arch

  out = _sharded_empty(out_shape, ids, dtype=dtypes.bfloat16)

  if grad_acc is not None and sink is not None:
    if order is not None and T_local % 256 == 0 and D % 256 == 0:
      def grad_fxn_acc_ord(dou: UOp, ker: UOp):
        dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
        ids_t = Tensor(ker.src[3], device=ker.src[3].device)
        ord_t = Tensor(ker.src[4], device=ker.src[4].device)
        g_upd = Tensor.custom_kernel(grad_acc, dout, ids_t, ord_t,
          fxn=functools.partial(_fast_emb_bwd_sorted_prg, arch=arch, T=T_local, D=D))[0]
        if is_multi and sink.uop.axis is not None:
          s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
        else:
          s_grad = (g_upd.flatten()[:1] * 0.0).reshape(sink.shape).cast(sink.dtype)
        return None, None, None, None, s_grad.uop

      return Tensor.custom_kernel(out, weight.contiguous(), ids.contiguous(), order.contiguous(), sink,
        fxn=functools.partial(_fast_emb_fwd_sink_ord_prg, arch=arch, T=T_local, D=D), grad_fxn=grad_fxn_acc_ord)[0]

    def grad_fxn_acc(dou: UOp, ker: UOp):
      dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      ids_t = Tensor(ker.src[3], device=ker.src[3].device)
      g_upd = Tensor.custom_kernel(grad_acc, dout, ids_t,
        fxn=functools.partial(_fast_emb_bwd_prg, arch=arch, T=T_local, D=D))[0]
      if is_multi and sink.uop.axis is not None:
        s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
      else:
        s_grad = (g_upd.flatten()[:1] * 0.0).reshape(sink.shape).cast(sink.dtype)
      return None, None, None, s_grad.uop

    return Tensor.custom_kernel(out, weight.contiguous(), ids.contiguous(), sink,
      fxn=functools.partial(_fast_emb_fwd_sink_prg, arch=arch, T=T_local, D=D), grad_fxn=grad_fxn_acc)[0]

  def grad_fxn(dou: UOp, ker: UOp):
    dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    ids_t = Tensor(ker.src[3], device=ker.src[3].device)
    if is_multi and ids_t.uop.axis == 0:
      dw_local = _sharded_zeros((ndev, V, D), ids_t, dtype=dtypes.float32)
      dw_local = Tensor.custom_kernel(dw_local, dout, ids_t,
        fxn=functools.partial(_fast_emb_bwd_prg, arch=arch, T=T_local, D=D))[0]
      dw = dw_local.cast(dtypes.bfloat16).contiguous().sum(axis=0)
    else:
      dw_f32 = Tensor.zeros(V, D, dtype=dtypes.float32, device=weight.device)
      dw_f32 = Tensor.custom_kernel(dw_f32, dout, ids_t,
        fxn=functools.partial(_fast_emb_bwd_prg, arch=arch, T=T_local, D=D))[0]
      dw = dw_f32.cast(dtypes.bfloat16)
    return None, dw.uop, None

  return Tensor.custom_kernel(out, weight.contiguous(), ids.contiguous(),
    fxn=functools.partial(_fast_emb_fwd_prg, arch=arch, T=T_local, D=D), grad_fxn=grad_fxn)[0]

def _fast_emb_fwd_sink_prg(out:UOp, weight:UOp, ids:UOp, _sink:UOp, arch:str, T:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"fast_emb_fwdv_{T}_{D}", _fast_emb_fwd_code(T, D), arch,
                          (out, weight, ids), (T,), (n_thr,))

def _fast_emb_fwd_sink_dynp_prg(out:UOp, weight:UOp, ids:UOp, cmeta:UOp, _sink:UOp, arch:str, T:int, D:int):
  n_thr = min(256, D // 8)
  return _compile_hip_uop(f"fast_emb_fwdvd_{T}_{D}", _fast_emb_fwd_code(T, D, dyn_p=True), arch,
                          (out, weight, ids, cmeta), (T,), (n_thr,))

def fast_gather_unique(weight: Tensor, ids: Tensor) -> Tensor:
  """O(P) gather of STRICTLY UNIQUE row ids (e.g. sampled softmax candidates) + zero-atomic scatter backward!
  weight: (V, D) bf16 (replicated on gpus)
  ids: (P,) int32 (replicated on gpus)
  Returns: (P, D) bf16 (replicated on gpus)
  """
  V, D = weight.shape
  P = ids.shape[0]
  single_dev = weight.device[0] if isinstance(weight.device, tuple) else weight.device
  arch = Device[single_dev].renderer.target.arch
  out = Tensor.empty(P, D, dtype=dtypes.bfloat16, device=weight.device)

  def grad_fxn(dou: UOp, ker: UOp):
    dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    ids_t = Tensor(ker.src[3], device=ker.src[3].device)
    dw = Tensor.zeros(V, D, dtype=dtypes.bfloat16, device=weight.device)
    dw = Tensor.custom_kernel(dw, dout, ids_t,
      fxn=functools.partial(_fast_unique_scatter_prg, arch=arch, P=P, D=D))[0]
    return None, dw.uop, None

  return Tensor.custom_kernel(out, weight.contiguous(), ids.contiguous(),
    fxn=functools.partial(_fast_emb_fwd_prg, arch=arch, T=P, D=D), grad_fxn=grad_fxn)[0]


# =============================================================================
# 5. High-Throughput RDNA3 WMMA BF16 Linear GEMM (82 TFLOPS fwd, 62 TFLOPS dx, 45 TFLOPS dW)
# =============================================================================
# Replaces default ~30 TFLOPS matmuls for all large linear projections (M, N, K multiples of 128).

def _gemm_nt_code(M: int, N: int, K: int, rdna4: bool = False, fuse_resid: bool = False) -> str:
  # C[M, N] = A[M, K] @ B[N, K]^T  (BM=128, BN=128, BK=32, 8 wave32s, 20.48 KB LDS -> 3 WGs/CU + 128-bit coalesced epilogue)
  if rdna4:
    extra_args = ", const short *X_res, const float *a_ptr, const float *c_ptr" if fuse_resid else ""
    ep_setup = "float va = a_ptr[0], vc = c_ptr[0];" if fuse_resid else ""
    ep_body = """
      int4_t vrx = *((const int4_t *)(X_res + (long)gr * GM_N + gc));
      const short *srx = (const short *)&vrx;
      int4_t vo; short *so = (short *)&vo;
      #pragma unroll
      for (int q = 0; q < 8; q++) so[q] = f32_to_bf16(va * bf16_to_f32(srx[q]) + vc * cf[q]);
      *((int4_t *)(C + (long)gr * GM_N + gc)) = vo;""" if fuse_resid else """
      int4_t vo; short *so = (short *)&vo;
      #pragma unroll
      for (int q = 0; q < 8; q++) so[q] = f32_to_bf16(cf[q]);
      *((int4_t *)(C + (long)gr * GM_N + gc)) = vo;"""
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_nt_bf16(short *C, const short *A, const short *B{extra_args}) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int nx = GM_N / 128;
  int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int grp = 8;
  int grp_sz = grp * nx;
  int g_id = lin / grp_sz;
  int rem = lin - g_id * grp_sz;
  int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
  int by = g_id * grp + (rem % g_rows);
  int bx = rem / g_rows;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) union {{
    struct {{ short a[128][40]; short b[128][40]; }} ab;
    float cf[32][132];
  }} smem;

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int r0 = tid >> 2;
  int c0 = (tid & 3) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&smem.ab.a[r0][c0])      = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&smem.ab.a[r0 + 64][c0]) = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + k0 + c0));
    *((int4_t *)&smem.ab.b[r0][c0])      = *((const int4_t *)(B + (long)(n_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&smem.ab.b[r0 + 64][c0]) = *((const int4_t *)(B + (long)(n_base + r0 + 64) * GM_K + k0 + c0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      auto ld8 = [](const short *p) -> bf16_8 {{
        int2_t v0 = *((const int2_t *)p);
        int2_t v1 = *((const int2_t *)(p + 8));
        const short *p0 = (const short *)&v0;
        const short *p1 = (const short *)&v1;
        return (bf16_8){{p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]}};
      }};
      bf16_8 a0 = ld8(&smem.ab.a[wm * 32 + lane16][ks + half * 4]);
      bf16_8 a1 = ld8(&smem.ab.a[wm * 32 + 16 + lane16][ks + half * 4]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj = ld8(&smem.ab.b[wn * 64 + j * 16 + lane16][ks + half * 4]);
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  {ep_setup}
  int er = tid >> 4;
  int ec = (tid & 15) * 8;
  #pragma unroll
  for (int qm = 0; qm < 4; qm++) {{
    if (wm == qm) {{
      #pragma unroll
      for (int i = 0; i < 2; i++) {{
        #pragma unroll
        for (int j = 0; j < 4; j++) {{
          int col = wn * 64 + j * 16 + lane16;
          #pragma unroll
          for (int k = 0; k < 8; k++) smem.cf[i * 16 + half * 8 + k][col] = acc[i][j][k];
        }}
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int s = 0; s < 2; s++) {{
      int rl = er + s * 16;
      int gr = m_base + qm * 32 + rl;
      int gc = n_base + ec;
      const float *cf = &smem.cf[rl][ec];{ep_body}
    }}
    if (qm < 3) {{
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
      __builtin_amdgcn_s_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }}
  }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_nt_bf16(short *C, const short *A, const short *B) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int nx = GM_N / 128;
  int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int grp = 8;
  int grp_sz = grp * nx;
  int g_id = lin / grp_sz;
  int rem = lin - g_id * grp_sz;
  int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
  int by = g_id * grp + (rem % g_rows);
  int bx = rem / g_rows;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[128][40];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int r0 = tid >> 2;
  int c0 = (tid & 3) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[r0][c0])      = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&s_a[r0 + 64][c0]) = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + k0 + c0));
    *((int4_t *)&s_b[r0][c0])      = *((const int4_t *)(B + (long)(n_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&s_b[r0 + 64][c0]) = *((const int4_t *)(B + (long)(n_base + r0 + 64) * GM_K + k0 + c0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0 = *((const bf16_16 *)&s_a[wm * 32 + lane16][ks]);
      bf16_16 a1 = *((const bf16_16 *)&s_a[wm * 32 + 16 + lane16][ks]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj = *((const bf16_16 *)&s_b[wn * 64 + j * 16 + lane16][ks]);
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);
      }}
    }}
  }}
}}
"""

def _gemm_nn_code(M: int, N: int, K: int, rdna4: bool = False, add_c: bool = False) -> str:
  c_store = ("long idx = (long)c_row * GM_N + c_col; C[idx] = f32_to_bf16(bf16_to_f32(C[idx]) + acc[i][j][k]);"
             if add_c else "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);")
  # C[M, N] = A[M, K] @ B[K, N]
  if rdna4:
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_nn_bf16(short *C, const short *A, const short *B) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int nx = GM_N / 128;
  int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int grp = 8;
  int grp_sz = grp * nx;
  int g_id = lin / grp_sz;
  int rem = lin - g_id * grp_sz;
  int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
  int by = g_id * grp + (rem % g_rows);
  int bx = rem / g_rows;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int a_r0 = tid >> 2;
  int a_c0 = (tid & 3) * 8;
  int b_k0 = tid >> 4;
  int b_n0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[a_r0][a_c0])      = *((const int4_t *)(A + (long)(m_base + a_r0) * GM_K + k0 + a_c0));
    *((int4_t *)&s_a[a_r0 + 64][a_c0]) = *((const int4_t *)(A + (long)(m_base + a_r0 + 64) * GM_K + k0 + a_c0));
    *((int4_t *)&s_b[b_k0][b_n0])      = *((const int4_t *)(B + (long)(k0 + b_k0) * GM_N + n_base + b_n0));
    *((int4_t *)&s_b[b_k0 + 16][b_n0]) = *((const int4_t *)(B + (long)(k0 + b_k0 + 16) * GM_N + n_base + b_n0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      auto ld8 = [](const short *p) -> bf16_8 {{
        int2_t v0 = *((const int2_t *)p);
        int2_t v1 = *((const int2_t *)(p + 8));
        const short *p0 = (const short *)&v0;
        const short *p1 = (const short *)&v1;
        return (bf16_8){{p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]}};
      }};
      bf16_8 a0 = ld8(&s_a[wm * 32 + lane16][ks + half * 4]);
      bf16_8 a1 = ld8(&s_a[wm * 32 + 16 + lane16][ks + half * 4]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj;
        int col = wn * 64 + j * 16 + lane16;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{
          bj[k]     = s_b[ks + half * 4 + k][col];
          bj[4 + k] = s_b[ks + 8 + half * 4 + k][col];
        }}
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {c_store}
      }}
    }}
  }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_nn_bf16(short *C, const short *A, const short *B) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int nx = GM_N / 128;
  int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int grp = 8;
  int grp_sz = grp * nx;
  int g_id = lin / grp_sz;
  int rem = lin - g_id * grp_sz;
  int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
  int by = g_id * grp + (rem % g_rows);
  int bx = rem / g_rows;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int a_r0 = tid >> 2;
  int a_c0 = (tid & 3) * 8;
  int b_k0 = tid >> 4;
  int b_n0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[a_r0][a_c0])      = *((const int4_t *)(A + (long)(m_base + a_r0) * GM_K + k0 + a_c0));
    *((int4_t *)&s_a[a_r0 + 64][a_c0]) = *((const int4_t *)(A + (long)(m_base + a_r0 + 64) * GM_K + k0 + a_c0));
    *((int4_t *)&s_b[b_k0][b_n0])      = *((const int4_t *)(B + (long)(k0 + b_k0) * GM_N + n_base + b_n0));
    *((int4_t *)&s_b[b_k0 + 16][b_n0]) = *((const int4_t *)(B + (long)(k0 + b_k0 + 16) * GM_N + n_base + b_n0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0 = *((const bf16_16 *)&s_a[wm * 32 + lane16][ks]);
      bf16_16 a1 = *((const bf16_16 *)&s_a[wm * 32 + 16 + lane16][ks]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj;
        #pragma unroll
        for (int k = 0; k < 16; k++) bj[k] = s_b[ks + k][wn * 64 + j * 16 + lane16];
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        {c_store}
      }}
    }}
  }}
}}
"""

def _gemm_tn_code(M: int, N: int, K: int, SK: int, rdna4: bool = False) -> str:
  k_per = K // SK
  assert k_per % 32 == 0
  if rdna4:
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}
#define GM_KPER {k_per}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_tn_bf16({"float" if SK > 1 else "short"} *C, const short *A, const short *B) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[32][136];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int k_start = bz * GM_KPER;
  int k_end = k_start + GM_KPER;
  int l_k0 = tid >> 4;
  int l_c0 = (tid & 15) * 8;

  for (int k0 = k_start; k0 < k_end; k0 += 32) {{
    *((int4_t *)&s_a[l_k0][l_c0])      = *((const int4_t *)(A + (long)(k0 + l_k0) * GM_M + m_base + l_c0));
    *((int4_t *)&s_a[l_k0 + 16][l_c0]) = *((const int4_t *)(A + (long)(k0 + l_k0 + 16) * GM_M + m_base + l_c0));
    *((int4_t *)&s_b[l_k0][l_c0])      = *((const int4_t *)(B + (long)(k0 + l_k0) * GM_N + n_base + l_c0));
    *((int4_t *)&s_b[l_k0 + 16][l_c0]) = *((const int4_t *)(B + (long)(k0 + l_k0 + 16) * GM_N + n_base + l_c0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_8 a0, a1;
      int ca0 = wm * 32 + lane16;
      int ca1 = wm * 32 + 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{
        a0[k]     = s_a[ks + half * 4 + k][ca0];
        a0[4 + k] = s_a[ks + 8 + half * 4 + k][ca0];
        a1[k]     = s_a[ks + half * 4 + k][ca1];
        a1[4 + k] = s_a[ks + 8 + half * 4 + k][ca1];
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj;
        int cb = wn * 64 + j * 16 + lane16;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{
          bj[k]     = s_b[ks + half * 4 + k][cb];
          bj[4 + k] = s_b[ks + 8 + half * 4 + k][cb];
        }}
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  long base_out = (long)bz * GM_M * GM_N;
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {"C[base_out + (long)c_row * GM_N + c_col] = acc[i][j][k];" if SK > 1 else "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);"}
      }}
    }}
  }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}
#define GM_KPER {k_per}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_tn_bf16({"float" if SK > 1 else "short"} *C, const short *A, const short *B) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[32][136];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int k_start = bz * GM_KPER;
  int k_end = k_start + GM_KPER;
  int l_k0 = tid >> 4;
  int l_c0 = (tid & 15) * 8;

  for (int k0 = k_start; k0 < k_end; k0 += 32) {{
    *((int4_t *)&s_a[l_k0][l_c0])      = *((const int4_t *)(A + (long)(k0 + l_k0) * GM_M + m_base + l_c0));
    *((int4_t *)&s_a[l_k0 + 16][l_c0]) = *((const int4_t *)(A + (long)(k0 + l_k0 + 16) * GM_M + m_base + l_c0));
    *((int4_t *)&s_b[l_k0][l_c0])      = *((const int4_t *)(B + (long)(k0 + l_k0) * GM_N + n_base + l_c0));
    *((int4_t *)&s_b[l_k0 + 16][l_c0]) = *((const int4_t *)(B + (long)(k0 + l_k0 + 16) * GM_N + n_base + l_c0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0, a1;
      #pragma unroll
      for (int k = 0; k < 16; k++) {{
        a0[k] = s_a[ks + k][wm * 32 + lane16];
        a1[k] = s_a[ks + k][wm * 32 + 16 + lane16];
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj;
        #pragma unroll
        for (int k = 0; k < 16; k++) bj[k] = s_b[ks + k][wn * 64 + j * 16 + lane16];
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  long base_out = (long)bz * GM_M * GM_N;
  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        {"C[base_out + (long)c_row * GM_N + c_col] = acc[i][j][k];" if SK > 1 else "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);"}
      }}
    }}
  }}
}}
"""

def _use_c3_bf16_32(arch: str, M: int, N: int, K: int) -> int:
  if not (_is_cdna3(arch) and os.environ.get("C3_BF16_32", "1") != "0" and M >= 4096 and M % 256 == 0 and K % 32 == 0):
    return 0
  if N % 256 == 0 and N >= 256: return 256
  if N % 128 == 0 and N >= 128: return 128
  return 0

def _gemm_nt_prg(c:UOp, a:UOp, b:UOp, arch:str, M:int, N:int, K:int):
  bn = _use_c3_bf16_32(arch, M, N, K)
  if bn:
    return _compile_hip_uop(f"gemm_nt32_{bn}_{M}_{N}_{K}", cdna3_gemm_nt_bf16_32x32_code(M, N, K, 256, bn), arch,
                            (c, a, b), (N // bn, M // 256), (512,))
  code = cdna3_gemm_nt_bf16_code(M, N, K) if _is_cdna3(arch) else _gemm_nt_code(M, N, K, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"gemm_ntv3_{M}_{N}_{K}", code, arch, (c, a, b), (N // 128, M // 128), (256,))

def _gemm_nt_res_sink_prg(c:UOp, a:UOp, b:UOp, x_res:UOp, ap:UOp, cp:UOp, _sink:UOp, arch:str, M:int, N:int, K:int):
  bn = _use_c3_bf16_32(arch, M, N, K)
  if bn:
    return _compile_hip_uop(f"gemm_nt32_res_{bn}_{M}_{N}_{K}", cdna3_gemm_nt_bf16_32x32_code(M, N, K, 256, bn, fuse_resid=True), arch,
                            (c, a, b, x_res, ap, cp), (N // bn, M // 256), (512,))
  code = cdna3_gemm_nt_bf16_code(M, N, K, fuse_resid=True) if _is_cdna3(arch) else _gemm_nt_code(M, N, K, rdna4=True, fuse_resid=True)
  return _compile_hip_uop(f"gemm_ntv3_res_{M}_{N}_{K}", code, arch,
                          (c, a, b, x_res, ap, cp), (N // 128, M // 128), (256,))

def _gemm_nn_prg(c:UOp, a:UOp, b:UOp, arch:str, M:int, N:int, K:int, add_c:bool = False):
  sfx = "_add" if add_c else ""
  if _is_cdna3(arch) and M % 256 == 0 and N % 128 == 0 and K % 32 == 0:
    return _compile_hip_uop(f"gemm_nn32{sfx}_{M}_{N}_{K}", cdna3_gemm_nn_bf16_32x32_code(M, N, K, bn=128, add_c=add_c), arch,
                            (c, a, b), (N // 128, M // 256), (512,))
  code = cdna3_gemm_nn_bf16_code(M, N, K, add_c=add_c) if _is_cdna3(arch) else _gemm_nn_code(M, N, K, rdna4=arch.startswith("gfx12"), add_c=add_c)
  return _compile_hip_uop(f"gemm_nn{sfx}_{M}_{N}_{K}", code, arch, (c, a, b), (N // 128, M // 128), (256,))

def _gemm_tn_prg(c:UOp, a:UOp, b:UOp, arch:str, M:int, N:int, K:int, SK:int):
  if _is_cdna3(arch):
    if M % 256 == 0 and N % 256 == 0 and SK > 1 and (K // SK) % 32 == 0 and (N // 256) * (M // 256) * SK >= 192:
      return _compile_hip_uop(f"gemm_tn32_{M}_{N}_{K}_{SK}", cdna3_gemm_tn_bf16_32x32_code(M, N, K, SK), arch,
                              (c, a, b), ((N // 256) * (M // 256) * SK,), (512,))
    return _compile_hip_uop(f"gemm_tn_{M}_{N}_{K}_{SK}", cdna3_gemm_tn_bf16_code(M, N, K, SK), arch,
                            (c, a, b), ((N // 128) * (M // 128) * SK,), (256,))
  code = _gemm_tn_code(M, N, K, SK, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"gemm_tn_{M}_{N}_{K}_{SK}", code, arch, (c, a, b), (N // 128, M // 128, SK), (256,))

def _lc2_bwd_dx_bf16_code(N_vec8: int) -> str:
  # Fused lc2 backward for BF16 fused-resid GEMM (emits dx = a*dy, dz = c*dy in BF16, da_part, dc_part; ZERO saved z buffer!)
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define LC_N {N_vec8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_lc2_bwd_bf16(short *dx, short *dz, float *da_part, float *dc_part,
                       const short *dy, const short *x, const short *out_t, const float *a_ptr, const float *c_ptr) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float a = a_ptr[0], c = c_ptr[0];
  float inv_c = (c > 1e-6f || c < -1e-6f) ? (1.0f / c) : 0.0f;
  float acc_da = 0.0f, acc_dc = 0.0f;
  for (int idx = wg * 256 + tid; idx < LC_N; idx += 512 * 256) {{
    int4_t vdy = ((const int4_t *)dy)[idx];
    int4_t vx  = ((const int4_t *)x)[idx];
    int4_t vo  = ((const int4_t *)out_t)[idx];
    const short *sdy = (const short *)&vdy, *sx = (const short *)&vx, *so = (const short *)&vo;
    int4_t vdx, vdz; short *sdx = (short *)&vdx, *sdz = (short *)&vdz;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float g = bf16_to_f32(sdy[i]), fx = bf16_to_f32(sx[i]), fo = bf16_to_f32(so[i]);
      acc_da += g * fx;
      acc_dc += g * (fo - a * fx);
      sdx[i] = f32_to_bf16(a * g);
      sdz[i] = f32_to_bf16(c * g);
    }}
    ((int4_t *)dx)[idx] = vdx;
    ((int4_t *)dz)[idx] = vdz;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    acc_da += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc_da)));
    acc_dc += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc_dc)));
  }}
  __attribute__((shared, aligned(16))) float s_wa[8];
  __attribute__((shared, aligned(16))) float s_wc[8];
  if (lane == 0) {{ s_wa[warp] = acc_da; s_wc[warp] = acc_dc; }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float sa = 0.0f, sc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) {{ sa += s_wa[w]; sc += s_wc[w]; }}
    da_part[wg] = sa;
    dc_part[wg] = sc * inv_c;
  }}
}}
"""

def _lc2_bwd_dx_bf16_prg(dx:UOp, dz:UOp, dap:UOp, dcp:UOp, dy:UOp, x:UOp, out_t:UOp, a:UOp, c:UOp, arch:str, N_vec8:int):
  return _compile_hip_uop(f"lc2_bdxbf16_{N_vec8}", _lc2_bwd_dx_bf16_code(N_vec8), arch,
                          (dx, dz, dap, dcp, dy, x, out_t, a, c), (512,), (256,))

def _gemm_tn_acc_code(M: int, N: int, K: int, rdna4: bool = False) -> str:
  # Accumulates dW[M, N] += A[K, M]^T @ B[K, N] directly into fp32 C[M, N] (ZERO allreduce for P=0 lm_head!)
  if rdna4:
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_tn_acc_f32(float *C, const short *A, const short *B) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[32][136];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;
  int l_k0 = tid >> 4; int l_c0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[l_k0][l_c0])      = *((const int4_t *)(A + (long)(k0 + l_k0) * GM_M + m_base + l_c0));
    *((int4_t *)&s_a[l_k0 + 16][l_c0]) = *((const int4_t *)(A + (long)(k0 + l_k0 + 16) * GM_M + m_base + l_c0));
    *((int4_t *)&s_b[l_k0][l_c0])      = *((const int4_t *)(B + (long)(k0 + l_k0) * GM_N + n_base + l_c0));
    *((int4_t *)&s_b[l_k0 + 16][l_c0]) = *((const int4_t *)(B + (long)(k0 + l_k0 + 16) * GM_N + n_base + l_c0));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_8 a0, a1;
      int ca0 = wm * 32 + lane16;
      int ca1 = wm * 32 + 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{
        a0[k]     = s_a[ks + half * 4 + k][ca0];
        a0[4 + k] = s_a[ks + 8 + half * 4 + k][ca0];
        a1[k]     = s_a[ks + half * 4 + k][ca1];
        a1[4 + k] = s_a[ks + 8 + half * 4 + k][ca1];
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj;
        int cb = wn * 64 + j * 16 + lane16;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{
          bj[k]     = s_b[ks + half * 4 + k][cb];
          bj[4 + k] = s_b[ks + 8 + half * 4 + k][cb];
        }}
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        __atomic_fetch_add(&C[(long)c_row * GM_N + c_col], acc[i][j][k], __ATOMIC_RELAXED);
      }}
    }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_tn_acc_f32(float *C, const short *A, const short *B) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[32][136];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;
  int l_k0 = tid >> 4; int l_c0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[l_k0][l_c0])      = *((const int4_t *)(A + (long)(k0 + l_k0) * GM_M + m_base + l_c0));
    *((int4_t *)&s_a[l_k0 + 16][l_c0]) = *((const int4_t *)(A + (long)(k0 + l_k0 + 16) * GM_M + m_base + l_c0));
    *((int4_t *)&s_b[l_k0][l_c0])      = *((const int4_t *)(B + (long)(k0 + l_k0) * GM_N + n_base + l_c0));
    *((int4_t *)&s_b[l_k0 + 16][l_c0]) = *((const int4_t *)(B + (long)(k0 + l_k0 + 16) * GM_N + n_base + l_c0));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0, a1;
      #pragma unroll
      for (int k = 0; k < 16; k++) {{
        a0[k] = s_a[ks + k][wm * 32 + lane16];
        a1[k] = s_a[ks + k][wm * 32 + 16 + lane16];
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj;
        #pragma unroll
        for (int k = 0; k < 16; k++) bj[k] = s_b[ks + k][wn * 64 + j * 16 + lane16];
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        __atomic_fetch_add(&C[(long)c_row * GM_N + c_col], acc[i][j][k], __ATOMIC_RELAXED);
      }}
    }}
}}
"""

def _gemm_tn_acc_prg(c:UOp, a:UOp, b:UOp, arch:str, M:int, N:int, K:int):
  if _is_cdna3(arch):
    return _compile_hip_uop(f"gemm_tn_acc_{M}_{N}_{K}", cdna3_gemm_tn_bf16_code(M, N, K, 1, acc_f32=True), arch,
                            (c, a, b), ((N // 128) * (M // 128),), (256,))
  return _compile_hip_uop(f"gemm_tn_acc_{M}_{N}_{K}", _gemm_tn_acc_code(M, N, K, rdna4=arch.startswith("gfx12")), arch,
                          (c, a, b), (N // 128, M // 128), (256,))

def _gemm_nt_sink_prg(c:UOp, a:UOp, b:UOp, _sink:UOp, arch:str, M:int, N:int, K:int):
  bn = _use_c3_bf16_32(arch, M, N, K)
  if bn:
    return _compile_hip_uop(f"gemm_nt32_{bn}_{M}_{N}_{K}", cdna3_gemm_nt_bf16_32x32_code(M, N, K, 256, bn), arch,
                            (c, a, b), (N // bn, M // 256), (512,))
  code = cdna3_gemm_nt_bf16_code(M, N, K) if _is_cdna3(arch) else _gemm_nt_code(M, N, K, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"gemm_ntv3_{M}_{N}_{K}", code, arch, (c, a, b), (N // 128, M // 128), (256,))

def _gemm_nt_scale_sink_prg(c:UOp, a:UOp, b_eff:UOp, _w:UOp, _s:UOp, _sink:UOp, arch:str, M:int, N:int, K:int):
  code = cdna3_gemm_nt_bf16_code(M, N, K) if _is_cdna3(arch) else _gemm_nt_code(M, N, K, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"gemm_nt_{M}_{N}_{K}", code, arch, (c, a, b_eff), (N // 128, M // 128), (256,))

def _reduce_sk_bf16_code(n_elems: int, SK: int, has_scale: bool, dyn_k: int = 0) -> str:
  if not has_scale:
    assert n_elems % 4 == 0
    nv4 = n_elems // 4
    cm_arg = ", const float *cmeta" if dyn_k > 0 else ""
    lim_expr = f"(((int)cmeta[2] * {dyn_k}) >> 2)" if dyn_k > 0 else "RSK_NV4"
    return _FA_COMMON_HEADER + f"""
#define RSK_NV4 {nv4}
#define RSK_SK {SK}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void reduce_sk_bf16(short *out, const float *parts{cm_arg}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= {lim_expr}) return;
  float4_t s = (float4_t){{0.0f, 0.0f, 0.0f, 0.0f}};
  const float4_t *pp = (const float4_t *)parts;
  #pragma unroll {8 if SK > 32 else SK}
  for (int k = 0; k < RSK_SK; k++) s += pp[(long)k * RSK_NV4 + idx];
  int2_t vo; short *so = (short *)&vo;
  so[0] = f32_to_bf16(s[0]); so[1] = f32_to_bf16(s[1]); so[2] = f32_to_bf16(s[2]); so[3] = f32_to_bf16(s[3]);
  ((int2_t *)out)[idx] = vo;
}}
"""
  return _FA_COMMON_HEADER + f"""
#define RSK_N {n_elems}
#define RSK_SK {SK}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void reduce_sk_scale_bf16(short *out, float *ds_part, const float *parts, const short *w, const float *sc_ptr) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float sc = sc_ptr[0];
  float acc_ds = 0.0f;
  for (int idx = wg * 256 + tid; idx < RSK_N; idx += 256 * 256) {{
    float g = 0.0f;
    #pragma unroll
    for (int k = 0; k < RSK_SK; k++) g += parts[(long)k * RSK_N + idx];
    out[idx] = f32_to_bf16(g * sc);
    acc_ds += g * bf16_to_f32(w[idx]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    acc_ds += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc_ds)));
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  if (lane == 0) s_w[warp] = acc_ds;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) tot += s_w[i];
    ds_part[wg] = tot;
  }}
}}
"""

def _scale_dot_bf16_code(n_elems: int) -> str:
  return _FA_COMMON_HEADER + f"""
#define RSK_N {n_elems}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void scale_dot_bf16(short *out, float *ds_part, const short *dw_eff, const short *w, const float *sc_ptr) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float sc = sc_ptr[0];
  float acc_ds = 0.0f;
  for (int idx = wg * 256 + tid; idx < RSK_N; idx += 256 * 256) {{
    float g = bf16_to_f32(dw_eff[idx]);
    out[idx] = f32_to_bf16(g * sc);
    acc_ds += g * bf16_to_f32(w[idx]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    acc_ds += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc_ds)));
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  if (lane == 0) s_w[warp] = acc_ds;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) tot += s_w[i];
    ds_part[wg] = tot;
  }}
}}
"""

def _reduce_sk_bf16_prg(out:UOp, parts:UOp, arch:str, n_elems:int, SK:int):
  nv4 = n_elems // 4
  return _compile_hip_uop(f"rsk_bf16v4_{n_elems}_{SK}", _reduce_sk_bf16_code(n_elems, SK, False), arch,
                          (out, parts), ((nv4 + 255) // 256,), (256,))

def _reduce_sk_bf16_dyn_prg(out:UOp, parts:UOp, cmeta:UOp, arch:str, n_elems:int, SK:int, K:int):
  nv4 = n_elems // 4
  return _compile_hip_uop(f"rsk_bf16v4d_{n_elems}_{SK}_{K}", _reduce_sk_bf16_code(n_elems, SK, False, dyn_k=K), arch,
                          (out, parts, cmeta), ((nv4 + 255) // 256,), (256,))

def _reduce_sk_acc_bf16_code(n_elems: int, SK: int, inplace: bool) -> str:
  assert n_elems % 4 == 0
  nv4 = n_elems // 4
  if inplace:
    return _FA_COMMON_HEADER + f"""
#define RSK_NV4 {nv4}
#define RSK_SK {SK}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void reduce_sk_acc_bf16(short *out, const float *parts, const float *keep_ptr) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= RSK_NV4) return;
  float keep = keep_ptr[0];
  float4_t s = (float4_t){{0.0f, 0.0f, 0.0f, 0.0f}};
  const float4_t *pp = (const float4_t *)parts;
  #pragma unroll {8 if SK > 32 else SK}
  for (int k = 0; k < RSK_SK; k++) s += pp[(long)k * RSK_NV4 + idx];
  if (keep != 0.0f) {{
    int2_t prev = ((const int2_t *)out)[idx];
    const short *sp = (const short *)&prev;
    s[0] += keep * bf16_to_f32(sp[0]); s[1] += keep * bf16_to_f32(sp[1]);
    s[2] += keep * bf16_to_f32(sp[2]); s[3] += keep * bf16_to_f32(sp[3]);
  }}
  int2_t vo; short *so = (short *)&vo;
  so[0] = f32_to_bf16(s[0]); so[1] = f32_to_bf16(s[1]); so[2] = f32_to_bf16(s[2]); so[3] = f32_to_bf16(s[3]);
  ((int2_t *)out)[idx] = vo;
}}
"""
  return _FA_COMMON_HEADER + f"""
#define RSK_NV4 {nv4}
#define RSK_SK {SK}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void reduce_sk_add_bf16(short *out, const float *parts, const short *acc, const float *keep_ptr) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= RSK_NV4) return;
  float keep = keep_ptr[0];
  float4_t s = (float4_t){{0.0f, 0.0f, 0.0f, 0.0f}};
  const float4_t *pp = (const float4_t *)parts;
  #pragma unroll {8 if SK > 32 else SK}
  for (int k = 0; k < RSK_SK; k++) s += pp[(long)k * RSK_NV4 + idx];
  if (keep != 0.0f) {{
    int2_t prev = ((const int2_t *)acc)[idx];
    const short *sp = (const short *)&prev;
    s[0] += keep * bf16_to_f32(sp[0]); s[1] += keep * bf16_to_f32(sp[1]);
    s[2] += keep * bf16_to_f32(sp[2]); s[3] += keep * bf16_to_f32(sp[3]);
  }}
  int2_t vo; short *so = (short *)&vo;
  so[0] = f32_to_bf16(s[0]); so[1] = f32_to_bf16(s[1]); so[2] = f32_to_bf16(s[2]); so[3] = f32_to_bf16(s[3]);
  ((int2_t *)out)[idx] = vo;
}}
"""

def _reduce_sk_acc_bf16_prg(out:UOp, parts:UOp, keep:UOp, arch:str, n_elems:int, SK:int):
  nv4 = n_elems // 4
  return _compile_hip_uop(f"rsk_acc_bf16_{n_elems}_{SK}", _reduce_sk_acc_bf16_code(n_elems, SK, True), arch,
                          (out, parts, keep), ((nv4 + 255) // 256,), (256,))

def _reduce_sk_add_bf16_prg(out:UOp, parts:UOp, acc:UOp, keep:UOp, arch:str, n_elems:int, SK:int):
  nv4 = n_elems // 4
  return _compile_hip_uop(f"rsk_add_bf16_{n_elems}_{SK}", _reduce_sk_acc_bf16_code(n_elems, SK, False), arch,
                          (out, parts, acc, keep), ((nv4 + 255) // 256,), (256,))

def _reduce_sk_scale_bf16_prg(out:UOp, dsp:UOp, parts:UOp, w:UOp, sc:UOp, arch:str, n_elems:int, SK:int):
  return _compile_hip_uop(f"rsk_sc_bf16_{n_elems}_{SK}", _reduce_sk_bf16_code(n_elems, SK, True), arch,
                          (out, dsp, parts, w, sc), (256,), (256,))

def _scale_dot_bf16_prg(out:UOp, dsp:UOp, dw_eff:UOp, w:UOp, sc:UOp, arch:str, n_elems:int):
  return _compile_hip_uop(f"sc_dot_bf16_{n_elems}", _scale_dot_bf16_code(n_elems), arch,
                          (out, dsp, dw_eff, w, sc), (256,), (256,))

# --- RDNA4 (gfx12) Native Dynamic Per-Tensor FP8 Quantizer + WMMA FP8 GEMMs ---

def _fp8_absmax_code(n_vec8: int, dyn_k: int = 0) -> str:
  cm_arg = ", const float *cmeta" if dyn_k > 0 else ""
  lim = f"(((int)cmeta[2] * {dyn_k}) >> 3)" if dyn_k > 0 else "F8_N"
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_absmax_p1(float *part, const short *x{cm_arg}) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  int n_lim = {lim};
  float mx = 0.0f;
  for (int idx = wg * 256 + tid; idx < n_lim; idx += 256 * 256) {{
    int4_t v = ((const int4_t *)x)[idx];
    const short *s = (const short *)&v;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float f = bf16_to_f32(s[i]);
      float a = (f < 0.0f) ? -f : f;
      if (a > mx) mx = a;
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  if (lane == 0) s_w[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (s_w[w] > m) m = s_w[w];
    part[wg] = m;
  }}
}}
"""

def _fp8_quant_code(n_vec8: int, n_wg: int, is_bf8: bool, e4_max: float = 440.0) -> str:
  max_val = "50000.0f" if is_bf8 else f"{e4_max:.1f}f"
  cvt_fn = "__builtin_amdgcn_cvt_pk_bf8_f32" if is_bf8 else "__builtin_amdgcn_cvt_pk_fp8_f32"
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
#define F8_NWG {n_wg}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_quant_p2(unsigned char *out, float *scale_out, const short *x, const float *part) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float mx = part[tid];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  __attribute__((shared, aligned(16))) float s_inv;
  if (lane == 0) s_w[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (s_w[w] > amax) amax = s_w[w];
    float sc = (amax > 1e-12f) ? (amax * (1.0f / {max_val})) : 1.0f;
    float inv_s = (amax > 1e-12f) ? ({max_val} / amax) : 0.0f;
    s_inv = inv_s;
    if (wg == 0) scale_out[0] = sc;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_s = s_inv;
  auto clamp_f8 = [](float x) -> float {{ return (x > {max_val}) ? {max_val} : ((x < -{max_val}) ? -{max_val} : x); }};
  for (int idx = wg * 256 + tid; idx < F8_N; idx += F8_NWG * 256) {{
    int4_t v = ((const int4_t *)x)[idx];
    const short *s = (const short *)&v;
    float f0 = clamp_f8(bf16_to_f32(s[0]) * inv_s), f1 = clamp_f8(bf16_to_f32(s[1]) * inv_s);
    float f2 = clamp_f8(bf16_to_f32(s[2]) * inv_s), f3 = clamp_f8(bf16_to_f32(s[3]) * inv_s);
    float f4 = clamp_f8(bf16_to_f32(s[4]) * inv_s), f5 = clamp_f8(bf16_to_f32(s[5]) * inv_s);
    float f6 = clamp_f8(bf16_to_f32(s[6]) * inv_s), f7 = clamp_f8(bf16_to_f32(s[7]) * inv_s);
    unsigned int u0 = {cvt_fn}(f0, f1, 0, false);
    u0 = {cvt_fn}(f2, f3, u0, true);
    unsigned int u1 = {cvt_fn}(f4, f5, 0, false);
    u1 = {cvt_fn}(f6, f7, u1, true);
    ((uint2_v *)out)[idx] = (uint2_v){{u0, u1}};
  }}
}}
"""

def _fp8_absmax_prg(part:UOp, x:UOp, arch:str, n_vec8:int):
  return _compile_hip_uop(f"fp8_amax_{n_vec8}", _fp8_absmax_code(n_vec8), arch, (part, x), (256,), (256,))

def _fp8_absmax_dyn_prg(part:UOp, x:UOp, cmeta:UOp, arch:str, n_vec8:int, K:int):
  return _compile_hip_uop(f"fp8_amaxd_{n_vec8}_{K}", _fp8_absmax_code(n_vec8, dyn_k=K), arch, (part, x, cmeta), (256,), (256,))

def _fp8_quant_prg(out:UOp, sc:UOp, x:UOp, part:UOp, arch:str, n_vec8:int, is_bf8:bool):
  n_wg = min(512, (n_vec8 + 255) // 256)
  e4_max = 232.0 if _is_cdna3(arch) else 440.0
  return _compile_hip_uop(f"fp8_q_{int(is_bf8)}_{n_vec8}", _fp8_quant_code(n_vec8, n_wg, is_bf8, e4_max=e4_max), arch,
                          (out, sc, x, part), (n_wg,), (256,))

def _fp8_quant_fixed_bf8_code(n_vec8: int, n_wg: int, inv_s: float = 256.0) -> str:
  # Single-pass E5M2 (bf8) quantizer with fixed scale 1/inv_s + clamp [-50000, 50000]
  # At inv_s=256: covers [2.4e-7, 195.3] (ZERO clamping on dy/dh outliers, ZERO underflow!)
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
#define F8_NWG {n_wg}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_quant_fixed_bf8(unsigned char *out, float *scale_out, const short *x) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  if (wg == 0 && tid == 0) scale_out[0] = (1.0f / {inv_s:.1f}f);
  const float inv_s = {inv_s:.1f}f;
  auto cl = [](float v) -> float {{ return (v > 50000.0f) ? 50000.0f : ((v < -50000.0f) ? -50000.0f : v); }};
  for (int idx = wg * 256 + tid; idx < F8_N; idx += F8_NWG * 256) {{
    int4_t v = ((const int4_t *)x)[idx];
    const short *s = (const short *)&v;
    float f0 = cl(bf16_to_f32(s[0]) * inv_s), f1 = cl(bf16_to_f32(s[1]) * inv_s);
    float f2 = cl(bf16_to_f32(s[2]) * inv_s), f3 = cl(bf16_to_f32(s[3]) * inv_s);
    float f4 = cl(bf16_to_f32(s[4]) * inv_s), f5 = cl(bf16_to_f32(s[5]) * inv_s);
    float f6 = cl(bf16_to_f32(s[6]) * inv_s), f7 = cl(bf16_to_f32(s[7]) * inv_s);
    unsigned int u0 = __builtin_amdgcn_cvt_pk_bf8_f32(f0, f1, 0, false);
    u0 = __builtin_amdgcn_cvt_pk_bf8_f32(f2, f3, u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_bf8_f32(f4, f5, 0, false);
    u1 = __builtin_amdgcn_cvt_pk_bf8_f32(f6, f7, u1, true);
    ((uint2_v *)out)[idx] = (uint2_v){{u0, u1}};
  }}
}}
"""

def _fp8_quant_fixed_e4m3_code(n_vec8: int, n_wg: int, inv_s: float = 56.0, e4_max: float = 440.0) -> str:
  # Single-pass E4M3 (fp8) quantizer with static clipped scale 1/inv_s + clamp [-e4_max, e4_max]
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
#define F8_NWG {n_wg}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_quant_fixed_e4m3(unsigned char *out, float *scale_out, const short *x) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  if (wg == 0 && tid == 0) scale_out[0] = (1.0f / {inv_s:.6f}f);
  const float inv_s = {inv_s:.6f}f;
  auto cl = [](float v) -> float {{ return (v > {e4_max:.1f}f) ? {e4_max:.1f}f : ((v < -{e4_max:.1f}f) ? -{e4_max:.1f}f : v); }};
  for (int idx = wg * 256 + tid; idx < F8_N; idx += F8_NWG * 256) {{
    int4_t v = ((const int4_t *)x)[idx];
    const short *s = (const short *)&v;
    float f0 = cl(bf16_to_f32(s[0]) * inv_s), f1 = cl(bf16_to_f32(s[1]) * inv_s);
    float f2 = cl(bf16_to_f32(s[2]) * inv_s), f3 = cl(bf16_to_f32(s[3]) * inv_s);
    float f4 = cl(bf16_to_f32(s[4]) * inv_s), f5 = cl(bf16_to_f32(s[5]) * inv_s);
    float f6 = cl(bf16_to_f32(s[6]) * inv_s), f7 = cl(bf16_to_f32(s[7]) * inv_s);
    unsigned int u0 = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, false);
    u0 = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_fp8_f32(f4, f5, 0, false);
    u1 = __builtin_amdgcn_cvt_pk_fp8_f32(f6, f7, u1, true);
    ((uint2_v *)out)[idx] = (uint2_v){{u0, u1}};
  }}
}}
"""

def _fp8_quant_fixed_e4m3_prg(out:UOp, sc:UOp, x:UOp, arch:str, n_vec8:int, inv_s:float = 56.0):
  n_wg = min(512, (n_vec8 + 255) // 256)
  is_c3 = _is_cdna3(arch)
  eff_inv_s = inv_s * (240.0 / 448.0) if is_c3 else inv_s
  e4_max = 232.0 if is_c3 else 440.0
  return _compile_hip_uop(f"fp8_qfixe4_{int(round(eff_inv_s * 100))}_{n_vec8}",
                          _fp8_quant_fixed_e4m3_code(n_vec8, n_wg, eff_inv_s, e4_max=e4_max), arch,
                          (out, sc, x), (n_wg,), (256,))

def _fp8_quant_fixed_bf8_prg(out:UOp, sc:UOp, x:UOp, arch:str, n_vec8:int, inv_s:float = 256.0):
  n_wg = min(512, (n_vec8 + 255) // 256)
  return _compile_hip_uop(f"fp8_qfix{int(inv_s)}_{n_vec8}", _fp8_quant_fixed_bf8_code(n_vec8, n_wg, inv_s), arch,
                          (out, sc, x), (n_wg,), (256,))

def _fp8_quant_with_t_code(N: int, K: int, e4_max: float = 440.0, dyn_n: bool = False) -> str:
  # Single-pass E4M3 quantize writing BOTH out[N, K] AND out_t[K, N] via coalesced 32x32 LDS transpose!
  assert N % 32 == 0 and K % 32 == 0
  cm_arg = ", const float *cmeta" if dyn_n else ""
  cm_chk = "\n  if (by * 32 >= (int)cmeta[2]) return;" if dyn_n else ""
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define FQ_N {N}
#define FQ_K {K}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_quant_with_t(unsigned char *out, unsigned char *out_t, float *scale_out, const short *x, const float *part{cm_arg}) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();{cm_chk}
  int tid = __builtin_amdgcn_workitem_id_x();
  __attribute__((shared, aligned(16))) float s_m[256];
  __attribute__((shared, aligned(16))) float s_inv;
  s_m[tid] = part[tid];
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  for (int st = 128; st > 0; st >>= 1) {{
    if (tid < st && s_m[tid + st] > s_m[tid]) s_m[tid] = s_m[tid + st];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
  if (tid == 0) {{
    float amax = s_m[0];
    float sc = (amax > 1e-12f) ? (amax * (1.0f / {e4_max:.1f}f)) : 1.0f;
    float inv_s = (amax > 1e-12f) ? ({e4_max:.1f}f / amax) : 0.0f;
    s_inv = inv_s;
    if (bx == 0 && by == 0) scale_out[0] = sc;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_s = s_inv;
  auto cl = [](float v) -> float {{ return (v > {e4_max:.1f}f) ? {e4_max:.1f}f : ((v < -{e4_max:.1f}f) ? -{e4_max:.1f}f : v); }};
  int r = tid >> 3;        // 0..31
  int c4 = tid & 7;        // 0..7 (x4 = 32 cols)
  int n_base = by * 32;
  int k_base = bx * 32;
  int2_t vx = *((const int2_t *)(x + (long)(n_base + r) * FQ_K + k_base + c4 * 4));
  const short *sx = (const short *)&vx;
  unsigned int u = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(sx[0]) * inv_s), cl(bf16_to_f32(sx[1]) * inv_s), 0, false);
  u = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(sx[2]) * inv_s), cl(bf16_to_f32(sx[3]) * inv_s), u, true);
  *((unsigned int *)(out + (long)(n_base + r) * FQ_K + k_base + c4 * 4)) = u;
  __attribute__((shared, aligned(16))) unsigned char s_t[32][33];
  s_t[r][c4 * 4 + 0] = (unsigned char)(u & 0xffu);
  s_t[r][c4 * 4 + 1] = (unsigned char)((u >> 8) & 0xffu);
  s_t[r][c4 * 4 + 2] = (unsigned char)((u >> 16) & 0xffu);
  s_t[r][c4 * 4 + 3] = (unsigned char)((u >> 24) & 0xffu);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  unsigned int ut = ((unsigned int)s_t[c4 * 4 + 0][r])
                  | ((unsigned int)s_t[c4 * 4 + 1][r] << 8)
                  | ((unsigned int)s_t[c4 * 4 + 2][r] << 16)
                  | ((unsigned int)s_t[c4 * 4 + 3][r] << 24);
  *((unsigned int *)(out_t + (long)(k_base + r) * FQ_N + n_base + c4 * 4)) = ut;
}}
"""

def _fp8_quant_with_t_prg(out:UOp, out_t:UOp, sc:UOp, x:UOp, part:UOp, arch:str, N:int, K:int):
  e4_max = 232.0 if _is_cdna3(arch) else 440.0
  return _compile_hip_uop(f"fp8_qt_{N}_{K}", _fp8_quant_with_t_code(N, K, e4_max=e4_max), arch,
                          (out, out_t, sc, x, part), (K // 32, N // 32), (256,))

def _fp8_quant_with_t_dyn_prg(out:UOp, out_t:UOp, sc:UOp, x:UOp, part:UOp, cmeta:UOp, arch:str, N:int, K:int):
  e4_max = 232.0 if _is_cdna3(arch) else 440.0
  return _compile_hip_uop(f"fp8_qtd_{N}_{K}", _fp8_quant_with_t_code(N, K, e4_max=e4_max, dyn_n=True), arch,
                          (out, out_t, sc, x, part, cmeta), (K // 32, N // 32), (256,))

def _quant_bf16_to_fp8_with_t_into(x: Tensor, out: Tensor, out_t: Tensor, sc: Tensor, arch: str,
                                   dyn_n_meta: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  N, K = (x.shape[1], x.shape[2]) if (sharded_0 and x.ndim == 3) else x.shape
  n_vec8 = (N * K) // 8
  part = _sharded_empty((ndev, 256), x, dtype=dtypes.float32) if sharded_0 else Tensor.empty(256, dtype=dtypes.float32, device=x.device)
  if dyn_n_meta is not None:
    part = Tensor.custom_kernel(part, x, dyn_n_meta, fxn=functools.partial(_fp8_absmax_dyn_prg, arch=arch, n_vec8=n_vec8, K=K))[0]
    out, out_t, sc = Tensor.custom_kernel(out, out_t, sc, x, part, dyn_n_meta,
      fxn=functools.partial(_fp8_quant_with_t_dyn_prg, arch=arch, N=N, K=K))[:3]
  else:
    part = Tensor.custom_kernel(part, x, fxn=functools.partial(_fp8_absmax_prg, arch=arch, n_vec8=n_vec8))[0]
    out, out_t, sc = Tensor.custom_kernel(out, out_t, sc, x, part,
      fxn=functools.partial(_fp8_quant_with_t_prg, arch=arch, N=N, K=K))[:3]
  return out, out_t, sc

def _fp8_amax_batch_va_code(x_vas: tuple[int, ...], nv8s: tuple[int, ...]) -> str:
  m_cnt = len(x_vas)
  xa = ", ".join(f"0x{v:x}ULL" for v in x_vas)
  na = ", ".join(str(v) for v in nv8s)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8B_M {m_cnt}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_amax_batch_va(float *part, const short *_dep) {{
  static const unsigned long long X_VAS[F8B_M] = {{{xa}}};
  static const int NV8[F8B_M] = {{{na}}};
  int wg = __builtin_amdgcn_workgroup_id_x();
  int m = wg >> 3;
  int sub = wg & 7;
  int tid = __builtin_amdgcn_workitem_id_x();
  const int4_t *xp = (const int4_t *)X_VAS[m];
  int n_v8 = NV8[m];
  float mx = 0.0f;
  for (int idx = sub * 256 + tid; idx < n_v8; idx += 8 * 256) {{
    int4_t v = xp[idx];
    const short *s = (const short *)&v;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float f = bf16_to_f32(s[i]);
      float a = (f < 0.0f) ? -f : f;
      if (a > mx) mx = a;
    }}
  }}
  __attribute__((shared, aligned(16))) float s_m[256];
  s_m[tid] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int st = 128; st > 0; st >>= 1) {{
    if (tid < st && s_m[tid + st] > s_m[tid]) s_m[tid] = s_m[tid + st];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
  if (tid == 0) part[wg] = s_m[0];
}}
"""

def _fp8_qt_batch_va_code(x_vas: tuple[int, ...], out_vas: tuple[int, ...], outt_vas: tuple[int, ...],
                          sc_vas: tuple[int, ...], ns: tuple[int, ...], ks: tuple[int, ...],
                          tile_offs: tuple[int, ...], e4_max: float = 440.0) -> str:
  m_cnt = len(x_vas)
  xa = ", ".join(f"0x{v:x}ULL" for v in x_vas)
  oa = ", ".join(f"0x{v:x}ULL" for v in out_vas)
  ota = ", ".join(f"0x{v:x}ULL" for v in outt_vas)
  sca = ", ".join(f"0x{v:x}ULL" for v in sc_vas)
  nsa = ", ".join(str(v) for v in ns)
  ksa = ", ".join(str(v) for v in ks)
  toa = ", ".join(str(v) for v in tile_offs)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define F8B_M {m_cnt}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_qt_batch_va(unsigned char *_dep_out, const float *part) {{
  static const unsigned long long X_VAS[F8B_M] = {{{xa}}};
  static const unsigned long long O_VAS[F8B_M] = {{{oa}}};
  static const unsigned long long OT_VAS[F8B_M] = {{{ota}}};
  static const unsigned long long SC_VAS[F8B_M] = {{{sca}}};
  static const int NS[F8B_M] = {{{nsa}}};
  static const int KS[F8B_M] = {{{ksa}}};
  static const int TOFFS[F8B_M + 1] = {{{toa}}};
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lo = 0, hi = F8B_M;
  while (lo + 1 < hi) {{
    int mid = (lo + hi) >> 1;
    if (wg < TOFFS[mid]) hi = mid; else lo = mid;
  }}
  int m = lo;
  int loc = wg - TOFFS[m];
  int N = NS[m], K = KS[m];
  int kx = K >> 5;
  int by = loc / kx;
  int bx = loc - by * kx;
  const float *pm = part + m * 8;
  float amax = pm[0];
  #pragma unroll
  for (int i = 1; i < 8; i++) if (pm[i] > amax) amax = pm[i];
  float sc = (amax > 1e-12f) ? (amax * (1.0f / {e4_max:.1f}f)) : 1.0f;
  float inv_s = (amax > 1e-12f) ? ({e4_max:.1f}f / amax) : 0.0f;
  if (loc == 0 && tid == 0) ((float *)SC_VAS[m])[0] = sc;
  auto cl = [](float v) -> float {{ return (v > {e4_max:.1f}f) ? {e4_max:.1f}f : ((v < -{e4_max:.1f}f) ? -{e4_max:.1f}f : v); }};
  const short *x = (const short *)X_VAS[m];
  unsigned char *out = (unsigned char *)O_VAS[m];
  unsigned char *out_t = (unsigned char *)OT_VAS[m];
  int r = tid >> 3;
  int c4 = tid & 7;
  int n_base = by * 32;
  int k_base = bx * 32;
  int2_t vx = *((const int2_t *)(x + (long)(n_base + r) * K + k_base + c4 * 4));
  const short *sx = (const short *)&vx;
  unsigned int u = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(sx[0]) * inv_s), cl(bf16_to_f32(sx[1]) * inv_s), 0, false);
  u = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(sx[2]) * inv_s), cl(bf16_to_f32(sx[3]) * inv_s), u, true);
  *((unsigned int *)(out + (long)(n_base + r) * K + k_base + c4 * 4)) = u;
  __attribute__((shared, aligned(16))) unsigned char s_t[32][33];
  s_t[r][c4 * 4 + 0] = (unsigned char)(u & 0xffu);
  s_t[r][c4 * 4 + 1] = (unsigned char)((u >> 8) & 0xffu);
  s_t[r][c4 * 4 + 2] = (unsigned char)((u >> 16) & 0xffu);
  s_t[r][c4 * 4 + 3] = (unsigned char)((u >> 24) & 0xffu);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  unsigned int ut = ((unsigned int)s_t[c4 * 4 + 0][r])
                  | ((unsigned int)s_t[c4 * 4 + 1][r] << 8)
                  | ((unsigned int)s_t[c4 * 4 + 2][r] << 16)
                  | ((unsigned int)s_t[c4 * 4 + 3][r] << 24);
  *((unsigned int *)(out_t + (long)(k_base + r) * N + n_base + c4 * 4)) = ut;
}}
"""

def _fp8_amax_batch_va_prg(part:UOp, dep:UOp, arch:str, x_vas:tuple[int, ...], nv8s:tuple[int, ...]):
  h = hash((x_vas, nv8s)) & 0xffffffff
  return _compile_hip_uop(f"fp8_amaxb_{len(x_vas)}_{h:x}", _fp8_amax_batch_va_code(x_vas, nv8s), arch,
                          (part, dep), (len(x_vas) * 8,), (256,))

def _fp8_qt_batch_va_prg(dep_out:UOp, part:UOp, arch:str, x_vas:tuple[int, ...], out_vas:tuple[int, ...],
                         outt_vas:tuple[int, ...], sc_vas:tuple[int, ...], ns:tuple[int, ...],
                         ks:tuple[int, ...], tile_offs:tuple[int, ...]):
  e4_max = 232.0 if _is_cdna3(arch) else 440.0
  h = hash((x_vas, out_vas, outt_vas, sc_vas)) & 0xffffffff
  return _compile_hip_uop(f"fp8_qtb_{len(x_vas)}_{h:x}",
                          _fp8_qt_batch_va_code(x_vas, out_vas, outt_vas, sc_vas, ns, ks, tile_offs, e4_max=e4_max),
                          arch, (dep_out, part), (tile_offs[-1],), (256,))

def fast_quant_fp8_weights_va(items: list[tuple[Tensor, Tensor, Tensor, Tensor]], part_buf: Tensor, arch: str) -> Tensor:
  """Batched VA E4M3 weight quantize+transpose for all ANVIL weights on one GPU (58 kernels -> 2 kernels!)."""
  x_vas = tuple(int(p.uop.buffer.ensure_allocated()._buf) for p, _, _, _ in items)
  out_vas = tuple(int(wf.uop.buffer.ensure_allocated()._buf) for _, wf, _, _ in items)
  outt_vas = tuple(int(wft.uop.buffer.ensure_allocated()._buf) for _, _, wft, _ in items)
  sc_vas = tuple(int(ws.uop.buffer.ensure_allocated()._buf) for _, _, _, ws in items)
  ns = tuple(int(p.shape[0]) for p, _, _, _ in items)
  ks = tuple(int(p.shape[1]) for p, _, _, _ in items)
  nv8s = tuple((n * k) // 8 for n, k in zip(ns, ks))
  toffs = [0]
  for n, k in zip(ns, ks): toffs.append(toffs[-1] + (n // 32) * (k // 32))
  part = Tensor.custom_kernel(part_buf, items[0][0],
    fxn=functools.partial(_fp8_amax_batch_va_prg, arch=arch, x_vas=x_vas, nv8s=nv8s))[0]
  return Tensor.custom_kernel(items[0][1], part,
    fxn=functools.partial(_fp8_qt_batch_va_prg, arch=arch, x_vas=x_vas, out_vas=out_vas,
                          outt_vas=outt_vas, sc_vas=sc_vas, ns=ns, ks=ks, tile_offs=tuple(toffs)))[0]

def _fp8_amax_pack_owner_code(x_vas: tuple[int, ...], nv8s: tuple[int, ...], n_deps: int) -> str:
  m_cnt = len(x_vas)
  xa = ", ".join(f"0x{v:x}ULL" for v in x_vas)
  na = ", ".join(str(v) for v in nv8s)
  d_args = ", ".join(f"const short *_d{i}" for i in range(n_deps))
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8O_M {m_cnt}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_amax_pack_owner_va(float *part, {d_args}) {{
  static const unsigned long long X_VAS[F8O_M] = {{{xa}}};
  static const int NV8[F8O_M] = {{{na}}};
  int wg = __builtin_amdgcn_workgroup_id_x();
  int m = wg >> 3;
  int sub = wg & 7;
  int tid = __builtin_amdgcn_workitem_id_x();
  const int4_t *xp = (const int4_t *)X_VAS[m];
  int n_v8 = NV8[m];
  float mx = 0.0f;
  for (int idx = sub * 256 + tid; idx < n_v8; idx += 8 * 256) {{
    int4_t v = xp[idx];
    const short *s = (const short *)&v;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float f = bf16_to_f32(s[i]);
      float a = (f < 0.0f) ? -f : f;
      if (a > mx) mx = a;
    }}
  }}
  __attribute__((shared, aligned(16))) float s_m[256];
  s_m[tid] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int st = 128; st > 0; st >>= 1) {{
    if (tid < st && s_m[tid + st] > s_m[tid]) s_m[tid] = s_m[tid + st];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
  if (tid == 0) part[wg] = s_m[0];
}}
"""

def _fp8_q_pack_owner_code(x_vas: tuple[int, ...], dst_vas: tuple[int, ...], offs_v8: tuple[int, ...],
                           n_deps: int, e4_max: float = 440.0) -> str:
  m_cnt = len(x_vas)
  tot_v8 = offs_v8[-1]
  xa = ", ".join(f"0x{v:x}ULL" for v in x_vas)
  da = ", ".join(f"0x{v:x}ULL" for v in dst_vas)
  oa = ", ".join(str(v) for v in offs_v8)
  d_args = ", ".join(f"const short *_d{i}" for i in range(n_deps))
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8Q_M {m_cnt}
#define F8Q_TV8 {tot_v8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fp8_q_pack_owner_va(unsigned char *_dst, float *dst_sc, const float *part, {d_args}) {{
  static const unsigned long long X_VAS[F8Q_M] = {{{xa}}};
  static const unsigned long long D_VAS[F8Q_M] = {{{da}}};
  static const int OFFS[F8Q_M + 1] = {{{oa}}};
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= F8Q_TV8) return;
  int lo = 0, hi = F8Q_M;
  while (lo + 1 < hi) {{
    int mid = (lo + hi) >> 1;
    if (idx < OFFS[mid]) hi = mid; else lo = mid;
  }}
  int m = lo;
  int loc = idx - OFFS[m];
  const float *pm = part + m * 8;
  float amax = pm[0];
  #pragma unroll
  for (int i = 1; i < 8; i++) if (pm[i] > amax) amax = pm[i];
  float sc = (amax > 1e-12f) ? (amax * (1.0f / {e4_max:.1f}f)) : 1.0f;
  float inv_s = (amax > 1e-12f) ? ({e4_max:.1f}f / amax) : 0.0f;
  if (loc == 0) dst_sc[m] = sc;
  auto cl = [](float v) -> float {{ return (v > {e4_max:.1f}f) ? {e4_max:.1f}f : ((v < -{e4_max:.1f}f) ? -{e4_max:.1f}f : v); }};
  int4_t v = ((const int4_t *)X_VAS[m])[loc];
  const short *s = (const short *)&v;
  unsigned int u0 = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(s[0]) * inv_s), cl(bf16_to_f32(s[1]) * inv_s), 0, false);
  u0 = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(s[2]) * inv_s), cl(bf16_to_f32(s[3]) * inv_s), u0, true);
  unsigned int u1 = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(s[4]) * inv_s), cl(bf16_to_f32(s[5]) * inv_s), 0, false);
  u1 = __builtin_amdgcn_cvt_pk_fp8_f32(cl(bf16_to_f32(s[6]) * inv_s), cl(bf16_to_f32(s[7]) * inv_s), u1, true);
  ((uint2_v *)D_VAS[m])[loc] = (uint2_v){{u0, u1}};
}}
"""

def _fp8_amax_pack_owner_prg(part:UOp, *deps, arch:str, x_vas:tuple[int, ...], nv8s:tuple[int, ...]):
  h = hash((x_vas, nv8s)) & 0xffffffff
  return _compile_hip_uop(f"fp8_amaxo_{len(x_vas)}_{h:x}", _fp8_amax_pack_owner_code(x_vas, nv8s, len(deps)),
                          arch, (part, *deps), (len(x_vas) * 8,), (256,))

def _fp8_q_pack_owner_prg(dst:UOp, dst_sc:UOp, part:UOp, *deps, arch:str, x_vas:tuple[int, ...],
                          dst_vas:tuple[int, ...], offs_v8:tuple[int, ...]):
  e4_max = 232.0 if _is_cdna3(arch) else 440.0
  h = hash((x_vas, dst_vas, offs_v8)) & 0xffffffff
  return _compile_hip_uop(f"fp8_qpacko_{len(x_vas)}_{offs_v8[-1]}_{h:x}",
                          _fp8_q_pack_owner_code(x_vas, dst_vas, offs_v8, len(deps), e4_max=e4_max),
                          arch, (dst, dst_sc, part, *deps), ((offs_v8[-1] + 255) // 256,), (256,))

def fast_quant_pack_fp8_owner_va(mat_specs: list[tuple[int, int]], dep_srcs: list[Tensor],
                                 dst_fp8: Tensor, dst_sc: Tensor, part_buf: Tensor, arch: str) -> tuple[Tensor, Tensor]:
  """Owner-side E4M3 quantize + tight pack directly from grp.w_shard views into 1D uint8 send buffer + float32 scales."""
  x_vas = tuple(va for va, _ in mat_specs)
  nv8s = tuple(nel // 8 for _, nel in mat_specs)
  d_base = int(dst_fp8.uop.buffer.ensure_allocated()._buf)
  dst_vas, offs_v8 = [], [0]
  d_off = 0
  for _, nel in mat_specs:
    assert nel % 8 == 0
    dst_vas.append(d_base + d_off)
    offs_v8.append(offs_v8[-1] + nel // 8)
    d_off += nel
  part = Tensor.custom_kernel(part_buf, *dep_srcs,
    fxn=functools.partial(_fp8_amax_pack_owner_prg, arch=arch, x_vas=x_vas, nv8s=nv8s))[0]
  o_fp8, o_sc = Tensor.custom_kernel(dst_fp8, dst_sc, part, *dep_srcs,
    fxn=functools.partial(_fp8_q_pack_owner_prg, arch=arch, x_vas=x_vas, dst_vas=tuple(dst_vas), offs_v8=tuple(offs_v8)))[:2]
  return o_fp8, o_sc

def _xgmi_ag_fp8_qt_va_code(peer_specs: tuple[tuple[int, tuple[tuple[int, int, int, int, int, int], ...]], ...],
                            n_dsts: int, n_syncs: int) -> str:
  # All-links-parallel Direct-XGMI FP8 AllGather + fused 64x64 LDS transpose into (wf, wf_t, ws)!
  n_p = len(peer_specs)
  d_args = ", ".join(f"unsigned char *_d{i}" for i in range(n_dsts))
  s_args = "".join(f", const unsigned char *_s{i}" for i in range(n_syncs))
  blocks = []
  for k, (sc_src_va, mats) in enumerate(peer_specs):
    m_k = len(mats)
    toffs = [0]
    for _, _, _, _, n, kk in mats:
      toffs.append(toffs[-1] + (n >> 6) * (kk >> 6))
    tot_t = toffs[-1]
    sva_s = ", ".join(f"0x{m[0]:x}ULL" for m in mats)
    wf_s = ", ".join(f"0x{m[1]:x}ULL" for m in mats)
    wft_s = ", ".join(f"0x{m[2]:x}ULL" for m in mats)
    ws_s = ", ".join(f"0x{m[3]:x}ULL" for m in mats)
    ns_s = ", ".join(str(m[4]) for m in mats)
    ks_s = ", ".join(str(m[5]) for m in mats)
    to_s = ", ".join(str(x) for x in toffs)
    cond = f"if (k == {k})" if k == 0 else (f"else if (k == {k})" if k < n_p - 1 else "else")
    blocks.append(f"""  {cond} {{
    if (blk < {tot_t}) {{
      static const unsigned long long SRC_VAS[{m_k}] = {{{sva_s}}};
      static const unsigned long long WF_VAS[{m_k}] = {{{wf_s}}};
      static const unsigned long long WFT_VAS[{m_k}] = {{{wft_s}}};
      static const unsigned long long WS_VAS[{m_k}] = {{{ws_s}}};
      static const int NS[{m_k}] = {{{ns_s}}};
      static const int KS[{m_k}] = {{{ks_s}}};
      static const int TOFFS[{m_k + 1}] = {{{to_s}}};
      int lo = 0, hi = {m_k};
      while (lo + 1 < hi) {{
        int mid = (lo + hi) >> 1;
        if (blk < TOFFS[mid]) hi = mid; else lo = mid;
      }}
      int m = lo;
      int loc = blk - TOFFS[m];
      int N = NS[m], K = KS[m];
      int kx = K >> 6;
      int by = loc / kx;
      int bx = loc - by * kx;
      int n_base = by << 6, k_base = bx << 6;
      int r0 = tid >> 2, c16 = tid & 3;
      if (loc == 0 && tid == 0) *((float *)WS_VAS[m]) = ((const float *)0x{sc_src_va:x}ULL)[m];
      int4_t v = *((const int4_t *)(((const unsigned char *)SRC_VAS[m]) + (long)(n_base + r0) * K + k_base + (c16 << 4)));
      *((int4_t *)(((unsigned char *)WF_VAS[m]) + (long)(n_base + r0) * K + k_base + (c16 << 4))) = v;
      const unsigned char *vb = (const unsigned char *)&v;
      #pragma unroll
      for (int b = 0; b < 16; b++) s_t[r0][(c16 << 4) + b] = vb[b];
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
      int4_t vt;
      unsigned char *vtb = (unsigned char *)&vt;
      #pragma unroll
      for (int b = 0; b < 16; b++) vtb[b] = s_t[(c16 << 4) + b][r0];
      *((int4_t *)(((unsigned char *)WFT_VAS[m]) + (long)(k_base + r0) * N + n_base + (c16 << 4))) = vt;
    }}
  }}""")
  body = "\n".join(blocks)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define XGF8_NP {n_p}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void xgmi_ag_fp8_qt_va({d_args}{s_args}) {{
  __attribute__((shared, aligned(16))) unsigned char s_t[64][65];
  int wg = __builtin_amdgcn_workgroup_id_x();
  int blk = wg / XGF8_NP;
  int k = wg - blk * XGF8_NP;
  int tid = __builtin_amdgcn_workitem_id_x();
{body}
}}
"""

def _xgmi_ag_fp8_qt_va_prg(*args, arch:str, peer_specs:tuple, n_dsts:int, max_tiles:int):
  n_syncs = len(args) - n_dsts
  h = hash(peer_specs) & 0xffffffff
  return _compile_hip_uop(f"xgmi_agf8qt_{len(peer_specs)}_{n_dsts}_{max_tiles}_{h:x}_{n_syncs}",
                          _xgmi_ag_fp8_qt_va_code(peer_specs, n_dsts, n_syncs),
                          arch, args, (max_tiles * len(peer_specs),), (256,))

def xgmi_ag_fp8_qt_va(peer_fp8_srcs: list[Tensor], peer_sc_srcs: list[Tensor],
                      peer_items: list[list[tuple[Tensor, Tensor, Tensor, int, int, int]]],
                      dst_dev: str) -> list[Tensor]:
  """Single-kernel all-links-parallel Direct-XGMI FP8 AllGather + 64x64 LDS transpose directly into (wf, wf_t, ws)!"""
  arch = Device[dst_dev].renderer.target.arch
  dst_canon = Device.canonicalize(dst_dev)
  peer_specs = []
  all_dsts: list[Tensor] = []
  syncs: list[Tensor] = []
  max_tiles = 0
  for src_fp8, src_sc, mats in zip(peer_fp8_srcs, peer_sc_srcs, peer_items):
    same_dev = (Device.canonicalize(src_fp8.device) == dst_canon)
    fp8_va = int(src_fp8.uop.buffer._buf) if same_dev else _ensure_xgmi_mapped(src_fp8.uop.buffer, dst_dev)
    sc_va = int(src_sc.uop.buffer._buf) if same_dev else _ensure_xgmi_mapped(src_sc.uop.buffer, dst_dev)
    if not same_dev:
      syncs.append(src_fp8.reshape(-1)[:1].contiguous().to(dst_dev))
    mat_t = []
    tot_t = 0
    for wf, wft, ws, n, kk, byte_off in mats:
      assert n % 64 == 0 and kk % 64 == 0
      wf_va = int(wf.uop.buffer.ensure_allocated()._buf)
      wft_va = int(wft.uop.buffer.ensure_allocated()._buf)
      ws_va = int(ws.uop.buffer.ensure_allocated()._buf)
      mat_t.append((fp8_va + byte_off, wf_va, wft_va, ws_va, n, kk))
      all_dsts.append(wf)
      tot_t += (n // 64) * (kk // 64)
    if tot_t > max_tiles: max_tiles = tot_t
    peer_specs.append((sc_va, tuple(mat_t)))
  return list(Tensor.custom_kernel(*all_dsts, *syncs,
    fxn=functools.partial(_xgmi_ag_fp8_qt_va_prg, arch=arch, peer_specs=tuple(peer_specs),
                          n_dsts=len(all_dsts), max_tiles=max_tiles))[:len(all_dsts)])

def _quant_bf16_to_fp8(x: Tensor, arch: str, is_bf8: bool = False, fixed_dy: bool = False,
                       fixed_inv_s: float | None = None) -> tuple[Tensor, Tensor]:
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  n_local = (x.numel() // ndev) if sharded_0 else x.numel()
  assert n_local % 8 == 0
  n_vec8 = n_local // 8
  sc_shape = (ndev, 1) if sharded_0 else (1,)
  out = _sharded_empty(x.shape, x, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(x.shape, dtype=dtypes.uint8, device=x.device)
  sc = _sharded_empty(sc_shape, x, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=x.device)
  if not is_bf8 and fixed_inv_s is not None and fixed_inv_s > 0.0:
    out, sc = Tensor.custom_kernel(out, sc, x,
      fxn=functools.partial(_fp8_quant_fixed_e4m3_prg, arch=arch, n_vec8=n_vec8, inv_s=fixed_inv_s))[:2]
    return out, sc
  if is_bf8 and fixed_dy and os.environ.get("FP8_FIXED_DY_BODY", "1") == "1":
    inv_s = fixed_inv_s if (fixed_inv_s is not None and fixed_inv_s > 0.0) else float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
    out, sc = Tensor.custom_kernel(out, sc, x,
      fxn=functools.partial(_fp8_quant_fixed_bf8_prg, arch=arch, n_vec8=n_vec8, inv_s=inv_s))[:2]
    return out, sc
  part_shape = (ndev, 256) if sharded_0 else (256,)
  part = _sharded_empty(part_shape, x, dtype=dtypes.float32) if sharded_0 else Tensor.empty(256, dtype=dtypes.float32, device=x.device)
  part = Tensor.custom_kernel(part, x, fxn=functools.partial(_fp8_absmax_prg, arch=arch, n_vec8=n_vec8))[0]
  out, sc = Tensor.custom_kernel(out, sc, x, part,
    fxn=functools.partial(_fp8_quant_prg, arch=arch, n_vec8=n_vec8, is_bf8=is_bf8))[:2]
  return out, sc

def _gemm_nt_fp8_code(M: int, N: int, K: int, emit_amax: bool = False, fuse_r2e4: bool = False, fuse_resid: bool = False, x_res_first: bool = False, a_bf8: bool = False, fuse_r2b_fp8: bool = False, inv_s: float = 256.0, dyn_n: bool = False, dyn_k: bool = False) -> str:
  # C[M, N] = (sa*sb) * A_fp8[M, K] @ B_fp8[N, K]^T  (BM=128, BN=128, BK=64, bank-conflict-free s[128][18])
  wmma_fn = "__builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12" if a_bf8 else "__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12"
  cmeta_arg = ", const float *cmeta" if (dyn_n or dyn_k) else ""
  if fuse_r2b_fp8:
    args = "unsigned char *C_bf8, float *sc_out, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p, const unsigned char *H2_fp8, const float *h2_sc_p"
  elif fuse_r2e4:
    args = "unsigned char *H2_fp8, float *part_out, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p, const float *h2_sc_p"
  elif fuse_resid and x_res_first:
    args = "short *C, const short *X_res, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p, const float *a_p, const float *c_p"
  elif fuse_resid:
    args = "short *C, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p, const short *X_res, const float *a_p, const float *c_p"
  elif emit_amax:
    args = "short *C, float *part_out, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p"
  else:
    args = "short *C, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p" + cmeta_arg
  if fuse_r2b_fp8:
    epilogue = f"""  if (bx_raw == 0 && by_raw == 0 && tid == 0) sc_out[0] = (1.0f / {inv_s:.1f}f);
  float sc_tot = sa_p[0] * sb_p[0] * {2.0 * inv_s:.1f}f * __builtin_sqrtf(h2_sc_p[0]);
  int er = tid >> 3; int ec = (tid & 7) * 16;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int u = 0; u < 4; u++) {{
    int row = er + u * 32;
    int4_t vh = *((const int4_t *)(H2_fp8 + (long)(m_base + row) * GM_N + n_base + ec));
    unsigned int *sp = (unsigned int *)&smem.u8[row][ec];
    sp[0] = (unsigned int)vh[0]; sp[1] = (unsigned int)vh[1];
    sp[2] = (unsigned int)vh[2]; sp[3] = (unsigned int)vh[3];
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int lc = wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {{
        int lr = wm * 32 + i * 16 + half * 8 + k;
        float h0 = __builtin_amdgcn_cvt_f32_fp8((unsigned int)smem.u8[lr][lc], 0);
        float h1 = __builtin_amdgcn_cvt_f32_fp8((unsigned int)smem.u8[lr + 1][lc], 0);
        float v0 = (h0 > 0.0f) ? (h0 * __builtin_amdgcn_rsqf(h0) * acc[i][j][k] * sc_tot) : 0.0f;
        float v1 = (h1 > 0.0f) ? (h1 * __builtin_amdgcn_rsqf(h1) * acc[i][j][k + 1] * sc_tot) : 0.0f;
        if (v0 > 50000.0f) v0 = 50000.0f; else if (v0 < -50000.0f) v0 = -50000.0f;
        if (v1 > 50000.0f) v1 = 50000.0f; else if (v1 < -50000.0f) v1 = -50000.0f;
        unsigned int pk = __builtin_amdgcn_cvt_pk_bf8_f32(v0, v1, 0, false);
        smem.u8[lr][lc]     = (unsigned char)(pk & 0xffu);
        smem.u8[lr + 1][lc] = (unsigned char)((pk >> 8) & 0xffu);
      }}
    }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int u = 0; u < 4; u++) {{
    int row = er + u * 32;
    const unsigned int *sp = (const unsigned int *)&smem.u8[row][ec];
    int4_t vo = {{(int)sp[0], (int)sp[1], (int)sp[2], (int)sp[3]}};
    *((int4_t *)(C_bf8 + (long)(m_base + row) * GM_N + n_base + ec)) = vo;
  }}"""
  elif fuse_r2e4:
    epilogue = """  float sc = sa_p[0] * sb_p[0];
  float inv_h2 = 1.0f / h2_sc_p[0];
  float my_max = 0.0f;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int lc = wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int lr = wm * 32 + i * 16 + half * 8 + k;
        float v0 = acc[i][j][k] * sc;
        float v1 = acc[i][j][k + 1] * sc;
        float p0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
        float p1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
        if (p0 > my_max) my_max = p0;
        if (p1 > my_max) my_max = p1;
        float q0 = p0 * inv_h2; if (q0 > 448.0f) q0 = 448.0f;
        float q1 = p1 * inv_h2; if (q1 > 448.0f) q1 = 448.0f;
        unsigned int pk = __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, 0, false);
        smem.u8[lr][lc]     = (unsigned char)(pk & 0xffu);
        smem.u8[lr + 1][lc] = (unsigned char)((pk >> 8) & 0xffu);
      }
    }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  {
    int er = tid >> 3; int ec = (tid & 7) * 16;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      int row = er + u * 32;
      const unsigned int *sp = (const unsigned int *)&smem.u8[row][ec];
      int4_t vo = {(int)sp[0], (int)sp[1], (int)sp[2], (int)sp[3]};
      *((int4_t *)(H2_fp8 + (long)(m_base + row) * GM_N + n_base + ec)) = vo;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, my_max)));
    if (o > my_max) my_max = o;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (lane == 0) smem.m[warp] = my_max;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (smem.m[w] > m) m = smem.m[w];
    part_out[by_raw * nx + bx_raw] = m;
  }"""
  elif fuse_resid:
    epilogue = """  float sc = sa_p[0] * sb_p[0] * c_p[0];
  float a_val = a_p[0];
  int er = tid >> 4; int ec = (tid & 15) * 8;
  #pragma unroll
  for (int hi = 0; hi < 2; hi++) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      int r = er + u * 16;
      *((int4_t *)&smem.s16[r][ec]) = *((const int4_t *)(X_res + (long)(m_base + hi * 64 + r) * GM_N + n_base + ec));
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    if ((wm >> 1) == hi) {
      int wm_sub = wm & 1;
      #pragma unroll
      for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int lc = wn * 64 + j * 16 + lane16;
          #pragma unroll
          for (int k = 0; k < 8; k++) {
            int lr = wm_sub * 32 + i * 16 + half * 8 + k;
            smem.s16[lr][lc] = f32_to_bf16(a_val * bf16_to_f32(smem.s16[lr][lc]) + acc[i][j][k] * sc);
          }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      int r = er + u * 16;
      *((int4_t *)(C + (long)(m_base + hi * 64 + r) * GM_N + n_base + ec)) = *((const int4_t *)&smem.s16[r][ec]);
    }
  }"""
  elif emit_amax:
    epilogue = """  float sc = sa_p[0] * sb_p[0];
  float my_max = 0.0f;
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        float val = acc[i][j][k] * sc;
        if (val > my_max) my_max = val;
        C[(long)c_row * GM_N + c_col] = f32_to_bf16(val);
      }
    }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, my_max)));
    if (o > my_max) my_max = o;
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (lane == 0) smem.m[warp] = my_max;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (smem.m[w] > m) m = smem.m[w];
    part_out[by_raw * nx + bx_raw] = m * m;
  }"""
  else:
    epilogue = """  float sc = sa_p[0] * sb_p[0];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k] * sc);
      }
    }"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_nt_fp8({args}) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int nx = GM_N / 128; int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int grp = (GM_K >= 4096 && nx <= 8) ? 16 : 8; int grp_sz = grp * nx;
  int g_id = lin / grp_sz; int rem = lin - g_id * grp_sz;
  int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
  int by = g_id * grp + (rem % g_rows);
  int bx = rem / g_rows;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) union {{
    struct {{ unsigned int a[128][16]; unsigned int b[128][16]; }} ab;
    unsigned char u8[128][128];
    short s16[64][128];
    float m[8];
  }} smem;
  unsigned int (&s_a)[128][16] = smem.ab.a;
  unsigned int (&s_b)[128][16] = smem.ab.b;

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;{" if (n_base >= (int)cmeta[2]) return;" if dyn_n else ""}
  {"int k_end = (int)cmeta[2];" if dyn_k else "int k_end = GM_K;"}
  int r0 = tid >> 2; int c4 = tid & 3;
  int c_sw = (c4 ^ ((r0 >> 1) & 3)) * 4;
  int do_swap = (r0 >> 3) & 1;

  // Software-pipelined 16KB exact XOR16 LDS (4 WGs/CU on RDNA4, ZERO bank conflicts on ds_write_b128 & ds_read_b64!)
  int4_t va0 = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + c4 * 16));
  int4_t va1 = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + c4 * 16));
  int4_t vb0 = *((const int4_t *)(B + (long)(n_base + r0) * GM_K + c4 * 16));
  int4_t vb1 = *((const int4_t *)(B + (long)(n_base + r0 + 64) * GM_K + c4 * 16));
  auto store4 = [&](unsigned int dst[128][16], int row, int4_t v) {{
    if (do_swap) v = (int4_t){{v[2], v[3], v[0], v[1]}};
    *((int4_t *)&dst[row][c_sw]) = v;
  }};
  store4(s_a, r0, va0); store4(s_a, r0 + 64, va1);
  store4(s_b, r0, vb0); store4(s_b, r0 + 64, vb1);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

  int l_sw = (((lane16 >> 1) & 3) * 2) ^ ((lane16 >> 3) & 1);
  int ra0 = wm * 32 + lane16, ra1 = ra0 + 16;
  int rb0 = wn * 64 + lane16;
  for (int k0 = 0; k0 < k_end; k0 += 64) {{
    int kn = k0 + 64;
    if (kn < k_end) {{
      va0 = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + kn + c4 * 16));
      va1 = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + kn + c4 * 16));
      vb0 = *((const int4_t *)(B + (long)(n_base + r0) * GM_K + kn + c4 * 16));
      vb1 = *((const int4_t *)(B + (long)(n_base + r0 + 64) * GM_K + kn + c4 * 16));
    }}

    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      int ko = ((ks * 2 + half) ^ l_sw) * 2;
      uint2_v a0 = *((const uint2_v *)&s_a[ra0][ko]);
      uint2_v a1 = *((const uint2_v *)&s_a[ra1][ko]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        uint2_v bj = *((const uint2_v *)&s_b[rb0 + j * 16][ko]);
        acc[0][j] = {wmma_fn}(a0, bj, acc[0][j]);
        acc[1][j] = {wmma_fn}(a1, bj, acc[1][j]);
      }}
    }}

    if (kn < k_end) {{
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
      store4(s_a, r0, va0); store4(s_a, r0 + 64, va1);
      store4(s_b, r0, vb0); store4(s_b, r0 + 64, vb1);
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }}
  }}

{epilogue}
}}
"""

def _gemm_nn_fp8_code(M: int, N: int, K: int, fuse_r2b: bool = False, inv_s: float = 256.0, fuse_r2b_fp8: bool = False,
                      add_c: bool = False) -> str:
  # C[M, N] = (sa*sb) * A_bf8[M, K] @ B_fp8[K, N] using 4x4 v_perm register transpose into bank-free s_b[128][17]!
  if fuse_r2b_fp8:
    args = "unsigned char *C_bf8, float *sc_out, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p, const unsigned char *H2_fp8, const float *h2_sc_p"
  elif fuse_r2b:
    args = "unsigned char *C_bf8, float *sc_out, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p, const short *H_in"
  else:
    args = "short *C, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p"
  if fuse_r2b_fp8:
    epilogue = f"""  if (bx_raw == 0 && by_raw == 0 && tid == 0) sc_out[0] = (1.0f / {inv_s:.1f}f);
  float sc_tot = sa_p[0] * sb_p[0] * {2.0 * inv_s:.1f}f * __builtin_sqrtf(h2_sc_p[0]);
  int er = tid >> 3; int ec = (tid & 7) * 16;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int u = 0; u < 4; u++) {{
    int row = er + u * 32;
    int4_t vh = *((const int4_t *)(H2_fp8 + (long)(m_base + row) * GM_N + n_base + ec));
    unsigned int *sp = (unsigned int *)&smem.u8[row][ec];
    sp[0] = (unsigned int)vh[0]; sp[1] = (unsigned int)vh[1];
    sp[2] = (unsigned int)vh[2]; sp[3] = (unsigned int)vh[3];
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int lc = wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {{
        int lr = wm * 32 + i * 16 + half * 8 + k;
        float h0 = __builtin_amdgcn_cvt_f32_fp8((unsigned int)smem.u8[lr][lc], 0);
        float h1 = __builtin_amdgcn_cvt_f32_fp8((unsigned int)smem.u8[lr + 1][lc], 0);
        float v0 = (h0 > 0.0f) ? (h0 * __builtin_amdgcn_rsqf(h0) * acc[i][j][k] * sc_tot) : 0.0f;
        float v1 = (h1 > 0.0f) ? (h1 * __builtin_amdgcn_rsqf(h1) * acc[i][j][k + 1] * sc_tot) : 0.0f;
        if (v0 > 50000.0f) v0 = 50000.0f; else if (v0 < -50000.0f) v0 = -50000.0f;
        if (v1 > 50000.0f) v1 = 50000.0f; else if (v1 < -50000.0f) v1 = -50000.0f;
        unsigned int pk = __builtin_amdgcn_cvt_pk_bf8_f32(v0, v1, 0, false);
        smem.u8[lr][lc]     = (unsigned char)(pk & 0xffu);
        smem.u8[lr + 1][lc] = (unsigned char)((pk >> 8) & 0xffu);
      }}
    }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int u = 0; u < 4; u++) {{
    int row = er + u * 32;
    const unsigned int *sp = (const unsigned int *)&smem.u8[row][ec];
    int4_t vo = {{(int)sp[0], (int)sp[1], (int)sp[2], (int)sp[3]}};
    *((int4_t *)(C_bf8 + (long)(m_base + row) * GM_N + n_base + ec)) = vo;
  }}"""
  elif fuse_r2b:
    epilogue = f"""  if (bx_raw == 0 && by_raw == 0 && tid == 0) sc_out[0] = (1.0f / {inv_s:.1f}f);
  float sc_tot = sa_p[0] * sb_p[0] * {2.0 * inv_s:.1f}f;
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        long off = (long)c_row * GM_N + c_col;
        float hv = bf16_to_f32(H_in[off]);
        float v = (hv > 0.0f) ? (hv * acc[i][j][k] * sc_tot) : 0.0f;
        if (v > 50000.0f) v = 50000.0f; else if (v < -50000.0f) v = -50000.0f;
        unsigned int pk = __builtin_amdgcn_cvt_pk_bf8_f32(v, 0.0f, 0, false);
        C_bf8[off] = (unsigned char)(pk & 0xffu);
      }}
    }}"""
  else:
    store_c = ("long off = (long)c_row * GM_N + c_col;\n        C[off] = f32_to_bf16(bf16_to_f32(C[off]) + acc[i][j][k] * sc);"
               if add_c else "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k] * sc);")
    epilogue = f"""  float sc = sa_p[0] * sb_p[0];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {store_c}
      }}
    }}"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_nn_fp8({args}) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int nx = GM_N / 128; int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int grp = (GM_K >= 4096 && nx <= 8) ? 16 : 8; int grp_sz = grp * nx;
  int g_id = lin / grp_sz; int rem = lin - g_id * grp_sz;
  int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
  int by = g_id * grp + (rem % g_rows);
  int bx = rem / g_rows;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) union {{
    struct {{ unsigned int a[128][17]; unsigned int b[128][17]; }} ab;
    unsigned char u8[128][132];
    short s16[64][136];
  }} smem;
  unsigned int (&s_a)[128][17] = smem.ab.a;
  unsigned int (&s_b)[128][17] = smem.ab.b;

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;
  int r0 = tid >> 2; int c0 = (tid & 3) * 4;
  int col4 = lane * 4;

  auto store_b_t = [&](unsigned int b0, unsigned int b1, unsigned int b2, unsigned int b3, int k_slot) {{
    unsigned int a0 = __builtin_amdgcn_perm(b1, b0, 0x05010400);
    unsigned int a1 = __builtin_amdgcn_perm(b1, b0, 0x07030602);
    unsigned int c0p = __builtin_amdgcn_perm(b3, b2, 0x05010400);
    unsigned int c1p = __builtin_amdgcn_perm(b3, b2, 0x07030602);
    s_b[col4 + 0][k_slot] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
    s_b[col4 + 1][k_slot] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
    s_b[col4 + 2][k_slot] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
    s_b[col4 + 3][k_slot] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
  }};

  int4_t va0 = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + c0 * 4));
  int4_t va1 = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + c0 * 4));
  int kb0 = warp * 4, kb1 = 32 + warp * 4;
  unsigned int b00 = *(const unsigned int *)(B + (long)(kb0 + 0) * GM_N + n_base + col4);
  unsigned int b01 = *(const unsigned int *)(B + (long)(kb0 + 1) * GM_N + n_base + col4);
  unsigned int b02 = *(const unsigned int *)(B + (long)(kb0 + 2) * GM_N + n_base + col4);
  unsigned int b03 = *(const unsigned int *)(B + (long)(kb0 + 3) * GM_N + n_base + col4);
  unsigned int b10 = *(const unsigned int *)(B + (long)(kb1 + 0) * GM_N + n_base + col4);
  unsigned int b11 = *(const unsigned int *)(B + (long)(kb1 + 1) * GM_N + n_base + col4);
  unsigned int b12 = *(const unsigned int *)(B + (long)(kb1 + 2) * GM_N + n_base + col4);
  unsigned int b13 = *(const unsigned int *)(B + (long)(kb1 + 3) * GM_N + n_base + col4);
  {{
    const unsigned int *pa0 = (const unsigned int *)&va0, *pa1 = (const unsigned int *)&va1;
    #pragma unroll
    for (int u = 0; u < 4; u++) {{ s_a[r0][c0 + u] = pa0[u]; s_a[r0 + 64][c0 + u] = pa1[u]; }}
    store_b_t(b00, b01, b02, b03, warp);
    store_b_t(b10, b11, b12, b13, warp + 8);
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

  for (int k0 = 0; k0 < GM_K; k0 += 64) {{
    int kn = k0 + 64;
    if (kn < GM_K) {{
      va0 = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + kn + c0 * 4));
      va1 = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + kn + c0 * 4));
      int nkb0 = kn + warp * 4, nkb1 = kn + 32 + warp * 4;
      b00 = *(const unsigned int *)(B + (long)(nkb0 + 0) * GM_N + n_base + col4);
      b01 = *(const unsigned int *)(B + (long)(nkb0 + 1) * GM_N + n_base + col4);
      b02 = *(const unsigned int *)(B + (long)(nkb0 + 2) * GM_N + n_base + col4);
      b03 = *(const unsigned int *)(B + (long)(nkb0 + 3) * GM_N + n_base + col4);
      b10 = *(const unsigned int *)(B + (long)(nkb1 + 0) * GM_N + n_base + col4);
      b11 = *(const unsigned int *)(B + (long)(nkb1 + 1) * GM_N + n_base + col4);
      b12 = *(const unsigned int *)(B + (long)(nkb1 + 2) * GM_N + n_base + col4);
      b13 = *(const unsigned int *)(B + (long)(nkb1 + 3) * GM_N + n_base + col4);
    }}

    #pragma unroll
    for (int ks = 0; ks < 16; ks += 4) {{
      int ko = ks + half;
      int ra0 = wm * 32 + lane16, ra1 = wm * 32 + 16 + lane16;
      uint2_v a0 = {{s_a[ra0][ko], s_a[ra0][ko + 2]}};
      uint2_v a1 = {{s_a[ra1][ko], s_a[ra1][ko + 2]}};
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        int rb = wn * 64 + j * 16 + lane16;
        uint2_v bj = {{s_b[rb][ko], s_b[rb][ko + 2]}};
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}

    if (kn < GM_K) {{
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
      const unsigned int *pa0 = (const unsigned int *)&va0, *pa1 = (const unsigned int *)&va1;
      #pragma unroll
      for (int u = 0; u < 4; u++) {{ s_a[r0][c0 + u] = pa0[u]; s_a[r0 + 64][c0 + u] = pa1[u]; }}
      store_b_t(b00, b01, b02, b03, warp);
      store_b_t(b10, b11, b12, b13, warp + 8);
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }}
  }}

{epilogue}
}}
"""

def _gemm_tn_fp8_code(M: int, N: int, K: int, SK: int, acc_f32: bool = False, dyn_m: bool = False) -> str:
  # Split-AB Double-Buffered BK=32 FP8 TN GEMM with L2 tile swizzle:
  # tid 0..127 load A (32x128) via 4 uint2_v, tid 128..255 load B (32x128) via 4 uint2_v -> 4 loads/thread, 1 barrier/iter!
  k_per = K // SK
  assert k_per % 32 == 0
  out_ty = "float" if (SK > 1 or acc_f32) else "short"
  keep_arg = ", const float *cmeta" if dyn_m else ""
  keep_load = ""
  if acc_f32:
    store_line = "__atomic_fetch_add(&C[(long)c_row * GM_N + c_col], acc[i][j][k] * sc, __ATOMIC_RELAXED);"
  elif SK > 1:
    store_line = "C[base_out + (long)c_row * GM_N + c_col] = acc[i][j][k] * sc;"
  else:
    store_line = "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k] * sc);"
  if k_per % 64 == 0:
    BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}
#define GM_KPER {k_per}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_tn_fp8({out_ty} *C, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p{keep_arg}) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  int nx = GM_N / 128; int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int bx, by;
  if (ny > nx && nx <= 8) {{
    int grp = (nx < 4) ? nx : 4; int grp_sz = grp * ny;
    int g_id = lin / grp_sz; int rem = lin - g_id * grp_sz;
    int g_cols = (g_id * grp + grp <= nx) ? grp : (nx - g_id * grp);
    bx = g_id * grp + (rem % g_cols);
    by = rem / g_cols;
  }} else {{
    int grp = (nx <= 8) ? ny : 4; int grp_sz = grp * nx;
    int g_id = lin / grp_sz; int rem = lin - g_id * grp_sz;
    int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
    by = g_id * grp + (rem % g_rows);
    bx = rem / g_rows;
  }}

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  int is_b = tid >> 7;
  int hw = (tid & 127) >> 3;
  int hw_sw = (hw & ~3) | ((hw & 1) << 1) | ((hw & 2) >> 1);
  int col16 = (tid & 7) * 16;

  // Zero-bank-conflict 16KB XOR16 LDS (+19-24% on RDNA4!)
  __attribute__((shared, aligned(32))) unsigned int s_ab[2][128][16];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;{" if (m_base >= (int)cmeta[2]) return;" if dyn_m else ""}
  int k_start = bz * GM_KPER; int k_end = k_start + GM_KPER;
  const unsigned char *src_ptr = is_b ? (B + n_base + col16) : (A + m_base + col16);
  long src_stride = is_b ? (long)GM_N : (long)GM_M;

  auto do_perm = [&](int4_t v0, int4_t v1, int4_t v2, int4_t v3, unsigned int out[4], int u) {{
    unsigned int x0 = (unsigned int)v0[u], x1 = (unsigned int)v1[u], x2 = (unsigned int)v2[u], x3 = (unsigned int)v3[u];
    unsigned int a0 = __builtin_amdgcn_perm(x1, x0, 0x05010400);
    unsigned int a1 = __builtin_amdgcn_perm(x1, x0, 0x07030602);
    unsigned int c0 = __builtin_amdgcn_perm(x3, x2, 0x05010400);
    unsigned int c1 = __builtin_amdgcn_perm(x3, x2, 0x07030602);
    out[0] = __builtin_amdgcn_perm(c0, a0, 0x05040100);
    out[1] = __builtin_amdgcn_perm(c0, a0, 0x07060302);
    out[2] = __builtin_amdgcn_perm(c1, a1, 0x05040100);
    out[3] = __builtin_amdgcn_perm(c1, a1, 0x07060302);
  }};
  auto write_16 = [&](unsigned int p[4][4]) {{
    int c1 = hw_sw & 1; int c2 = (hw_sw >> 1) ^ (tid & 7);
    int par = hw & 1;
    #pragma unroll
    for (int u = 0; u < 4; u++) {{
      int r_b = col16 + u * 4;
      int col_lo = c1 | ((c2 ^ (u * 2)) << 1);
      int col_hi = c1 | ((c2 ^ (u * 2 + 1)) << 1);
      if (par == 0) {{
        s_ab[is_b][r_b + 0][col_lo] = p[u][0];
        s_ab[is_b][r_b + 1][col_lo] = p[u][1];
        s_ab[is_b][r_b + 2][col_hi] = p[u][2];
        s_ab[is_b][r_b + 3][col_hi] = p[u][3];
      }} else {{
        s_ab[is_b][r_b + 1][col_lo] = p[u][1];
        s_ab[is_b][r_b + 0][col_lo] = p[u][0];
        s_ab[is_b][r_b + 3][col_hi] = p[u][3];
        s_ab[is_b][r_b + 2][col_hi] = p[u][2];
      }}
    }}
  }};

  const unsigned char *pS = src_ptr + (long)(k_start + hw * 4) * src_stride;
  int4_t v0 = *((const int4_t *)(pS + 0 * src_stride));
  int4_t v1 = *((const int4_t *)(pS + 1 * src_stride));
  int4_t v2 = *((const int4_t *)(pS + 2 * src_stride));
  int4_t v3 = *((const int4_t *)(pS + 3 * src_stride));
  unsigned int p[4][4];
  #pragma unroll
  for (int u = 0; u < 4; u++) do_perm(v0, v1, v2, v3, p[u], u);
  write_16(p);
  {BAR}
  pS += 64 * src_stride;

  int ra0 = wm * 32 + lane16, ra1 = ra0 + 16;
  int rb_base = wn * 64 + lane16;
  int l16_h = (lane16 >> 1) & 7;
  int a0_sw = l16_h ^ (wm * 2);
  int a1_sw = l16_h ^ (wm * 2 + 1);
  int b_sw0 = l16_h ^ (wn * 4);

  #pragma nounroll
  for (int k0 = k_start + 64; k0 < k_end; k0 += 64) {{
    v0 = *((const int4_t *)(pS + 0 * src_stride));
    v1 = *((const int4_t *)(pS + 1 * src_stride));
    v2 = *((const int4_t *)(pS + 2 * src_stride));
    v3 = *((const int4_t *)(pS + 3 * src_stride));
    pS += 64 * src_stride;
    #pragma unroll
    for (int ks = 0; ks < 4; ks++) {{
      int k2 = ks * 2 + half;
      uint2_v va0 = *((const uint2_v *)&s_ab[0][ra0][(k2 ^ a0_sw) << 1]);
      uint2_v va1 = *((const uint2_v *)&s_ab[0][ra1][(k2 ^ a1_sw) << 1]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        uint2_v bj = *((const uint2_v *)&s_ab[1][rb_base + j * 16][(k2 ^ (b_sw0 ^ j)) << 1]);
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(va0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(va1, bj, acc[1][j]);
      }}
      do_perm(v0, v1, v2, v3, p[ks], ks);
    }}
    {BAR}
    write_16(p);
    {BAR}
  }}
  #pragma unroll
  for (int ks = 0; ks < 4; ks++) {{
    int k2 = ks * 2 + half;
    uint2_v va0 = *((const uint2_v *)&s_ab[0][ra0][(k2 ^ a0_sw) << 1]);
    uint2_v va1 = *((const uint2_v *)&s_ab[0][ra1][(k2 ^ a1_sw) << 1]);
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      uint2_v bj = *((const uint2_v *)&s_ab[1][rb_base + j * 16][(k2 ^ (b_sw0 ^ j)) << 1]);
      acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(va0, bj, acc[0][j]);
      acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(va1, bj, acc[1][j]);
    }}
  }}

  float sc = sa_p[0] * sb_p[0];
{keep_load}  long base_out = (long)bz * GM_M * GM_N;
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {store_line}
      }}
    }}
}}
"""
  return _FA_COMMON_HEADER + f"""
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}
#define GM_KPER {k_per}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void gemm_tn_fp8({out_ty} *C, const unsigned char *A, const unsigned char *B, const float *sa_p, const float *sb_p{keep_arg}) {{
  int bx_raw = __builtin_amdgcn_workgroup_id_x();
  int by_raw = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  int nx = GM_N / 128; int ny = GM_M / 128;
  int lin = by_raw * nx + bx_raw;
  int bx, by;
  if (ny > nx && nx <= 8) {{
    int grp = (nx < 4) ? nx : 4; int grp_sz = grp * ny;
    int g_id = lin / grp_sz; int rem = lin - g_id * grp_sz;
    int g_cols = (g_id * grp + grp <= nx) ? grp : (nx - g_id * grp);
    bx = g_id * grp + (rem % g_cols);
    by = rem / g_cols;
  }} else {{
    int grp = (nx <= 8) ? ny : 4; int grp_sz = grp * nx;
    int g_id = lin / grp_sz; int rem = lin - g_id * grp_sz;
    int g_rows = (g_id * grp + grp <= ny) ? grp : (ny - g_id * grp);
    by = g_id * grp + (rem % g_rows);
    bx = rem / g_rows;
  }}

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  int is_b = tid >> 7;
  int hw = (tid & 127) >> 4;
  int col8 = (tid & 15) * 8;

  __attribute__((shared, aligned(32))) unsigned int s_ab[2][2][128][9];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;{" if (m_base >= (int)cmeta[2]) return;" if dyn_m else ""}
  int k_start = bz * GM_KPER; int k_end = k_start + GM_KPER;
  const unsigned char *src_ptr = is_b ? (B + n_base + col8) : (A + m_base + col8);
  long src_stride = is_b ? (long)GM_N : (long)GM_M;

  auto store_t8 = [&](int buf, uint2_v v0, uint2_v v1, uint2_v v2, uint2_v v3) {{
    unsigned int a0 = __builtin_amdgcn_perm(v1[0], v0[0], 0x05010400);
    unsigned int a1 = __builtin_amdgcn_perm(v1[0], v0[0], 0x07030602);
    unsigned int c0p = __builtin_amdgcn_perm(v3[0], v2[0], 0x05010400);
    unsigned int c1p = __builtin_amdgcn_perm(v3[0], v2[0], 0x07030602);
    s_ab[buf][is_b][col8 + 0][hw] = __builtin_amdgcn_perm(c0p, a0, 0x05040100);
    s_ab[buf][is_b][col8 + 1][hw] = __builtin_amdgcn_perm(c0p, a0, 0x07060302);
    s_ab[buf][is_b][col8 + 2][hw] = __builtin_amdgcn_perm(c1p, a1, 0x05040100);
    s_ab[buf][is_b][col8 + 3][hw] = __builtin_amdgcn_perm(c1p, a1, 0x07060302);
    unsigned int e0 = __builtin_amdgcn_perm(v1[1], v0[1], 0x05010400);
    unsigned int e1 = __builtin_amdgcn_perm(v1[1], v0[1], 0x07030602);
    unsigned int f0p = __builtin_amdgcn_perm(v3[1], v2[1], 0x05010400);
    unsigned int f1p = __builtin_amdgcn_perm(v3[1], v2[1], 0x07030602);
    s_ab[buf][is_b][col8 + 4][hw] = __builtin_amdgcn_perm(f0p, e0, 0x05040100);
    s_ab[buf][is_b][col8 + 5][hw] = __builtin_amdgcn_perm(f0p, e0, 0x07060302);
    s_ab[buf][is_b][col8 + 6][hw] = __builtin_amdgcn_perm(f1p, e1, 0x05040100);
    s_ab[buf][is_b][col8 + 7][hw] = __builtin_amdgcn_perm(f1p, e1, 0x07060302);
  }};

  int kb = k_start + hw * 4;
  uint2_v v0 = *(const uint2_v *)(src_ptr + (long)(kb + 0) * src_stride);
  uint2_v v1 = *(const uint2_v *)(src_ptr + (long)(kb + 1) * src_stride);
  uint2_v v2 = *(const uint2_v *)(src_ptr + (long)(kb + 2) * src_stride);
  uint2_v v3 = *(const uint2_v *)(src_ptr + (long)(kb + 3) * src_stride);
  store_t8(0, v0, v1, v2, v3);
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

  int buf = 0;
  for (int k0 = k_start; k0 < k_end; k0 += 32) {{
    int kn = k0 + 32;
    if (kn < k_end) {{
      int nkb = kn + hw * 4;
      v0 = *(const uint2_v *)(src_ptr + (long)(nkb + 0) * src_stride);
      v1 = *(const uint2_v *)(src_ptr + (long)(nkb + 1) * src_stride);
      v2 = *(const uint2_v *)(src_ptr + (long)(nkb + 2) * src_stride);
      v3 = *(const uint2_v *)(src_ptr + (long)(nkb + 3) * src_stride);
    }}
    #pragma unroll
    for (int ks = 0; ks < 8; ks += 4) {{
      int ko = ks + half;
      int ra0 = wm * 32 + lane16, ra1 = wm * 32 + 16 + lane16;
      uint2_v va0 = {{s_ab[buf][0][ra0][ko], s_ab[buf][0][ra0][ko + 2]}};
      uint2_v va1 = {{s_ab[buf][0][ra1][ko], s_ab[buf][0][ra1][ko + 2]}};
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        int rb = wn * 64 + j * 16 + lane16;
        uint2_v bj = {{s_ab[buf][1][rb][ko], s_ab[buf][1][rb][ko + 2]}};
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(va0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf8_fp8_w32_gfx12(va1, bj, acc[1][j]);
      }}
    }}
    if (kn < k_end) {{
      buf ^= 1;
      store_t8(buf, v0, v1, v2, v3);
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }}
  }}

  float sc = sa_p[0] * sb_p[0];
{keep_load}  long base_out = (long)bz * GM_M * GM_N;
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {store_line}
      }}
    }}
}}
"""

def _use_c3_nt_256x256(arch: str, M: int, N: int, K: int, allow_ntail: bool = False) -> bool:
  n_ok = (N % 128 == 0) if allow_ntail else (N % 256 == 0)
  return (_is_cdna3(arch) and os.environ.get("C3_NT_256X256", "1") != "0" and
          M >= 4096 and M % 256 == 0 and N >= 768 and n_ok and K >= 768 and K % 128 == 0)

def _use_c3_tn_256x256(arch: str, M: int, N: int, K: int, SK: int) -> bool:
  return (_is_cdna3(arch) and os.environ.get("C3_TN_256X256", "1") != "0" and
          M >= 768 and M % 128 == 0 and N >= 768 and N % 256 == 0 and (K // SK) % 128 == 0)

def _gnt_fp8(arch: str, M: int, N: int, K: int, **kw) -> tuple[str, tuple[int, int], tuple[int]]:
  plain_nt = not (kw.get("emit_amax", False) or kw.get("fuse_r2e4", False) or kw.get("fuse_resid", False) or kw.get("fuse_r2b_fp8", False))
  if _use_c3_nt_256x256(arch, M, N, K, allow_ntail=plain_nt):
    code = cdna3_gemm_nt_fp8_256x256_code(M, N, K, **kw)
    return code, ((N + 255) // 256, M // 256), (512,)
  code = cdna3_gemm_nt_fp8_code(M, N, K, **kw) if _is_cdna3(arch) else _gemm_nt_fp8_code(M, N, K, **kw)
  return code, (N // 128, M // 128), (256,)

def _gnn_fp8(arch: str, M: int, N: int, K: int, **kw) -> str:
  return cdna3_gemm_nn_fp8_code(M, N, K, **kw) if _is_cdna3(arch) else _gemm_nn_fp8_code(M, N, K, **kw)
def _gtn_fp8(arch: str, M: int, N: int, K: int, SK: int, **kw) -> tuple[str, tuple[int, ...], tuple[int]]:
  if _use_c3_tn_256x256(arch, M, N, K, SK):
    return cdna3_gemm_tn_fp8_256x256_code(M, N, K, SK, **kw), ((N // 256) * ((M + 255) // 256) * SK,), (512,)
  code = cdna3_gemm_tn_fp8_code(M, N, K, SK, **kw) if _is_cdna3(arch) else _gemm_tn_fp8_code(M, N, K, SK, **kw)
  return code, (N // 128, M // 128, SK), (256,)

def _gemm_nt_fp8_raw_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_nt_fp8_raw_dynn_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, cmeta:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, dyn_n=True)
  return _compile_hip_uop(f"gemm_nt_fp8dn_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb, cmeta), gsz, lsz)

def _gemm_nt_fp8_prg(c:UOp, _x:UOp, _w:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_nt_fp8_sink_prg(c:UOp, _x:UOp, _w:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, _sink:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_nn_fp8_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  return _compile_hip_uop(f"gemm_nn_fp8_{M}_{N}_{K}", _gnn_fp8(arch, M, N, K, fuse_r2b=False), arch,
                          (c, a, b, sa, sb), (N // 128, M // 128), (256,))

def _gemm_nn_fp8_add_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  return _compile_hip_uop(f"gemm_nn_fp8_add_{M}_{N}_{K}", _gnn_fp8(arch, M, N, K, fuse_r2b=False, add_c=True), arch,
                          (c, a, b, sa, sb), (N // 128, M // 128), (256,))

def _gemm_nn_fp8_r2b_prg(c:UOp, sc_out:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, h:UOp, arch:str, M:int, N:int, K:int, inv_s:float = 256.0):
  return _compile_hip_uop(f"gemm_nn_fp8_r2b{int(inv_s)}_{M}_{N}_{K}", _gnn_fp8(arch, M, N, K, fuse_r2b=True, inv_s=inv_s), arch,
                          (c, sc_out, a, b, sa, sb, h), (N // 128, M // 128), (256,))

def _gemm_nn_fp8_r2b_fp8_prg(c:UOp, sc_out:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, h2f:UOp, h2s:UOp, arch:str, M:int, N:int, K:int, inv_s:float = 256.0):
  return _compile_hip_uop(f"gemm_nn_fp8_r2bf8_{int(inv_s)}_{M}_{N}_{K}", _gnn_fp8(arch, M, N, K, fuse_r2b=False, inv_s=inv_s, fuse_r2b_fp8=True), arch,
                          (c, sc_out, a, b, sa, sb, h2f, h2s), (N // 128, M // 128), (256,))

def _gemm_nt_bf8_prg(c:UOp, a:UOp, b_t:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  if _use_c3_nt_256x256(arch, M, N, K):
    return _compile_hip_uop(f"gemm_nt_bf8_256x256_{M}_{N}_{K}", cdna3_gemm_nt_fp8_256x256_code(M, N, K, a_bf8=True), arch,
                            (c, a, b_t, sa, sb), (N // 256, M // 256), (512,))
  code = cdna3_gemm_nt_fp8_code(M, N, K, a_bf8=True) if _is_cdna3(arch) else _gemm_nt_fp8_code(M, N, K, a_bf8=True)
  return _compile_hip_uop(f"gemm_nt_bf8_{M}_{N}_{K}", code, arch, (c, a, b_t, sa, sb), (N // 128, M // 128), (256,))

def _gemm_nt_bf8_dynk_prg(c:UOp, a:UOp, b_t:UOp, sa:UOp, sb:UOp, cmeta:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, a_bf8=True, dyn_k=True)
  return _compile_hip_uop(f"gemm_nt_bf8dk_{M}_{N}_{K}", code, arch, (c, a, b_t, sa, sb, cmeta), gsz, lsz)

def _gemm_nt_bf8_r2b_fp8_prg(c:UOp, sc_out:UOp, a:UOp, b_t:UOp, sa:UOp, sb:UOp, h2f:UOp, h2s:UOp, arch:str, M:int, N:int, K:int, inv_s:float = 256.0):
  if _use_c3_nt_256x256(arch, M, N, K):
    return _compile_hip_uop(f"gemm_nt_bf8_256x256_r2bf8_{int(inv_s)}_{M}_{N}_{K}",
                            cdna3_gemm_nt_fp8_256x256_code(M, N, K, a_bf8=True, fuse_r2b_fp8=True, inv_s=inv_s), arch,
                            (c, sc_out, a, b_t, sa, sb, h2f, h2s), (N // 256, M // 256), (512,))
  code = (cdna3_gemm_nt_fp8_code(M, N, K, a_bf8=True, fuse_r2b_fp8=True, inv_s=inv_s) if _is_cdna3(arch)
          else _gemm_nt_fp8_code(M, N, K, a_bf8=True, fuse_r2b_fp8=True, inv_s=inv_s))
  return _compile_hip_uop(f"gemm_nt_bf8_r2bf8_{int(inv_s)}_{M}_{N}_{K}", code, arch,
                          (c, sc_out, a, b_t, sa, sb, h2f, h2s), (N // 128, M // 128), (256,))

def _gemm_nt_fp8_amax_prg(c:UOp, part:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, emit_amax=True)
  return _compile_hip_uop(f"gemm_nt_fp8_amax_{M}_{N}_{K}", code, arch, (c, part, a, b, sa, sb), gsz, lsz)

def _gemm_nt_fp8_r2e4_prg(h2f:UOp, part:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, h2s:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, emit_amax=False, fuse_r2e4=True)
  return _compile_hip_uop(f"gemm_nt_fp8_r2e4_{M}_{N}_{K}", code, arch, (h2f, part, a, b, sa, sb, h2s), gsz, lsz)

def _update_post_sc_code(n_part: int, headroom: float = 1.05, fp8_max: float = 448.0, min_sc: float = 1e-6) -> str:
  mul = headroom / fp8_max
  return _FA_COMMON_HEADER + f"""
#define UPS_N {n_part}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void update_post_sc(float *sc_buf, const float *part) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  float mx = 0.0f;
  for (int i = tid; i < UPS_N; i += 256) {{
    float v = part[i];
    if (v > mx) mx = v;
  }}
  __attribute__((shared, aligned(16))) float s_m[256];
  s_m[tid] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  #pragma unroll
  for (int st = 128; st > 0; st >>= 1) {{
    if (tid < st) {{
      float o = s_m[tid + st];
      if (o > s_m[tid]) s_m[tid] = o;
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
  if (tid == 0) {{
    float m = s_m[0];
    if (m > 0.0f) {{
      float ns = m * {mul:.10e}f;
      if (ns < {min_sc:.10e}f) ns = {min_sc:.10e}f;
      sc_buf[0] = ns;
    }}
  }}
}}
"""

def _update_post_sc_prg(sc_buf:UOp, part:UOp, arch:str, n_part:int):
  e4_max = 240.0 if _is_cdna3(arch) else 448.0
  return _compile_hip_uop(f"upd_post_sc_{n_part}", _update_post_sc_code(n_part, headroom=1.05, fp8_max=e4_max, min_sc=1e-6), arch, (sc_buf, part), (1,), (256,))

def _gemm_tn_fp8_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int, SK:int):
  code, gsz, lsz = _gtn_fp8(arch, M, N, K, SK, acc_f32=False)
  return _compile_hip_uop(f"gemm_tn_fp8_{M}_{N}_{K}_{SK}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_tn_fp8_skbf16_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int, SK:int):
  code, gsz, lsz = _gtn_fp8(arch, M, N, K, SK, acc_f32=False, sk_bf16=True)
  return _compile_hip_uop(f"gemm_tn_fp8b16_{M}_{N}_{K}_{SK}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_tn_fp8_dynm_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, cmeta:UOp, arch:str, M:int, N:int, K:int, SK:int):
  code, gsz, lsz = _gtn_fp8(arch, M, N, K, SK, acc_f32=False, dyn_m=True)
  return _compile_hip_uop(f"gemm_tn_fp8dm_{M}_{N}_{K}_{SK}", code, arch, (c, a, b, sa, sb, cmeta), gsz, lsz)

def _gemm_tn_acc_fp8_prg(c:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gtn_fp8(arch, M, N, K, 1, acc_f32=True)
  return _compile_hip_uop(f"gemm_tn_acc_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _relu2_fp8_quant_code(n_vec8: int, n_wg: int, n_part: int = 256, e4_max: float = 440.0) -> str:
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
#define F8_NWG {n_wg}
#define F8_NP {n_part}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void relu2_fp8_quant_p2(unsigned char *out, float *scale_out, const short *h, const float *part) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float mx = 0.0f;
  for (int i = tid; i < F8_NP; i += 256) {{ float p = part[i]; if (p > mx) mx = p; }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  __attribute__((shared, aligned(16))) float s_inv;
  if (lane == 0) s_w[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (s_w[w] > amax) amax = s_w[w];
    float sc = (amax > 1e-12f) ? (amax * (1.0f / {e4_max:.1f}f)) : 1.0f;
    float inv_s = (amax > 1e-12f) ? ({e4_max:.1f}f / amax) : 0.0f;
    s_inv = inv_s;
    if (wg == 0) scale_out[0] = sc;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_s = s_inv;
  auto r2 = [&](short sv) -> float {{
    float f = bf16_to_f32(sv);
    if (f <= 0.0f) return 0.0f;
    float v = f * f * inv_s;
    return (v > {e4_max:.1f}f) ? {e4_max:.1f}f : v;
  }};
  for (int idx = wg * 256 + tid; idx < F8_N; idx += F8_NWG * 256) {{
    int4_t v = ((const int4_t *)h)[idx];
    const short *s = (const short *)&v;
    unsigned int u0 = __builtin_amdgcn_cvt_pk_fp8_f32(r2(s[0]), r2(s[1]), 0, false);
    u0 = __builtin_amdgcn_cvt_pk_fp8_f32(r2(s[2]), r2(s[3]), u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_fp8_f32(r2(s[4]), r2(s[5]), 0, false);
    u1 = __builtin_amdgcn_cvt_pk_fp8_f32(r2(s[6]), r2(s[7]), u1, true);
    ((uint2_v *)out)[idx] = (uint2_v){{u0, u1}};
  }}
}}
"""

def _relu2_bwd_bf8_absmax_code(n_vec8: int) -> str:
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void relu2_bwd_bf8_amax_p1(float *part, const short *dh2, const short *h) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float mx = 0.0f;
  for (int idx = wg * 256 + tid; idx < F8_N; idx += 256 * 256) {{
    int4_t vd = ((const int4_t *)dh2)[idx];
    int4_t vh = ((const int4_t *)h)[idx];
    const short *sd = (const short *)&vd;
    const short *sh = (const short *)&vh;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float hv = bf16_to_f32(sh[i]);
      if (hv > 0.0f) {{
        float g = 2.0f * hv * bf16_to_f32(sd[i]);
        float a = (g < 0.0f) ? -g : g;
        if (a > mx) mx = a;
      }}
    }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  if (lane == 0) s_w[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float m = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (s_w[w] > m) m = s_w[w];
    part[wg] = m;
  }}
}}
"""

def _relu2_bwd_bf8_quant_code(n_vec8: int, n_wg: int) -> str:
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define F8_N {n_vec8}
#define F8_NWG {n_wg}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void relu2_bwd_bf8_quant_p2(unsigned char *out, float *scale_out, const short *dh2, const short *h, const float *part) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float mx = part[tid];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    float o = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, mx)));
    if (o > mx) mx = o;
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  __attribute__((shared, aligned(16))) float s_inv;
  if (lane == 0) s_w[warp] = mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) if (s_w[w] > amax) amax = s_w[w];
    float sc = (amax > 1e-12f) ? (amax * (1.0f / 50000.0f)) : 1.0f;
    float inv_s = (amax > 1e-12f) ? (50000.0f / amax) : 0.0f;
    s_inv = inv_s;
    if (wg == 0) scale_out[0] = sc;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float inv_s = s_inv;
  auto r2b = [&](short sdv, short shv) -> float {{
    float hv = bf16_to_f32(shv);
    if (hv <= 0.0f) return 0.0f;
    float v = 2.0f * hv * bf16_to_f32(sdv) * inv_s;
    return (v > 50000.0f) ? 50000.0f : ((v < -50000.0f) ? -50000.0f : v);
  }};
  for (int idx = wg * 256 + tid; idx < F8_N; idx += F8_NWG * 256) {{
    int4_t vd = ((const int4_t *)dh2)[idx];
    int4_t vh = ((const int4_t *)h)[idx];
    const short *sd = (const short *)&vd;
    const short *sh = (const short *)&vh;
    unsigned int u0 = __builtin_amdgcn_cvt_pk_bf8_f32(r2b(sd[0], sh[0]), r2b(sd[1], sh[1]), 0, false);
    u0 = __builtin_amdgcn_cvt_pk_bf8_f32(r2b(sd[2], sh[2]), r2b(sd[3], sh[3]), u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_bf8_f32(r2b(sd[4], sh[4]), r2b(sd[5], sh[5]), 0, false);
    u1 = __builtin_amdgcn_cvt_pk_bf8_f32(r2b(sd[6], sh[6]), r2b(sd[7], sh[7]), u1, true);
    ((uint2_v *)out)[idx] = (uint2_v){{u0, u1}};
  }}
}}
"""

def _relu2_fp8_quant_prg(out:UOp, sc:UOp, h:UOp, part:UOp, arch:str, n_vec8:int, n_part:int = 256):
  n_wg = min(512, (n_vec8 + 255) // 256)
  e4_max = 232.0 if _is_cdna3(arch) else 440.0
  return _compile_hip_uop(f"r2_fp8_q_{n_vec8}_{n_part}", _relu2_fp8_quant_code(n_vec8, n_wg, n_part, e4_max=e4_max), arch, (out, sc, h, part), (n_wg,), (256,))

def _relu2_bwd_bf8_absmax_prg(part:UOp, dh2:UOp, h:UOp, arch:str, n_vec8:int):
  return _compile_hip_uop(f"r2b_bf8_amax_{n_vec8}", _relu2_bwd_bf8_absmax_code(n_vec8), arch, (part, dh2, h), (256,), (256,))

def _relu2_bwd_bf8_quant_prg(out:UOp, sc:UOp, dh2:UOp, h:UOp, part:UOp, arch:str, n_vec8:int):
  n_wg = min(512, (n_vec8 + 255) // 256)
  return _compile_hip_uop(f"r2b_bf8_q_{n_vec8}", _relu2_bwd_bf8_quant_code(n_vec8, n_wg), arch,
                          (out, sc, dh2, h, part), (n_wg,), (256,))

def _rms_norm_fp8_fwd_code(N_rows: int, D: int, x_inv: float = 16.0, e4_max: float = 440.0, emit_bf16: bool = False) -> str:
  # Single-pass vectorized RMSNorm -> FP8 (E4M3) [+ optional BF16] with static scale 1/x_inv
  assert D % 256 == 0
  EV = D // 256
  sc_val = 1.0 / x_inv
  bf16_arg = "short *out_bf16, " if emit_bf16 else ""
  bf16_ptr = "  int4_t *obp = (int4_t *)(out_bf16 + (long)row * RN_D);\n" if emit_bf16 else ""
  bf16_emit = """    int4_t vb; short *sb = (short *)&vb;
    sb[0] = f32_to_bf16(bf16_to_f32(s[0]) * inv); sb[1] = f32_to_bf16(bf16_to_f32(s[1]) * inv);
    sb[2] = f32_to_bf16(bf16_to_f32(s[2]) * inv); sb[3] = f32_to_bf16(bf16_to_f32(s[3]) * inv);
    sb[4] = f32_to_bf16(bf16_to_f32(s[4]) * inv); sb[5] = f32_to_bf16(bf16_to_f32(s[5]) * inv);
    sb[6] = f32_to_bf16(bf16_to_f32(s[6]) * inv); sb[7] = f32_to_bf16(bf16_to_f32(s[7]) * inv);
    obp[e * 32 + lane] = vb;\n""" if emit_bf16 else ""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_fp8_fwd({bf16_arg}unsigned char *out_fp8, float *scale_out, float *rstd, const short *x) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  if (wg == 0 && tid == 0) scale_out[0] = {sc_val:.12e}f;
  int warp = tid >> 5; int lane = tid & 31;
  int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int4_t *xp = (const int4_t *)(x + (long)row * RN_D);
{bf16_ptr}  uint2_v *op = (uint2_v *)(out_fp8 + (long)row * RN_D);
  int4_t vx[RN_EV];
  float sq = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane];
    const short *s = (const short *)&vx[e];
    #pragma unroll
    for (int i = 0; i < 8; i++) {{ float f = bf16_to_f32(s[i]); sq += f * f; }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += shfl_xor32_f(sq, lane, off);
  float inv = 1.0f / __builtin_sqrtf(sq * (1.0f / (float)RN_D) + 1e-6f);
  if (lane == 0) rstd[row] = inv;
  float sc_inv = inv * {x_inv:.6f}f;
  auto cl = [](float v) -> float {{ return (v > {e4_max:.1f}f) ? {e4_max:.1f}f : ((v < -{e4_max:.1f}f) ? -{e4_max:.1f}f : v); }};
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    const short *s = (const short *)&vx[e];
{bf16_emit}    float f0 = cl(bf16_to_f32(s[0]) * sc_inv), f1 = cl(bf16_to_f32(s[1]) * sc_inv);
    float f2 = cl(bf16_to_f32(s[2]) * sc_inv), f3 = cl(bf16_to_f32(s[3]) * sc_inv);
    float f4 = cl(bf16_to_f32(s[4]) * sc_inv), f5 = cl(bf16_to_f32(s[5]) * sc_inv);
    float f6 = cl(bf16_to_f32(s[6]) * sc_inv), f7 = cl(bf16_to_f32(s[7]) * sc_inv);
    unsigned int u0 = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, false);
    u0 = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_fp8_f32(f4, f5, 0, false);
    u1 = __builtin_amdgcn_cvt_pk_fp8_f32(f6, f7, u1, true);
    op[e * 32 + lane] = (uint2_v){{u0, u1}};
  }}
}}
"""

def _rms_bf16_fp8_fwd_prg(out_bf16:UOp, out_fp8:UOp, sc:UOp, rstd:UOp, x:UOp, arch:str, N_rows:int, D:int, inv_s:float):
  is_c3 = _is_cdna3(arch)
  eff_inv_s = inv_s * (240.0 / 448.0) if is_c3 else inv_s
  e4_max = 232.0 if is_c3 else 440.0
  return _compile_hip_uop(f"rms_b16f8_fwd_{N_rows}_{D}_{int(round(eff_inv_s*100))}",
                          _rms_norm_fp8_fwd_code(N_rows, D, x_inv=eff_inv_s, e4_max=e4_max, emit_bf16=True), arch,
                          (out_bf16, out_fp8, sc, rstd, x), ((N_rows + 7) // 8,), (256,))

def _rms_fp8_fwd_prg(out_fp8:UOp, sc:UOp, rstd:UOp, x:UOp, arch:str, N_rows:int, D:int):
  is_c3 = _is_cdna3(arch)
  x_inv = float(os.environ.get("MLP_X_INV", "16.0")) * ((240.0 / 448.0) if is_c3 else 1.0)
  e4_max = 232.0 if is_c3 else 440.0
  return _compile_hip_uop(f"rms_fp8_fwd_{N_rows}_{D}_{int(round(x_inv*10))}",
                          _rms_norm_fp8_fwd_code(N_rows, D, x_inv=x_inv, e4_max=e4_max), arch,
                          (out_fp8, sc, rstd, x), ((N_rows + 7) // 8,), (256,))

def _gemm_nt_fp8_res_prg(c:UOp, _x:UOp, _w:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, x_res:UOp, ap:UOp, cp:UOp,
                         arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, fuse_resid=True)
  return _compile_hip_uop(f"gemm_nt_fp8_res_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb, x_res, ap, cp), gsz, lsz)

def _gemm_nt_fp8_res_sink_prg(c:UOp, _x:UOp, _w:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, x_res:UOp, ap:UOp, cp:UOp, _sink:UOp,
                              arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, fuse_resid=True)
  return _compile_hip_uop(f"gemm_nt_fp8_res_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb, x_res, ap, cp), gsz, lsz)

def _lc2_bwd_e5m2_code(N_vec8: int, emit_dx: bool, inv_s: float = 1048576.0, is_c3: bool = False) -> str:
  # Fused lc2 backward + E5M2 quantize of dz = c * dy (ZERO BF16 dz, ZERO saved z buffer!)
  # Reconstructs z = (out - a * x) / c on the fly for dc = sum(dy * z)!
  n_wg = 608 if is_c3 else 512
  w_mask = 63 if is_c3 else 31
  w_shift = 6 if is_c3 else 5
  w_off0 = 32 if is_c3 else 16
  n_w = 4 if is_c3 else 8
  hdr = "/*CDNA3_NATIVE*/\n" if is_c3 else ""
  dx_arg = "short *dx, " if emit_dx else ""
  dx_decl = "int4_t vdx; short *sdx = (short *)&vdx;" if emit_dx else ""
  dx_set = "sdx[i] = f32_to_bf16(a * g);" if emit_dx else ""
  dx_store = "((int4_t *)dx)[idx] = vdx;" if emit_dx else ""
  return hdr + _FA_COMMON_HEADER + f"""
#define LC_N {N_vec8}
#define LC_INV_S {inv_s:.1f}f
#define LC_SC {(1.0 / inv_s):.12e}f
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_lc2_bwd_e5m2({dx_arg}unsigned char *dz_bf8, float *dz_sc, float *da_part, float *dc_part,
                       const short *dy, const short *x, const short *out_t, const float *a_ptr, const float *c_ptr) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & {w_mask}; int warp = tid >> {w_shift};
  float a = a_ptr[0], c = c_ptr[0];
  if (wg == 0 && tid == 0) dz_sc[0] = c * LC_SC;
  float inv_c = (c > 1e-6f || c < -1e-6f) ? (1.0f / c) : 0.0f;
  float acc_da = 0.0f, acc_dc = 0.0f;
  auto cl = [](float v) -> float {{ return (v > 50000.0f) ? 50000.0f : ((v < -50000.0f) ? -50000.0f : v); }};
  for (int idx = wg * 256 + tid; idx < LC_N; idx += {n_wg} * 256) {{
    int4_t vdy = ((const int4_t *)dy)[idx];
    int4_t vx  = ((const int4_t *)x)[idx];
    int4_t vo  = ((const int4_t *)out_t)[idx];
    const short *sdy = (const short *)&vdy;
    const short *sx  = (const short *)&vx;
    const short *so  = (const short *)&vo;
    {dx_decl}
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float g = bf16_to_f32(sdy[i]);
      float fx = bf16_to_f32(sx[i]);
      float fo = bf16_to_f32(so[i]);
      acc_da += g * fx;
      acc_dc += g * (fo - a * fx);
      {dx_set}
      qv[i] = cl(g * LC_INV_S);
    }}
    {dx_store}
    unsigned int u0 = __builtin_amdgcn_cvt_pk_bf8_f32(qv[0], qv[1], 0, false);
    u0 = __builtin_amdgcn_cvt_pk_bf8_f32(qv[2], qv[3], u0, true);
    unsigned int u1 = __builtin_amdgcn_cvt_pk_bf8_f32(qv[4], qv[5], 0, false);
    u1 = __builtin_amdgcn_cvt_pk_bf8_f32(qv[6], qv[7], u1, true);
    ((uint2_v *)dz_bf8)[idx] = (uint2_v){{u0, u1}};
  }}
  #pragma unroll
  for (int off = {w_off0}; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    acc_da += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc_da)));
    acc_dc += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, acc_dc)));
  }}
  __attribute__((shared, aligned(16))) float s_wa[{n_w}];
  __attribute__((shared, aligned(16))) float s_wc[{n_w}];
  if (lane == 0) {{ s_wa[warp] = acc_da; s_wc[warp] = acc_dc; }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float sa = 0.0f, sc = 0.0f;
    #pragma unroll
    for (int w = 0; w < {n_w}; w++) {{ sa += s_wa[w]; sc += s_wc[w]; }}
    da_part[wg] = sa;
    dc_part[wg] = sc * inv_c;
  }}
}}
"""

def _sum1_f32_code(N: int) -> str:
  return _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_sum1_f32(float *out, const float *in) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  float s = 0.0f;
  for (int i = tid; i < {N}; i += 256) s += in[i];
  int lane = tid & 31, warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += shfl_xor32_f(s, lane, off);
  __attribute__((shared)) float sw[8];
  if (lane == 0) sw[warp] = s;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) tot += sw[w];
    out[0] = tot;
  }}
}}
"""

def _sum2_f32_code(N: int) -> str:
  return _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_sum2_f32(float *out0, float *out1, const float *in0, const float *in1) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  float s0 = 0.0f, s1 = 0.0f;
  for (int i = tid; i < {N}; i += 256) {{ s0 += in0[i]; s1 += in1[i]; }}
  int lane = tid & 31, warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{ s0 += shfl_xor32_f(s0, lane, off); s1 += shfl_xor32_f(s1, lane, off); }}
  __attribute__((shared)) float sw0[8], sw1[8];
  if (lane == 0) {{ sw0[warp] = s0; sw1[warp] = s1; }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float t0 = 0.0f, t1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) {{ t0 += sw0[w]; t1 += sw1[w]; }}
    out0[0] = t0; out1[0] = t1;
  }}
}}
"""

def _sum1_f32_prg(out:UOp, inp:UOp, arch:str, N:int):
  return _compile_hip_uop(f"sum1f_{N}", _sum1_f32_code(N), arch, (out, inp), (1,), (256,))

def _sum2_f32_prg(o0:UOp, o1:UOp, i0:UOp, i1:UOp, arch:str, N:int):
  return _compile_hip_uop(f"sum2f_{N}", _sum2_f32_code(N), arch, (o0, o1, i0, i1), (1,), (256,))

def _fast_sum1_f32(p: Tensor, target_shape: tuple[int, ...], sharded_out: bool, arch: str) -> Tensor:
  if not sharded_out: return p.sum().reshape(target_shape).contiguous()
  N = p.shape[-1]
  out = _sharded_empty(target_shape, p, dtype=dtypes.float32)
  return Tensor.custom_kernel(out, p, fxn=functools.partial(_sum1_f32_prg, arch=arch, N=N))[0]

def _fast_sum2_f32(p0: Tensor, p1: Tensor, sh0: tuple[int, ...], sh1: tuple[int, ...],
                   a_sh: bool, c_sh: bool, arch: str) -> tuple[Tensor, Tensor]:
  if not (a_sh and c_sh):
    return (p0.sum(axis=1).reshape(sh0).contiguous() if a_sh else p0.sum().reshape(sh0).contiguous(),
            p1.sum(axis=1).reshape(sh1).contiguous() if c_sh else p1.sum().reshape(sh1).contiguous())
  N = p0.shape[-1]
  o0 = _sharded_empty(sh0, p0, dtype=dtypes.float32)
  o1 = _sharded_empty(sh1, p1, dtype=dtypes.float32)
  r0, r1 = Tensor.custom_kernel(o0, o1, p0, p1, fxn=functools.partial(_sum2_f32_prg, arch=arch, N=N))[:2]
  return r0, r1

def _lc2_bwd_e5m2_prg(dz_bf8:UOp, dz_sc:UOp, dap:UOp, dcp:UOp, dy:UOp, x:UOp, out_t:UOp, a:UOp, c:UOp,
                      arch:str, N_vec8:int, inv_s:float = 1048576.0):
  is_c3 = _is_cdna3(arch)
  n_wg = 608 if is_c3 else 512
  return _compile_hip_uop(f"lc2_be5_{N_vec8}_{int(inv_s)}_{n_wg}", _lc2_bwd_e5m2_code(N_vec8, False, inv_s, is_c3=is_c3), arch,
                          (dz_bf8, dz_sc, dap, dcp, dy, x, out_t, a, c), (n_wg,), (256,))

def _lc2_bwd_dx_e5m2_prg(dx:UOp, dz_bf8:UOp, dz_sc:UOp, dap:UOp, dcp:UOp, dy:UOp, x:UOp, out_t:UOp, a:UOp, c:UOp,
                         arch:str, N_vec8:int, inv_s:float = 1048576.0):
  is_c3 = _is_cdna3(arch)
  n_wg = 608 if is_c3 else 512
  return _compile_hip_uop(f"lc2_bdxe5_{N_vec8}_{int(inv_s)}_{n_wg}", _lc2_bwd_e5m2_code(N_vec8, True, inv_s, is_c3=is_c3), arch,
                          (dx, dz_bf8, dz_sc, dap, dcp, dy, x, out_t, a, c), (n_wg,), (256,))

def _gemm_nt_fp8_mlp_norm_res_prg(c:UOp, x_res:UOp, _w1:UOp, _w2:UOp, _rstd:UOp, _xf:UOp, _xs:UOp, _w1f:UOp, _w1s:UOp,
                                  _h:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, ap:UOp, cp:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, fuse_resid=True, x_res_first=True)
  return _compile_hip_uop(f"gemm_nt_fp8_res1_{M}_{N}_{K}", code, arch, (c, x_res, a, b, sa, sb, ap, cp), gsz, lsz)

def _gemm_nt_fp8_mlp_norm_res_sink_prg(c:UOp, x_res:UOp, _w1:UOp, _w2:UOp, _rstd:UOp, _xf:UOp, _xs:UOp, _w1f:UOp, _w1s:UOp,
                                       _h:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, ap:UOp, cp:UOp, _sk:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K, fuse_resid=True, x_res_first=True)
  return _compile_hip_uop(f"gemm_nt_fp8_res1_{M}_{N}_{K}", code, arch, (c, x_res, a, b, sa, sb, ap, cp), gsz, lsz)

def _gemm_nt_fp8_mlp_norm_prg(c:UOp, _x:UOp, _w1:UOp, _w2:UOp, _rstd:UOp, _xf:UOp, _xs:UOp, _w1f:UOp, _w1s:UOp,
                              _h:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_nt_fp8_mlp_norm_sink_prg(c:UOp, _x:UOp, _w1:UOp, _w2:UOp, _rstd:UOp, _xf:UOp, _xs:UOp, _w1f:UOp, _w1s:UOp,
                                   _h:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, _sk:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_nt_fp8_mlp_prg(c:UOp, _x:UOp, _w1:UOp, _w2:UOp, _xf:UOp, _xs:UOp, _w1f:UOp, _w1s:UOp,
                         _h:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def _gemm_nt_fp8_mlp_sink_prg(c:UOp, _x:UOp, _w1:UOp, _w2:UOp, _xf:UOp, _xs:UOp, _w1f:UOp, _w1s:UOp,
                              _h:UOp, a:UOp, b:UOp, sa:UOp, sb:UOp, _sk:UOp, arch:str, M:int, N:int, K:int):
  code, gsz, lsz = _gnt_fp8(arch, M, N, K)
  return _compile_hip_uop(f"gemm_nt_fp8_{M}_{N}_{K}", code, arch, (c, a, b, sa, sb), gsz, lsz)

def fast_mlp_fp8(x: Tensor, w1: Tensor, w2: Tensor, scale: Tensor | None = None, norm_in: bool = False,
                 dw1_buf: Tensor | None = None, dw2_buf: Tensor | None = None, dw_sink: Tensor | None = None,
                 acc_keep: Tensor | None = None, dw_mode: str = "allreduce",
                 post_sc_buf: Tensor | None = None,
                 resid_a: Tensor | None = None, post_c: Tensor | None = None,
                 w1_fp8_pair: tuple[Tensor, Tensor] | None = None,
                 w2_fp8_pair: tuple[Tensor, Tensor] | None = None,
                 dx_box: list[Tensor] | None = None) -> Tensor:
  """Fused RDNA4 FP8 ReLU^2 MLP: y = (relu((rms_norm(x) if norm_in else x) @ w1.T)^2) @ (scale * w2).T.
  When resid_a & post_c are given (with norm_in=True), fuses y = resid_a * x + post_c * mlp(x) + E5M2 dy quant + rms_bwd_add!
  """
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  H, D = w1.shape
  assert w2.shape == (D, H)
  M_local = (x.numel() // D // ndev) if sharded_0 else (x.numel() // D)
  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch
  if not (_has_fp8(arch) and os.environ.get("FP8", "1") != "0" and
          M_local % 128 == 0 and H % 128 == 0 and D % 128 == 0 and
          x.dtype == dtypes.bfloat16 and w1.dtype == dtypes.bfloat16 and w2.dtype == dtypes.bfloat16):
    x_in = fast_rms_norm(x) if norm_in else x
    h = fast_linear_bf16(x_in, w1, fp8=False, dw_buf=dw1_buf, sink=dw_sink, acc_keep=acc_keep, dw_mode=dw_mode)
    h2 = fast_relu2(h)
    y = fast_linear_bf16(h2, w2, scale=scale, fp8=False, dw_buf=dw2_buf, sink=dw_sink, acc_keep=acc_keep, dw_mode=dw_mode)
    return fast_lincomb2(x, y, resid_a, post_c) if (resid_a is not None and post_c is not None) else y

  x_c = x.contiguous()
  w1_c = w1.contiguous()
  w2_c = (w2 * scale.cast(dtypes.bfloat16)).contiguous() if scale is not None else w2.contiguous()

  sc_shape = (ndev, 1) if sharded_0 else (1,)
  part_shape = (ndev, 256) if sharded_0 else (256,)
  rstd = None
  if norm_in and D % 256 == 0:
    x_fp8 = _sharded_empty(x.shape, x_c, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(x.shape, dtype=dtypes.uint8, device=x_c.device)
    x_sc = _sharded_empty(sc_shape, x_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=x_c.device)
    rstd_shape = (ndev, M_local) if sharded_0 else (M_local,)
    rstd = _sharded_empty(rstd_shape, x_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(M_local, dtype=dtypes.float32, device=x_c.device)
    x_fp8, x_sc, rstd = Tensor.custom_kernel(x_fp8, x_sc, rstd, x_c,
      fxn=functools.partial(_rms_fp8_fwd_prg, arch=arch, N_rows=M_local, D=D))[:3]
  else:
    if norm_in: x_c = fast_rms_norm(x_c).contiguous()
    _mlp_x_inv = float(os.environ.get("MLP_X_INV", "16.0"))
    x_fp8, x_sc = _quant_bf16_to_fp8(x_c, arch, is_bf8=False, fixed_inv_s=(_mlp_x_inv if _mlp_x_inv > 0 else None))

  w1_fp8_t = None
  if w1_fp8_pair is not None:
    w1_fp8, w1_sc = w1_fp8_pair[0], w1_fp8_pair[1]
    if len(w1_fp8_pair) >= 3: w1_fp8_t = w1_fp8_pair[2]
  else:
    w1_fp8, w1_sc = _quant_bf16_to_fp8(w1_c, arch, is_bf8=False)
  h_shape = (*x.shape[:-1], H)
  n_vec8_h = (M_local * H) // 8
  n_part_h = ((M_local // 256) * (H // 256)) if _use_c3_nt_256x256(arch, M_local, H, D) else ((M_local // 128) * (H // 128))
  part_h_shape = (ndev, n_part_h) if sharded_0 else (n_part_h,)
  fixed_dy = (os.environ.get("FP8_FIXED_DY_BODY", "1") == "1")
  use_r2e4 = (post_sc_buf is not None and fixed_dy and os.environ.get("FUSED_MLP_H2_FP8", "1") != "0")
  if use_r2e4:
    assert post_sc_buf is not None
    h2_sc = (post_sc_buf + 0.0).contiguous()
    h2_fp8 = _sharded_empty(h_shape, x_c, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(h_shape, dtype=dtypes.uint8, device=x_c.device)
    part_h = _sharded_empty(part_h_shape, x_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(n_part_h, dtype=dtypes.float32, device=x_c.device)
    h2_fp8, part_h = Tensor.custom_kernel(h2_fp8, part_h, x_fp8, w1_fp8, x_sc, w1_sc, h2_sc,
      fxn=functools.partial(_gemm_nt_fp8_r2e4_prg, arch=arch, M=M_local, N=H, K=D))[:2]
    h = Tensor.custom_kernel(post_sc_buf, part_h,
      fxn=functools.partial(_update_post_sc_prg, arch=arch, n_part=n_part_h))[0]
  else:
    h = _sharded_empty(h_shape, x_c, dtype=dtypes.bfloat16)
    part_h = _sharded_empty(part_h_shape, x_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(n_part_h, dtype=dtypes.float32, device=x_c.device)
    h, part_h = Tensor.custom_kernel(h, part_h, x_fp8, w1_fp8, x_sc, w1_sc,
      fxn=functools.partial(_gemm_nt_fp8_amax_prg, arch=arch, M=M_local, N=H, K=D))[:2]

    h2_fp8 = _sharded_empty(h_shape, x_c, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(h_shape, dtype=dtypes.uint8, device=x_c.device)
    h2_sc = _sharded_empty(sc_shape, x_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=x_c.device)
    h2_fp8, h2_sc = Tensor.custom_kernel(h2_fp8, h2_sc, h, part_h,
      fxn=functools.partial(_relu2_fp8_quant_prg, arch=arch, n_vec8=n_vec8_h, n_part=n_part_h))[:2]

  w2_fp8_t = None
  if w2_fp8_pair is not None and scale is None:
    w2_fp8, w2_sc = w2_fp8_pair[0], w2_fp8_pair[1]
    if len(w2_fp8_pair) >= 3: w2_fp8_t = w2_fp8_pair[2]
  else:
    w2_fp8, w2_sc = _quant_bf16_to_fp8(w2_c, arch, is_bf8=False)
  out = _sharded_empty(x.shape, x_c, dtype=dtypes.bfloat16)

  blocks_2d = (H // 128) * (D // 128)
  use_ga_acc = (dw_mode == "accum" and sharded_0 and dw1_buf is not None and dw2_buf is not None and dw_sink is not None and acc_keep is not None)
  use_ga_add = (dw_mode == "add_allreduce" and sharded_0 and dw1_buf is not None and dw2_buf is not None and acc_keep is not None)
  if blocks_2d >= 512 or M_local < 512: SK = 1
  elif _is_cdna3(arch) and M_local >= 32768 and _use_c3_tn_256x256(arch, H, D, M_local, 8): SK = 8
  elif _is_cdna3(arch) and M_local >= 32768 and (M_local // 16) % 32 == 0: SK = 16
  elif _is_cdna3(arch) and M_local >= 32768 and (M_local // 12) % 32 == 0: SK = 12
  elif (not _is_cdna3(arch)) and blocks_2d >= 128 and (M_local // 2) % 64 == 0 and os.environ.get("R4_MLP_SK2", "1") != "0": SK = 2
  elif (blocks_2d >= 96 if not _is_cdna3(arch) else blocks_2d >= 200) and (M_local // 4) % 64 == 0: SK = 4
  elif (M_local // 8) % 64 == 0: SK = 8
  elif (M_local // 4) % 64 == 0: SK = 4
  else: SK = 1
  if (use_ga_acc or use_ga_add) and SK == 1 and (M_local // 4) % 64 == 0:
    SK = 4

  use_fused_norm = (rstd is not None)
  use_fused_resid = (use_fused_norm and fixed_dy and resid_a is not None and post_c is not None and os.environ.get("FUSED_RESID_GEMM", "1") != "0")
  if use_fused_resid:
    assert resid_a is not None and post_c is not None
    a_sh = is_multi and resid_a.uop.axis == 0
    c_sh = is_multi and post_c.uop.axis == 0
    a_f = resid_a.float().reshape(ndev, 1).contiguous() if a_sh else resid_a.float().reshape(1).contiguous()
    c_f = post_c.float().reshape(ndev, 1).contiguous() if c_sh else post_c.float().reshape(1).contiguous()
  else:
    a_sh = c_sh = False
    a_f = c_f = None

  def grad_fxn_mlp(dou: UOp, ker: UOp):
    off = 1 if use_fused_norm else 0
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    if use_fused_resid:
      assert a_f is not None and c_f is not None
      inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
      x_orig = Tensor(ker.src[2], device=ker.src[2].device)
      out_t = Tensor(ker.src[1].after(ker), device=ker.src[1].device)
      a_t = Tensor(ker.src[15], device=ker.src[15].device)
      c_t = Tensor(ker.src[16], device=ker.src[16].device)
      dy_bf8 = _sharded_empty(x_c.shape, dy, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(x_c.shape, dtype=dtypes.uint8, device=dy.device)
      dy_sc = _sharded_empty(sc_shape, dy, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=dy.device)
      lc_nwg = 608 if _is_cdna3(arch) else 512
      dap = _sharded_empty((ndev, lc_nwg) if sharded_0 else (lc_nwg,), dy, dtype=dtypes.float32)
      dcp = _sharded_empty((ndev, lc_nwg) if sharded_0 else (lc_nwg,), dy, dtype=dtypes.float32)
      dy_bf8, dy_sc, dap, dcp = Tensor.custom_kernel(dy_bf8, dy_sc, dap, dcp, dy, x_orig, out_t, a_t, c_t,
        fxn=functools.partial(_lc2_bwd_e5m2_prg, arch=arch, N_vec8=(M_local * D) // 8, inv_s=inv_s))[:4]
      da, dc = _fast_sum2_f32(dap, dcp, a_f.shape, c_f.shape, a_sh, c_sh, arch)
    else:
      dy_bf8, dy_sc = _quant_bf16_to_fp8(dy, arch, is_bf8=True, fixed_dy=fixed_dy)
      da = dc = None
      a_t = None
    xf   = Tensor(ker.src[5 + off],  device=ker.src[5 + off].device)
    xs   = Tensor(ker.src[6 + off],  device=ker.src[6 + off].device)
    w1f  = Tensor(ker.src[7 + off],  device=ker.src[7 + off].device)
    w1s  = Tensor(ker.src[8 + off],  device=ker.src[8 + off].device)
    h_t  = Tensor(ker.src[9 + off],  device=ker.src[9 + off].device)
    h2f  = Tensor(ker.src[10 + off], device=ker.src[10 + off].device)
    w2f  = Tensor(ker.src[11 + off], device=ker.src[11 + off].device)
    h2s  = Tensor(ker.src[12 + off], device=ker.src[12 + off].device)
    w2s  = Tensor(ker.src[13 + off], device=ker.src[13 + off].device)

    dh_bf8 = _sharded_empty(h_shape, dy, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(h_shape, dtype=dtypes.uint8, device=dy.device)
    dh_sc = _sharded_empty(sc_shape, dy, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=dy.device)
    if use_r2e4:
      inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
      if w2_fp8_t is not None and os.environ.get("FP8_WT_NT", "1") != "0":
        dh_bf8, dh_sc = Tensor.custom_kernel(dh_bf8, dh_sc, dy_bf8, w2_fp8_t, dy_sc, w2s, h2f, h2s,
          fxn=functools.partial(_gemm_nt_bf8_r2b_fp8_prg, arch=arch, M=M_local, N=H, K=D, inv_s=inv_s))[:2]
      else:
        dh_bf8, dh_sc = Tensor.custom_kernel(dh_bf8, dh_sc, dy_bf8, w2f, dy_sc, w2s, h2f, h2s,
          fxn=functools.partial(_gemm_nn_fp8_r2b_fp8_prg, arch=arch, M=M_local, N=H, K=D, inv_s=inv_s))[:2]
    elif fixed_dy:
      inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
      dh_bf8, dh_sc = Tensor.custom_kernel(dh_bf8, dh_sc, dy_bf8, w2f, dy_sc, w2s, h_t,
        fxn=functools.partial(_gemm_nn_fp8_r2b_prg, arch=arch, M=M_local, N=H, K=D, inv_s=inv_s))[:2]
    else:
      dh2 = _sharded_empty(h_shape, dy, dtype=dtypes.bfloat16)
      dh2 = Tensor.custom_kernel(dh2, dy_bf8, w2f, dy_sc, w2s,
        fxn=functools.partial(_gemm_nn_fp8_prg, arch=arch, M=M_local, N=H, K=D))[0]
      part_dh = _sharded_empty(part_shape, dy, dtype=dtypes.float32) if sharded_0 else Tensor.empty(256, dtype=dtypes.float32, device=dy.device)
      part_dh = Tensor.custom_kernel(part_dh, dh2, h_t,
        fxn=functools.partial(_relu2_bwd_bf8_absmax_prg, arch=arch, n_vec8=n_vec8_h))[0]
      dh_bf8, dh_sc = Tensor.custom_kernel(dh_bf8, dh_sc, dh2, h_t, part_dh,
        fxn=functools.partial(_relu2_bwd_bf8_quant_prg, arch=arch, n_vec8=n_vec8_h))[:2]

    dx_n = _sharded_empty(x_c.shape, dy, dtype=dtypes.bfloat16)
    if w1_fp8_t is not None and os.environ.get("FP8_WT_NT", "1") != "0":
      dx_n = Tensor.custom_kernel(dx_n, dh_bf8, w1_fp8_t, dh_sc, w1s,
        fxn=functools.partial(_gemm_nt_bf8_prg, arch=arch, M=M_local, N=D, K=H))[0]
    else:
      dx_n = Tensor.custom_kernel(dx_n, dh_bf8, w1f, dh_sc, w1s,
        fxn=functools.partial(_gemm_nn_fp8_prg, arch=arch, M=M_local, N=D, K=H))[0]
    if use_fused_norm:
      x_orig = Tensor(ker.src[2], device=ker.src[2].device)
      rstd_t = Tensor(ker.src[5], device=ker.src[5].device)
      dx = _sharded_empty(x_c.shape, dy, dtype=dtypes.bfloat16)
      if use_fused_resid:
        assert a_t is not None
        dx = Tensor.custom_kernel(dx, dx_n, x_orig, rstd_t, dy, a_t,
          fxn=functools.partial(_rms_bwd_add_prg, arch=arch, N_rows=M_local, D=D))[0]
      else:
        dx = Tensor.custom_kernel(dx, dx_n, x_orig, rstd_t,
          fxn=functools.partial(_rms_bwd_prg, arch=arch, N_rows=M_local, D=D))[0]
    else:
      dx = dx_n

    if sharded_0:
      if use_ga_acc:
        assert dw1_buf is not None and dw2_buf is not None and dw_sink is not None and acc_keep is not None
        if dw1_buf.ndim == 4:
          sk_d = dw1_buf.shape[1]
          tn_prg = _gemm_tn_fp8_skbf16_prg if dw1_buf.dtype == dtypes.bfloat16 else _gemm_tn_fp8_prg
          g2_upd = Tensor.custom_kernel(dw2_buf, dy_bf8, h2f, dy_sc, h2s,
            fxn=functools.partial(tn_prg, arch=arch, M=D, N=H, K=M_local, SK=sk_d))[0]
          g1_upd = Tensor.custom_kernel(dw1_buf, dh_bf8, xf, dh_sc, xs,
            fxn=functools.partial(tn_prg, arch=arch, M=H, N=D, K=M_local, SK=sk_d))[0]
        else:
          assert SK > 1
          dw2_p = _sharded_empty((ndev, SK, D, H), dy, dtype=dtypes.float32)
          dw2_p = Tensor.custom_kernel(dw2_p, dy_bf8, h2f, dy_sc, h2s,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=D, N=H, K=M_local, SK=SK))[0]
          g2_upd = Tensor.custom_kernel(dw2_buf, dw2_p, acc_keep,
            fxn=functools.partial(_reduce_sk_acc_bf16_prg, arch=arch, n_elems=D * H, SK=SK))[0]
          dw1_p = _sharded_empty((ndev, SK, H, D), dy, dtype=dtypes.float32)
          dw1_p = Tensor.custom_kernel(dw1_p, dh_bf8, xf, dh_sc, xs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=H, N=D, K=M_local, SK=SK))[0]
          g1_upd = Tensor.custom_kernel(dw1_buf, dw1_p, acc_keep,
            fxn=functools.partial(_reduce_sk_acc_bf16_prg, arch=arch, n_elems=H * D, SK=SK))[0]
        s_acc = g1_upd.reshape(ndev, -1)[:, :1] + g2_upd.reshape(ndev, -1)[:, :1]
        s_grad = (s_acc * 0.0).reshape(dw_sink.shape).cast(dw_sink.dtype)
        if dx_box is not None and not use_fused_norm:
          dx_box.append(dx)
          dx_ret = None
        else:
          dx_ret = dx.uop
        if use_fused_resid:
          assert da is not None and dc is not None
          return None, dx_ret, None, None, None, None, None, None, None, None, None, None, None, None, da.uop, dc.uop, s_grad.uop
        if use_fused_norm:
          return None, dx_ret, None, None, None, None, None, None, None, None, None, None, None, None, s_grad.uop
        return None, dx_ret, None, None, None, None, None, None, None, None, None, None, None, s_grad.uop
      if SK > 1:
        dw2_p = _sharded_empty((ndev, SK, D, H), dy, dtype=dtypes.float32)
        dw2_p = Tensor.custom_kernel(dw2_p, dy_bf8, h2f, dy_sc, h2s,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=D, N=H, K=M_local, SK=SK))[0]
        dw2_l = _sharded_empty((ndev, D, H), dy, dtype=dtypes.bfloat16)
        if use_ga_add:
          assert dw2_buf is not None and acc_keep is not None
          dw2_l = Tensor.custom_kernel(dw2_l, dw2_p, dw2_buf, acc_keep,
            fxn=functools.partial(_reduce_sk_add_bf16_prg, arch=arch, n_elems=D * H, SK=SK))[0]
        else:
          dw2_l = Tensor.custom_kernel(dw2_l, dw2_p,
            fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=D * H, SK=SK))[0]
        dw1_p = _sharded_empty((ndev, SK, H, D), dy, dtype=dtypes.float32)
        dw1_p = Tensor.custom_kernel(dw1_p, dh_bf8, xf, dh_sc, xs,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=H, N=D, K=M_local, SK=SK))[0]
        dw1_l = _sharded_empty((ndev, H, D), dy, dtype=dtypes.bfloat16)
        if use_ga_add:
          assert dw1_buf is not None and acc_keep is not None
          dw1_l = Tensor.custom_kernel(dw1_l, dw1_p, dw1_buf, acc_keep,
            fxn=functools.partial(_reduce_sk_add_bf16_prg, arch=arch, n_elems=H * D, SK=SK))[0]
        else:
          dw1_l = Tensor.custom_kernel(dw1_l, dw1_p,
            fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=H * D, SK=SK))[0]
      else:
        dw2_l = _sharded_empty((ndev, D, H), dy, dtype=dtypes.bfloat16)
        dw2_l = Tensor.custom_kernel(dw2_l, dy_bf8, h2f, dy_sc, h2s,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=D, N=H, K=M_local, SK=1))[0]
        dw1_l = _sharded_empty((ndev, H, D), dy, dtype=dtypes.bfloat16)
        dw1_l = Tensor.custom_kernel(dw1_l, dh_bf8, xf, dh_sc, xs,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=H, N=D, K=M_local, SK=1))[0]
      dw2 = dw2_l.sum(axis=0)
      dw1 = dw1_l.sum(axis=0)
    else:
      if SK > 1:
        dw2_p = Tensor.empty(SK, D, H, dtype=dtypes.float32, device=w2_c.device)
        dw2_p = Tensor.custom_kernel(dw2_p, dy_bf8, h2f, dy_sc, h2s,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=D, N=H, K=M_local, SK=SK))[0]
        dw2 = dw2_p.sum(axis=0).cast(dtypes.bfloat16)
        dw1_p = Tensor.empty(SK, H, D, dtype=dtypes.float32, device=w1_c.device)
        dw1_p = Tensor.custom_kernel(dw1_p, dh_bf8, xf, dh_sc, xs,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=H, N=D, K=M_local, SK=SK))[0]
        dw1 = dw1_p.sum(axis=0).cast(dtypes.bfloat16)
      else:
        dw2 = Tensor.empty(D, H, dtype=dtypes.bfloat16, device=w2_c.device)
        dw2 = Tensor.custom_kernel(dw2, dy_bf8, h2f, dy_sc, h2s,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=D, N=H, K=M_local, SK=1))[0]
        dw1 = Tensor.empty(H, D, dtype=dtypes.bfloat16, device=w1_c.device)
        dw1 = Tensor.custom_kernel(dw1, dh_bf8, xf, dh_sc, xs,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=H, N=D, K=M_local, SK=1))[0]
    if use_fused_resid:
      assert da is not None and dc is not None
      return None, dx.uop, dw1.uop, dw2.uop, None, None, None, None, None, None, None, None, None, None, da.uop, dc.uop
    if use_fused_norm:
      return None, dx.uop, dw1.uop, dw2.uop, None, None, None, None, None, None, None, None, None, None
    return None, dx.uop, dw1.uop, dw2.uop, None, None, None, None, None, None, None, None, None

  if use_fused_resid:
    assert a_f is not None and c_f is not None
    if use_ga_acc:
      assert dw_sink is not None
      return Tensor.custom_kernel(
        out, x_c, w1_c, w2_c, rstd, x_fp8, x_sc, w1_fp8, w1_sc, h, h2_fp8, w2_fp8, h2_sc, w2_sc, a_f, c_f, dw_sink,
        fxn=functools.partial(_gemm_nt_fp8_mlp_norm_res_sink_prg, arch=arch, M=M_local, N=D, K=H),
        grad_fxn=grad_fxn_mlp,
      )[0]
    return Tensor.custom_kernel(
      out, x_c, w1_c, w2_c, rstd, x_fp8, x_sc, w1_fp8, w1_sc, h, h2_fp8, w2_fp8, h2_sc, w2_sc, a_f, c_f,
      fxn=functools.partial(_gemm_nt_fp8_mlp_norm_res_prg, arch=arch, M=M_local, N=D, K=H),
      grad_fxn=grad_fxn_mlp,
    )[0]
  if use_fused_norm:
    if use_ga_acc:
      assert dw_sink is not None
      res = Tensor.custom_kernel(
        out, x_c, w1_c, w2_c, rstd, x_fp8, x_sc, w1_fp8, w1_sc, h, h2_fp8, w2_fp8, h2_sc, w2_sc, dw_sink,
        fxn=functools.partial(_gemm_nt_fp8_mlp_norm_sink_prg, arch=arch, M=M_local, N=D, K=H),
        grad_fxn=grad_fxn_mlp,
      )[0]
    else:
      res = Tensor.custom_kernel(
        out, x_c, w1_c, w2_c, rstd, x_fp8, x_sc, w1_fp8, w1_sc, h, h2_fp8, w2_fp8, h2_sc, w2_sc,
        fxn=functools.partial(_gemm_nt_fp8_mlp_norm_prg, arch=arch, M=M_local, N=D, K=H),
        grad_fxn=grad_fxn_mlp,
      )[0]
  elif use_ga_acc:
    assert dw_sink is not None
    res = Tensor.custom_kernel(
      out, x_c, w1_c, w2_c, x_fp8, x_sc, w1_fp8, w1_sc, h, h2_fp8, w2_fp8, h2_sc, w2_sc, dw_sink,
      fxn=functools.partial(_gemm_nt_fp8_mlp_sink_prg, arch=arch, M=M_local, N=D, K=H),
      grad_fxn=grad_fxn_mlp,
    )[0]
  else:
    res = Tensor.custom_kernel(
      out, x_c, w1_c, w2_c, x_fp8, x_sc, w1_fp8, w1_sc, h, h2_fp8, w2_fp8, h2_sc, w2_sc,
      fxn=functools.partial(_gemm_nt_fp8_mlp_prg, arch=arch, M=M_local, N=D, K=H),
      grad_fxn=grad_fxn_mlp,
    )[0]
  return fast_lincomb2(x, res, resid_a, post_c) if (resid_a is not None and post_c is not None) else res

def fused_lm_head_ce_fp8(h: Tensor, w: Tensor, targets: Tensor, prefix_targets: Tensor, loss_weights: Tensor,
                         cand_meta: Tensor, grad_acc: Tensor | None = None, sink: Tensor | None = None) -> Tensor:
  """Fused RDNA4 FP8 LM-head + softcapped CE with direct E5M2 dlogits output (zero underflow, half dlogits VRAM!).
  Supports both sampled w_cand (W, P, D) sharded on axis 0 AND full lm_head (V, D) replicated with grad_acc+sink.
  """
  is_multi = isinstance(h.device, tuple)
  ndev = len(h.device) if is_multi else 1
  sharded_0 = is_multi and h.uop.axis == 0
  w_sharded = is_multi and w.ndim == 3 and w.uop.axis == 0
  P, K = (w.shape[1], w.shape[2]) if w_sharded else (w.shape[0], w.shape[1])
  M_tot = h.numel() // K
  M_local = (M_tot // ndev) if sharded_0 else M_tot
  single_dev = h.device[0] if is_multi else h.device
  arch = Device[single_dev].renderer.target.arch
  use_fp8 = (_has_fp8(arch) and os.environ.get("FP8", "1") != "0" and
             os.environ.get("FP8_LM_HEAD", "1") != "0" and
             (grad_acc is None or os.environ.get("FP8_LM_HEAD_FULL", "1") != "0") and
             M_local % 128 == 0 and P % 128 == 0 and K % 128 == 0 and
             h.dtype == dtypes.bfloat16 and w.dtype == dtypes.bfloat16)
  if not use_fp8:
    logits = fast_linear_bf16(h, w, grad_acc=grad_acc, sink=sink, fp8=False).reshape(M_tot, P)
    return fused_softcapped_ce(logits, targets, prefix_targets, loss_weights, cand_meta)

  h_c = h.contiguous()
  w_c = w.contiguous()
  targets_c = targets.contiguous()
  prefix_c = prefix_targets.contiguous()
  cmeta_c = cand_meta.contiguous()

  x_inv = float(os.environ.get("FP8_LM_X_INV", "4.48"))
  w_inv = float(os.environ.get("FP8_LM_W_INV", "0"))
  h_fp8, h_sc = _quant_bf16_to_fp8(h_c, arch, is_bf8=False, fixed_inv_s=(x_inv if x_inv > 0 else None))
  use_lm_nt = (w_inv <= 0 and P % 32 == 0 and K % 32 == 0 and os.environ.get("FP8_LM_NT", "1") != "0")
  use_dyn_p = (w_sharded and use_lm_nt and (cand_meta.shape[-1] >= 3) and os.environ.get("DYN_P", "1") != "0")
  if use_lm_nt:
    w_out = _sharded_empty(w_c.shape, w_c, dtype=dtypes.uint8) if w_sharded else Tensor.empty(*w_c.shape, dtype=dtypes.uint8, device=w_c.device)
    wt_shape = (ndev, K, P) if w_sharded else (K, P)
    wt_out = _sharded_empty(wt_shape, w_c, dtype=dtypes.uint8) if w_sharded else Tensor.empty(K, P, dtype=dtypes.uint8, device=w_c.device)
    ws_out = _sharded_empty((ndev, 1), w_c, dtype=dtypes.float32) if w_sharded else Tensor.empty(1, dtype=dtypes.float32, device=w_c.device)
    w_fp8, w_fp8_t, w_sc = _quant_bf16_to_fp8_with_t_into(w_c, w_out, wt_out, ws_out, arch, dyn_n_meta=(cmeta_c if use_dyn_p else None))
  else:
    w_fp8, w_sc = _quant_bf16_to_fp8(w_c, arch, is_bf8=False, fixed_inv_s=(w_inv if w_inv > 0 else None))
    w_fp8_t = w_fp8

  logits = _sharded_empty((M_tot, P), h_c, dtype=dtypes.bfloat16)
  if use_dyn_p:
    logits = Tensor.custom_kernel(logits, h_fp8, w_fp8, h_sc, w_sc, cmeta_c,
      fxn=functools.partial(_gemm_nt_fp8_raw_dynn_prg, arch=arch, M=M_local, N=P, K=K))[0]
  else:
    logits = Tensor.custom_kernel(logits, h_fp8, w_fp8, h_sc, w_sc,
      fxn=functools.partial(_gemm_nt_fp8_raw_prg, arch=arch, M=M_local, N=P, K=K))[0]

  loss_out = _sharded_empty((M_tot,), targets_c, dtype=dtypes.float32)
  dy_bf8 = _sharded_empty((M_tot, P), h_c, dtype=dtypes.uint8)
  sc_shape = (ndev, 1) if sharded_0 else (1,)
  dy_sc = _sharded_empty(sc_shape, h_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=h_c.device)

  use_acc = (grad_acc is not None and sink is not None and sharded_0 and not w_sharded)
  blocks_2d = ((P // 256) * (K // 256)) if _is_cdna3(arch) else ((P // 128) * (K // 128))
  if blocks_2d >= 512 or M_local < 512: SK = 1
  elif _is_cdna3(arch) and M_local >= 32768 and _use_c3_tn_256x256(arch, P, K, M_local, 8): SK = 8
  elif _is_cdna3(arch) and blocks_2d >= 96 and _use_c3_tn_256x256(arch, P, K, M_local, 4): SK = 4
  elif _is_cdna3(arch) and M_local >= 32768 and (M_local // 12) % 32 == 0: SK = 12
  elif (blocks_2d >= 96 if not _is_cdna3(arch) else blocks_2d >= 200) and (M_local // 4) % 64 == 0: SK = 4
  elif (M_local // 8) % 64 == 0: SK = 8
  elif (M_local // 4) % 64 == 0: SK = 4
  else: SK = 1

  def grad_fxn_lm(dloss_u: UOp, ker: UOp):
    dyf = Tensor(ker.src[2].after(ker), device=ker.src[2].device)
    dys = Tensor(ker.src[3].after(ker), device=ker.src[3].device)
    cmeta_t = Tensor(ker.src[8], device=ker.src[8].device)
    hf = Tensor(ker.src[11], device=ker.src[11].device)
    wf = Tensor(ker.src[12], device=ker.src[12].device)
    hs = Tensor(ker.src[13], device=ker.src[13].device)
    ws = Tensor(ker.src[14], device=ker.src[14].device)
    dh = _sharded_empty(h_c.shape, h_c, dtype=dtypes.bfloat16)
    if use_dyn_p:
      dh = Tensor.custom_kernel(dh, dyf, wf, dys, ws, cmeta_t,
        fxn=functools.partial(_gemm_nt_bf8_dynk_prg, arch=arch, M=M_local, N=K, K=P))[0]
    else:
      dh = Tensor.custom_kernel(dh, dyf, wf, dys, ws,
        fxn=functools.partial(_gemm_nt_bf8_prg if use_lm_nt else _gemm_nn_fp8_prg, arch=arch, M=M_local, N=K, K=P))[0]
    if use_acc:
      assert grad_acc is not None and sink is not None
      g_upd = Tensor.custom_kernel(grad_acc, dyf, hf, dys, hs,
        fxn=functools.partial(_gemm_tn_acc_fp8_prg, arch=arch, M=P, N=K, K=M_local))[0]
      s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
      return None, None, None, None, None, None, None, None, dh.uop, None, None, None, None, None, s_grad.uop
    if sharded_0:
      if SK > 1:
        dw_part = _sharded_empty((ndev, SK, P, K), h_c, dtype=dtypes.float32)
        if use_dyn_p:
          dw_part = Tensor.custom_kernel(dw_part, dyf, hf, dys, hs, cmeta_t,
            fxn=functools.partial(_gemm_tn_fp8_dynm_prg, arch=arch, M=P, N=K, K=M_local, SK=SK))[0]
          dw_loc = _sharded_empty((ndev, P, K), h_c, dtype=dtypes.bfloat16)
          dw_loc = Tensor.custom_kernel(dw_loc, dw_part, cmeta_t,
            fxn=functools.partial(_reduce_sk_bf16_dyn_prg, arch=arch, n_elems=P * K, SK=SK, K=K))[0]
        else:
          dw_part = Tensor.custom_kernel(dw_part, dyf, hf, dys, hs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=P, N=K, K=M_local, SK=SK))[0]
          dw_loc = _sharded_empty((ndev, P, K), h_c, dtype=dtypes.bfloat16)
          dw_loc = Tensor.custom_kernel(dw_loc, dw_part,
            fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=P * K, SK=SK))[0]
      else:
        dw_loc = _sharded_empty((ndev, P, K), h_c, dtype=dtypes.bfloat16)
        if use_dyn_p:
          dw_loc = Tensor.custom_kernel(dw_loc, dyf, hf, dys, hs, cmeta_t,
            fxn=functools.partial(_gemm_tn_fp8_dynm_prg, arch=arch, M=P, N=K, K=M_local, SK=1))[0]
        else:
          dw_loc = Tensor.custom_kernel(dw_loc, dyf, hf, dys, hs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=P, N=K, K=M_local, SK=1))[0]
      dw = dw_loc if w_sharded else dw_loc.sum(axis=0)
    else:
      if SK > 1:
        dw_part = Tensor.empty(SK, P, K, dtype=dtypes.float32, device=w_c.device)
        dw_part = Tensor.custom_kernel(dw_part, dyf, hf, dys, hs,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=P, N=K, K=M_local, SK=SK))[0]
        dw = dw_part.sum(axis=0).cast(dtypes.bfloat16)
      else:
        dw = Tensor.empty(P, K, dtype=dtypes.bfloat16, device=w_c.device)
        dw = Tensor.custom_kernel(dw, dyf, hf, dys, hs,
          fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=P, N=K, K=M_local, SK=1))[0]
    return None, None, None, None, None, None, None, None, dh.uop, dw.uop, None, None, None, None

  if use_acc:
    assert sink is not None
    loss_per_tok = Tensor.custom_kernel(
      loss_out, dy_bf8, dy_sc, logits, targets_c, prefix_c, loss_weights, cmeta_c,
      h_c, w_c, h_fp8, w_fp8_t, h_sc, w_sc, sink,
      fxn=functools.partial(_fused_ce_e5m2_lm_sink_prg, arch=arch, T=M_local, P=P),
      grad_fxn=grad_fxn_lm,
    )[0]
  else:
    loss_per_tok = Tensor.custom_kernel(
      loss_out, dy_bf8, dy_sc, logits, targets_c, prefix_c, loss_weights, cmeta_c,
      h_c, w_c, h_fp8, w_fp8_t, h_sc, w_sc,
      fxn=functools.partial(_fused_ce_e5m2_lm_prg, arch=arch, T=M_local, P=P, dyn_p=use_dyn_p),
      grad_fxn=grad_fxn_lm,
    )[0]
  return loss_per_tok.mean()

def fast_linear_bf16(x: Tensor, w: Tensor, grad_acc: Tensor | None = None, sink: Tensor | None = None,
                     dw_buf: Tensor | None = None, scale: Tensor | None = None, fp8: bool = True,
                     acc_keep: Tensor | None = None, dw_mode: str = "allreduce",
                     resid_x: Tensor | None = None, resid_a: Tensor | None = None, post_c: Tensor | None = None,
                     fp8_x_inv: float | None = None, fp8_w_inv: float | None = None,
                     w_fp8_pair: tuple[Tensor, Tensor] | None = None,
                     x_fp8_pair: tuple[Tensor, Tensor] | None = None,
                     drx_acc: Tensor | None = None,
                     dy_bf8_box: list[tuple[Tensor, Tensor]] | None = None,
                     dx_acc: Tensor | None = None, dx_acc_add: bool = False, dx_emit: bool = True,
                     dx_acc_box: list[Tensor] | None = None,
                     dx_box: list[Tensor] | None = None) -> Tensor:
  """High-throughput RDNA3 WMMA BF16 linear layer: y = x @ (scale * w).T (or resid_a * resid_x + post_c * (x @ w.T)).
  x: (W, T, K) or (W*T, K) bf16 sharded on axis 0 (or single-GPU (..., K))
  w: (N, K) bf16 replicated across GPUs, OR (W, N, K) bf16 sharded on axis 0 (per-GPU weights!)
  dw_buf: optional (W, N, K) bf16 sharded axis 0 -> overwrites local per-GPU dW with ZERO AllReduce!
  scale: optional 0-D/(1,) scalar multiplier folded into w (exact d_scale computed without matrix AllReduce!).
  Falls back to standard matmul if M, N, K are not multiples of 128.
  """
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  w_sharded = is_multi and w.ndim == 3 and w.uop.axis == 0
  N, K = (w.shape[1], w.shape[2]) if w_sharded else (w.shape[0], w.shape[1])
  if sharded_0:
    M_local = (x.shape[0] // ndev) if x.ndim == 2 else (x.shape[1] * (x.shape[0] // ndev))
  else:
    M_local = x.numel() // K
  if M_local % 128 != 0 or N % 128 != 0 or K % 128 != 0 or x.dtype != dtypes.bfloat16 or w.dtype != dtypes.bfloat16:
    w_eff = (w * scale.cast(w.dtype)) if scale is not None else w
    y = (x @ w_eff.transpose(-2, -1)).contiguous()
    return fast_lincomb2(resid_x, y, resid_a, post_c) if (resid_x is not None and resid_a is not None and post_c is not None) else y

  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch
  out_shape = (*x.shape[:-1], N)
  x_c = x.contiguous()
  w_c = w.contiguous()
  out = _sharded_empty(out_shape, x_c, dtype=dtypes.bfloat16)

  # Pick Split-K for dW = dy^T @ x so all CUs are saturated (zero-copy _sharded_empty, no atomics!)
  blocks_2d = (N // 128) * (K // 128)
  if blocks_2d >= 512 or M_local < 512: SK = 1
  elif _is_cdna3(arch) and blocks_2d <= 6 and (M_local // 48) % 64 == 0: SK = 48
  elif _is_cdna3(arch) and blocks_2d <= 6 and (M_local // 32) % 64 == 0: SK = 32
  elif _is_cdna3(arch) and M_local >= 32768 and _use_c3_tn_256x256(arch, N, K, M_local, 8) and (N // 256) * (K // 256) > 20: SK = 8
  elif _is_cdna3(arch) and M_local >= 32768 and blocks_2d <= 256 and (M_local // 16) % 32 == 0: SK = 16
  elif (blocks_2d >= 96 if not _is_cdna3(arch) else blocks_2d >= 200) and (M_local // 4) % 64 == 0: SK = 4
  elif (M_local // 8) % 64 == 0: SK = 8
  elif (M_local // 4) % 64 == 0: SK = 4
  else: SK = 1

  # Native RDNA4 (gfx12) dynamic FP8 WMMA path (2x Tensor Core throughput + 2x smaller saved activations!)
  use_ga_fp8_acc = (dw_mode == "accum" and sharded_0 and not w_sharded and dw_buf is not None and sink is not None and acc_keep is not None)
  use_ga_fp8_add = (dw_mode == "add_allreduce" and sharded_0 and not w_sharded and dw_buf is not None and acc_keep is not None)
  use_fp8 = fp8 and _has_fp8(arch) and (os.environ.get("FP8", "1") != "0") and (dw_buf is None or use_ga_fp8_acc or use_ga_fp8_add)
  if use_fp8 and N >= 10000 and os.environ.get("FP8_LM_HEAD", "0") == "0":
    use_fp8 = False
  if (not use_fp8) and _is_cdna3(arch):
    if blocks_2d == 1 and M_local >= 8192 and (M_local // 256) % 32 == 0: SK = 256
    elif blocks_2d == 1 and M_local >= 4096 and (M_local // 128) % 32 == 0: SK = 128
    elif blocks_2d <= 6 and M_local >= 8192 and (M_local // 64) % 32 == 0: SK = 64
    elif N % 256 == 0 and K % 256 == 0 and (N // 256) * (K // 256) <= 16 and M_local >= 24576 and (M_local // 32) % 32 == 0: SK = 32
  elif (not use_fp8) and arch.startswith("gfx12"):
    if blocks_2d == 1 and M_local >= 4096 and (M_local // 64) % 64 == 0: SK = 64
    elif blocks_2d <= 6 and M_local >= 4096 and (M_local // 16) % 64 == 0: SK = 16
  if use_fp8:
    if (use_ga_fp8_acc or use_ga_fp8_add) and SK == 1 and (M_local // 4) % 64 == 0:
      SK = 4
    if scale is not None:
      w_c = (w_c * scale.cast(dtypes.bfloat16)).contiguous()
    if x_fp8_pair is not None:
      x_fp8, x_sc = x_fp8_pair
    else:
      x_fp8, x_sc = _quant_bf16_to_fp8(x_c, arch, is_bf8=False, fixed_inv_s=fp8_x_inv)
    w_fp8_t = None
    if w_fp8_pair is not None and scale is None and fp8_w_inv is None:
      w_fp8, w_sc = w_fp8_pair[0], w_fp8_pair[1]
      if len(w_fp8_pair) >= 3: w_fp8_t = w_fp8_pair[2]
    else:
      w_fp8, w_sc = _quant_bf16_to_fp8(w_c, arch, is_bf8=False, fixed_inv_s=fp8_w_inv)
    if resid_x is not None and resid_a is not None and post_c is not None and grad_acc is None and os.environ.get("FUSED_RESID_GEMM", "1") != "0":
      rx_c = resid_x.contiguous()
      a_sh = is_multi and resid_a.uop.axis == 0
      c_sh = is_multi and post_c.uop.axis == 0
      a_f = resid_a.float().reshape(ndev, 1).contiguous() if a_sh else resid_a.float().reshape(1).contiguous()
      c_f = post_c.float().reshape(ndev, 1).contiguous() if c_sh else post_c.float().reshape(1).contiguous()
      sc_shape = (ndev, 1) if sharded_0 else (1,)

      def grad_fxn_fp8_res(dou: UOp, ker: UOp):
        dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
        inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
        out_t = Tensor(ker.src[1].after(ker), device=ker.src[1].device)
        xf = Tensor(ker.src[4], device=ker.src[4].device)
        wf = Tensor(ker.src[5], device=ker.src[5].device)
        xs = Tensor(ker.src[6], device=ker.src[6].device)
        ws = Tensor(ker.src[7], device=ker.src[7].device)
        rx_t = Tensor(ker.src[8], device=ker.src[8].device)
        a_t = Tensor(ker.src[9], device=ker.src[9].device)
        c_t = Tensor(ker.src[10], device=ker.src[10].device)
        drx_dst = drx_acc if drx_acc is not None else _sharded_empty(rx_c.shape, dy, dtype=dtypes.bfloat16)
        dy_bf8 = _sharded_empty(out_shape, dy, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(out_shape, dtype=dtypes.uint8, device=dy.device)
        dy_sc = _sharded_empty(sc_shape, dy, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=dy.device)
        lc_nwg = 608 if _is_cdna3(arch) else 512
        dap = _sharded_empty((ndev, lc_nwg) if sharded_0 else (lc_nwg,), dy, dtype=dtypes.float32)
        dcp = _sharded_empty((ndev, lc_nwg) if sharded_0 else (lc_nwg,), dy, dtype=dtypes.float32)
        drx, dy_bf8, dy_sc, dap, dcp = Tensor.custom_kernel(drx_dst, dy_bf8, dy_sc, dap, dcp, dy, rx_t, out_t, a_t, c_t,
          fxn=functools.partial(_lc2_bwd_dx_e5m2_prg, arch=arch, N_vec8=(M_local * N) // 8, inv_s=inv_s))[:5]
        da, dc = _fast_sum2_f32(dap, dcp, a_f.shape, c_f.shape, a_sh, c_sh, arch)
        dx = _sharded_empty(x_c.shape, dy, dtype=dtypes.bfloat16)
        if w_fp8_t is not None and os.environ.get("FP8_WT_NT", "1") != "0":
          dx = Tensor.custom_kernel(dx, dy_bf8, w_fp8_t, dy_sc, ws,
            fxn=functools.partial(_gemm_nt_bf8_prg, arch=arch, M=M_local, N=K, K=N))[0]
        else:
          dx = Tensor.custom_kernel(dx, dy_bf8, wf, dy_sc, ws,
            fxn=functools.partial(_gemm_nn_fp8_prg, arch=arch, M=M_local, N=K, K=N))[0]
        drx_ret = None if drx_acc is not None else drx.uop
        if sharded_0:
          if use_ga_fp8_acc:
            assert dw_buf is not None and sink is not None and acc_keep is not None
            if dw_buf.ndim == 4:
              tn_prg = _gemm_tn_fp8_skbf16_prg if dw_buf.dtype == dtypes.bfloat16 else _gemm_tn_fp8_prg
              g_upd = Tensor.custom_kernel(dw_buf, dy_bf8, xf, dy_sc, xs,
                fxn=functools.partial(tn_prg, arch=arch, M=N, N=K, K=M_local, SK=dw_buf.shape[1]))[0]
            else:
              assert SK > 1
              dw_part = _sharded_empty((ndev, SK, N, K), dy, dtype=dtypes.float32)
              dw_part = Tensor.custom_kernel(dw_part, dy_bf8, xf, dy_sc, xs,
                fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
              g_upd = Tensor.custom_kernel(dw_buf, dw_part, acc_keep,
                fxn=functools.partial(_reduce_sk_acc_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
            s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
            return None, dx.uop, None, None, None, None, None, drx_ret, da.uop, dc.uop, s_grad.uop
          if SK > 1:
            dw_part = _sharded_empty((ndev, SK, N, K), dy, dtype=dtypes.float32)
            dw_part = Tensor.custom_kernel(dw_part, dy_bf8, xf, dy_sc, xs,
              fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
            dw_loc = _sharded_empty((ndev, N, K), dy, dtype=dtypes.bfloat16)
            if use_ga_fp8_add:
              assert dw_buf is not None and acc_keep is not None
              dw_loc = Tensor.custom_kernel(dw_loc, dw_part, dw_buf, acc_keep,
                fxn=functools.partial(_reduce_sk_add_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
            else:
              dw_loc = Tensor.custom_kernel(dw_loc, dw_part,
                fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
          else:
            dw_loc = _sharded_empty((ndev, N, K), dy, dtype=dtypes.bfloat16)
            dw_loc = Tensor.custom_kernel(dw_loc, dy_bf8, xf, dy_sc, xs,
              fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
          dw = dw_loc if w_sharded else dw_loc.sum(axis=0)
        else:
          if SK > 1:
            dw_part = Tensor.empty(SK, N, K, dtype=dtypes.float32, device=w_c.device)
            dw_part = Tensor.custom_kernel(dw_part, dy_bf8, xf, dy_sc, xs,
              fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
            dw = dw_part.sum(axis=0).cast(dtypes.bfloat16)
          else:
            dw = Tensor.empty(N, K, dtype=dtypes.bfloat16, device=w_c.device)
            dw = Tensor.custom_kernel(dw, dy_bf8, xf, dy_sc, xs,
              fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
        return None, dx.uop, dw.uop, None, None, None, None, drx_ret, da.uop, dc.uop

      if use_ga_fp8_acc:
        assert sink is not None
        return Tensor.custom_kernel(out, x_c, w_c, x_fp8, w_fp8, x_sc, w_sc, rx_c, a_f, c_f, sink,
          fxn=functools.partial(_gemm_nt_fp8_res_sink_prg, arch=arch, M=M_local, N=N, K=K),
          grad_fxn=grad_fxn_fp8_res)[0]
      return Tensor.custom_kernel(out, x_c, w_c, x_fp8, w_fp8, x_sc, w_sc, rx_c, a_f, c_f,
        fxn=functools.partial(_gemm_nt_fp8_res_prg, arch=arch, M=M_local, N=N, K=K),
        grad_fxn=grad_fxn_fp8_res)[0]
    if grad_acc is not None and sink is not None and sharded_0 and not w_sharded:
      def grad_fxn_fp8_acc(dou: UOp, ker: UOp):
        dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
        dy_bf8, dy_sc = _quant_bf16_to_fp8(dy, arch, is_bf8=True)
        xf = Tensor(ker.src[4], device=ker.src[4].device)
        wf = Tensor(ker.src[5], device=ker.src[5].device)
        xs = Tensor(ker.src[6], device=ker.src[6].device)
        ws = Tensor(ker.src[7], device=ker.src[7].device)
        dx = _sharded_empty(x_c.shape, dy, dtype=dtypes.bfloat16)
        if w_fp8_t is not None and os.environ.get("FP8_WT_NT", "1") != "0":
          dx = Tensor.custom_kernel(dx, dy_bf8, w_fp8_t, dy_sc, ws,
            fxn=functools.partial(_gemm_nt_bf8_prg, arch=arch, M=M_local, N=K, K=N))[0]
        else:
          dx = Tensor.custom_kernel(dx, dy_bf8, wf, dy_sc, ws,
            fxn=functools.partial(_gemm_nn_fp8_prg, arch=arch, M=M_local, N=K, K=N))[0]
        g_upd = Tensor.custom_kernel(grad_acc, dy_bf8, xf, dy_sc, xs,
          fxn=functools.partial(_gemm_tn_acc_fp8_prg, arch=arch, M=N, N=K, K=M_local))[0]
        s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
        return None, dx.uop, None, None, None, None, None, s_grad.uop

      return Tensor.custom_kernel(out, x_c, w_c, x_fp8, w_fp8, x_sc, w_sc, sink,
        fxn=functools.partial(_gemm_nt_fp8_sink_prg, arch=arch, M=M_local, N=N, K=K),
        grad_fxn=grad_fxn_fp8_acc)[0]

    def grad_fxn_fp8(dou: UOp, ker: UOp):
      if dy_bf8_box is not None and len(dy_bf8_box) > 0:
        dy_bf8, dy_sc = dy_bf8_box[0]
        dy_ref = dy_bf8
      else:
        dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
        dy_bf8, dy_sc = _quant_bf16_to_fp8(dy, arch, is_bf8=True, fixed_dy=True)
        dy_ref = dy
      xf = Tensor(ker.src[4], device=ker.src[4].device)
      wf = Tensor(ker.src[5], device=ker.src[5].device)
      xs = Tensor(ker.src[6], device=ker.src[6].device)
      ws = Tensor(ker.src[7], device=ker.src[7].device)
      dx_acc_eff = dx_acc_box[0] if (dx_acc_box and len(dx_acc_box) > 0) else dx_acc
      if dx_acc_eff is not None and dx_acc_add and not (w_fp8_t is not None and os.environ.get("FP8_WT_NT", "1") != "0"):
        dx = Tensor.custom_kernel(dx_acc_eff, dy_bf8, wf, dy_sc, ws,
          fxn=functools.partial(_gemm_nn_fp8_add_prg, arch=arch, M=M_local, N=K, K=N))[0]
      else:
        dx = dx_acc_eff if (dx_acc_eff is not None and not dx_acc_add) else _sharded_empty(x_c.shape, dy_ref, dtype=dtypes.bfloat16)
        if w_fp8_t is not None and os.environ.get("FP8_WT_NT", "1") != "0":
          dx = Tensor.custom_kernel(dx, dy_bf8, w_fp8_t, dy_sc, ws,
            fxn=functools.partial(_gemm_nt_bf8_prg, arch=arch, M=M_local, N=K, K=N))[0]
        else:
          dx = Tensor.custom_kernel(dx, dy_bf8, wf, dy_sc, ws,
            fxn=functools.partial(_gemm_nn_fp8_prg, arch=arch, M=M_local, N=K, K=N))[0]
      if dx_box is not None:
        dx_box.append(dx)
        dx_ret = None
      else:
        dx_ret = dx.uop if (dx_acc_eff is None or dx_emit) else None
      if sharded_0:
        if use_ga_fp8_acc:
          assert dw_buf is not None and sink is not None and acc_keep is not None
          if dw_buf.ndim == 4:
            tn_prg = _gemm_tn_fp8_skbf16_prg if dw_buf.dtype == dtypes.bfloat16 else _gemm_tn_fp8_prg
            g_upd = Tensor.custom_kernel(dw_buf, dy_bf8, xf, dy_sc, xs,
              fxn=functools.partial(tn_prg, arch=arch, M=N, N=K, K=M_local, SK=dw_buf.shape[1]))[0]
          else:
            assert SK > 1
            dw_part = _sharded_empty((ndev, SK, N, K), dy_ref, dtype=dtypes.float32)
            dw_part = Tensor.custom_kernel(dw_part, dy_bf8, xf, dy_sc, xs,
              fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
            g_upd = Tensor.custom_kernel(dw_buf, dw_part, acc_keep,
              fxn=functools.partial(_reduce_sk_acc_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
          s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
          return None, dx_ret, None, None, None, None, None, s_grad.uop
        if SK > 1:
          dw_part = _sharded_empty((ndev, SK, N, K), dy_ref, dtype=dtypes.float32)
          dw_part = Tensor.custom_kernel(dw_part, dy_bf8, xf, dy_sc, xs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
          dw_loc = _sharded_empty((ndev, N, K), dy_ref, dtype=dtypes.bfloat16)
          if use_ga_fp8_add:
            assert dw_buf is not None and acc_keep is not None
            dw_loc = Tensor.custom_kernel(dw_loc, dw_part, dw_buf, acc_keep,
              fxn=functools.partial(_reduce_sk_add_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
          else:
            dw_loc = Tensor.custom_kernel(dw_loc, dw_part,
              fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
        else:
          dw_loc = _sharded_empty((ndev, N, K), dy_ref, dtype=dtypes.bfloat16)
          dw_loc = Tensor.custom_kernel(dw_loc, dy_bf8, xf, dy_sc, xs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
        dw = dw_loc if w_sharded else dw_loc.sum(axis=0)
      else:
        if SK > 1:
          dw_part = Tensor.empty(SK, N, K, dtype=dtypes.float32, device=w_c.device)
          dw_part = Tensor.custom_kernel(dw_part, dy_bf8, xf, dy_sc, xs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
          dw = dw_part.sum(axis=0).cast(dtypes.bfloat16)
        else:
          dw = Tensor.empty(N, K, dtype=dtypes.bfloat16, device=w_c.device)
          dw = Tensor.custom_kernel(dw, dy_bf8, xf, dy_sc, xs,
            fxn=functools.partial(_gemm_tn_fp8_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
      return None, dx_ret, dw.uop, None, None, None, None

    if use_ga_fp8_acc:
      assert sink is not None
      res = Tensor.custom_kernel(out, x_c, w_c, x_fp8, w_fp8, x_sc, w_sc, sink,
        fxn=functools.partial(_gemm_nt_fp8_sink_prg, arch=arch, M=M_local, N=N, K=K),
        grad_fxn=grad_fxn_fp8)[0]
    else:
      res = Tensor.custom_kernel(out, x_c, w_c, x_fp8, w_fp8, x_sc, w_sc,
        fxn=functools.partial(_gemm_nt_fp8_prg, arch=arch, M=M_local, N=N, K=K),
        grad_fxn=grad_fxn_fp8)[0]
    if resid_x is not None and resid_a is not None and post_c is not None:
      return fast_lincomb2(resid_x, res, resid_a, post_c)
    return res

  if resid_x is not None and resid_a is not None and post_c is not None:
    if ((arch.startswith("gfx12") or _is_cdna3(arch)) and grad_acc is None and scale is None and dw_buf is not None and sink is not None
        and sharded_0 and not w_sharded and os.environ.get("FUSED_RESID_GEMM", "1") != "0"):
      if acc_keep is not None and SK == 1 and (M_local // 4) % 64 == 0:
        SK = 4
      rx_c = resid_x.contiguous()
      a_sh = is_multi and resid_a.uop.axis == 0
      c_sh = is_multi and post_c.uop.axis == 0
      a_f = resid_a.float().reshape(ndev, 1).contiguous() if a_sh else resid_a.float().reshape(1).contiguous()
      c_f = post_c.float().reshape(ndev, 1).contiguous() if c_sh else post_c.float().reshape(1).contiguous()

      def grad_fxn_local_res(dou: UOp, ker: UOp):
        dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
        out_t = Tensor(ker.src[1].after(ker), device=ker.src[1].device)
        x_t = Tensor(ker.src[2], device=ker.src[2].device)
        w_t = Tensor(ker.src[3], device=ker.src[3].device)
        rx_t = Tensor(ker.src[4], device=ker.src[4].device)
        a_t = Tensor(ker.src[5], device=ker.src[5].device)
        c_t = Tensor(ker.src[6], device=ker.src[6].device)
        drx_dst = drx_acc if drx_acc is not None else _sharded_empty(rx_c.shape, dy, dtype=dtypes.bfloat16)
        dz = _sharded_empty(out_shape, dy, dtype=dtypes.bfloat16)
        dap = _sharded_empty((ndev, 512), dy, dtype=dtypes.float32)
        dcp = _sharded_empty((ndev, 512), dy, dtype=dtypes.float32)
        drx, dz, dap, dcp = Tensor.custom_kernel(drx_dst, dz, dap, dcp, dy, rx_t, out_t, a_t, c_t,
          fxn=functools.partial(_lc2_bwd_dx_bf16_prg, arch=arch, N_vec8=(M_local * N) // 8))[:4]
        da, dc = _fast_sum2_f32(dap, dcp, a_f.shape, c_f.shape, a_sh, c_sh, arch)
        dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
        dx = Tensor.custom_kernel(dx, dz, w_t,
          fxn=functools.partial(_gemm_nn_prg, arch=arch, M=M_local, N=K, K=N))[0]
        if SK > 1:
          dw_part = _sharded_empty((ndev, SK, N, K), x_t, dtype=dtypes.float32)
          dw_part = Tensor.custom_kernel(dw_part, dz, x_t,
            fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
          if acc_keep is not None:
            g_upd = Tensor.custom_kernel(dw_buf, dw_part, acc_keep,
              fxn=functools.partial(_reduce_sk_acc_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
          else:
            g_upd = Tensor.custom_kernel(dw_buf, dw_part,
              fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
        else:
          assert acc_keep is None, "BF16 grad_accum requires SK > 1"
          g_upd = Tensor.custom_kernel(dw_buf, dz, x_t,
            fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
        s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
        drx_ret = None if drx_acc is not None else drx.uop
        return None, dx.uop, None, drx_ret, da.uop, dc.uop, s_grad.uop

      return Tensor.custom_kernel(out, x_c, w_c, rx_c, a_f, c_f, sink,
        fxn=functools.partial(_gemm_nt_res_sink_prg, arch=arch, M=M_local, N=N, K=K),
        grad_fxn=grad_fxn_local_res)[0]
    y_res = fast_linear_bf16(x, w, grad_acc=grad_acc, sink=sink, dw_buf=dw_buf, scale=scale,
                             fp8=False, acc_keep=acc_keep, dw_mode=dw_mode)
    return fast_lincomb2(resid_x, y_res, resid_a, post_c)

  if dw_buf is not None and sink is not None and sharded_0 and not w_sharded:
    if acc_keep is not None and SK == 1 and (M_local // 4) % 64 == 0:
      SK = 4
    if scale is None:
      def grad_fxn_local(dou: UOp, ker: UOp):
        dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
        x_t = Tensor(ker.src[2], device=ker.src[2].device)
        w_t = Tensor(ker.src[3], device=ker.src[3].device)
        dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
        dx = Tensor.custom_kernel(dx, dy, w_t,
          fxn=functools.partial(_gemm_nn_prg, arch=arch, M=M_local, N=K, K=N))[0]
        if SK > 1:
          dw_part = _sharded_empty((ndev, SK, N, K), x_t, dtype=dtypes.float32)
          dw_part = Tensor.custom_kernel(dw_part, dy, x_t,
            fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
          if acc_keep is not None:
            g_upd = Tensor.custom_kernel(dw_buf, dw_part, acc_keep,
              fxn=functools.partial(_reduce_sk_acc_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
          else:
            g_upd = Tensor.custom_kernel(dw_buf, dw_part,
              fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
        else:
          assert acc_keep is None, "BF16 grad_accum requires SK > 1"
          g_upd = Tensor.custom_kernel(dw_buf, dy, x_t,
            fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
        s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
        return None, dx.uop, None, s_grad.uop

      return Tensor.custom_kernel(out, x_c, w_c, sink,
        fxn=functools.partial(_gemm_nt_sink_prg, arch=arch, M=M_local, N=N, K=K),
        grad_fxn=grad_fxn_local)[0]

    s_f = scale.float().reshape(1).contiguous()
    w_eff = (w_c * s_f.cast(dtypes.bfloat16)).contiguous()
    def grad_fxn_local_scale(dou: UOp, ker: UOp):
      dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      x_t = Tensor(ker.src[2], device=ker.src[2].device)
      we_t = Tensor(ker.src[3], device=ker.src[3].device)
      w_t = Tensor(ker.src[4], device=ker.src[4].device)
      sc_t = Tensor(ker.src[5], device=ker.src[5].device)
      dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
      dx = Tensor.custom_kernel(dx, dy, we_t,
        fxn=functools.partial(_gemm_nn_prg, arch=arch, M=M_local, N=K, K=N))[0]
      dsp = _sharded_empty((ndev, 256), x_t, dtype=dtypes.float32)
      if SK > 1:
        dw_part = _sharded_empty((ndev, SK, N, K), x_t, dtype=dtypes.float32)
        dw_part = Tensor.custom_kernel(dw_part, dy, x_t,
          fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
        g_upd, dsp = Tensor.custom_kernel(dw_buf, dsp, dw_part, w_t, sc_t,
          fxn=functools.partial(_reduce_sk_scale_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[:2]
      else:
        dw_eff = _sharded_empty((ndev, N, K), x_t, dtype=dtypes.bfloat16)
        dw_eff = Tensor.custom_kernel(dw_eff, dy, x_t,
          fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
        g_upd, dsp = Tensor.custom_kernel(dw_buf, dsp, dw_eff, w_t, sc_t,
          fxn=functools.partial(_scale_dot_bf16_prg, arch=arch, n_elems=N * K))[:2]
      d_sc = dsp.sum().reshape(s_f.shape)
      s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
      return None, dx.uop, None, None, d_sc.uop, s_grad.uop

    return Tensor.custom_kernel(out, x_c, w_eff, w_c, s_f, sink,
      fxn=functools.partial(_gemm_nt_scale_sink_prg, arch=arch, M=M_local, N=N, K=K),
      grad_fxn=grad_fxn_local_scale)[0]

  if scale is not None:
    sc_v = scale.cast(dtypes.bfloat16) if isinstance(scale, Tensor) else scale
    w_c = (w_c * sc_v).cast(dtypes.bfloat16).contiguous()

  if grad_acc is not None and sink is not None and sharded_0 and not w_sharded:
    def grad_fxn_acc(dou: UOp, ker: UOp):
      dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      x_t = Tensor(ker.src[2], device=ker.src[2].device)
      w_t = Tensor(ker.src[3], device=ker.src[3].device)
      dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
      dx = Tensor.custom_kernel(dx, dy, w_t,
        fxn=functools.partial(_gemm_nn_prg, arch=arch, M=M_local, N=K, K=N))[0]
      g_upd = Tensor.custom_kernel(grad_acc, dy, x_t,
        fxn=functools.partial(_gemm_tn_acc_prg, arch=arch, M=N, N=K, K=M_local))[0]
      s_grad = (g_upd.reshape(ndev, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
      return None, dx.uop, None, s_grad.uop

    return Tensor.custom_kernel(out, x_c, w_c, sink,
      fxn=functools.partial(_gemm_nt_sink_prg, arch=arch, M=M_local, N=N, K=K),
      grad_fxn=grad_fxn_acc)[0]

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    x_t = Tensor(ker.src[2], device=ker.src[2].device)
    w_t = Tensor(ker.src[3], device=ker.src[3].device)

    # dx[M_local, K] = dy[M_local, N] @ w[N, K] (optionally accumulated in-place into dx_acc!)
    dx_acc_eff = dx_acc_box[0] if (dx_acc_box and len(dx_acc_box) > 0) else dx_acc
    dx = dx_acc_eff if dx_acc_eff is not None else _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
    dx = Tensor.custom_kernel(dx, dy, w_t,
      fxn=functools.partial(_gemm_nn_prg, arch=arch, M=M_local, N=K, K=N, add_c=(dx_acc_eff is not None and dx_acc_add)))[0]

    # dW[N, K] = dy[M_local, N]^T @ x[M_local, K] (allreduced if w is replicated, kept sharded if w_sharded!)
    if sharded_0:
      if SK > 1:
        dw_part = _sharded_empty((ndev, SK, N, K), x_t, dtype=dtypes.float32)
        dw_part = Tensor.custom_kernel(dw_part, dy, x_t,
          fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
        dw_loc = _sharded_empty((ndev, N, K), x_t, dtype=dtypes.bfloat16)
        dw_loc = Tensor.custom_kernel(dw_loc, dw_part,
          fxn=functools.partial(_reduce_sk_bf16_prg, arch=arch, n_elems=N * K, SK=SK))[0]
      else:
        dw_loc = _sharded_empty((ndev, N, K), x_t, dtype=dtypes.bfloat16)
        dw_loc = Tensor.custom_kernel(dw_loc, dy, x_t,
          fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
      dw = dw_loc if w_sharded else dw_loc.sum(axis=0)
    else:
      if SK > 1:
        dw_part = Tensor.empty(SK, N, K, dtype=dtypes.float32, device=w_t.device)
        dw_part = Tensor.custom_kernel(dw_part, dy, x_t,
          fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=SK))[0]
        dw = dw_part.sum(axis=0).cast(dtypes.bfloat16)
      else:
        dw = Tensor.empty(N, K, dtype=dtypes.bfloat16, device=w_t.device)
        dw = Tensor.custom_kernel(dw, dy, x_t,
          fxn=functools.partial(_gemm_tn_prg, arch=arch, M=N, N=K, K=M_local, SK=1))[0]
    return None, (dx.uop if (dx_acc is None or dx_emit) else None), dw.uop

  return Tensor.custom_kernel(out, x_c, w_c,
    fxn=functools.partial(_gemm_nt_prg, arch=arch, M=M_local, N=N, K=K),
    grad_fxn=grad_fxn)[0]


# =============================================================================
# 6. Batched RDNA3 WMMA BF16 GEMM for ANVIL Orthogonalization (82 TFLOPS -> 56ms -> ~7ms!)
# =============================================================================

def _bgemm_nt_code(B: int, M: int, N: int, K: int, rdna4: bool = False, add_src: bool = False, alpha: float = 0.0, beta: float = 1.0) -> str:
  # C[b, M, N] = A[b, M, K] @ X[b, N, K]^T (optional fused alpha*D + beta*acc)
  args = "short *C_all, const short *A_all, const short *B_all, const short *D_all" if add_src else "short *C_all, const short *A_all, const short *B_all"
  d_ptr = "  const short *D = D_all + (long)bz * GM_M * GM_N;\n" if add_src else ""
  store = (f"long idx = (long)c_row * GM_N + c_col; C[idx] = f32_to_bf16({alpha:.10e}f * bf16_to_f32(D[idx]) + {beta:.10e}f * acc[i][j][k]);"
           if add_src else "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);")
  if rdna4:
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void bgemm_nt_bf16({args}) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  const short *A = A_all + (long)bz * GM_M * GM_K;
  const short *B = B_all + (long)bz * GM_N * GM_K;
  short *C = C_all + (long)bz * GM_M * GM_N;
{d_ptr}
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[128][40];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;
  int r0 = tid >> 2; int c0 = (tid & 3) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[r0][c0])      = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&s_a[r0 + 64][c0]) = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + k0 + c0));
    *((int4_t *)&s_b[r0][c0])      = *((const int4_t *)(B + (long)(n_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&s_b[r0 + 64][c0]) = *((const int4_t *)(B + (long)(n_base + r0 + 64) * GM_K + k0 + c0));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      auto ld8 = [](const short *p) -> bf16_8 {{
        int2_t v0 = *((const int2_t *)p); int2_t v1 = *((const int2_t *)(p + 8));
        const short *p0 = (const short *)&v0; const short *p1 = (const short *)&v1;
        return (bf16_8){{p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]}};
      }};
      bf16_8 a0 = ld8(&s_a[wm * 32 + lane16][ks + half * 4]);
      bf16_8 a1 = ld8(&s_a[wm * 32 + 16 + lane16][ks + half * 4]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj = ld8(&s_b[wn * 64 + j * 16 + lane16][ks + half * 4]);
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {store}
      }}
    }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void bgemm_nt_bf16({args}) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  const short *A = A_all + (long)bz * GM_M * GM_K;
  const short *B = B_all + (long)bz * GM_N * GM_K;
  short *C = C_all + (long)bz * GM_M * GM_N;
{d_ptr}
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[128][40];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int r0 = tid >> 2;
  int c0 = (tid & 3) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[r0][c0])      = *((const int4_t *)(A + (long)(m_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&s_a[r0 + 64][c0]) = *((const int4_t *)(A + (long)(m_base + r0 + 64) * GM_K + k0 + c0));
    *((int4_t *)&s_b[r0][c0])      = *((const int4_t *)(B + (long)(n_base + r0) * GM_K + k0 + c0));
    *((int4_t *)&s_b[r0 + 64][c0]) = *((const int4_t *)(B + (long)(n_base + r0 + 64) * GM_K + k0 + c0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0 = *((const bf16_16 *)&s_a[wm * 32 + lane16][ks]);
      bf16_16 a1 = *((const bf16_16 *)&s_a[wm * 32 + 16 + lane16][ks]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj = *((const bf16_16 *)&s_b[wn * 64 + j * 16 + lane16][ks]);
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        {store}
      }}
    }}
  }}
}}
"""

def _bgemm_nn_code(B: int, M: int, N: int, K: int, rdna4: bool = False, add_src: bool = False, alpha: float = 0.0, beta: float = 1.0) -> str:
  # C[b, M, N] = A[b, M, K] @ B[b, K, N] (optional fused alpha*D + beta*acc)
  args = "short *C_all, const short *A_all, const short *B_all, const short *D_all" if add_src else "short *C_all, const short *A_all, const short *B_all"
  d_ptr = "  const short *D = D_all + (long)bz * GM_M * GM_N;\n" if add_src else ""
  store = (f"long idx = (long)c_row * GM_N + c_col; C[idx] = f32_to_bf16({alpha:.10e}f * bf16_to_f32(D[idx]) + {beta:.10e}f * acc[i][j][k]);"
           if add_src else "C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);")
  if rdna4:
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void bgemm_nn_bf16({args}) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  const short *A = A_all + (long)bz * GM_M * GM_K;
  const short *B = B_all + (long)bz * GM_K * GM_N;
  short *C = C_all + (long)bz * GM_M * GM_N;
{d_ptr}
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;
  int a_r0 = tid >> 2; int a_c0 = (tid & 3) * 8;
  int b_k0 = tid >> 4; int b_n0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[a_r0][a_c0])      = *((const int4_t *)(A + (long)(m_base + a_r0) * GM_K + k0 + a_c0));
    *((int4_t *)&s_a[a_r0 + 64][a_c0]) = *((const int4_t *)(A + (long)(m_base + a_r0 + 64) * GM_K + k0 + a_c0));
    *((int4_t *)&s_b[b_k0][b_n0])      = *((const int4_t *)(B + (long)(k0 + b_k0) * GM_N + n_base + b_n0));
    *((int4_t *)&s_b[b_k0 + 16][b_n0]) = *((const int4_t *)(B + (long)(k0 + b_k0 + 16) * GM_N + n_base + b_n0));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      auto ld8 = [](const short *p) -> bf16_8 {{
        int2_t v0 = *((const int2_t *)p); int2_t v1 = *((const int2_t *)(p + 8));
        const short *p0 = (const short *)&v0; const short *p1 = (const short *)&v1;
        return (bf16_8){{p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]}};
      }};
      bf16_8 a0 = ld8(&s_a[wm * 32 + lane16][ks + half * 4]);
      bf16_8 a1 = ld8(&s_a[wm * 32 + 16 + lane16][ks + half * 4]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj;
        int col = wn * 64 + j * 16 + lane16;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ bj[k] = s_b[ks + half * 4 + k][col]; bj[4 + k] = s_b[ks + 8 + half * 4 + k][col]; }}
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        {store}
      }}
    }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void bgemm_nn_bf16({args}) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  const short *A = A_all + (long)bz * GM_M * GM_K;
  const short *B = B_all + (long)bz * GM_K * GM_N;
  short *C = C_all + (long)bz * GM_M * GM_N;
{d_ptr}
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[128][40];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int a_r0 = tid >> 2;
  int a_c0 = (tid & 3) * 8;
  int b_k0 = tid >> 4;
  int b_n0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[a_r0][a_c0])      = *((const int4_t *)(A + (long)(m_base + a_r0) * GM_K + k0 + a_c0));
    *((int4_t *)&s_a[a_r0 + 64][a_c0]) = *((const int4_t *)(A + (long)(m_base + a_r0 + 64) * GM_K + k0 + a_c0));
    *((int4_t *)&s_b[b_k0][b_n0])      = *((const int4_t *)(B + (long)(k0 + b_k0) * GM_N + n_base + b_n0));
    *((int4_t *)&s_b[b_k0 + 16][b_n0]) = *((const int4_t *)(B + (long)(k0 + b_k0 + 16) * GM_N + n_base + b_n0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0 = *((const bf16_16 *)&s_a[wm * 32 + lane16][ks]);
      bf16_16 a1 = *((const bf16_16 *)&s_a[wm * 32 + 16 + lane16][ks]);
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj;
        #pragma unroll
        for (int k = 0; k < 16; k++) bj[k] = s_b[ks + k][wn * 64 + j * 16 + lane16];
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        {store}
      }}
    }}
  }}
}}
"""

def _bgemm_tn_code(B: int, M: int, N: int, K: int, rdna4: bool = False) -> str:
  # C[b, M, N] = A[b, K, M]^T @ B[b, K, N]
  if rdna4:
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void bgemm_tn_bf16(short *C_all, const short *A_all, const short *B_all) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  const short *A = A_all + (long)bz * GM_K * GM_M;
  const short *B = B_all + (long)bz * GM_K * GM_N;
  short *C = C_all + (long)bz * GM_M * GM_N;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int lane16 = lane & 15; int half = lane >> 4;
  int wm = warp >> 1; int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[32][136];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128; int n_base = bx * 128;
  int l_k0 = tid >> 4; int l_c0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[l_k0][l_c0])      = *((const int4_t *)(A + (long)(k0 + l_k0) * GM_M + m_base + l_c0));
    *((int4_t *)&s_a[l_k0 + 16][l_c0]) = *((const int4_t *)(A + (long)(k0 + l_k0 + 16) * GM_M + m_base + l_c0));
    *((int4_t *)&s_b[l_k0][l_c0])      = *((const int4_t *)(B + (long)(k0 + l_k0) * GM_N + n_base + l_c0));
    *((int4_t *)&s_b[l_k0 + 16][l_c0]) = *((const int4_t *)(B + (long)(k0 + l_k0 + 16) * GM_N + n_base + l_c0));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_8 a0, a1;
      int ca0 = wm * 32 + lane16; int ca1 = wm * 32 + 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 4; k++) {{
        a0[k] = s_a[ks + half * 4 + k][ca0]; a0[4 + k] = s_a[ks + 8 + half * 4 + k][ca0];
        a1[k] = s_a[ks + half * 4 + k][ca1]; a1[4 + k] = s_a[ks + 8 + half * 4 + k][ca1];
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_8 bj; int cb = wn * 64 + j * 16 + lane16;
        #pragma unroll
        for (int k = 0; k < 4; k++) {{ bj[k] = s_b[ks + half * 4 + k][cb]; bj[4 + k] = s_b[ks + 8 + half * 4 + k][cb]; }}
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half * 8 + k;
        C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);
      }}
    }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define GM_M {M}
#define GM_N {N}
#define GM_K {K}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void bgemm_tn_bf16(short *C_all, const short *A_all, const short *B_all) {{
  int bx = __builtin_amdgcn_workgroup_id_x();
  int by = __builtin_amdgcn_workgroup_id_y();
  int bz = __builtin_amdgcn_workgroup_id_z();
  const short *A = A_all + (long)bz * GM_K * GM_M;
  const short *B = B_all + (long)bz * GM_K * GM_N;
  short *C = C_all + (long)bz * GM_M * GM_N;

  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int lane16 = lane & 15;
  int half = lane >> 4;
  int wm = warp >> 1;
  int wn = warp & 1;

  __attribute__((shared, aligned(32))) short s_a[32][136];
  __attribute__((shared, aligned(32))) short s_b[32][136];

  fp32_8 acc[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++)
    #pragma unroll
    for (int j = 0; j < 4; j++)
      acc[i][j] = {{0,0,0,0,0,0,0,0}};

  int m_base = by * 128;
  int n_base = bx * 128;
  int l_k0 = tid >> 4;
  int l_c0 = (tid & 15) * 8;

  for (int k0 = 0; k0 < GM_K; k0 += 32) {{
    *((int4_t *)&s_a[l_k0][l_c0])      = *((const int4_t *)(A + (long)(k0 + l_k0) * GM_M + m_base + l_c0));
    *((int4_t *)&s_a[l_k0 + 16][l_c0]) = *((const int4_t *)(A + (long)(k0 + l_k0 + 16) * GM_M + m_base + l_c0));
    *((int4_t *)&s_b[l_k0][l_c0])      = *((const int4_t *)(B + (long)(k0 + l_k0) * GM_N + n_base + l_c0));
    *((int4_t *)&s_b[l_k0 + 16][l_c0]) = *((const int4_t *)(B + (long)(k0 + l_k0 + 16) * GM_N + n_base + l_c0));

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

    #pragma unroll
    for (int ks = 0; ks < 32; ks += 16) {{
      bf16_16 a0, a1;
      #pragma unroll
      for (int k = 0; k < 16; k++) {{
        a0[k] = s_a[ks + k][wm * 32 + lane16];
        a1[k] = s_a[ks + k][wm * 32 + 16 + lane16];
      }}
      #pragma unroll
      for (int j = 0; j < 4; j++) {{
        bf16_16 bj;
        #pragma unroll
        for (int k = 0; k < 16; k++) bj[k] = s_b[ks + k][wn * 64 + j * 16 + lane16];
        acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, bj, acc[0][j]);
        acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, bj, acc[1][j]);
      }}
    }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}

  #pragma unroll
  for (int i = 0; i < 2; i++) {{
    #pragma unroll
    for (int j = 0; j < 4; j++) {{
      int c_col = n_base + wn * 64 + j * 16 + lane16;
      #pragma unroll
      for (int k = 0; k < 8; k++) {{
        int c_row = m_base + wm * 32 + i * 16 + half + 2 * k;
        C[(long)c_row * GM_N + c_col] = f32_to_bf16(acc[i][j][k]);
      }}
    }}
  }}
}}
"""

def _bgemm_nt_prg(c:UOp, a:UOp, b:UOp, arch:str, B:int, M:int, N:int, K:int):
  code = cdna3_bgemm_nt_bf16_code(B, M, N, K) if _is_cdna3(arch) else _bgemm_nt_code(B, M, N, K, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"bgemm_nt_{B}_{M}_{N}_{K}", code, arch, (c, a, b), (N // 128, M // 128, B), (256,))

def _bgemm_nt_add_prg(c:UOp, a:UOp, b:UOp, d:UOp, arch:str, B:int, M:int, N:int, K:int, alpha:float, beta:float):
  code = (cdna3_bgemm_nt_bf16_code(B, M, N, K, add_src=True, alpha=alpha, beta=beta) if _is_cdna3(arch)
          else _bgemm_nt_code(B, M, N, K, rdna4=arch.startswith("gfx12"), add_src=True, alpha=alpha, beta=beta))
  tag = f"{int(round(alpha * 1e6))}_{int(round(beta * 1e6))}".replace("-", "m")
  return _compile_hip_uop(f"bgemm_nta_{B}_{M}_{N}_{K}_{tag}", code, arch, (c, a, b, d), (N // 128, M // 128, B), (256,))

def _bgemm_nn_prg(c:UOp, a:UOp, b:UOp, arch:str, B:int, M:int, N:int, K:int):
  code = cdna3_bgemm_nn_bf16_code(B, M, N, K) if _is_cdna3(arch) else _bgemm_nn_code(B, M, N, K, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"bgemm_nn_{B}_{M}_{N}_{K}", code, arch, (c, a, b), (N // 128, M // 128, B), (256,))

def _bgemm_nn_add_prg(c:UOp, a:UOp, b:UOp, d:UOp, arch:str, B:int, M:int, N:int, K:int, alpha:float, beta:float):
  code = (cdna3_bgemm_nn_bf16_code(B, M, N, K, add_src=True, alpha=alpha, beta=beta) if _is_cdna3(arch)
          else _bgemm_nn_code(B, M, N, K, rdna4=arch.startswith("gfx12"), add_src=True, alpha=alpha, beta=beta))
  tag = f"{int(round(alpha * 1e6))}_{int(round(beta * 1e6))}".replace("-", "m")
  return _compile_hip_uop(f"bgemm_nna_{B}_{M}_{N}_{K}_{tag}", code, arch, (c, a, b, d), (N // 128, M // 128, B), (256,))

def _bgemm_tn_prg(c:UOp, a:UOp, b:UOp, arch:str, B:int, M:int, N:int, K:int):
  code = cdna3_bgemm_tn_bf16_code(B, M, N, K) if _is_cdna3(arch) else _bgemm_tn_code(B, M, N, K, rdna4=arch.startswith("gfx12"))
  return _compile_hip_uop(f"bgemm_tn_{B}_{M}_{N}_{K}", code, arch, (c, a, b), (N // 128, M // 128, B), (256,))

def fast_batched_gemm_bf16(a: Tensor, b: Tensor, mode: str,
                           add_src: Tensor | None = None, alpha: float = 0.0, beta: float = 1.0) -> Tensor:
  """Batched RDNA3/4/CDNA3 BF16 GEMM for ANVIL (optional fused alpha*add_src + beta*acc):
  mode='nt': a[B,M,K] @ b[B,N,K]^T -> [B,M,N]
  mode='nn': a[B,M,K] @ b[B,K,N]   -> [B,M,N]
  mode='tn': a[B,K,M]^T @ b[B,K,N] -> [B,M,N]
  """
  assert a.ndim == 3 and b.ndim == 3
  B_tot = a.shape[0]
  is_multi = isinstance(a.device, tuple)
  ndev = len(a.device) if is_multi else 1
  B_loc = (B_tot // ndev) if (is_multi and a.uop.axis == 0) else B_tot
  if mode == "nt": M, K, N = a.shape[1], a.shape[2], b.shape[1]
  elif mode == "nn": M, K, N = a.shape[1], a.shape[2], b.shape[2]
  else: K, M, N = a.shape[1], a.shape[2], b.shape[2]
  if M % 128 != 0 or N % 128 != 0 or K % 32 != 0:
    res = (a @ b.transpose(-2, -1)) if mode == "nt" else ((a @ b) if mode == "nn" else (a.transpose(-2, -1) @ b))
    if add_src is not None: res = (alpha * add_src.float() + beta * res.float()).cast(dtypes.bfloat16)
    return res.contiguous()
  single_dev = a.device[0] if is_multi else a.device
  arch = Device[single_dev].renderer.target.arch
  out = _sharded_empty((B_tot, M, N), a, dtype=dtypes.bfloat16)
  if add_src is not None and mode in ("nt", "nn"):
    prg_a = _bgemm_nt_add_prg if mode == "nt" else _bgemm_nn_add_prg
    return Tensor.custom_kernel(out, a.contiguous(), b.contiguous(), add_src.contiguous(),
      fxn=functools.partial(prg_a, arch=arch, B=B_loc, M=M, N=N, K=K, alpha=alpha, beta=beta))[0]
  prg = {"nt": _bgemm_nt_prg, "nn": _bgemm_nn_prg, "tn": _bgemm_tn_prg}[mode]
  return Tensor.custom_kernel(out, a.contiguous(), b.contiguous(),
    fxn=functools.partial(prg, arch=arch, B=B_loc, M=M, N=N, K=K))[0]


# =============================================================================
# 7. Single-Pass Warp-Shuffle RDNA3 RMSNorm (10x faster: 58ms -> ~5ms!)
#    + Per-GPU Sharded Unique-Row Gather (enables P=10240 per GPU -> 2x faster lm_head!)
# =============================================================================

def _rms_norm_fwd_code(N_rows: int, D: int) -> str:
  # 1 wave32 per row, 8 wave32s (256 threads) per WG, int4/int2/u32 vectorized -> ZERO LDS, ZERO barriers!
  assert D % 32 == 0
  if D % 256 == 0:
    EV = D // 256
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_fwd(short *out, float *rstd, const short *x) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int4_t *xp = (const int4_t *)(x + (long)row * RN_D);
  int4_t *op = (int4_t *)(out + (long)row * RN_D);
  int4_t vx[RN_EV]; float sq = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane];
    const short *s = (const short *)&vx[e];
    #pragma unroll
    for (int i = 0; i < 8; i++) {{ float f = bf16_to_f32(s[i]); sq += f * f; }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += shfl_xor32_f(sq, lane, off);
  float inv = 1.0f / __builtin_sqrtf(sq * (1.0f / (float)RN_D) + 1e-6f);
  if (lane == 0) rstd[row] = inv;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    const short *s = (const short *)&vx[e]; int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(bf16_to_f32(s[i]) * inv);
    op[e * 32 + lane] = vo;
  }}
}}
"""
  if D % 128 == 0:
    EV = D // 128
    return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_fwd(short *out, float *rstd, const short *x) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int2_t *xp = (const int2_t *)(x + (long)row * RN_D);
  int2_t *op = (int2_t *)(out + (long)row * RN_D);
  int2_t vx[RN_EV]; float sq = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane];
    const short *s = (const short *)&vx[e];
    #pragma unroll
    for (int i = 0; i < 4; i++) {{ float f = bf16_to_f32(s[i]); sq += f * f; }}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += shfl_xor32_f(sq, lane, off);
  float inv = 1.0f / __builtin_sqrtf(sq * (1.0f / (float)RN_D) + 1e-6f);
  if (lane == 0) rstd[row] = inv;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    const short *s = (const short *)&vx[e]; int2_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 4; i++) so[i] = f32_to_bf16(bf16_to_f32(s[i]) * inv);
    op[e * 32 + lane] = vo;
  }}
}}
"""
  E = D // 32
  return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_E {E}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_fwd(short *out, float *rstd, const short *x) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int row = wg * 8 + warp;
  if (row >= RN_N) return;

  const short *xp = x + (long)row * RN_D;
  short *op = out + (long)row * RN_D;
  float v[RN_E];
  float sq = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_E; e++) {{
    float f = bf16_to_f32(xp[e * 32 + lane]);
    v[e] = f;
    sq += f * f;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += shfl_xor32_f(sq, lane, off);
  float inv = 1.0f / __builtin_sqrtf(sq * (1.0f / (float)RN_D) + 1e-6f);
  if (lane == 0) rstd[row] = inv;
  #pragma unroll
  for (int e = 0; e < RN_E; e++) op[e * 32 + lane] = f32_to_bf16(v[e] * inv);
}}
"""

def _rms_norm_bwd_code(N_rows: int, D: int) -> str:
  assert D % 32 == 0
  if D % 256 == 0:
    EV = D // 256
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_bwd(short *dx, const short *dy, const short *x, const float *rstd) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int4_t *xp = (const int4_t *)(x + (long)row * RN_D);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * RN_D);
  int4_t *dxp = (int4_t *)(dx + (long)row * RN_D);
  float inv = rstd[row];
  int4_t vx[RN_EV], vdy[RN_EV]; float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane]; vdy[e] = dyp[e * 32 + lane];
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e];
    #pragma unroll
    for (int i = 0; i < 8; i++) dot += bf16_to_f32(sx[i]) * bf16_to_f32(sdy[i]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  float coeff = dot * inv * inv * (1.0f / (float)RN_D);
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e];
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(inv * (bf16_to_f32(sdy[i]) - bf16_to_f32(sx[i]) * coeff));
    dxp[e * 32 + lane] = vo;
  }}
}}
"""
  if D % 128 == 0:
    EV = D // 128
    return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_bwd(short *dx, const short *dy, const short *x, const float *rstd) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int2_t *xp = (const int2_t *)(x + (long)row * RN_D);
  const int2_t *dyp = (const int2_t *)(dy + (long)row * RN_D);
  int2_t *dxp = (int2_t *)(dx + (long)row * RN_D);
  float inv = rstd[row];
  int2_t vx[RN_EV], vdy[RN_EV]; float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane]; vdy[e] = dyp[e * 32 + lane];
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e];
    #pragma unroll
    for (int i = 0; i < 4; i++) dot += bf16_to_f32(sx[i]) * bf16_to_f32(sdy[i]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  float coeff = dot * inv * inv * (1.0f / (float)RN_D);
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e];
    int2_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 4; i++) so[i] = f32_to_bf16(inv * (bf16_to_f32(sdy[i]) - bf16_to_f32(sx[i]) * coeff));
    dxp[e * 32 + lane] = vo;
  }}
}}
"""
  E = D // 32
  return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_E {E}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_bwd(short *dx, const short *dy, const short *x, const float *rstd) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5;
  int lane = tid & 31;
  int row = wg * 8 + warp;
  if (row >= RN_N) return;

  const short *xp = x + (long)row * RN_D;
  const short *dyp = dy + (long)row * RN_D;
  short *dxp = dx + (long)row * RN_D;
  float inv = rstd[row];

  float vx[RN_E], vdy[RN_E];
  float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_E; e++) {{
    float fx = bf16_to_f32(xp[e * 32 + lane]);
    float fdy = bf16_to_f32(dyp[e * 32 + lane]);
    vx[e] = fx;
    vdy[e] = fdy;
    dot += fx * fdy;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  float coeff = dot * inv * inv * (1.0f / (float)RN_D);
  #pragma unroll
  for (int e = 0; e < RN_E; e++) {{
    dxp[e * 32 + lane] = f32_to_bf16(inv * (vdy[e] - vx[e] * coeff));
  }}
}}
"""

def _rms_fwd_prg(out:UOp, rstd:UOp, x:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"rms_fwd_{N_rows}_{D}", _rms_norm_fwd_code(N_rows, D), arch,
                          (out, rstd, x), ((N_rows + 7) // 8,), (256,))

def _rms_norm_bwd_add_code(N_rows: int, D: int) -> str:
  # Fused dx = a * dy_res + rms_norm_bwd(dy_norm, x, rstd) -> eliminates dx_res write & dx add kernel!
  assert D % 256 == 0
  EV = D // 256
  return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_bwd_add(short *dx, const short *dy, const short *x, const float *rstd, const short *dy_res, const float *a_ptr) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int4_t *xp = (const int4_t *)(x + (long)row * RN_D);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * RN_D);
  const int4_t *drp = (const int4_t *)(dy_res + (long)row * RN_D);
  int4_t *dxp = (int4_t *)(dx + (long)row * RN_D);
  float inv = rstd[row];
  float a = a_ptr[0];
  int4_t vx[RN_EV], vdy[RN_EV]; float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane]; vdy[e] = dyp[e * 32 + lane];
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e];
    #pragma unroll
    for (int i = 0; i < 8; i++) dot += bf16_to_f32(sx[i]) * bf16_to_f32(sdy[i]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  float coeff = dot * inv * inv * (1.0f / (float)RN_D);
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    int4_t vdr = drp[e * 32 + lane];
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e], *sdr = (const short *)&vdr;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(a * bf16_to_f32(sdr[i]) + inv * (bf16_to_f32(sdy[i]) - bf16_to_f32(sx[i]) * coeff));
    dxp[e * 32 + lane] = vo;
  }}
}}
"""

def _rms_norm_bwd_add1_code(N_rows: int, D: int) -> str:
  # Fused dx = dy_res + rms_norm_bwd(dy_norm, x, rstd) -> eliminates unvectorized BF16 add kernel!
  assert D % 256 == 0
  EV = D // 256
  return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_bwd_add1(short *dx, const short *dy, const short *x, const float *rstd, const short *dy_res) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int4_t *xp = (const int4_t *)(x + (long)row * RN_D);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * RN_D);
  const int4_t *drp = (const int4_t *)(dy_res + (long)row * RN_D);
  int4_t *dxp = (int4_t *)(dx + (long)row * RN_D);
  float inv = rstd[row];
  int4_t vx[RN_EV], vdy[RN_EV]; float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane]; vdy[e] = dyp[e * 32 + lane];
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e];
    #pragma unroll
    for (int i = 0; i < 8; i++) dot += bf16_to_f32(sx[i]) * bf16_to_f32(sdy[i]);
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  float coeff = dot * inv * inv * (1.0f / (float)RN_D);
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    int4_t vdr = drp[e * 32 + lane];
    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy[e], *sdr = (const short *)&vdr;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(bf16_to_f32(sdr[i]) + inv * (bf16_to_f32(sdy[i]) - bf16_to_f32(sx[i]) * coeff));
    dxp[e * 32 + lane] = vo;
  }}
}}
"""

def _rms_norm_bwd_add_dy_code(N_rows: int, D: int, has_dx_add: bool = True, has_dy_add: bool = True,
                              has_dy_add2: bool = False, has_dy6: bool = False, has_dx_add2: bool = False) -> str:
  # Fused dx = [dy_res +] [dy_res2 +] rms_norm_bwd(dy [+ dy_add] [+ dy_add2] [+ dy6[:6]], x, rstd) -> eliminates BF16 add & 6->768 pad+add!
  assert D % 256 == 0
  EV = D // 256
  da_arg = ", const short *dy_add" if has_dy_add else ""
  da2_arg = ", const short *dy_add2" if has_dy_add2 else ""
  d6_arg = ", const short *dy6" if has_dy6 else ""
  dr_arg = ", const short *dy_res" if has_dx_add else ""
  dr2_arg = ", const short *dy_res2" if has_dx_add2 else ""
  da_ptr = "  const int4_t *dap = (const int4_t *)(dy_add + (long)row * RN_D);\n" if has_dy_add else ""
  da2_ptr = "  const int4_t *da2p = (const int4_t *)(dy_add2 + (long)row * RN_D);\n" if has_dy_add2 else ""
  dr_ptr = "  const int4_t *drp = (const int4_t *)(dy_res + (long)row * RN_D);\n" if has_dx_add else ""
  dr2_ptr = "  const int4_t *dr2p = (const int4_t *)(dy_res2 + (long)row * RN_D);\n" if has_dx_add2 else ""
  da_load = ("    int4_t vda = dap[e * 32 + lane]; const short *sda = (const short *)&vda;\n" if has_dy_add else "") + (
             "    int4_t vda2 = da2p[e * 32 + lane]; const short *sda2 = (const short *)&vda2;\n" if has_dy_add2 else "")
  d_expr = "bf16_to_f32(sdy[i])" + (" + bf16_to_f32(sda[i])" if has_dy_add else "") + (" + bf16_to_f32(sda2[i])" if has_dy_add2 else "")
  dy6_blk = """    if (e == 0 && lane == 0) {
      const short *d6p = dy6 + (long)row * 6;
      #pragma unroll
      for (int i = 0; i < 6; i++) { float v6 = bf16_to_f32(d6p[i]); dyf[0][i] += v6; dot += bf16_to_f32(sx[i]) * v6; }
    }\n""" if has_dy6 else ""
  out_expr = (("bf16_to_f32(sdr[i]) + " if has_dx_add else "") + ("bf16_to_f32(sdr2[i]) + " if has_dx_add2 else "")
              + "inv * (dyf[e][i] - bf16_to_f32(sx[i]) * coeff)")
  dr_load = ("    int4_t vdr = drp[e * 32 + lane]; const short *sdr = (const short *)&vdr;\n" if has_dx_add else "") + (
             "    int4_t vdr2 = dr2p[e * 32 + lane]; const short *sdr2 = (const short *)&vdr2;\n" if has_dx_add2 else "")
  return _FA_COMMON_HEADER + f"""
#define RN_N {N_rows}
#define RN_D {D}
#define RN_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_rms_bwd_adddy(short *dx, const short *dy, const short *x, const float *rstd{da_arg}{da2_arg}{d6_arg}{dr_arg}{dr2_arg}) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= RN_N) return;
  const int4_t *xp = (const int4_t *)(x + (long)row * RN_D);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * RN_D);
{da_ptr}{da2_ptr}{dr_ptr}{dr2_ptr}  int4_t *dxp = (int4_t *)(dx + (long)row * RN_D);
  float inv = rstd[row];
  int4_t vx[RN_EV]; float dyf[RN_EV][8]; float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
    vx[e] = xp[e * 32 + lane];
    int4_t vdy = dyp[e * 32 + lane];
{da_load}    const short *sx = (const short *)&vx[e], *sdy = (const short *)&vdy;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float d = {d_expr};
      dyf[e][i] = d;
      dot += bf16_to_f32(sx[i]) * d;
    }}
{dy6_blk}  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  float coeff = dot * inv * inv * (1.0f / (float)RN_D);
  #pragma unroll
  for (int e = 0; e < RN_EV; e++) {{
{dr_load}    const short *sx = (const short *)&vx[e];
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16({out_expr});
    dxp[e * 32 + lane] = vo;
  }}
}}
"""

def _rms_bwd_flex_prg(*uops:UOp, arch:str, N_rows:int, D:int, has_dx_add:bool, has_dy_add:bool,
                      has_dy_add2:bool = False, has_dy6:bool = False, has_dx_add2:bool = False):
  tag = f"rms_bwd_f_{int(has_dx_add)}{int(has_dx_add2)}{int(has_dy_add)}{int(has_dy_add2)}{int(has_dy6)}_{N_rows}_{D}"
  return _compile_hip_uop(tag, _rms_norm_bwd_add_dy_code(N_rows, D, has_dx_add=has_dx_add, has_dy_add=has_dy_add,
                                                          has_dy_add2=has_dy_add2, has_dy6=has_dy6, has_dx_add2=has_dx_add2),
                          arch, uops, ((N_rows + 7) // 8,), (256,))

def _rms_bwd_adddy1_prg(dx:UOp, dy:UOp, x:UOp, rstd:UOp, dy_add:UOp, dy_res:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"rms_bwd_adddy1_{N_rows}_{D}", _rms_norm_bwd_add_dy_code(N_rows, D, has_dx_add=True), arch,
                          (dx, dy, x, rstd, dy_add, dy_res), ((N_rows + 7) // 8,), (256,))

def _rms_bwd_adddy0_prg(dx:UOp, dy:UOp, x:UOp, rstd:UOp, dy_add:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"rms_bwd_adddy0_{N_rows}_{D}", _rms_norm_bwd_add_dy_code(N_rows, D, has_dx_add=False), arch,
                          (dx, dy, x, rstd, dy_add), ((N_rows + 7) // 8,), (256,))

def _rms_bwd_add1_prg(dx:UOp, dy:UOp, x:UOp, rstd:UOp, dy_res:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"rms_bwd_add1_{N_rows}_{D}", _rms_norm_bwd_add1_code(N_rows, D), arch,
                          (dx, dy, x, rstd, dy_res), ((N_rows + 7) // 8,), (256,))

def _rms_bwd_add_prg(dx:UOp, dy:UOp, x:UOp, rstd:UOp, dy_res:UOp, a_p:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"rms_bwd_add_{N_rows}_{D}", _rms_norm_bwd_add_code(N_rows, D), arch,
                          (dx, dy, x, rstd, dy_res, a_p), ((N_rows + 7) // 8,), (256,))

def _rms_bwd_prg(dx:UOp, dy:UOp, x:UOp, rstd:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"rms_bwd_{N_rows}_{D}", _rms_norm_bwd_code(N_rows, D), arch,
                          (dx, dy, x, rstd), ((N_rows + 7) // 8,), (256,))

def fast_rms_norm(x: Tensor, dx_add_buf: Tensor | None = None, dy_add_buf: Tensor | None = None,
                  dy_add_box: list[Tensor] | None = None, dy6_box: list[Tensor] | None = None,
                  fp8_x_inv: float | None = None, fp8_out_box: list[tuple[Tensor, Tensor]] | None = None,
                  dx_add_buf2: Tensor | None = None,
                  dx_add_box: list[Tensor] | None = None, dx_add_box2: list[Tensor] | None = None) -> Tensor:
  """Single-pass warp-shuffle BF16 RMSNorm (fwd + bwd). 10x faster than 2-pass reduction!
  When dx_add_buf / dy_add_buf / dy_add_box / dy6_box is provided (D%256==0), backward fuses
  dx = [dx_add_buf +] rms_bwd(dy [+ dy_add_buf] [+ dy_add_box] [+ dy6[:6]], x, rstd)!
  When fp8_x_inv + fp8_out_box is provided (D%256==0, FP8 arch), forward fuses BF16 + fixed-scale E4M3!"""
  D = x.shape[-1]
  if x.dtype != dtypes.bfloat16 or D % 32 != 0 or D > 1024:
    return (x.float() * (x.float().square().mean(axis=-1, keepdim=True) + 1e-6).rsqrt()).cast(x.dtype)
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  N_total = x.numel() // D
  N_local = (N_total // ndev) if sharded_0 else N_total
  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch

  x_c = x.contiguous()
  out = _sharded_empty(x.shape, x_c, dtype=dtypes.bfloat16)
  rstd_shape = (ndev, N_local) if sharded_0 else (N_local,)
  rstd = _sharded_empty(rstd_shape, x_c, dtype=dtypes.float32)
  use_add = (dx_add_buf is not None and D % 256 == 0)
  use_add2 = (dx_add_buf2 is not None and D % 256 == 0)
  use_fp8_out = (fp8_x_inv is not None and fp8_x_inv > 0.0 and fp8_out_box is not None and D % 256 == 0 and _has_fp8(arch))

  def _run_bwd(dy: Tensor, rstd_t: Tensor, x_t: Tensor) -> Tensor:
    dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
    dy_a1 = dy_add_buf
    dy_a2 = dy_add_box[0] if (dy_add_box and len(dy_add_box) > 0) else None
    if dy_a1 is None and dy_a2 is not None:
      dy_a1, dy_a2 = dy_a2, None
    dy_6 = dy6_box[0] if (dy6_box and len(dy6_box) > 0) else None
    use_dy_add = (dy_a1 is not None and D % 256 == 0)
    use_dy_add2 = (dy_a2 is not None and D % 256 == 0)
    use_dy6 = (dy_6 is not None and D % 256 == 0)
    dxa1 = dx_add_box[0] if (dx_add_box and len(dx_add_box) > 0) else dx_add_buf
    dxa2 = dx_add_box2[0] if (dx_add_box2 and len(dx_add_box2) > 0) else dx_add_buf2
    use_add_b = (dxa1 is not None and D % 256 == 0)
    use_add2_b = (dxa2 is not None and D % 256 == 0)
    if use_dy6 or use_dy_add2 or use_add2_b:
      extra: list[Tensor] = []
      if use_dy_add:
        assert dy_a1 is not None
        extra.append(dy_a1)
      if use_dy_add2:
        assert dy_a2 is not None
        extra.append(dy_a2)
      if use_dy6:
        assert dy_6 is not None
        extra.append(dy_6)
      if use_add_b:
        assert dxa1 is not None
        extra.append(dxa1)
      if use_add2_b:
        assert dxa2 is not None
        extra.append(dxa2)
      return Tensor.custom_kernel(dx, dy, x_t, rstd_t, *extra,
        fxn=functools.partial(_rms_bwd_flex_prg, arch=arch, N_rows=N_local, D=D,
                              has_dx_add=use_add_b, has_dy_add=use_dy_add, has_dy_add2=use_dy_add2,
                              has_dy6=use_dy6, has_dx_add2=use_add2_b))[0]
    if use_dy_add and use_add_b:
      assert dy_a1 is not None and dxa1 is not None
      return Tensor.custom_kernel(dx, dy, x_t, rstd_t, dy_a1, dxa1,
        fxn=functools.partial(_rms_bwd_adddy1_prg, arch=arch, N_rows=N_local, D=D))[0]
    if use_dy_add:
      assert dy_a1 is not None
      return Tensor.custom_kernel(dx, dy, x_t, rstd_t, dy_a1,
        fxn=functools.partial(_rms_bwd_adddy0_prg, arch=arch, N_rows=N_local, D=D))[0]
    if use_add_b:
      assert dxa1 is not None
      return Tensor.custom_kernel(dx, dy, x_t, rstd_t, dxa1,
        fxn=functools.partial(_rms_bwd_add1_prg, arch=arch, N_rows=N_local, D=D))[0]
    return Tensor.custom_kernel(dx, dy, x_t, rstd_t,
      fxn=functools.partial(_rms_bwd_prg, arch=arch, N_rows=N_local, D=D))[0]

  if use_fp8_out:
    assert fp8_x_inv is not None and fp8_out_box is not None
    sc_shape = (ndev, 1) if sharded_0 else (1,)
    out_fp8 = _sharded_empty(x.shape, x_c, dtype=dtypes.uint8) if sharded_0 else Tensor.empty(x.shape, dtype=dtypes.uint8, device=x_c.device)
    out_sc = _sharded_empty(sc_shape, x_c, dtype=dtypes.float32) if sharded_0 else Tensor.empty(1, dtype=dtypes.float32, device=x_c.device)
    def grad_fxn_f8(dou: UOp, ker: UOp):
      dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      rstd_t = Tensor(ker.src[4].after(ker), device=ker.src[4].device)
      x_t = Tensor(ker.src[5], device=ker.src[5].device)
      dx = _run_bwd(dy, rstd_t, x_t)
      return None, None, None, None, dx.uop
    res = Tensor.custom_kernel(out, out_fp8, out_sc, rstd, x_c,
      fxn=functools.partial(_rms_bf16_fp8_fwd_prg, arch=arch, N_rows=N_local, D=D, inv_s=fp8_x_inv),
      grad_fxn=grad_fxn_f8)
    fp8_out_box.append((res[1], res[2]))
    return res[0]

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    rstd_t = Tensor(ker.src[2].after(ker), device=ker.src[2].device)
    x_t = Tensor(ker.src[3], device=ker.src[3].device)
    dx = _run_bwd(dy, rstd_t, x_t)
    return None, None, dx.uop

  return Tensor.custom_kernel(out, rstd, x_c,
    fxn=functools.partial(_rms_fwd_prg, arch=arch, N_rows=N_local, D=D),
    grad_fxn=grad_fxn)[0]

def _fast_unique_scatter_add_f32_code(P: int, D: int, dyn_p: bool = False) -> str:
  # Unique row indices per GPU -> ZERO atomics! Adds bf16 dout[row] into fp32 grad_acc[ids[row]]!
  cm_arg = ", const float *cmeta" if dyn_p else ""
  cm_chk = "\n  if (row >= (int)cmeta[2]) return;" if dyn_p else ""
  return _FA_COMMON_HEADER + f"""
#define FU_P {P}
#define FU_D {D}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_unique_scatter_add_f32(float *dw_acc, const short *dout, const int *ids{cm_arg}) {{
  int row = __builtin_amdgcn_workgroup_id_x();{cm_chk}
  int tid = __builtin_amdgcn_workitem_id_x();
  int idx = ids[row];
  const short *src = dout + (long)row * FU_D;
  float *dst = dw_acc + (long)idx * FU_D;
  for (int d = tid; d < FU_D; d += 256) dst[d] += bf16_to_f32(src[d]);
}}
"""

def _fast_unique_scatter_add_f32_prg(dw:UOp, dout:UOp, ids:UOp, arch:str, P:int, D:int):
  return _compile_hip_uop(f"fast_unique_sadd_{P}_{D}", _fast_unique_scatter_add_f32_code(P, D), arch,
                          (dw, dout, ids), (P,), (256,))

def _fast_unique_scatter_add_f32_dynp_prg(dw:UOp, dout:UOp, ids:UOp, cmeta:UOp, arch:str, P:int, D:int):
  return _compile_hip_uop(f"fast_unique_saddd_{P}_{D}", _fast_unique_scatter_add_f32_code(P, D, dyn_p=True), arch,
                          (dw, dout, ids, cmeta), (P,), (256,))

def fast_gather_unique_sharded(weight: Tensor, ids: Tensor, grad_acc: Tensor, sink: Tensor,
                               cand_meta: Tensor | None = None) -> Tensor:
  """Per-GPU O(P) gather of STRICTLY UNIQUE row ids (enables P=10240 per GPU!) + ZERO-atomic,
  ZERO-allreduce in-place fp32 gradient accumulation into grad_acc!
  weight: (V, D) bf16 replicated
  ids: (W, P) int32 sharded axis 0
  grad_acc: (W, V, D) fp32 sharded axis 0 (mutated in-place during backward!)
  sink: (W, 1) fp32 param sharded axis 0
  Returns: (W, P, D) bf16 sharded axis 0!
  """
  V, D = weight.shape
  W, P = ids.shape
  single_dev = ids.device[0] if isinstance(ids.device, tuple) else ids.device
  arch = Device[single_dev].renderer.target.arch
  out = _sharded_empty((W, P, D), ids, dtype=dtypes.bfloat16)
  use_dyn_p = (cand_meta is not None and cand_meta.shape[-1] >= 3 and os.environ.get("DYN_P", "1") != "0")

  if use_dyn_p:
    assert cand_meta is not None
    def grad_fxn_dp(dou: UOp, ker: UOp):
      dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      ids_t = Tensor(ker.src[3], device=ker.src[3].device)
      cm_t = Tensor(ker.src[4], device=ker.src[4].device)
      g_upd = Tensor.custom_kernel(grad_acc, dout, ids_t, cm_t,
        fxn=functools.partial(_fast_unique_scatter_add_f32_dynp_prg, arch=arch, P=P, D=D))[0]
      s_grad = (g_upd.reshape(W, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
      return None, None, None, None, s_grad.uop

    return Tensor.custom_kernel(out, weight, ids.contiguous(), cand_meta.contiguous(), sink,
      fxn=functools.partial(_fast_emb_fwd_sink_dynp_prg, arch=arch, T=P, D=D),
      grad_fxn=grad_fxn_dp)[0]

  def grad_fxn(dou: UOp, ker: UOp):
    dout = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    ids_t = Tensor(ker.src[3], device=ker.src[3].device)
    g_upd = Tensor.custom_kernel(grad_acc, dout, ids_t,
      fxn=functools.partial(_fast_unique_scatter_add_f32_prg, arch=arch, P=P, D=D))[0]
    s_grad = (g_upd.reshape(W, -1)[:, :1] * 0.0).reshape(sink.shape).cast(sink.dtype)
    return None, None, None, s_grad.uop

  return Tensor.custom_kernel(out, weight, ids.contiguous(), sink,
    fxn=functools.partial(_fast_emb_fwd_sink_prg, arch=arch, T=P, D=D),
    grad_fxn=grad_fxn)[0]


# =============================================================================
# 8. Pure-tinygrad Elementwise Activations & Linear Combinations
#    (accelerated by core 128-bit bf16/fp8 coalescing + 256-thread AMD heuristic)
# =============================================================================

def _bf8_dtype(dev: str | tuple[str, ...]):
  d = dev[0] if isinstance(dev, tuple) else dev
  return dtypes.fp8e5m2fnuz if Device[d].renderer.target.arch.startswith("gfx94") else dtypes.fp8e5m2

def fast_relu2(x: Tensor) -> Tensor:
  """Pure-tinygrad relu(x)^2 computed in FP32, stored in BF16 (128-bit coalesced, 256-thread AMD workgroups)."""
  return x.float().relu().square().cast(x.dtype).contiguous()

def fast_gelu(x: Tensor) -> Tensor:
  """Pure-tinygrad GELU computed in FP32, stored in BF16 (128-bit coalesced, 256-thread AMD workgroups)."""
  return x.float().gelu().cast(x.dtype).contiguous()

def _broadcast_scalar(x: Tensor, a: Tensor) -> Tensor:
  a_sh = isinstance(x.device, tuple) and a.uop.axis == 0
  return a.float().reshape((x.shape[0],) + (1,) * (x.ndim - 1)) if a_sh else a.float().reshape((1,) * x.ndim)

def fast_lincomb2(x: Tensor, z: Tensor, a: Tensor, c: Tensor) -> Tensor:
  """Pure-tinygrad BF16 linear combination: out = a * x + c * z."""
  return (x.float() * _broadcast_scalar(x, a) + z.float() * _broadcast_scalar(z, c)).cast(x.dtype).contiguous()


def _lc2_add_fwd_code(N_vec8: int) -> str:
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RM_N {N_vec8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_lc2_add_fwd(short *out, const short *x, const short *z1, const short *z2, const float *a_ptr, const float *c_ptr) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= RM_N) return;
  float a = a_ptr[0], c = c_ptr[0];
  int4_t vx = ((const int4_t *)x)[idx], v1 = ((const int4_t *)z1)[idx], v2 = ((const int4_t *)z2)[idx];
  const short *sx = (const short *)&vx, *s1 = (const short *)&v1, *s2 = (const short *)&v2;
  int4_t vo; short *so = (short *)&vo;
  #pragma unroll
  for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(a * bf16_to_f32(sx[i]) + c * (bf16_to_f32(s1[i]) + bf16_to_f32(s2[i])));
  ((int4_t *)out)[idx] = vo;
}}
"""

def _lc2_add_bwd_code(N_vec8: int) -> str:
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define RM_N {N_vec8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_lc2_add_bwd(short *dx, short *dz, float *da_part, float *dc_part,
                      const short *dy, const short *x, const short *z1, const short *z2,
                      const float *a_ptr, const float *c_ptr) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31; int warp = tid >> 5;
  float a = a_ptr[0], c = c_ptr[0];
  float da = 0.0f, dc = 0.0f;
  for (int idx = wg * 256 + tid; idx < RM_N; idx += 512 * 256) {{
    int4_t vdy = ((const int4_t *)dy)[idx], vx = ((const int4_t *)x)[idx];
    int4_t v1 = ((const int4_t *)z1)[idx], v2 = ((const int4_t *)z2)[idx];
    const short *sdy = (const short *)&vdy, *sx = (const short *)&vx, *s1 = (const short *)&v1, *s2 = (const short *)&v2;
    int4_t vdx, vdz; short *sdx = (short *)&vdx, *sdz = (short *)&vdz;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float fd = bf16_to_f32(sdy[i]);
      da += fd * bf16_to_f32(sx[i]);
      dc += fd * (bf16_to_f32(s1[i]) + bf16_to_f32(s2[i]));
      sdx[i] = f32_to_bf16(fd * a);
      sdz[i] = f32_to_bf16(fd * c);
    }}
    ((int4_t *)dx)[idx] = vdx;
    ((int4_t *)dz)[idx] = vdz;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    int src = (lane ^ off) * 4;
    da += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, da)));
    dc += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, dc)));
  }}
  __attribute__((shared, aligned(16))) float s_a[8], s_c[8];
  if (lane == 0) {{ s_a[warp] = da; s_c[warp] = dc; }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float ta = 0.0f, tc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) {{ ta += s_a[w]; tc += s_c[w]; }}
    da_part[wg] = ta; dc_part[wg] = tc;
  }}
}}
"""

def _lc2_add_fwd_prg(out:UOp, x:UOp, z1:UOp, z2:UOp, a:UOp, c:UOp, arch:str, N_vec8:int):
  return _compile_hip_uop(f"lc2a_fwd_{N_vec8}", _lc2_add_fwd_code(N_vec8), arch,
                          (out, x, z1, z2, a, c), ((N_vec8 + 255) // 256,), (256,))

def _lc2_add_bwd_prg(dx:UOp, dz:UOp, dap:UOp, dcp:UOp, dy:UOp, x:UOp, z1:UOp, z2:UOp, a:UOp, c:UOp, arch:str, N_vec8:int):
  return _compile_hip_uop(f"lc2a_bwd_{N_vec8}", _lc2_add_bwd_code(N_vec8), arch,
                          (dx, dz, dap, dcp, dy, x, z1, z2, a, c), (512,), (256,))

def fast_lincomb2_add(x: Tensor, z1: Tensor, z2: Tensor, a: Tensor, c: Tensor, dx_acc: Tensor | None = None) -> Tensor:
  """Fused vectorized BF16 linear combination: out = a * x + c * (z1 + z2) (eliminates z1+z2 add kernel!)."""
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  n_local = (x.numel() // ndev) if sharded_0 else x.numel()
  if x.dtype != dtypes.bfloat16 or n_local % 8 != 0:
    return fast_lincomb2(x, (z1 + z2).contiguous(), a, c)
  N_vec8 = n_local // 8
  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch
  x_c, z1_c, z2_c = x.contiguous(), z1.contiguous(), z2.contiguous()
  a_sh = is_multi and a.uop.axis == 0
  c_sh = is_multi and c.uop.axis == 0
  a_f = a.float().reshape(ndev, 1).contiguous() if a_sh else a.float().reshape(1).contiguous()
  c_f = c.float().reshape(ndev, 1).contiguous() if c_sh else c.float().reshape(1).contiguous()
  out = _sharded_empty(x.shape, x_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    x_t = Tensor(ker.src[2], device=ker.src[2].device)
    z1_t = Tensor(ker.src[3], device=ker.src[3].device)
    z2_t = Tensor(ker.src[4], device=ker.src[4].device)
    a_t = Tensor(ker.src[5], device=ker.src[5].device)
    c_t = Tensor(ker.src[6], device=ker.src[6].device)
    dx_dst = dx_acc if dx_acc is not None else _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
    dz = _sharded_empty(z1_t.shape, z1_t, dtype=dtypes.bfloat16)
    dap = _sharded_empty((ndev, 512) if sharded_0 else (512,), x_t, dtype=dtypes.float32)
    dcp = _sharded_empty((ndev, 512) if sharded_0 else (512,), z1_t, dtype=dtypes.float32)
    dx, dz, dap, dcp = Tensor.custom_kernel(dx_dst, dz, dap, dcp, dy, x_t, z1_t, z2_t, a_t, c_t,
      fxn=functools.partial(_lc2_add_bwd_prg, arch=arch, N_vec8=N_vec8))[:4]
    da, dc = _fast_sum2_f32(dap, dcp, a_f.shape, c_f.shape, a_sh, c_sh, arch)
    if dx_acc is not None:
      return None, None, dz.uop, dz.uop, da.uop, dc.uop
    return None, dx.uop, dz.uop, dz.uop, da.uop, dc.uop

  return Tensor.custom_kernel(out, x_c, z1_c, z2_c, a_f, c_f,
    fxn=functools.partial(_lc2_add_fwd_prg, arch=arch, N_vec8=N_vec8), grad_fxn=grad_fxn)[0]


def fast_scale_bf16(x: Tensor, a: Tensor) -> Tensor:
  """Pure-tinygrad BF16 scalar multiply out = a * x."""
  return (x.float() * _broadcast_scalar(x, a)).cast(x.dtype).contiguous()


# =============================================================================
# 10. Fused Single-Pass 10-Source Grouped MUDD Post-Loop Mix (18.5ms -> ~1ms!)
# =============================================================================

def _mudd_mix10_fwd_code(T: int, G: int, GD: int) -> str:
  # Vectorized 128-bit int4_t: 8 threads/group (8 bf16/thread), 2 tokens/WG -> 192 threads/WG, 4x fewer memory ops!
  assert GD == 64 and T % 2 == 0 and G % 4 == 0
  D = G * GD
  n_thr = G * 16
  return _FA_COMMON_HEADER + f"""
#define MM_T {T}
#define MM_G {G}
#define MM_D8 {D // 8}
#define MM_G8 {G * 8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_mudd_mix10_fwd(
    short *out, const short *x, const short *coef,
    const short *s0, const short *s1, const short *s2, const short *s3, const short *s4,
    const short *s5, const short *s6, const short *s7, const short *s8, const short *s9) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  int lt = tid / MM_G8;
  int rem = tid - lt * MM_G8;
  int g = rem >> 3;
  int sub = rem & 7;
  int t = __builtin_amdgcn_workgroup_id_x() * 2 + lt;
  long off = (long)t * MM_D8 + g * 8 + sub;
  const short *cp = coef + (long)t * (10 * MM_G) + g;
  const int4_t *srcs[10] = {{
    (const int4_t *)s0, (const int4_t *)s1, (const int4_t *)s2, (const int4_t *)s3, (const int4_t *)s4,
    (const int4_t *)s5, (const int4_t *)s6, (const int4_t *)s7, (const int4_t *)s8, (const int4_t *)s9
  }};
  int4_t xv = ((const int4_t *)x)[off];
  const short *sx = (const short *)&xv;
  float a[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) a[i] = bf16_to_f32(sx[i]);
  #pragma unroll
  for (int k = 0; k < 10; k++) {{
    float c = bf16_to_f32(cp[k * MM_G]);
    int4_t sv = srcs[k][off];
    const short *ss = (const short *)&sv;
    #pragma unroll
    for (int i = 0; i < 8; i++) a[i] += c * bf16_to_f32(ss[i]);
  }}
  int4_t ov; short *so = (short *)&ov;
  #pragma unroll
  for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(a[i]);
  ((int4_t *)out)[off] = ov;
}}
"""

def _mudd_mix10_bwd_code(T: int, G: int, GD: int, has_dx_out: bool = False) -> str:
  # Vectorized 128-bit int4_t, ZERO LDS, ZERO barriers: 8 threads/group reduces dcoef via only 3 ds_bpermutes (sh=4,2,1)!
  assert GD == 64 and T % 2 == 0 and G % 4 == 0
  D = G * GD
  n_thr = G * 16
  dx_arg = "\n    short *dx_out," if has_dx_out else ""
  dx_st = "\n  ((int4_t *)dx_out)[off] = dyv;" if has_dx_out else ""
  return _FA_COMMON_HEADER + f"""
#define MM_T {T}
#define MM_G {G}
#define MM_D8 {D // 8}
#define MM_G8 {G * 8}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_mudd_mix10_bwd(
    short *dcoef,
    short *ds0, short *ds1, short *ds2, short *ds3, short *ds4,
    short *ds5, short *ds6, short *ds7, short *ds8, short *ds9,{dx_arg}
    const short *dy, const short *coef,
    const short *s0, const short *s1, const short *s2, const short *s3, const short *s4,
    const short *s5, const short *s6, const short *s7, const short *s8, const short *s9) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  int lt = tid / MM_G8;
  int rem = tid - lt * MM_G8;
  int g = rem >> 3;
  int sub = rem & 7;
  int lane = tid & 31;
  int t = __builtin_amdgcn_workgroup_id_x() * 2 + lt;
  long off = (long)t * MM_D8 + g * 8 + sub;
  const short *cp = coef + (long)t * (10 * MM_G) + g;
  short *dcp = dcoef + (long)t * (10 * MM_G) + g;
  const int4_t *srcs[10] = {{
    (const int4_t *)s0, (const int4_t *)s1, (const int4_t *)s2, (const int4_t *)s3, (const int4_t *)s4,
    (const int4_t *)s5, (const int4_t *)s6, (const int4_t *)s7, (const int4_t *)s8, (const int4_t *)s9
  }};
  int4_t *dsrcs[10] = {{
    (int4_t *)ds0, (int4_t *)ds1, (int4_t *)ds2, (int4_t *)ds3, (int4_t *)ds4,
    (int4_t *)ds5, (int4_t *)ds6, (int4_t *)ds7, (int4_t *)ds8, (int4_t *)ds9
  }};
  int4_t dyv = ((const int4_t *)dy)[off];{dx_st}
  const short *sdy = (const short *)&dyv;
  float dyf[8];
  #pragma unroll
  for (int i = 0; i < 8; i++) dyf[i] = bf16_to_f32(sdy[i]);
  #pragma unroll
  for (int k = 0; k < 10; k++) {{
    float c = bf16_to_f32(cp[k * MM_G]);
    int4_t dv; short *sdv = (short *)&dv;
    #pragma unroll
    for (int i = 0; i < 8; i++) sdv[i] = f32_to_bf16(c * dyf[i]);
    dsrcs[k][off] = dv;
    int4_t sv = srcs[k][off];
    const short *ss = (const short *)&sv;
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) dot += dyf[i] * bf16_to_f32(ss[i]);
    #pragma unroll
    for (int sh = 4; sh > 0; sh >>= 1) dot += shfl_xor32_f(dot, lane, sh);
    if (sub == 0) dcp[k * MM_G] = f32_to_bf16(dot);
  }}
}}
"""

def _mudd_mix10_fwd_prg(out:UOp, x:UOp, coef:UOp, s0:UOp, s1:UOp, s2:UOp, s3:UOp, s4:UOp,
                        s5:UOp, s6:UOp, s7:UOp, s8:UOp, s9:UOp, arch:str, T:int, G:int, GD:int):
  return _compile_hip_uop(f"mudd_mix10v4_fwd_{T}_{G}_{GD}", _mudd_mix10_fwd_code(T, G, GD), arch,
                          (out, x, coef, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9), (T // 2,), (G * 16,))

def _mudd_mix10_bwd_prg(dcoef:UOp, ds0:UOp, ds1:UOp, ds2:UOp, ds3:UOp, ds4:UOp,
                        ds5:UOp, ds6:UOp, ds7:UOp, ds8:UOp, ds9:UOp, dy:UOp, coef:UOp,
                        s0:UOp, s1:UOp, s2:UOp, s3:UOp, s4:UOp, s5:UOp, s6:UOp, s7:UOp, s8:UOp, s9:UOp,
                        arch:str, T:int, G:int, GD:int):
  return _compile_hip_uop(f"mudd_mix10v4_bwd_{T}_{G}_{GD}", _mudd_mix10_bwd_code(T, G, GD), arch,
                          (dcoef, ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7, ds8, ds9, dy, coef,
                           s0, s1, s2, s3, s4, s5, s6, s7, s8, s9), (T // 2,), (G * 16,))

def _mudd_mix10_bwd_dx_prg(dcoef:UOp, ds0:UOp, ds1:UOp, ds2:UOp, ds3:UOp, ds4:UOp,
                           ds5:UOp, ds6:UOp, ds7:UOp, ds8:UOp, ds9:UOp, dx_out:UOp, dy:UOp, coef:UOp,
                           s0:UOp, s1:UOp, s2:UOp, s3:UOp, s4:UOp, s5:UOp, s6:UOp, s7:UOp, s8:UOp, s9:UOp,
                           arch:str, T:int, G:int, GD:int):
  return _compile_hip_uop(f"mudd_mix10v4_bwddx_{T}_{G}_{GD}", _mudd_mix10_bwd_code(T, G, GD, has_dx_out=True), arch,
                          (dcoef, ds0, ds1, ds2, ds3, ds4, ds5, ds6, ds7, ds8, ds9, dx_out, dy, coef,
                           s0, s1, s2, s3, s4, s5, s6, s7, s8, s9), (T // 2,), (G * 16,))

def fast_mudd_mix10(x: Tensor, coef: Tensor, sources: list[Tensor],
                    dsrc_accs: dict[int, Tensor] | None = None,
                    dx_out_buf: Tensor | None = None) -> Tensor:
  """Single-pass fused 10-source grouped MUDD post-loop mix (fwd + bwd, zero LDS, zero barriers!).
  x: (W, T, D) bf16 sharded axis 0; coef: (W, T, 10, G) bf16; sources: list of 10 (W, T, D) bf16 tensors.
  When dsrc_accs maps source index k -> persistent accumulator buffer, backward initializes dsrc_accs[k]
  directly and returns dy ordered AFTER the kernel so downstream consumers accumulate in-place!
  """
  assert len(sources) == 10
  W_sh, T, D = x.shape
  G = coef.shape[-1]
  GD = D // G
  assert GD == 64 and D == G * GD
  is_multi = isinstance(x.device, tuple)
  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch
  x_c = x.contiguous()
  c_c = coef.cast(dtypes.bfloat16).contiguous()
  s_cs = [s.cast(dtypes.bfloat16).contiguous() for s in sources]
  out = _sharded_empty(x.shape, x_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    c_t = Tensor(ker.src[3], device=ker.src[3].device)
    s_ts = [Tensor(ker.src[4 + k], device=ker.src[4 + k].device) for k in range(10)]
    dcoef = _sharded_empty(c_t.shape, c_t, dtype=dtypes.bfloat16)
    ds_outs = [
      (dsrc_accs[k] if (dsrc_accs is not None and k in dsrc_accs) else _sharded_empty(s_ts[k].shape, s_ts[k], dtype=dtypes.bfloat16))
      for k in range(10)
    ]
    if dx_out_buf is not None:
      res = Tensor.custom_kernel(dcoef, *ds_outs, dx_out_buf, dy, c_t, *s_ts,
        fxn=functools.partial(_mudd_mix10_bwd_dx_prg, arch=arch, T=T, G=G, GD=GD))
      dx_uop = None
    else:
      res = Tensor.custom_kernel(dcoef, *ds_outs, dy, c_t, *s_ts,
        fxn=functools.partial(_mudd_mix10_bwd_prg, arch=arch, T=T, G=G, GD=GD))
      dx_uop = res[11].uop if (dsrc_accs is not None and len(dsrc_accs) > 0) else dy.uop
    ds_uops = tuple(None if (dsrc_accs is not None and k in dsrc_accs) else res[1 + k].uop for k in range(10))
    return (None, dx_uop, res[0].uop, *ds_uops)

  return Tensor.custom_kernel(out, x_c, c_c, *s_cs,
    fxn=functools.partial(_mudd_mix10_fwd_prg, arch=arch, T=T, G=G, GD=GD),
    grad_fxn=grad_fxn)[0]


# =============================================================================
# 11. Single-Pass Warp-Shuffle Token-Gate Add & Head-Gate Mul (eliminates 64ms/step MUDD bloat!)
# =============================================================================

def _tok_gate_add_fwd_code(N_rows: int, D: int, has_x: bool) -> str:
  assert D % 32 == 0
  if D % 256 == 0:
    EV = D // 256
    args = "short *out, const short *x, const short *src, const short *gate" if has_x else "short *out, const short *src, const short *gate"
    xp_decl = "const int4_t *xp = (const int4_t *)(x + (long)row * TG_D);" if has_x else ""
    body = ("int4_t vx = xp[e * 32 + lane]; const short *sx = (const short *)&vx;\n"
            "    #pragma unroll\n"
            "    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(bf16_to_f32(sx[i]) + g * bf16_to_f32(ss[i]));" if has_x else
            "#pragma unroll\n"
            "    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(g * bf16_to_f32(ss[i]));")
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_{"add" if has_x else "mul"}_fwd({args}) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float g = bf16_to_f32(gate[row]);
  {xp_decl}
  const int4_t *sp = (const int4_t *)(src + (long)row * TG_D);
  int4_t *op = (int4_t *)(out + (long)row * TG_D);
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vs = sp[e * 32 + lane]; const short *ss = (const short *)&vs;
    int4_t vo; short *so = (short *)&vo;
    {body}
    op[e * 32 + lane] = vo;
  }}
}}
"""
  if D % 128 == 0:
    EV = D // 128
    args = "short *out, const short *x, const short *src, const short *gate" if has_x else "short *out, const short *src, const short *gate"
    xp_decl = "const int2_t *xp = (const int2_t *)(x + (long)row * TG_D);" if has_x else ""
    body = ("int2_t vx = xp[e * 32 + lane]; const short *sx = (const short *)&vx;\n"
            "    #pragma unroll\n"
            "    for (int i = 0; i < 4; i++) so[i] = f32_to_bf16(bf16_to_f32(sx[i]) + g * bf16_to_f32(ss[i]));" if has_x else
            "#pragma unroll\n"
            "    for (int i = 0; i < 4; i++) so[i] = f32_to_bf16(g * bf16_to_f32(ss[i]));")
    return _FA_COMMON_HEADER + f"""
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_{"add" if has_x else "mul"}_fwd({args}) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float g = bf16_to_f32(gate[row]);
  {xp_decl}
  const int2_t *sp = (const int2_t *)(src + (long)row * TG_D);
  int2_t *op = (int2_t *)(out + (long)row * TG_D);
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int2_t vs = sp[e * 32 + lane]; const short *ss = (const short *)&vs;
    int2_t vo; short *so = (short *)&vo;
    {body}
    op[e * 32 + lane] = vo;
  }}
}}
"""
  E = D // 32
  if has_x:
    body = "op[e * 32 + lane] = f32_to_bf16(bf16_to_f32(xp[e * 32 + lane]) + g * bf16_to_f32(sp[e * 32 + lane]));"
    args = "short *out, const short *x, const short *src, const short *gate"
    xp_decl = "const short *xp = x + (long)row * TG_D;"
  else:
    body = "op[e * 32 + lane] = f32_to_bf16(g * bf16_to_f32(sp[e * 32 + lane]));"
    args = "short *out, const short *src, const short *gate"
    xp_decl = ""
  return _FA_COMMON_HEADER + f"""
#define TG_N {N_rows}
#define TG_D {D}
#define TG_E {E}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_{"add" if has_x else "mul"}_fwd({args}) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31;
  int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float g = bf16_to_f32(gate[row]);
  {xp_decl}
  const short *sp = src + (long)row * TG_D;
  short *op = out + (long)row * TG_D;
  #pragma unroll
  for (int e = 0; e < TG_E; e++) {{ {body} }}
}}
"""

def _tok_gate_bwd_code(N_rows: int, D: int, acc_mode: int = 0, add_dx: bool = False) -> str:
  assert D % 32 == 0
  if D % 256 == 0:
    EV = D // 256
    acc_load = "int4_t vcur = dsp[e * 32 + lane]; const short *scur = (const short *)&vcur;" if acc_mode else ""
    acc_expr = "f32_to_bf16(bf16_to_f32(scur[i]) + fdy * g)" if acc_mode else "f32_to_bf16(fdy * g)"
    dx_arg = "short *dx_acc, " if add_dx else ""
    dx_ptr = "  int4_t *dxp = (int4_t *)(dx_acc + (long)row * TG_D);\n" if add_dx else ""
    dx_load = "int4_t vdx = dxp[e * 32 + lane]; const short *sdx = (const short *)&vdx; int4_t vox; short *sox = (short *)&vox;\n" if add_dx else ""
    dx_upd = " sox[i] = f32_to_bf16(bf16_to_f32(sdx[i]) + fdy);" if add_dx else ""
    dx_st = " dxp[e * 32 + lane] = vox;" if add_dx else ""
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_bwd(short *dsrc, short *dgate, {dx_arg}const short *dy, const short *src, const short *gate) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float g = bf16_to_f32(gate[row]);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * TG_D);
  const int4_t *sp = (const int4_t *)(src + (long)row * TG_D);
  int4_t *dsp = (int4_t *)(dsrc + (long)row * TG_D);
{dx_ptr}  float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vdy = dyp[e * 32 + lane], vs = sp[e * 32 + lane];
    {acc_load}
    {dx_load}    const short *sdy = (const short *)&vdy, *ss = (const short *)&vs;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float fdy = bf16_to_f32(sdy[i]), fs = bf16_to_f32(ss[i]);
      so[i] = {acc_expr};{dx_upd}
      dot += fdy * fs;
    }}
    dsp[e * 32 + lane] = vo;{dx_st}
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  if (lane == 0) dgate[row] = f32_to_bf16(dot);
}}
"""
  if D % 128 == 0:
    EV = D // 128
    acc_load = "int2_t vcur = dsp[e * 32 + lane]; const short *scur = (const short *)&vcur;" if acc_mode else ""
    acc_expr = "f32_to_bf16(bf16_to_f32(scur[i]) + fdy * g)" if acc_mode else "f32_to_bf16(fdy * g)"
    return _FA_COMMON_HEADER + f"""
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_bwd(short *dsrc, short *dgate, const short *dy, const short *src, const short *gate) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float g = bf16_to_f32(gate[row]);
  const int2_t *dyp = (const int2_t *)(dy + (long)row * TG_D);
  const int2_t *sp = (const int2_t *)(src + (long)row * TG_D);
  int2_t *dsp = (int2_t *)(dsrc + (long)row * TG_D);
  float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int2_t vdy = dyp[e * 32 + lane], vs = sp[e * 32 + lane];
    {acc_load}
    const short *sdy = (const short *)&vdy, *ss = (const short *)&vs;
    int2_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 4; i++) {{
      float fdy = bf16_to_f32(sdy[i]), fs = bf16_to_f32(ss[i]);
      so[i] = {acc_expr};
      dot += fdy * fs;
    }}
    dsp[e * 32 + lane] = vo;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  if (lane == 0) dgate[row] = f32_to_bf16(dot);
}}
"""
  E = D // 32
  return _FA_COMMON_HEADER + f"""
#define TG_N {N_rows}
#define TG_D {D}
#define TG_E {E}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_bwd(short *dsrc, short *dgate, const short *dy, const short *src, const short *gate) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31;
  int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float g = bf16_to_f32(gate[row]);
  const short *dyp = dy + (long)row * TG_D;
  const short *sp = src + (long)row * TG_D;
  short *dsp = dsrc + (long)row * TG_D;
  float dot = 0.0f;
  #pragma unroll
  for (int e = 0; e < TG_E; e++) {{
    int c = e * 32 + lane;
    float fdy = bf16_to_f32(dyp[c]);
    float fs = bf16_to_f32(sp[c]);
    dsp[c] = f32_to_bf16(fdy * g);
    dot += fdy * fs;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += shfl_xor32_f(dot, lane, off);
  if (lane == 0) dgate[row] = f32_to_bf16(dot);
}}
"""

def _tgate_add_fwd_prg(out:UOp, x:UOp, src:UOp, gate:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tgate_add_fwd_{N_rows}_{D}", _tok_gate_add_fwd_code(N_rows, D, True), arch,
                          (out, x, src, gate), ((N_rows + 7) // 8,), (256,))

def _tgate_mul_fwd_prg(out:UOp, src:UOp, gate:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tgate_mul_fwd_{N_rows}_{D}", _tok_gate_add_fwd_code(N_rows, D, False), arch,
                          (out, src, gate), ((N_rows + 7) // 8,), (256,))

def _tgate_bwd_prg(dsrc:UOp, dgate:UOp, dy:UOp, src:UOp, gate:UOp, arch:str, N_rows:int, D:int, acc_mode:int = 0):
  return _compile_hip_uop(f"tgate_bwd_{N_rows}_{D}_{acc_mode}", _tok_gate_bwd_code(N_rows, D, acc_mode=acc_mode), arch,
                          (dsrc, dgate, dy, src, gate), ((N_rows + 7) // 8,), (256,))

def _tgate_bwd_dx_prg(dsrc:UOp, dgate:UOp, dx_acc:UOp, dy:UOp, src:UOp, gate:UOp, arch:str, N_rows:int, D:int, acc_mode:int = 0):
  return _compile_hip_uop(f"tgate_bwddx_{N_rows}_{D}_{acc_mode}", _tok_gate_bwd_code(N_rows, D, acc_mode=acc_mode, add_dx=True), arch,
                          (dsrc, dgate, dx_acc, dy, src, gate), ((N_rows + 7) // 8,), (256,))

def _tgate_adds_fwd_code(N_rows: int, D: int) -> str:
  assert D % 256 == 0
  EV = D // 256
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_adds_fwd(short *out, const short *x, const short *src, const short *gate, const float *xs_p) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float fx = xs_p[0], g = bf16_to_f32(gate[row]);
  const int4_t *xp = (const int4_t *)(x + (long)row * TG_D);
  const int4_t *sp = (const int4_t *)(src + (long)row * TG_D);
  int4_t *op = (int4_t *)(out + (long)row * TG_D);
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vx = xp[e * 32 + lane], vs = sp[e * 32 + lane];
    const short *sx = (const short *)&vx, *ss = (const short *)&vs;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(fx * bf16_to_f32(sx[i]) + g * bf16_to_f32(ss[i]));
    op[e * 32 + lane] = vo;
  }}
}}
"""

def _tgate_adds_bwd_code(N_rows: int, D: int, acc_mode: int = 0) -> str:
  assert D % 256 == 0
  EV = D // 256
  acc_load = "int4_t vcur = dsp[e * 32 + lane]; const short *scur = (const short *)&vcur;" if acc_mode else ""
  acc_expr = "f32_to_bf16(bf16_to_f32(scur[i]) + fd * g)" if acc_mode else "f32_to_bf16(fd * g)"
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_adds_bwd(short *dx, short *dsrc, short *dgate, float *dxs_wg,
                         const short *dy, const short *x, const short *src, const short *gate, const float *xs_p) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  float fx = xs_p[0], dotx = 0.0f;
  if (row < TG_N) {{
    float g = bf16_to_f32(gate[row]);
    const int4_t *dyp = (const int4_t *)(dy + (long)row * TG_D);
    const int4_t *xp = (const int4_t *)(x + (long)row * TG_D);
    const int4_t *sp = (const int4_t *)(src + (long)row * TG_D);
    int4_t *dxp = (int4_t *)(dx + (long)row * TG_D);
    int4_t *dsp = (int4_t *)(dsrc + (long)row * TG_D);
    float dots = 0.0f;
    #pragma unroll
    for (int e = 0; e < TG_EV; e++) {{
      int4_t vdy = dyp[e * 32 + lane], vx = xp[e * 32 + lane], vs = sp[e * 32 + lane];
      {acc_load}
      const short *sdy = (const short *)&vdy, *sx = (const short *)&vx, *ss = (const short *)&vs;
      int4_t vox, vos; short *sox = (short *)&vox, *sos = (short *)&vos;
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        float fd = bf16_to_f32(sdy[i]);
        dotx += fd * bf16_to_f32(sx[i]); dots += fd * bf16_to_f32(ss[i]);
        sox[i] = f32_to_bf16(fd * fx); sos[i] = {acc_expr};
      }}
      dxp[e * 32 + lane] = vox; dsp[e * 32 + lane] = vos;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      int sl = (lane ^ off) * 4;
      dotx += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dotx)));
      dots += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dots)));
    }}
    if (lane == 0) dgate[row] = f32_to_bf16(dots);
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  if (lane == 0) s_w[warp] = dotx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) s += s_w[w];
    dxs_wg[wg] = s;
  }}
}}
"""

def _tgate_adds_fwd_prg(out:UOp, x:UOp, src:UOp, gate:UOp, xs:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tgate_adds_f_{N_rows}_{D}", _tgate_adds_fwd_code(N_rows, D), arch,
                          (out, x, src, gate, xs), ((N_rows + 7) // 8,), (256,))

def _tgate_adds_bwd_prg(dx:UOp, dsrc:UOp, dgate:UOp, dxs_wg:UOp, dy:UOp, x:UOp, src:UOp, gate:UOp, xs:UOp, arch:str, N_rows:int, D:int, acc_mode:int = 0):
  return _compile_hip_uop(f"tgate_adds_b_{N_rows}_{D}_{acc_mode}", _tgate_adds_bwd_code(N_rows, D, acc_mode=acc_mode), arch,
                          (dx, dsrc, dgate, dxs_wg, dy, x, src, gate, xs), ((N_rows + 7) // 8,), (256,))

def fast_tok_gate_add(x: Tensor, src: Tensor, gate: Tensor, x_scale: Tensor | None = None,
                      dsrc_acc: Tensor | None = None, dsrc_init: bool = False, dsrc_emit: bool = True,
                      dx_acc: Tensor | None = None) -> Tensor:
  """Single-pass warp-shuffle out = (x_scale * x if x_scale else x) + src * gate (x, src: (..., D) bf16, gate: (..., 1) bf16)."""
  D = src.shape[-1]
  if src.dtype != dtypes.bfloat16 or D % 32 != 0 or (x_scale is not None and D % 256 != 0):
    base = fast_scale_bf16(x, x_scale) if x_scale is not None else x
    return (base + src * gate.cast(src.dtype)).contiguous()
  is_multi = isinstance(src.device, tuple)
  ndev = len(src.device) if is_multi else 1
  sharded_0 = is_multi and src.uop.axis == 0
  N_local = (src.numel() // D // ndev) if sharded_0 else (src.numel() // D)
  single_dev = src.device[0] if is_multi else src.device
  arch = Device[single_dev].renderer.target.arch
  x_c, s_c, g_c = x.cast(dtypes.bfloat16).contiguous(), src.contiguous(), gate.cast(dtypes.bfloat16).contiguous()
  out = _sharded_empty(src.shape, s_c, dtype=dtypes.bfloat16)
  use_acc = (dsrc_acc is not None and D % 128 == 0)
  acc_mode = 0 if (not use_acc or dsrc_init) else 1

  if x_scale is not None:
    xs_sh = is_multi and x_scale.uop.axis == 0
    xs_f = x_scale.float().reshape(ndev, 1).contiguous() if xs_sh else x_scale.float().reshape(1).contiguous()
    n_wg = (N_local + 7) // 8
    def grad_fxn_s(dou: UOp, ker: UOp):
      dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      x_t = Tensor(ker.src[2], device=ker.src[2].device)
      s_t = Tensor(ker.src[3], device=ker.src[3].device)
      g_t = Tensor(ker.src[4], device=ker.src[4].device)
      xs_t = Tensor(ker.src[5], device=ker.src[5].device)
      dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
      dsrc = dsrc_acc if use_acc else _sharded_empty(s_t.shape, s_t, dtype=dtypes.bfloat16)
      dgate = _sharded_empty(g_t.shape, g_t, dtype=dtypes.bfloat16)
      dxs_wg = _sharded_empty((ndev, n_wg) if sharded_0 else (n_wg,), dy, dtype=dtypes.float32)
      dx, dsrc, dgate, dxs_wg = Tensor.custom_kernel(dx, dsrc, dgate, dxs_wg, dy, x_t, s_t, g_t, xs_t,
        fxn=functools.partial(_tgate_adds_bwd_prg, arch=arch, N_rows=N_local, D=D, acc_mode=acc_mode))[:4]
      dxs = _fast_sum1_f32(dxs_wg, xs_f.shape, xs_sh, arch)
      return None, dx.uop, (dsrc.uop if (not use_acc or dsrc_emit) else None), dgate.uop, dxs.uop
    return Tensor.custom_kernel(out, x_c, s_c, g_c, xs_f,
      fxn=functools.partial(_tgate_adds_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn_s)[0]

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    s_t = Tensor(ker.src[3], device=ker.src[3].device)
    g_t = Tensor(ker.src[4], device=ker.src[4].device)
    dsrc = dsrc_acc if use_acc else _sharded_empty(s_t.shape, s_t, dtype=dtypes.bfloat16)
    dgate = _sharded_empty(g_t.shape, g_t, dtype=dtypes.bfloat16)
    if dx_acc is not None and D % 256 == 0:
      dsrc, dgate = Tensor.custom_kernel(dsrc, dgate, dx_acc, dy, s_t, g_t,
        fxn=functools.partial(_tgate_bwd_dx_prg, arch=arch, N_rows=N_local, D=D, acc_mode=acc_mode))[:2]
      return None, None, (dsrc.uop if (not use_acc or dsrc_emit) else None), dgate.uop
    dsrc, dgate, dy_after = Tensor.custom_kernel(dsrc, dgate, dy, s_t, g_t,
      fxn=functools.partial(_tgate_bwd_prg, arch=arch, N_rows=N_local, D=D, acc_mode=acc_mode))[:3]
    dx_u = dy_after.uop if use_acc else dy.uop
    return None, dx_u, (dsrc.uop if (not use_acc or dsrc_emit) else None), dgate.uop

  return Tensor.custom_kernel(out, x_c, s_c, g_c,
    fxn=functools.partial(_tgate_add_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn)[0]

def fast_tok_gate_mul(src: Tensor, gate: Tensor) -> Tensor:
  """Single-pass warp-shuffle out = src * gate (reuses _tok_gate_add_fwd_code & _tgate_bwd_prg)."""
  D = src.shape[-1]
  if src.dtype != dtypes.bfloat16 or D % 32 != 0:
    return (src.float() * gate.float()).cast(src.dtype).contiguous()
  is_multi = isinstance(src.device, tuple)
  ndev = len(src.device) if is_multi else 1
  sharded_0 = is_multi and src.uop.axis == 0
  N_local = (src.numel() // D // ndev) if sharded_0 else (src.numel() // D)
  single_dev = src.device[0] if is_multi else src.device
  arch = Device[single_dev].renderer.target.arch
  s_c, g_c = src.cast(dtypes.bfloat16).contiguous(), gate.cast(dtypes.bfloat16).contiguous()
  out = _sharded_empty(src.shape, s_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    s_t = Tensor(ker.src[2], device=ker.src[2].device)
    g_t = Tensor(ker.src[3], device=ker.src[3].device)
    dsrc = _sharded_empty(s_t.shape, s_t, dtype=dtypes.bfloat16)
    dgate = _sharded_empty(g_t.shape, g_t, dtype=dtypes.bfloat16)
    dsrc, dgate = Tensor.custom_kernel(dsrc, dgate, dy, s_t, g_t,
      fxn=functools.partial(_tgate_bwd_prg, arch=arch, N_rows=N_local, D=D))[:2]
    return None, dsrc.uop, dgate.uop

  return Tensor.custom_kernel(out, s_c, g_c,
    fxn=functools.partial(_tgate_mul_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn)[0]


# =============================================================================
# 12. Pure-tinygrad Cautious AdamW, Packed FP8/BF16 Cast+Zero & Concat/Sum Ops
#     (accelerated by core 128-bit coalescing, 256-thread AMD heuristic, & v_cvt_pk_bf8_f32)
# =============================================================================

def fast_cautious_adam_bf16(master: Tensor, m_buf: Tensor, v_buf: Tensor, g_bf16: Tensor,
                            lr_sc: Tensor, step_t: Tensor, b1_t: Tensor, b2_t: Tensor, wd_mul_t: Tensor,
                            base_lr: float, wd: float, eps: float, w_out: Tensor | None = None) -> list[Tensor]:
  """Pure-tinygrad Cautious AdamW on sharded fp32 state -> returns [w_bf16, master, m, v]."""
  eff_lr = base_lr * lr_sc.float()
  b1, b2, wdm = b1_t.float(), b2_t.float(), wd_mul_t.float()
  bc1 = 1.0 - b1.pow(step_t.float())
  bc2 = 1.0 - b2.pow(step_t.float())
  eff_wd = (wd * wdm) * eff_lr * eff_lr
  g = g_bf16.float()
  m_new = b1 * m_buf + (1.0 - b1) * g
  v_new = b2 * v_buf + (1.0 - b2) * (g * g)
  upd = (m_new / bc1) / ((v_new / bc2).sqrt() + eps)
  w_new = master - ((eff_wd > 0.0) & ((upd * master) > 0.0)).where(eff_wd * master, 0.0) - eff_lr * upd
  w_bf16 = w_new.cast(dtypes.bfloat16)
  if w_out is not None: w_bf16 = w_out.assign(w_bf16)
  return [w_bf16, master.assign(w_new), m_buf.assign(m_new), v_buf.assign(v_new)]

def fast_f32_to_bf8_zero(s1: Tensor, s2: Tensor | None = None, inv_s: float = 16384.0,
                         out: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
  """Pure-tinygrad f32->E5M2 uint8 cast (using core packed v_cvt_pk_bf8_f32) + in-place zeroing of s1 (and s2)."""
  assert s1.dtype == dtypes.float32 and not isinstance(s1.device, tuple)
  bf8_dt = _bf8_dtype(s1.device)
  s = (s1 + s2) if s2 is not None else s1
  q = (s * inv_s).clip(-50000.0, 50000.0).cast(bf8_dt).bitcast(dtypes.uint8).reshape(-1)
  out_t = out.assign(q.reshape(out.shape)) if out is not None else q.contiguous()
  zs = [s1.assign(Tensor(0.0, dtype=s1.dtype, device=s1.device).expand(s1.shape))]
  if s2 is not None: zs.append(s2.assign(Tensor(0.0, dtype=s2.dtype, device=s2.device).expand(s2.shape)))
  return out_t, zs

def fast_f32_to_bf16_zero(s1: Tensor, s2: Tensor | None = None, out: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
  """Pure-tinygrad fp32->bf16 cast (or sum+cast) + in-place zeroing of s1 (and s2)."""
  assert s1.dtype == dtypes.float32 and not isinstance(s1.device, tuple)
  s = (s1 + s2) if s2 is not None else s1
  q = s.cast(dtypes.bfloat16)
  out_t = out.assign(q.reshape(out.shape)) if out is not None else q.contiguous()
  zs = [s1.assign(Tensor(0.0, dtype=s1.dtype, device=s1.device).expand(s1.shape))]
  if s2 is not None: zs.append(s2.assign(Tensor(0.0, dtype=s2.dtype, device=s2.device).expand(s2.shape)))
  return out_t, zs

def fast_cat_bf16_to_bf8(parts: list[Tensor], inv_s: float = 4096.0, out: Tensor | None = None) -> Tensor:
  """Pure-tinygrad concat + E5M2 quantize of K single-GPU 1D bf16 tensors -> uint8."""
  bf8_dt = _bf8_dtype(parts[0].device)
  cat = parts[0].reshape(-1) if len(parts) == 1 else Tensor.cat(*[p.reshape(-1) for p in parts], dim=0)
  q = (cat.float() * inv_s).clip(-50000.0, 50000.0).cast(bf8_dt).bitcast(dtypes.uint8)
  return out.assign(q.reshape(out.shape)) if out is not None else q.contiguous()

def fast_sum_bf8_list(xs: list[Tensor], inv_s: float = 4096.0, to_bf16: bool = False) -> Tensor:
  """Pure-tinygrad fused sum of K single-GPU E5M2 uint8 tensors -> fp32 or bf16."""
  bf8_dt = _bf8_dtype(xs[0].device)
  acc = xs[0].bitcast(bf8_dt).float()
  for x in xs[1:]: acc = acc + x.bitcast(bf8_dt).float()
  acc = acc * (1.0 / inv_s)
  return acc.cast(dtypes.bfloat16) if to_bf16 else acc

def fast_cat_bf16(parts: list[Tensor], out: Tensor | None = None) -> Tensor:
  """Pure-tinygrad concat of K single-GPU 1D bf16 tensors."""
  res = parts[0].reshape(-1) if len(parts) == 1 else Tensor.cat(*[p.reshape(-1) for p in parts], dim=0)
  return out.assign(res.reshape(out.shape)) if out is not None else res.contiguous()

def fast_split_copy_bf16(src: Tensor, dsts: list[Tensor]) -> list[Tensor]:
  """Pure-tinygrad split-copy of 1D bf16 src into K single-GPU bf16 dst buffers."""
  flat = src.reshape(-1)
  outs, off = [], 0
  for d in dsts:
    n = d.numel()
    outs.append(d.assign(flat[off:off + n].reshape(d.shape)))
    off += n
  return outs

def fast_sum_bf16_list(xs: list[Tensor], to_bf16: bool = False) -> Tensor:
  """Pure-tinygrad fused sum of K single-GPU bf16 tensors -> fp32 or bf16."""
  acc = xs[0].float()
  for x in xs[1:]: acc = acc + x.float()
  return acc.cast(dtypes.bfloat16) if to_bf16 else acc


# =============================================================================
# 14. Fused Single-Pass XSA & 3-Way Token-Gated Mix (Layer 10 MUDD)
# =============================================================================

def _xsa_fwd_code(N_rows: int, D: int) -> str:
  # Vectorized 128-bit int4_t: 1 int4_t (8 bf16)/thread -> 8 thr/row (D=64) or 16 thr/row (D=128), 32 or 16 rows/WG!
  assert D in (64, 128)
  t_row = D // 8
  r_wg = 256 // t_row
  shift = 3 if t_row == 8 else 4
  sh_start = t_row // 2
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define XSA_N {N_rows}
#define XSA_D8 {t_row}
#define XSA_RWG {r_wg}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_xsa_fwd(short *out, const short *y, const short *v, const short *alpha_in) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int sub = tid & {t_row - 1}; int lane = tid & 31; int row = wg * XSA_RWG + (tid >> {shift});
  if (row >= XSA_N) return;
  float ar = bf16_to_f32(alpha_in[row]);
  float aa = (ar >= 0.0f) ? ar : -ar;
  float e2 = fast_exp2(-2.0f * aa * 1.4426950408889634f);
  float a = (1.0f - e2) * __builtin_amdgcn_rcpf(1.0f + e2);
  if (ar < 0.0f) a = -a;
  long idx = (long)row * XSA_D8 + sub;
  int4_t vy = ((const int4_t *)y)[idx], vv4 = ((const int4_t *)v)[idx];
  const short *sy = (const short *)&vy, *sv = (const short *)&vv4;
  float fy[8], fv[8];
  float dot = 0.0f, vv = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; i++) {{
    fy[i] = bf16_to_f32(sy[i]); fv[i] = bf16_to_f32(sv[i]);
    dot += fy[i] * fv[i]; vv += fv[i] * fv[i];
  }}
  #pragma unroll
  for (int off = {sh_start}; off > 0; off >>= 1) {{
    int sl = (lane ^ off) * 4;
    dot += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dot)));
    vv  += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, vv)));
  }}
  float denom = (vv > 1e-8f) ? vv : 1e-8f;
  float coef = a * dot * __builtin_amdgcn_rcpf(denom);
  int4_t vo; short *so = (short *)&vo;
  #pragma unroll
  for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(fy[i] - coef * fv[i]);
  ((int4_t *)out)[idx] = vo;
}}
"""

def _xsa_bwd_code(N_rows: int, D: int) -> str:
  assert D in (64, 128)
  t_row = D // 8
  r_wg = 256 // t_row
  shift = 3 if t_row == 8 else 4
  sh_start = t_row // 2
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define XSA_N {N_rows}
#define XSA_D8 {t_row}
#define XSA_RWG {r_wg}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_xsa_bwd(short *dy_out, short *dv_out, short *da_out,
                  const short *dy, const short *y, const short *v, const short *alpha_in) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int sub = tid & {t_row - 1}; int lane = tid & 31; int row = wg * XSA_RWG + (tid >> {shift});
  if (row >= XSA_N) return;
  float ar = bf16_to_f32(alpha_in[row]);
  float aa = (ar >= 0.0f) ? ar : -ar;
  float e2 = fast_exp2(-2.0f * aa * 1.4426950408889634f);
  float a = (1.0f - e2) * __builtin_amdgcn_rcpf(1.0f + e2);
  if (ar < 0.0f) a = -a;
  long idx = (long)row * XSA_D8 + sub;
  int4_t vdy = ((const int4_t *)dy)[idx], vy = ((const int4_t *)y)[idx], vv4 = ((const int4_t *)v)[idx];
  const short *sdy = (const short *)&vdy, *sy = (const short *)&vy, *sv = (const short *)&vv4;
  float fd[8], fy[8], fv[8];
  float yv = 0.0f, vv = 0.0f, dyv = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; i++) {{
    fd[i] = bf16_to_f32(sdy[i]); fy[i] = bf16_to_f32(sy[i]); fv[i] = bf16_to_f32(sv[i]);
    yv += fy[i] * fv[i]; vv += fv[i] * fv[i]; dyv += fd[i] * fv[i];
  }}
  #pragma unroll
  for (int off = {sh_start}; off > 0; off >>= 1) {{
    int sl = (lane ^ off) * 4;
    yv  += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, yv)));
    vv  += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, vv)));
    dyv += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dyv)));
  }}
  float inv_d = (vv > 1e-8f) ? __builtin_amdgcn_rcpf(vv) : (1.0f / 1e-8f);
  float c_y = a * dyv * inv_d;
  float c_v1 = -a * inv_d;
  float c_v2 = (vv > 1e-8f) ? (2.0f * a * yv * dyv * inv_d * inv_d) : 0.0f;
  int4_t vdyo, vdvo; short *sdyo = (short *)&vdyo, *sdvo = (short *)&vdvo;
  #pragma unroll
  for (int i = 0; i < 8; i++) {{
    sdyo[i] = f32_to_bf16(fd[i] - c_y * fv[i]);
    sdvo[i] = f32_to_bf16(c_v1 * (dyv * fy[i] + yv * fd[i]) + c_v2 * fv[i]);
  }}
  ((int4_t *)dy_out)[idx] = vdyo;
  ((int4_t *)dv_out)[idx] = vdvo;
  if (sub == 0) {{
    float da = -(1.0f - a * a) * (yv * inv_d) * dyv;
    da_out[row] = f32_to_bf16(da);
  }}
}}
"""

def _xsa_fwd_prg(out:UOp, y:UOp, v:UOp, a:UOp, arch:str, N_rows:int, D:int):
  r_wg = 256 // (D // 8)
  return _compile_hip_uop(f"xsa_fwdv_{N_rows}_{D}", _xsa_fwd_code(N_rows, D), arch,
                          (out, y, v, a), ((N_rows + r_wg - 1) // r_wg,), (256,))

def _xsa_bwd_prg(dyo:UOp, dvo:UOp, dao:UOp, dy:UOp, y:UOp, v:UOp, a:UOp, arch:str, N_rows:int, D:int):
  r_wg = 256 // (D // 8)
  return _compile_hip_uop(f"xsa_bwdv_{N_rows}_{D}", _xsa_bwd_code(N_rows, D), arch,
                          (dyo, dvo, dao, dy, y, v, a), ((N_rows + r_wg - 1) // r_wg,), (256,))

def fast_xsa(y: Tensor, v: Tensor, alpha: Tensor, dv_acc: Tensor | None = None) -> Tensor:
  """Single-pass warp-shuffle Gated XSA: y - tanh(alpha) * ((y.v) / max(v.v, 1e-8)) * v."""
  D = y.shape[-1]
  if y.dtype != dtypes.bfloat16 or D not in (64, 128):
    dot = (y.float() * v.float()).sum(axis=-1, keepdim=True)
    denom = v.float().square().sum(axis=-1, keepdim=True).maximum(1e-8)
    a = alpha.tanh().reshape(*y.shape[:-1], 1).float()
    return (y.float() - a * (dot / denom) * v.float()).cast(y.dtype)
  is_multi = isinstance(y.device, tuple)
  ndev = len(y.device) if is_multi else 1
  sharded_0 = is_multi and y.uop.axis == 0
  N_local = (y.numel() // D // ndev) if sharded_0 else (y.numel() // D)
  single_dev = y.device[0] if is_multi else y.device
  arch = Device[single_dev].renderer.target.arch
  y_c, v_c = y.contiguous(), v.contiguous()
  a_c = alpha.cast(dtypes.bfloat16).reshape(*y.shape[:-1], 1).contiguous()
  out = _sharded_empty(y.shape, y_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    y_t = Tensor(ker.src[2], device=ker.src[2].device)
    v_t = Tensor(ker.src[3], device=ker.src[3].device)
    a_t = Tensor(ker.src[4], device=ker.src[4].device)
    dyo = _sharded_empty(y_t.shape, y_t, dtype=dtypes.bfloat16)
    dvo_in = dv_acc if dv_acc is not None else _sharded_empty(v_t.shape, v_t, dtype=dtypes.bfloat16)
    dao = _sharded_empty(a_t.shape, a_t, dtype=dtypes.bfloat16)
    dyo, dvo, dao = Tensor.custom_kernel(dyo, dvo_in, dao, dy, y_t, v_t, a_t,
      fxn=functools.partial(_xsa_bwd_prg, arch=arch, N_rows=N_local, D=D))[:3]
    return None, dyo.uop, (None if dv_acc is not None else dvo.uop), dao.uop

  return Tensor.custom_kernel(out, y_c, v_c, a_c,
    fxn=functools.partial(_xsa_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn)[0]


def _tgate3_fwd_code(N_rows: int, D: int) -> str:
  assert D % 256 == 0
  EV = D // 256
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate3_fwd(short *out, const short *a, const short *ga, const short *b, const short *gb, const short *c, const short *gc) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]), fc = bf16_to_f32(gc[row]);
  const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
  const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
  const int4_t *cp = (const int4_t *)(c + (long)row * TG_D);
  int4_t *op = (int4_t *)(out + (long)row * TG_D);
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t va = ap[e * 32 + lane], vb = bp[e * 32 + lane], vc = cp[e * 32 + lane];
    const short *sa = (const short *)&va, *sb = (const short *)&vb, *sc = (const short *)&vc;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++)
      so[i] = f32_to_bf16(fa * bf16_to_f32(sa[i]) + fb * bf16_to_f32(sb[i]) + fc * bf16_to_f32(sc[i]));
    op[e * 32 + lane] = vo;
  }}
}}
"""

def _tgate3_bwd_code(N_rows: int, D: int, acc_a: int = 0, acc_b: int = 0, acc_c: int = 0) -> str:
  assert D % 256 == 0
  EV = D // 256
  la = "int4_t vca = dap[e * 32 + lane]; const short *sca = (const short *)&vca;" if acc_a else ""
  lb = "int4_t vcb = dbp[e * 32 + lane]; const short *scb = (const short *)&vcb;" if acc_b else ""
  lc = "int4_t vcc = dcp[e * 32 + lane]; const short *scc = (const short *)&vcc;" if acc_c else ""
  ea = "f32_to_bf16(bf16_to_f32(sca[i]) + fd * fa)" if acc_a else "f32_to_bf16(fd * fa)"
  eb = "f32_to_bf16(bf16_to_f32(scb[i]) + fd * fb)" if acc_b else "f32_to_bf16(fd * fb)"
  ec = "f32_to_bf16(bf16_to_f32(scc[i]) + fd * fc)" if acc_c else "f32_to_bf16(fd * fc)"
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate3_bwd(short *da, short *dga, short *db, short *dgb, short *dc, short *dgc,
                     const short *dy, const short *a, const short *ga, const short *b, const short *gb, const short *c, const short *gc) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]), fc = bf16_to_f32(gc[row]);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * TG_D);
  const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
  const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
  const int4_t *cp = (const int4_t *)(c + (long)row * TG_D);
  int4_t *dap = (int4_t *)(da + (long)row * TG_D);
  int4_t *dbp = (int4_t *)(db + (long)row * TG_D);
  int4_t *dcp = (int4_t *)(dc + (long)row * TG_D);
  float dota = 0.0f, dotb = 0.0f, dotc = 0.0f;
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vdy = dyp[e * 32 + lane], va = ap[e * 32 + lane], vb = bp[e * 32 + lane], vc = cp[e * 32 + lane];
    {la}
    {lb}
    {lc}
    const short *sdy = (const short *)&vdy, *sa = (const short *)&va, *sb = (const short *)&vb, *sc = (const short *)&vc;
    int4_t voa, vob, voc; short *soa = (short *)&voa, *sob = (short *)&vob, *soc = (short *)&voc;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float fd = bf16_to_f32(sdy[i]);
      dota += fd * bf16_to_f32(sa[i]); dotb += fd * bf16_to_f32(sb[i]); dotc += fd * bf16_to_f32(sc[i]);
      soa[i] = {ea}; sob[i] = {eb}; soc[i] = {ec};
    }}
    dap[e * 32 + lane] = voa; dbp[e * 32 + lane] = vob; dcp[e * 32 + lane] = voc;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    dota += shfl_xor32_f(dota, lane, off);
    dotb += shfl_xor32_f(dotb, lane, off);
    dotc += shfl_xor32_f(dotc, lane, off);
  }}
  if (lane == 0) {{ dga[row] = f32_to_bf16(dota); dgb[row] = f32_to_bf16(dotb); dgc[row] = f32_to_bf16(dotc); }}
}}
"""

def _tgate3_fwd_prg(out:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, c:UOp, gc:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tgate3_fwd_{N_rows}_{D}", _tgate3_fwd_code(N_rows, D), arch,
                          (out, a, ga, b, gb, c, gc), ((N_rows + 7) // 8,), (256,))

def _tgate3_bwd_prg(da:UOp, dga:UOp, db:UOp, dgb:UOp, dc:UOp, dgc:UOp,
                    dy:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, c:UOp, gc:UOp,
                    arch:str, N_rows:int, D:int, acc_a:int = 0, acc_b:int = 0, acc_c:int = 0):
  return _compile_hip_uop(f"tgate3_bwd_{N_rows}_{D}_{acc_a}{acc_b}{acc_c}",
                          _tgate3_bwd_code(N_rows, D, acc_a, acc_b, acc_c), arch,
                          (da, dga, db, dgb, dc, dgc, dy, a, ga, b, gb, c, gc), ((N_rows + 7) // 8,), (256,))

def fast_tgate3(a: Tensor, ga: Tensor, b: Tensor, gb: Tensor, c: Tensor, gc: Tensor,
                da_acc: Tensor | None = None, da_emit: bool = True,
                db_acc: Tensor | None = None, db_emit: bool = True,
                dc_acc: Tensor | None = None, dc_emit: bool = True,
                dep_boxes: tuple[list[Tensor] | None, list[Tensor] | None, list[Tensor] | None] | None = None,
                out_boxes: tuple[list[Tensor] | None, list[Tensor] | None, list[Tensor] | None] | None = None) -> Tensor:
  """Single-pass fused 3-way token-gated linear combination: ga*a + gb*b + gc*c."""
  D = a.shape[-1]
  if a.dtype != dtypes.bfloat16 or D % 256 != 0:
    return fast_tok_gate_add(fast_tok_gate_add(fast_tok_gate_mul(a, ga), b, gb), c, gc)
  is_multi = isinstance(a.device, tuple)
  ndev = len(a.device) if is_multi else 1
  sharded_0 = is_multi and a.uop.axis == 0
  N_local = (a.numel() // D // ndev) if sharded_0 else (a.numel() // D)
  single_dev = a.device[0] if is_multi else a.device
  arch = Device[single_dev].renderer.target.arch
  a_c, b_c, c_c = a.cast(dtypes.bfloat16).contiguous(), b.cast(dtypes.bfloat16).contiguous(), c.cast(dtypes.bfloat16).contiguous()
  ga_c, gb_c, gc_c = ga.cast(dtypes.bfloat16).contiguous(), gb.cast(dtypes.bfloat16).contiguous(), gc.cast(dtypes.bfloat16).contiguous()
  out = _sharded_empty(a.shape, a_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    a_t, ga_t = Tensor(ker.src[2], device=ker.src[2].device), Tensor(ker.src[3], device=ker.src[3].device)
    b_t, gb_t = Tensor(ker.src[4], device=ker.src[4].device), Tensor(ker.src[5], device=ker.src[5].device)
    c_t, gc_t = Tensor(ker.src[6], device=ker.src[6].device), Tensor(ker.src[7], device=ker.src[7].device)
    da_s = dep_boxes[0][0] if (dep_boxes is not None and dep_boxes[0]) else da_acc
    db_s = dep_boxes[1][0] if (dep_boxes is not None and dep_boxes[1]) else db_acc
    dc_s = dep_boxes[2][0] if (dep_boxes is not None and dep_boxes[2]) else dc_acc
    da_in = da_s if da_s is not None else _sharded_empty(a_t.shape, a_t, dtype=dtypes.bfloat16)
    db_in = db_s if db_s is not None else _sharded_empty(b_t.shape, b_t, dtype=dtypes.bfloat16)
    dc_in = dc_s if dc_s is not None else _sharded_empty(c_t.shape, c_t, dtype=dtypes.bfloat16)
    dga, dgb, dgc = _sharded_empty(ga_t.shape, ga_t, dtype=dtypes.bfloat16), _sharded_empty(gb_t.shape, gb_t, dtype=dtypes.bfloat16), _sharded_empty(gc_t.shape, gc_t, dtype=dtypes.bfloat16)
    da, dga, db, dgb, dc, dgc = Tensor.custom_kernel(da_in, dga, db_in, dgb, dc_in, dgc, dy, a_t, ga_t, b_t, gb_t, c_t, gc_t,
      fxn=functools.partial(_tgate3_bwd_prg, arch=arch, N_rows=N_local, D=D,
                            acc_a=int(da_s is not None), acc_b=int(db_s is not None), acc_c=int(dc_s is not None)))[:6]
    if out_boxes is not None:
      if out_boxes[0] is not None: out_boxes[0].append(da)
      if out_boxes[1] is not None: out_boxes[1].append(db)
      if out_boxes[2] is not None: out_boxes[2].append(dc)
    return (None,
            da.uop if (da_s is None or da_emit) else None, dga.uop,
            db.uop if (db_s is None or db_emit) else None, dgb.uop,
            dc.uop if (dc_s is None or dc_emit) else None, dgc.uop)

  return Tensor.custom_kernel(out, a_c, ga_c, b_c, gb_c, c_c, gc_c,
    fxn=functools.partial(_tgate3_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn)[0]


def _tgate2_fwd_code(N_rows: int, D: int) -> str:
  assert D % 256 == 0
  EV = D // 256
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate2_fwd(short *out, const short *a, const short *ga, const short *b, const short *gb) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]);
  const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
  const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
  int4_t *op = (int4_t *)(out + (long)row * TG_D);
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t va = ap[e * 32 + lane], vb = bp[e * 32 + lane];
    const short *sa = (const short *)&va, *sb = (const short *)&vb;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++)
      so[i] = f32_to_bf16(fa * bf16_to_f32(sa[i]) + fb * bf16_to_f32(sb[i]));
    op[e * 32 + lane] = vo;
  }}
}}
"""

def _tgate2_bwd_code(N_rows: int, D: int) -> str:
  assert D % 256 == 0
  EV = D // 256
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate2_bwd(short *da, short *dga, short *db, short *dgb,
                     const short *dy, const short *a, const short *ga, const short *b, const short *gb) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * TG_D);
  const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
  const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
  int4_t *dap = (int4_t *)(da + (long)row * TG_D);
  int4_t *dbp = (int4_t *)(db + (long)row * TG_D);
  float dota = 0.0f, dotb = 0.0f;
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vdy = dyp[e * 32 + lane], va = ap[e * 32 + lane], vb = bp[e * 32 + lane];
    const short *sdy = (const short *)&vdy, *sa = (const short *)&va, *sb = (const short *)&vb;
    int4_t voa, vob; short *soa = (short *)&voa, *sob = (short *)&vob;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float fd = bf16_to_f32(sdy[i]);
      dota += fd * bf16_to_f32(sa[i]); dotb += fd * bf16_to_f32(sb[i]);
      soa[i] = f32_to_bf16(fd * fa); sob[i] = f32_to_bf16(fd * fb);
    }}
    dap[e * 32 + lane] = voa; dbp[e * 32 + lane] = vob;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    dota += shfl_xor32_f(dota, lane, off);
    dotb += shfl_xor32_f(dotb, lane, off);
  }}
  if (lane == 0) {{ dga[row] = f32_to_bf16(dota); dgb[row] = f32_to_bf16(dotb); }}
}}
"""

def _tgate2_fwd_prg(out:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tgate2_fwd_{N_rows}_{D}", _tgate2_fwd_code(N_rows, D), arch,
                          (out, a, ga, b, gb), ((N_rows + 7) // 8,), (256,))

def _tgate2_bwd_prg(da:UOp, dga:UOp, db:UOp, dgb:UOp, dy:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tgate2_bwd_{N_rows}_{D}", _tgate2_bwd_code(N_rows, D), arch,
                          (da, dga, db, dgb, dy, a, ga, b, gb), ((N_rows + 7) // 8,), (256,))

def fast_tgate2(a: Tensor, ga: Tensor, b: Tensor, gb: Tensor, da_acc: Tensor | None = None) -> Tensor:
  """Single-pass fused 2-way token-gated linear combination: ga*a + gb*b."""
  D = a.shape[-1]
  if a.dtype != dtypes.bfloat16 or D % 256 != 0:
    return fast_tok_gate_add(fast_tok_gate_mul(a, ga), b, gb)
  is_multi = isinstance(a.device, tuple)
  ndev = len(a.device) if is_multi else 1
  sharded_0 = is_multi and a.uop.axis == 0
  N_local = (a.numel() // D // ndev) if sharded_0 else (a.numel() // D)
  single_dev = a.device[0] if is_multi else a.device
  arch = Device[single_dev].renderer.target.arch
  a_c, b_c = a.cast(dtypes.bfloat16).contiguous(), b.cast(dtypes.bfloat16).contiguous()
  ga_c, gb_c = ga.cast(dtypes.bfloat16).contiguous(), gb.cast(dtypes.bfloat16).contiguous()
  out = _sharded_empty(a.shape, a_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    a_t, ga_t = Tensor(ker.src[2], device=ker.src[2].device), Tensor(ker.src[3], device=ker.src[3].device)
    b_t, gb_t = Tensor(ker.src[4], device=ker.src[4].device), Tensor(ker.src[5], device=ker.src[5].device)
    da_dst = da_acc if da_acc is not None else _sharded_empty(a_t.shape, a_t, dtype=dtypes.bfloat16)
    db = _sharded_empty(b_t.shape, b_t, dtype=dtypes.bfloat16)
    dga, dgb = _sharded_empty(ga_t.shape, ga_t, dtype=dtypes.bfloat16), _sharded_empty(gb_t.shape, gb_t, dtype=dtypes.bfloat16)
    da, dga, db, dgb = Tensor.custom_kernel(da_dst, dga, db, dgb, dy, a_t, ga_t, b_t, gb_t,
      fxn=functools.partial(_tgate2_bwd_prg, arch=arch, N_rows=N_local, D=D))[:4]
    if da_acc is not None:
      return None, None, dga.uop, db.uop, dgb.uop
    return None, da.uop, dga.uop, db.uop, dgb.uop

  return Tensor.custom_kernel(out, a_c, ga_c, b_c, gb_c,
    fxn=functools.partial(_tgate2_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn)[0]


def _tgate_add2_fwd_code(N_rows: int, D: int, has_xs: bool) -> str:
  assert D % 256 == 0
  EV = D // 256
  xs_arg = ", const float *xs_p" if has_xs else ""
  xs_load = "float fx = xs_p[0];" if has_xs else ""
  x_term = "fx * bf16_to_f32(sx[i])" if has_xs else "bf16_to_f32(sx[i])"
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_add2_fwd(short *out, const short *x, const short *a, const short *ga, const short *b, const short *gb{xs_arg}) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  {xs_load}
  float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]);
  const int4_t *xp = (const int4_t *)(x + (long)row * TG_D);
  const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
  const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
  int4_t *op = (int4_t *)(out + (long)row * TG_D);
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vx = xp[e * 32 + lane], va = ap[e * 32 + lane], vb = bp[e * 32 + lane];
    const short *sx = (const short *)&vx, *sa = (const short *)&va, *sb = (const short *)&vb;
    int4_t vo; short *so = (short *)&vo;
    #pragma unroll
    for (int i = 0; i < 8; i++)
      so[i] = f32_to_bf16({x_term} + fa * bf16_to_f32(sa[i]) + fb * bf16_to_f32(sb[i]));
    op[e * 32 + lane] = vo;
  }}
}}
"""

def _tgate_add2_bwd_code(N_rows: int, D: int, has_xs: bool, acc_a: int = 0, acc_b: int = 0, acc_x: int = 0) -> str:
  assert D % 256 == 0
  EV = D // 256
  la_load = "int4_t vca = dap[e * 32 + lane]; const short *sca = (const short *)&vca;" if acc_a else ""
  lb_load = "int4_t vcb = dbp[e * 32 + lane]; const short *scb = (const short *)&vcb;" if acc_b else ""
  lx_load = "int4_t vcx = dxp[e * 32 + lane]; const short *scx = (const short *)&vcx;" if acc_x else ""
  ea_expr = "f32_to_bf16(bf16_to_f32(sca[i]) + fd * fa)" if acc_a else "f32_to_bf16(fd * fa)"
  eb_expr = "f32_to_bf16(bf16_to_f32(scb[i]) + fd * fb)" if acc_b else "f32_to_bf16(fd * fb)"
  ex_expr = "f32_to_bf16(bf16_to_f32(scx[i]) + fd * fx)" if acc_x else "f32_to_bf16(fd * fx)"
  if not has_xs:
    # dx == dy directly (returned without touching memory!)
    return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_add2_bwd(short *da, short *dga, short *db, short *dgb,
                         const short *dy, const short *a, const short *ga, const short *b, const short *gb) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  if (row >= TG_N) return;
  float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]);
  const int4_t *dyp = (const int4_t *)(dy + (long)row * TG_D);
  const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
  const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
  int4_t *dap = (int4_t *)(da + (long)row * TG_D);
  int4_t *dbp = (int4_t *)(db + (long)row * TG_D);
  float dota = 0.0f, dotb = 0.0f;
  #pragma unroll
  for (int e = 0; e < TG_EV; e++) {{
    int4_t vdy = dyp[e * 32 + lane], va = ap[e * 32 + lane], vb = bp[e * 32 + lane];
    {la_load} {lb_load}
    const short *sdy = (const short *)&vdy, *sa = (const short *)&va, *sb = (const short *)&vb;
    int4_t voa, vob; short *soa = (short *)&voa, *sob = (short *)&vob;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float fd = bf16_to_f32(sdy[i]);
      dota += fd * bf16_to_f32(sa[i]); dotb += fd * bf16_to_f32(sb[i]);
      soa[i] = {ea_expr}; sob[i] = {eb_expr};
    }}
    dap[e * 32 + lane] = voa; dbp[e * 32 + lane] = vob;
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    dota += shfl_xor32_f(dota, lane, off);
    dotb += shfl_xor32_f(dotb, lane, off);
  }}
  if (lane == 0) {{ dga[row] = f32_to_bf16(dota); dgb[row] = f32_to_bf16(dotb); }}
}}
"""
  return _FA_COMMON_HEADER + f"""
typedef int int4_t __attribute__((ext_vector_type(4)));
#define TG_N {N_rows}
#define TG_D {D}
#define TG_EV {EV}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_tgate_add2s_bwd(short *dx, short *da, short *dga, short *db, short *dgb, float *dxs_wg,
                          const short *dy, const short *x, const short *a, const short *ga, const short *b, const short *gb, const float *xs_p) {{
  int wg = __builtin_amdgcn_workgroup_id_x(); int tid = __builtin_amdgcn_workitem_id_x();
  int warp = tid >> 5; int lane = tid & 31; int row = wg * 8 + warp;
  float fx = xs_p[0];
  float dotx = 0.0f;
  if (row < TG_N) {{
    float fa = bf16_to_f32(ga[row]), fb = bf16_to_f32(gb[row]);
    const int4_t *dyp = (const int4_t *)(dy + (long)row * TG_D);
    const int4_t *xp = (const int4_t *)(x + (long)row * TG_D);
    const int4_t *ap = (const int4_t *)(a + (long)row * TG_D);
    const int4_t *bp = (const int4_t *)(b + (long)row * TG_D);
    int4_t *dxp = (int4_t *)(dx + (long)row * TG_D);
    int4_t *dap = (int4_t *)(da + (long)row * TG_D);
    int4_t *dbp = (int4_t *)(db + (long)row * TG_D);
    float dota = 0.0f, dotb = 0.0f;
    #pragma unroll
    for (int e = 0; e < TG_EV; e++) {{
      int4_t vdy = dyp[e * 32 + lane], vx = xp[e * 32 + lane], va = ap[e * 32 + lane], vb = bp[e * 32 + lane];
      {lx_load} {la_load} {lb_load}
      const short *sdy = (const short *)&vdy, *sx = (const short *)&vx, *sa = (const short *)&va, *sb = (const short *)&vb;
      int4_t vox, voa, vob; short *sox = (short *)&vox, *soa = (short *)&voa, *sob = (short *)&vob;
      #pragma unroll
      for (int i = 0; i < 8; i++) {{
        float fd = bf16_to_f32(sdy[i]);
        dotx += fd * bf16_to_f32(sx[i]); dota += fd * bf16_to_f32(sa[i]); dotb += fd * bf16_to_f32(sb[i]);
        sox[i] = {ex_expr}; soa[i] = {ea_expr}; sob[i] = {eb_expr};
      }}
      dxp[e * 32 + lane] = vox; dap[e * 32 + lane] = voa; dbp[e * 32 + lane] = vob;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      int sl = (lane ^ off) * 4;
      dotx += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dotx)));
      dota += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dota)));
      dotb += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(sl, __builtin_bit_cast(int, dotb)));
    }}
    if (lane == 0) {{ dga[row] = f32_to_bf16(dota); dgb[row] = f32_to_bf16(dotb); }}
  }}
  __attribute__((shared, aligned(16))) float s_w[8];
  if (lane == 0) s_w[warp] = dotx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) s += s_w[w];
    dxs_wg[wg] = s;
  }}
}}
"""

def _tgate_add2_fwd_prg(out:UOp, x:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tga2_f_{N_rows}_{D}", _tgate_add2_fwd_code(N_rows, D, False), arch,
                          (out, x, a, ga, b, gb), ((N_rows + 7) // 8,), (256,))

def _tgate_add2s_fwd_prg(out:UOp, x:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, xs:UOp, arch:str, N_rows:int, D:int):
  return _compile_hip_uop(f"tga2s_f_{N_rows}_{D}", _tgate_add2_fwd_code(N_rows, D, True), arch,
                          (out, x, a, ga, b, gb, xs), ((N_rows + 7) // 8,), (256,))

def _tgate_add2_bwd_prg(da:UOp, dga:UOp, db:UOp, dgb:UOp, dy:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, arch:str, N_rows:int, D:int, acc_a:int = 0, acc_b:int = 0):
  return _compile_hip_uop(f"tga2_b_{N_rows}_{D}_{acc_a}_{acc_b}", _tgate_add2_bwd_code(N_rows, D, False, acc_a=acc_a, acc_b=acc_b), arch,
                          (da, dga, db, dgb, dy, a, ga, b, gb), ((N_rows + 7) // 8,), (256,))

def _tgate_add2s_bwd_prg(dx:UOp, da:UOp, dga:UOp, db:UOp, dgb:UOp, dxs_wg:UOp,
                         dy:UOp, x:UOp, a:UOp, ga:UOp, b:UOp, gb:UOp, xs:UOp, arch:str, N_rows:int, D:int,
                         acc_a:int = 0, acc_b:int = 0, acc_x:int = 0):
  return _compile_hip_uop(f"tga2s_b_{N_rows}_{D}_{acc_a}_{acc_b}_{acc_x}",
                          _tgate_add2_bwd_code(N_rows, D, True, acc_a=acc_a, acc_b=acc_b, acc_x=acc_x), arch,
                          (dx, da, dga, db, dgb, dxs_wg, dy, x, a, ga, b, gb, xs), ((N_rows + 7) // 8,), (256,))

def fast_tgate_add2(x: Tensor, a: Tensor, ga: Tensor, b: Tensor, gb: Tensor, x_scale: Tensor | None = None,
                    da_acc: Tensor | None = None, da_init: bool = False, da_emit: bool = True,
                    db_acc: Tensor | None = None, db_init: bool = False, db_emit: bool = True,
                    dx_out_buf: Tensor | None = None, dx_out_add: bool = False) -> Tensor:
  """Single-pass fused y = (x_scale * x if x_scale else x) + ga * a + gb * b."""
  D = x.shape[-1]
  if x.dtype != dtypes.bfloat16 or D % 256 != 0:
    base = fast_scale_bf16(x, x_scale) if x_scale is not None else x
    return fast_tok_gate_add(fast_tok_gate_add(base, a, ga), b, gb)
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  N_local = (x.numel() // D // ndev) if sharded_0 else (x.numel() // D)
  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch
  x_c, a_c, b_c = x.cast(dtypes.bfloat16).contiguous(), a.cast(dtypes.bfloat16).contiguous(), b.cast(dtypes.bfloat16).contiguous()
  ga_c, gb_c = ga.cast(dtypes.bfloat16).contiguous(), gb.cast(dtypes.bfloat16).contiguous()
  out = _sharded_empty(x.shape, x_c, dtype=dtypes.bfloat16)
  use_a = (da_acc is not None)
  use_b = (db_acc is not None)
  acc_a = 0 if (not use_a or da_init) else 1
  acc_b = 0 if (not use_b or db_init) else 1

  if x_scale is None:
    def grad_fxn0(dou: UOp, ker: UOp):
      dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
      a_t, ga_t = Tensor(ker.src[3], device=ker.src[3].device), Tensor(ker.src[4], device=ker.src[4].device)
      b_t, gb_t = Tensor(ker.src[5], device=ker.src[5].device), Tensor(ker.src[6], device=ker.src[6].device)
      da = da_acc if use_a else _sharded_empty(a_t.shape, a_t, dtype=dtypes.bfloat16)
      db = db_acc if use_b else _sharded_empty(b_t.shape, b_t, dtype=dtypes.bfloat16)
      dga, dgb = _sharded_empty(ga_t.shape, ga_t, dtype=dtypes.bfloat16), _sharded_empty(gb_t.shape, gb_t, dtype=dtypes.bfloat16)
      da, dga, db, dgb, dy_after = Tensor.custom_kernel(da, dga, db, dgb, dy, a_t, ga_t, b_t, gb_t,
        fxn=functools.partial(_tgate_add2_bwd_prg, arch=arch, N_rows=N_local, D=D, acc_a=acc_a, acc_b=acc_b))[:5]
      dx_u = dy_after.uop if (use_a or use_b) else dy.uop
      return None, dx_u, (da.uop if (not use_a or da_emit) else None), dga.uop, (db.uop if (not use_b or db_emit) else None), dgb.uop

    return Tensor.custom_kernel(out, x_c, a_c, ga_c, b_c, gb_c,
      fxn=functools.partial(_tgate_add2_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn0)[0]

  xs_sh = is_multi and x_scale.uop.axis == 0
  xs_f = x_scale.float().reshape(ndev, 1).contiguous() if xs_sh else x_scale.float().reshape(1).contiguous()
  n_wg = (N_local + 7) // 8

  def grad_fxn1(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    x_t = Tensor(ker.src[2], device=ker.src[2].device)
    a_t, ga_t = Tensor(ker.src[3], device=ker.src[3].device), Tensor(ker.src[4], device=ker.src[4].device)
    b_t, gb_t = Tensor(ker.src[5], device=ker.src[5].device), Tensor(ker.src[6], device=ker.src[6].device)
    xs_t = Tensor(ker.src[7], device=ker.src[7].device)
    dx = dx_out_buf if dx_out_buf is not None else _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
    da = da_acc if use_a else _sharded_empty(a_t.shape, a_t, dtype=dtypes.bfloat16)
    db = db_acc if use_b else _sharded_empty(b_t.shape, b_t, dtype=dtypes.bfloat16)
    dga, dgb = _sharded_empty(ga_t.shape, ga_t, dtype=dtypes.bfloat16), _sharded_empty(gb_t.shape, gb_t, dtype=dtypes.bfloat16)
    dxs_wg = _sharded_empty((ndev, n_wg) if sharded_0 else (n_wg,), dy, dtype=dtypes.float32)
    dx, da, dga, db, dgb, dxs_wg = Tensor.custom_kernel(dx, da, dga, db, dgb, dxs_wg, dy, x_t, a_t, ga_t, b_t, gb_t, xs_t,
      fxn=functools.partial(_tgate_add2s_bwd_prg, arch=arch, N_rows=N_local, D=D, acc_a=acc_a, acc_b=acc_b,
                            acc_x=int(dx_out_buf is not None and dx_out_add)))[:6]
    dxs = _fast_sum1_f32(dxs_wg, xs_f.shape, xs_sh, arch)
    return None, (None if dx_out_buf is not None else dx.uop), (da.uop if (not use_a or da_emit) else None), dga.uop, (db.uop if (not use_b or db_emit) else None), dgb.uop, dxs.uop

  return Tensor.custom_kernel(out, x_c, a_c, ga_c, b_c, gb_c, xs_f,
    fxn=functools.partial(_tgate_add2s_fwd_prg, arch=arch, N_rows=N_local, D=D), grad_fxn=grad_fxn1)[0]


# =============================================================================
# 15. Fused Single-Pass Smear Gate (eliminates x_prev copy + 2.0ms smear_gate bwd reduction!)
# =============================================================================

def _smear_fwd_code(T: int, D: int) -> str:
  return _FA_COMMON_HEADER + f"""
#define SM_T {T}
#define SM_D {D}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_smear_fwd(short *out, const short *x, const short *w, const float *lam_p) {{
  int t = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  const short *xt = x + (long)t * SM_D;
  short *yt = out + (long)t * SM_D;
  if (t == 0) {{
    for (int d = tid; d < SM_D; d += 256) yt[d] = xt[d];
    return;
  }}
  __attribute__((shared, aligned(16))) float s_g;
  if (tid == 0) {{
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 12; j++) dot += bf16_to_f32(xt[j]) * bf16_to_f32(w[j]);
    float sig = 1.0f / (1.0f + fast_exp2(-dot * 1.4426950408889634f));
    s_g = lam_p[0] * sig;
  }}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  float g = s_g;
  const short *xp = x + (long)(t - 1) * SM_D;
  for (int d = tid; d < SM_D; d += 256) {{
    yt[d] = f32_to_bf16(bf16_to_f32(xt[d]) + g * bf16_to_f32(xp[d]));
  }}
}}
"""

def _smear_bwd_code(T: int, D: int, n_wg: int = 512) -> str:
  BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
  return _FA_COMMON_HEADER + f"""
#define SM_T {T}
#define SM_D {D}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_smear_bwd(short *dx, float *dw_part, float *dlam_part,
                    const short *dy, const short *x, const short *w, const float *lam_p) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lane = tid & 31;
  int warp = tid >> 5;
  float lam = lam_p[0];
  float w_reg = (tid < 12) ? bf16_to_f32(w[tid]) : 0.0f;
  float acc_w = 0.0f;
  float acc_lam = 0.0f;
  __attribute__((shared, aligned(16))) float s_warp[8];
  __attribute__((shared, aligned(16))) float s_sc[4];  // [s_t, g_next, dz_t, 0]

  for (int t = wg; t < SM_T; t += {n_wg}) {{
    const short *xt = x + (long)t * SM_D;
    const short *dyt = dy + (long)t * SM_D;
    float dg_loc = 0.0f;
    if (t > 0) {{
      const short *xp = x + (long)(t - 1) * SM_D;
      for (int d = tid; d < SM_D; d += 256) dg_loc += bf16_to_f32(dyt[d]) * bf16_to_f32(xp[d]);
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      int src = (lane ^ off) * 4;
      dg_loc += __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(int, dg_loc)));
    }}
    if (lane == 0) s_warp[warp] = dg_loc;
    if (tid == 0) {{
      float st = 0.0f;
      if (t > 0) {{
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; j++) dot += bf16_to_f32(xt[j]) * bf16_to_f32(w[j]);
        st = 1.0f / (1.0f + fast_exp2(-dot * 1.4426950408889634f));
      }}
      float g_next = 0.0f;
      if (t + 1 < SM_T) {{
        const short *xn = x + (long)(t + 1) * SM_D;
        float dotn = 0.0f;
        #pragma unroll
        for (int j = 0; j < 12; j++) dotn += bf16_to_f32(xn[j]) * bf16_to_f32(w[j]);
        g_next = lam / (1.0f + fast_exp2(-dotn * 1.4426950408889634f));
      }}
      s_sc[0] = st;
      s_sc[1] = g_next;
    }}
    {BAR}
    if (tid == 0) {{
      float dg = 0.0f;
      #pragma unroll
      for (int k = 0; k < 8; k++) dg += s_warp[k];
      float st = s_sc[0];
      acc_lam += dg * st;
      s_sc[2] = dg * lam * st * (1.0f - st);
    }}
    {BAR}
    float g_next = s_sc[1];
    float dz_t = s_sc[2];
    if (t > 0 && tid < 12) acc_w += dz_t * bf16_to_f32(xt[tid]);
    short *dxt = dx + (long)t * SM_D;
    const short *dyn = (t + 1 < SM_T) ? (dy + (long)(t + 1) * SM_D) : dyt;
    for (int d = tid; d < SM_D; d += 256) {{
      float v = bf16_to_f32(dyt[d]);
      if (t + 1 < SM_T) v += g_next * bf16_to_f32(dyn[d]);
      if (t > 0 && d < 12) v += dz_t * w_reg;
      dxt[d] = f32_to_bf16(v);
    }}
  }}
  if (tid < 12) dw_part[wg * 12 + tid] = acc_w;
  if (tid == 0) dlam_part[wg] = acc_lam;
}}
"""

def _smear_fwd_prg(out:UOp, x:UOp, w:UOp, lam:UOp, arch:str, T:int, D:int):
  return _compile_hip_uop(f"smear_fwd_{T}_{D}", _smear_fwd_code(T, D), arch, (out, x, w, lam), (T,), (256,))

def _smear_bwd_prg(dx:UOp, dwp:UOp, dlp:UOp, dy:UOp, x:UOp, w:UOp, lam:UOp, arch:str, T:int, D:int, n_wg:int = 512):
  return _compile_hip_uop(f"smear_bwdv2_{T}_{D}_{n_wg}", _smear_bwd_code(T, D, n_wg), arch, (dx, dwp, dlp, dy, x, w, lam), (n_wg,), (256,))

def fast_smear(x: Tensor, w: Tensor, lam: Tensor) -> Tensor:
  """Fused single-pass smear gate: y[0]=x[0], y[t]=x[t]+lam*sigmoid(x[t,:12]@w.T)*x[t-1]."""
  is_multi = isinstance(x.device, tuple)
  ndev = len(x.device) if is_multi else 1
  sharded_0 = is_multi and x.uop.axis == 0
  D = x.shape[-1]
  T = x.shape[-2]
  single_dev = x.device[0] if is_multi else x.device
  arch = Device[single_dev].renderer.target.arch
  x_c = x.cast(dtypes.bfloat16).contiguous()
  w_c = w.cast(dtypes.bfloat16).contiguous()
  w_sh = is_multi and w_c.uop.axis == 0
  lam_sh = is_multi and lam.uop.axis == 0
  lam_f = lam.float().reshape(ndev, 1).contiguous() if lam_sh else lam.float().reshape(1).contiguous()
  out = _sharded_empty(x.shape, x_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    x_t = Tensor(ker.src[2], device=ker.src[2].device)
    w_t = Tensor(ker.src[3], device=ker.src[3].device)
    l_t = Tensor(ker.src[4], device=ker.src[4].device)
    dx = _sharded_empty(x_t.shape, x_t, dtype=dtypes.bfloat16)
    n_wg = 2048 if (_is_cdna3(arch) and T >= 16384) else 512
    dwp = _sharded_empty((ndev, n_wg, 12) if sharded_0 else (n_wg, 12), x_t, dtype=dtypes.float32)
    dlp = _sharded_empty((ndev, n_wg) if sharded_0 else (n_wg,), x_t, dtype=dtypes.float32)
    dx, dwp, dlp = Tensor.custom_kernel(dx, dwp, dlp, dy, x_t, w_t, l_t,
      fxn=functools.partial(_smear_bwd_prg, arch=arch, T=T, D=D, n_wg=n_wg))[:3]
    dw = (dwp.sum(axis=1).reshape(w_c.shape) if w_sh else dwp.sum(axis=(0, 1) if sharded_0 else 0).reshape(w_c.shape)).cast(w_c.dtype).contiguous()
    dl = (dlp.sum(axis=1).reshape(lam_f.shape) if lam_sh else dlp.sum().reshape(lam_f.shape)).contiguous()
    return None, dx.uop, dw.uop, dl.uop

  return Tensor.custom_kernel(out, x_c, w_c, lam_f,
    fxn=functools.partial(_smear_fwd_prg, arch=arch, T=T, D=D), grad_fxn=grad_fxn)[0]


# =============================================================================
# 16. Fused QKV Split + QK-RMSNorm + RoPE (+ KeyOffset / Paired) + V-Scale/AuxAdd (-8ms/mb!)
# =============================================================================

def _qkv_prep_fwd_code(T: int, H: int, qk_dim: int, v_dim: int, paired: bool, key_offset: bool, has_aux: bool, aux_stride: int, t_tile: int = 4,
                       cdna3: bool = False, qk_fp8: bool = False) -> str:
  # Vectorized 64-bit/32-bit unified Q+K+V prep: 1 WG processes t_tile tokens for Q, K, and V with coalesced int2_t/uint loads & stores!
  # On CDNA3: /*CDNA3_NATIVE*/ wave64 with H*64 threads (2 tokens in parallel per wave64 -> 100% SIMD utilization!).
  # With qk_fp8=True (CDNA3): writes Q/K directly as E4M3FNUZ (fixed inv_s=28/20, ZERO clamp since RMS=1) + qk_sc + v_part absmax!
  assert qk_dim in (64, 128) and v_dim in (64, 128)
  if cdna3: assert t_tile % 2 == 0
  qkv_d = H * (2 * qk_dim + v_dim)
  h_out = (H // 2) if paired else H
  t_out_tot = (2 * T) if paired else T
  n_q = t_out_tot * h_out * qk_dim
  n_wg = T // t_tile
  t_out_expr = "2 * t + (h & 1)" if paired else "t"
  h_out_expr = "h >> 1" if paired else "h"
  cs_off_expr = f"(long)t * {qk_dim} + (h & 1) * {qk_dim // 2}" if paired else f"(long)t * {qk_dim // 2}"
  aux_arg = ", const short *aux_v" if has_aux else ""
  qk_inv_s = 20.0 if qk_dim == 128 else 28.0
  n_thr = (H * 64) if cdna3 else (H * 32)
  shfl_expr = "shfl_xor64_f(sq, lane64, off)" if cdna3 else "shfl_xor32_f(sq, lane, off)"
  qk_ptr_ty = "unsigned char" if qk_fp8 else "short"
  extra_out_args = "float *qk_sc, float *v_part, " if qk_fp8 else ""
  hdr = ("""/*CDNA3_NATIVE*/
typedef int int2_t __attribute__((ext_vector_type(2)));
__attribute__((device)) static inline float bf16_to_f32(short s) {
  unsigned int u = ((unsigned int)(unsigned short)s) << 16;
  return __builtin_bit_cast(float, u);
}
__attribute__((device)) static inline short f32_to_bf16(float f) {
  unsigned int u = __builtin_bit_cast(unsigned int, f);
  return (short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__attribute__((device)) static inline float shfl_xor64_f(float v, int lane64, int mask) {
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane64 ^ mask) * 4, __builtin_bit_cast(int, v)));
}
""" if cdna3 else _FA_COMMON_HEADER)
  qk_fp8_helpers = (f"""
__attribute__((device)) static inline float _cl_qkf8(float v) {{
  float s = v * {qk_inv_s:.1f}f;
  return (s > 232.0f) ? 232.0f : ((s < -232.0f) ? -232.0f : s);
}}
__attribute__((device)) static inline unsigned short pack2_qk_fp8(float a, float b) {{
  return (unsigned short)__builtin_amdgcn_cvt_pk_fp8_f32(_cl_qkf8(a), _cl_qkf8(b), 0, false);
}}
__attribute__((device)) static inline unsigned int pack4_qk_fp8(float a, float b, float c, float d) {{
  unsigned int u = __builtin_amdgcn_cvt_pk_fp8_f32(_cl_qkf8(a), _cl_qkf8(b), 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(_cl_qkf8(c), _cl_qkf8(d), u, true);
}}""" if qk_fp8 else "")

  if qk_dim == 128:
    if qk_fp8:
      ko_block = (
        """if (blk == 1 && lane >= 16) {
          if (t == 0) *((unsigned int *)(out_ptr + (long)h_out * QKP_QKD + lane * 4)) = 0u;
          if (t + 1 < QKP_T) {
            *((unsigned int *)(out_ptr + (long)((t + 1) * QKP_HOUT + h_out) * QKP_QKD + lane * 4)) = pack4_qk_fp8(u0, u1, u2, u3);
          }
          continue;
        }"""
        if key_offset else ""
      )
      qk_store = """*((unsigned int *)(out_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_QKD + lane * 4)) =
        pack4_qk_fp8(u0 * c0 - u1 * s0, u0 * s0 + u1 * c0, u2 * c1 - u3 * s1, u2 * s1 + u3 * c1);"""
    else:
      ko_block = (
        """if (blk == 1 && lane >= 16) {
          if (t == 0) *((int2_t *)(out_ptr + (long)h_out * QKP_QKD + lane * 4)) = (int2_t){0, 0};
          if (t + 1 < QKP_T) {
            int2_t pv = {(int)pack2_bf16(u0, u1), (int)pack2_bf16(u2, u3)};
            *((int2_t *)(out_ptr + (long)((t + 1) * QKP_HOUT + h_out) * QKP_QKD + lane * 4)) = pv;
          }
          continue;
        }"""
        if key_offset else ""
      )
      qk_store = """int2_t vo = {(int)pack2_bf16(u0 * c0 - u1 * s0, u0 * s0 + u1 * c0),
                    (int)pack2_bf16(u2 * c1 - u3 * s1, u2 * s1 + u3 * c1)};
      *((int2_t *)(out_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_QKD + lane * 4)) = vo;"""
    qk_body = f"""
      long src_base = (long)t * QKP_QKVD + (long)(blk * QKP_H + h) * QKP_QKD + lane * 4;
      int2_t vx = *((const int2_t *)(qkv + src_base));
      unsigned int w0 = (unsigned int)vx[0], w1 = (unsigned int)vx[1];
      float x0 = __builtin_bit_cast(float, (w0 & 0xffffu) << 16);
      float x1 = __builtin_bit_cast(float, w0 & 0xffff0000u);
      float x2 = __builtin_bit_cast(float, (w1 & 0xffffu) << 16);
      float x3 = __builtin_bit_cast(float, w1 & 0xffff0000u);
      float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += {shfl_expr};
      float inv = 1.0f / __builtin_sqrtf(sq * (1.0f / 128.0f) + 1e-6f);
      if (lane == 0) rstd_qk[(long)(blk * QKP_T + t) * QKP_H + h] = inv;
      float u0 = x0 * inv, u1 = x1 * inv, u2 = x2 * inv, u3 = x3 * inv;
      {qk_ptr_ty} *out_ptr = (blk == 0) ? q_out : k_out;
      {ko_block}
      long cs_off = {cs_off_expr} + lane * 2;
      unsigned int cw = *((const unsigned int *)(cos_t + cs_off));
      unsigned int sw = *((const unsigned int *)(sin_t + cs_off));
      float c0 = __builtin_bit_cast(float, (cw & 0xffffu) << 16), c1 = __builtin_bit_cast(float, cw & 0xffff0000u);
      float s0 = __builtin_bit_cast(float, (sw & 0xffffu) << 16), s1 = __builtin_bit_cast(float, sw & 0xffff0000u);
      {qk_store}"""
  else:
    qk_store64 = (
      """*((unsigned short *)(out_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_QKD + lane * 2)) = pack2_qk_fp8(u0 * c0 - u1 * s0, u0 * s0 + u1 * c0);"""
      if qk_fp8 else
      """unsigned int vo = pack2_bf16(u0 * c0 - u1 * s0, u0 * s0 + u1 * c0);
      *((unsigned int *)(out_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_QKD + lane * 2)) = vo;"""
    )
    qk_body = f"""
      long src_base = (long)t * QKP_QKVD + (long)(blk * QKP_H + h) * QKP_QKD + lane * 2;
      unsigned int w0 = *((const unsigned int *)(qkv + src_base));
      float x0 = __builtin_bit_cast(float, (w0 & 0xffffu) << 16);
      float x1 = __builtin_bit_cast(float, w0 & 0xffff0000u);
      float sq = x0 * x0 + x1 * x1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += {shfl_expr};
      float inv = 1.0f / __builtin_sqrtf(sq * (1.0f / 64.0f) + 1e-6f);
      if (lane == 0) rstd_qk[(long)(blk * QKP_T + t) * QKP_H + h] = inv;
      float u0 = x0 * inv, u1 = x1 * inv;
      {qk_ptr_ty} *out_ptr = (blk == 0) ? q_out : k_out;
      long cs_off = {cs_off_expr} + lane;
      float c0 = bf16_to_f32(cos_t[cs_off]);
      float s0 = bf16_to_f32(sin_t[cs_off]);
      {qk_store64}"""

  if v_dim == 128:
    aux_v_code = (
      f"""int2_t va = *((const int2_t *)(aux_v + ((long)t * QKP_H + h) * {aux_stride} + lane * 4));
      unsigned int a0 = (unsigned int)va[0], a1 = (unsigned int)va[1];
      v0 += __builtin_bit_cast(float, (a0 & 0xffffu) << 16);
      v1 += __builtin_bit_cast(float, a0 & 0xffff0000u);
      v2 += __builtin_bit_cast(float, (a1 & 0xffffu) << 16);
      v3 += __builtin_bit_cast(float, a1 & 0xffff0000u);"""
      if has_aux else ""
    )
    v_amax_code = (
      """float av0 = __builtin_fabsf(v0); if (av0 > v_mx) v_mx = av0;
    float av1 = __builtin_fabsf(v1); if (av1 > v_mx) v_mx = av1;
    float av2 = __builtin_fabsf(v2); if (av2 > v_mx) v_mx = av2;
    float av3 = __builtin_fabsf(v3); if (av3 > v_mx) v_mx = av3;"""
      if qk_fp8 else ""
    )
    v_body = f"""
    int2_t vv = *((const int2_t *)(qkv + (long)t * QKP_QKVD + (long)(2 * QKP_H * QKP_QKD + h * QKP_VD) + lane * 4));
    unsigned int vw0 = (unsigned int)vv[0], vw1 = (unsigned int)vv[1];
    float v0 = sa * __builtin_bit_cast(float, (vw0 & 0xffffu) << 16);
    float v1 = sa * __builtin_bit_cast(float, vw0 & 0xffff0000u);
    float v2 = sa * __builtin_bit_cast(float, (vw1 & 0xffffu) << 16);
    float v3 = sa * __builtin_bit_cast(float, vw1 & 0xffff0000u);
    {aux_v_code}
    {v_amax_code}
    int2_t vo = {{(int)pack2_bf16(v0, v1), (int)pack2_bf16(v2, v3)}};
    *((int2_t *)(v_out + (long)(t_out * QKP_HOUT + h_out) * QKP_VD + lane * 4)) = vo;"""
  else:
    aux_v_code = (
      f"""unsigned int a0 = *((const unsigned int *)(aux_v + ((long)t * QKP_H + h) * {aux_stride} + lane * 2));
      v0 += __builtin_bit_cast(float, (a0 & 0xffffu) << 16);
      v1 += __builtin_bit_cast(float, a0 & 0xffff0000u);"""
      if has_aux else ""
    )
    v_amax_code64 = (
      """float av0 = __builtin_fabsf(v0); if (av0 > v_mx) v_mx = av0;
    float av1 = __builtin_fabsf(v1); if (av1 > v_mx) v_mx = av1;"""
      if qk_fp8 else ""
    )
    v_body = f"""
    unsigned int vw0 = *((const unsigned int *)(qkv + (long)t * QKP_QKVD + (long)(2 * QKP_H * QKP_QKD + h * QKP_VD) + lane * 2));
    float v0 = sa * __builtin_bit_cast(float, (vw0 & 0xffffu) << 16);
    float v1 = sa * __builtin_bit_cast(float, vw0 & 0xffff0000u);
    {aux_v_code}
    {v_amax_code64}
    *((unsigned int *)(v_out + (long)(t_out * QKP_HOUT + h_out) * QKP_VD + lane * 2)) = pack2_bf16(v0, v1);"""

  if cdna3:
    tid_init = """int wg = __builtin_amdgcn_workgroup_id_x();
  int t0 = wg * QKP_TT;
  int tid = __builtin_amdgcn_workitem_id_x();
  int h = tid >> 6;
  int lane64 = tid & 63;
  int half = lane64 >> 5;
  int lane = lane64 & 31;"""
    loop_hdr = "for (int dt = 0; dt < QKP_TT; dt += 2) {\n    int t = t0 + dt + half;"
  else:
    tid_init = """int wg = __builtin_amdgcn_workgroup_id_x();
  int t0 = wg * QKP_TT;
  int tid = __builtin_amdgcn_workitem_id_x();
  int h = tid >> 5;
  int lane = tid & 31;"""
    loop_hdr = "for (int dt = 0; dt < QKP_TT; dt++) {\n    int t = t0 + dt;"

  if qk_fp8:
    qk_sc_init = f"if (wg == 0 && tid < QKP_HOUT) qk_sc[tid] = (1.0f / {qk_inv_s:.1f}f);\n  float v_mx = 0.0f;"
    if paired:
      v_part_epilogue = """  #pragma unroll
  for (int off = 32; off > 0; off >>= 1) { float o = shfl_xor64_f(v_mx, lane64, off); if (o > v_mx) v_mx = o; }
  __attribute__((shared, aligned(16))) float s_vmx[QKP_H];
  if (lane64 == 0) s_vmx[h] = v_mx;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid < QKP_HOUT) {
    float m0 = s_vmx[2 * tid], m1 = s_vmx[2 * tid + 1];
    v_part[(long)tid * QKP_NWG + wg] = (m0 > m1) ? m0 : m1;
  }"""
    else:
      v_part_epilogue = """  #pragma unroll
  for (int off = 32; off > 0; off >>= 1) { float o = shfl_xor64_f(v_mx, lane64, off); if (o > v_mx) v_mx = o; }
  if (lane64 == 0) v_part[(long)h * QKP_NWG + wg] = v_mx;"""
  else:
    qk_sc_init = ""
    v_part_epilogue = ""

  return hdr + f"""
__attribute__((device)) static inline unsigned int pack2_bf16(float a, float b) {{
  return ((unsigned int)(unsigned short)f32_to_bf16(a)) | (((unsigned int)(unsigned short)f32_to_bf16(b)) << 16);
}}{qk_fp8_helpers}
#define QKP_T {T}
#define QKP_H {H}
#define QKP_HOUT {h_out}
#define QKP_QKD {qk_dim}
#define QKP_VD {v_dim}
#define QKP_QKVD {qkv_d}
#define QKP_NQ {n_q}
#define QKP_TT {t_tile}
#define QKP_NWG {n_wg}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_qkv_prep_fwd({qk_ptr_ty} *q_out, {qk_ptr_ty} *k_out, short *v_out, float *rstd_qk, {extra_out_args}
                       const short *qkv, const short *cos_t, const short *sin_t, const float *sa0_p{aux_arg}) {{
  {tid_init}
  {qk_sc_init}
  int h_out = {h_out_expr};
  float sa = sa0_p[0];

  {loop_hdr}
    int t_out = {t_out_expr};
    #pragma unroll
    for (int blk = 0; blk < 2; blk++) {{
      {qk_body}
    }}
    {v_body}
  }}
{v_part_epilogue}
}}
"""

def _qkv_prep_bwd_code(T: int, H: int, qk_dim: int, v_dim: int, paired: bool, key_offset: bool, has_aux: bool, aux_stride: int, t_tile: int = 4, bf8_inv_s: float = 0.0, has_dv_add: bool = False, cdna3: bool = False) -> str:
  assert qk_dim in (64, 128) and v_dim in (64, 128)
  if cdna3: assert t_tile % 2 == 0
  qkv_d = H * (2 * qk_dim + v_dim)
  h_out = (H // 2) if paired else H
  t_out_tot = (2 * T) if paired else T
  n_q = t_out_tot * h_out * qk_dim
  t_out_expr = "2 * t + (h & 1)" if paired else "t"
  h_out_expr = "h >> 1" if paired else "h"
  cs_off_expr = f"(long)t * {qk_dim} + (h & 1) * {qk_dim // 2}" if paired else f"(long)t * {qk_dim // 2}"
  daux_arg = "short *d_aux, " if has_aux else ""
  dvadd_arg = ", const short *dv_add_ptr" if has_dv_add else ""
  is_bf8 = bf8_inv_s > 0.0
  dqkv_arg = "unsigned char *dqkv, float *sc_out" if is_bf8 else "short *dqkv"
  sc_init = f"if (wg == 0 && tid == 0) sc_out[0] = (1.0f / {bf8_inv_s:.1f}f);" if is_bf8 else ""
  n_thr = (H * 64) if cdna3 else (H * 32)
  shfl_dot = "shfl_xor64_f(dot, lane64, off)" if cdna3 else "shfl_xor32_f(dot, lane, off)"
  hdr = ("""/*CDNA3_NATIVE*/
typedef int int2_t __attribute__((ext_vector_type(2)));
__attribute__((device)) static inline float bf16_to_f32(short s) {
  unsigned int u = ((unsigned int)(unsigned short)s) << 16;
  return __builtin_bit_cast(float, u);
}
__attribute__((device)) static inline short f32_to_bf16(float f) {
  unsigned int u = __builtin_bit_cast(unsigned int, f);
  return (short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__attribute__((device)) static inline float shfl_xor64_f(float v, int lane64, int mask) {
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane64 ^ mask) * 4, __builtin_bit_cast(int, v)));
}
""" if cdna3 else _FA_COMMON_HEADER)
  bf8_helpers = (f"""
__attribute__((device)) static inline float _cl_bf8(float v) {{
  float s = v * {bf8_inv_s:.1f}f;
  return (s > 50000.0f) ? 50000.0f : ((s < -50000.0f) ? -50000.0f : s);
}}
__attribute__((device)) static inline unsigned short pack2_bf8(float a, float b) {{
  return (unsigned short)__builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(a), _cl_bf8(b), 0, false);
}}
__attribute__((device)) static inline unsigned int pack4_bf8(float a, float b, float c, float d) {{
  unsigned int u = __builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(a), _cl_bf8(b), 0, false);
  return __builtin_amdgcn_cvt_pk_bf8_f32(_cl_bf8(c), _cl_bf8(d), u, true);
}}""" if is_bf8 else "")

  if qk_dim == 128:
    ko_load = (
      """if (blk == 1 && lane >= 16) {
          if (t + 1 < QKP_T) {
            int2_t vd = *((const int2_t *)(in_ptr + (long)((t + 1) * QKP_HOUT + h_out) * QKP_QKD + lane * 4));
            unsigned int dw0 = (unsigned int)vd[0], dw1 = (unsigned int)vd[1];
            g0 = __builtin_bit_cast(float, (dw0 & 0xffffu) << 16);
            g1 = __builtin_bit_cast(float, dw0 & 0xffff0000u);
            g2 = __builtin_bit_cast(float, (dw1 & 0xffffu) << 16);
            g3 = __builtin_bit_cast(float, dw1 & 0xffff0000u);
          } else { g0 = 0.0f; g1 = 0.0f; g2 = 0.0f; g3 = 0.0f; }
        } else"""
      if key_offset else ""
    )
    qk_bwd_body = f"""
      long src_base = (long)t * QKP_QKVD + (long)(blk * QKP_H + h) * QKP_QKD + lane * 4;
      const short *in_ptr = (blk == 0) ? dq_in : dk_in;
      int2_t vx = *((const int2_t *)(qkv + src_base));
      unsigned int xw0 = (unsigned int)vx[0], xw1 = (unsigned int)vx[1];
      float x0 = __builtin_bit_cast(float, (xw0 & 0xffffu) << 16);
      float x1 = __builtin_bit_cast(float, xw0 & 0xffff0000u);
      float x2 = __builtin_bit_cast(float, (xw1 & 0xffffu) << 16);
      float x3 = __builtin_bit_cast(float, xw1 & 0xffff0000u);
      float g0, g1, g2, g3;
      {ko_load} {{
        int2_t vd = *((const int2_t *)(in_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_QKD + lane * 4));
        unsigned int dw0 = (unsigned int)vd[0], dw1 = (unsigned int)vd[1];
        float dy0 = __builtin_bit_cast(float, (dw0 & 0xffffu) << 16);
        float dy1 = __builtin_bit_cast(float, dw0 & 0xffff0000u);
        float dy2 = __builtin_bit_cast(float, (dw1 & 0xffffu) << 16);
        float dy3 = __builtin_bit_cast(float, dw1 & 0xffff0000u);
        long cs_off = {cs_off_expr} + lane * 2;
        unsigned int cw = *((const unsigned int *)(cos_t + cs_off));
        unsigned int sw = *((const unsigned int *)(sin_t + cs_off));
        float c0 = __builtin_bit_cast(float, (cw & 0xffffu) << 16), c1 = __builtin_bit_cast(float, cw & 0xffff0000u);
        float s0 = __builtin_bit_cast(float, (sw & 0xffffu) << 16), s1 = __builtin_bit_cast(float, sw & 0xffff0000u);
        g0 =  dy0 * c0 + dy1 * s0;
        g1 = -dy0 * s0 + dy1 * c0;
        g2 =  dy2 * c1 + dy3 * s1;
        g3 = -dy2 * s1 + dy3 * c1;
      }}
      float dot = g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += {shfl_dot};
      float inv = rstd_qk[(long)(blk * QKP_T + t) * QKP_H + h];
      float coef = dot * (inv * inv * inv) * (1.0f / 128.0f);
      {("*((unsigned int *)(dqkv + src_base)) = pack4_bf8(g0 * inv - x0 * coef, g1 * inv - x1 * coef, g2 * inv - x2 * coef, g3 * inv - x3 * coef);" if is_bf8 else "int2_t vout = {(int)pack2_bf16(g0 * inv - x0 * coef, g1 * inv - x1 * coef), (int)pack2_bf16(g2 * inv - x2 * coef, g3 * inv - x3 * coef)}; *((int2_t *)(dqkv + src_base)) = vout;")}"""
  else:
    qk_bwd_body = f"""
      long src_base = (long)t * QKP_QKVD + (long)(blk * QKP_H + h) * QKP_QKD + lane * 2;
      const short *in_ptr = (blk == 0) ? dq_in : dk_in;
      unsigned int xw0 = *((const unsigned int *)(qkv + src_base));
      float x0 = __builtin_bit_cast(float, (xw0 & 0xffffu) << 16);
      float x1 = __builtin_bit_cast(float, xw0 & 0xffff0000u);
      unsigned int dw0 = *((const unsigned int *)(in_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_QKD + lane * 2));
      float dy0 = __builtin_bit_cast(float, (dw0 & 0xffffu) << 16);
      float dy1 = __builtin_bit_cast(float, dw0 & 0xffff0000u);
      long cs_off = {cs_off_expr} + lane;
      float c0 = bf16_to_f32(cos_t[cs_off]);
      float s0 = bf16_to_f32(sin_t[cs_off]);
      float g0 =  dy0 * c0 + dy1 * s0;
      float g1 = -dy0 * s0 + dy1 * c0;
      float dot = g0 * x0 + g1 * x1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += {shfl_dot};
      float inv = rstd_qk[(long)(blk * QKP_T + t) * QKP_H + h];
      float coef = dot * (inv * inv * inv) * (1.0f / 64.0f);
      {("*((unsigned short *)(dqkv + src_base)) = pack2_bf8(g0 * inv - x0 * coef, g1 * inv - x1 * coef);" if is_bf8 else "*((unsigned int *)(dqkv + src_base)) = pack2_bf16(g0 * inv - x0 * coef, g1 * inv - x1 * coef);")}"""

  if v_dim == 128:
    dv_add_code = ("""
    int2_t vda = *((const int2_t *)(dv_add_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_VD + lane * 4));
    unsigned int aw0 = (unsigned int)vda[0], aw1 = (unsigned int)vda[1];
    d0 += __builtin_bit_cast(float, (aw0 & 0xffffu) << 16);
    d1 += __builtin_bit_cast(float, aw0 & 0xffff0000u);
    d2 += __builtin_bit_cast(float, (aw1 & 0xffffu) << 16);
    d3 += __builtin_bit_cast(float, aw1 & 0xffff0000u);""" if has_dv_add else "")
    daux_st = (
      (f"int2_t vda_o = {{(int)pack2_bf16(d0, d1), (int)pack2_bf16(d2, d3)}}; *((int2_t *)(d_aux + ((long)t * QKP_H + h) * {aux_stride} + lane * 4)) = vda_o;"
       if has_dv_add else f"*((int2_t *)(d_aux + ((long)t * QKP_H + h) * {aux_stride} + lane * 4)) = vdv;")
      if has_aux else ""
    )
    v_bwd_body = f"""
    long v_src = (long)t * QKP_QKVD + (long)(2 * QKP_H * QKP_QKD + h * QKP_VD) + lane * 4;
    int2_t vdv = *((const int2_t *)(dv_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_VD + lane * 4));
    int2_t vqv = *((const int2_t *)(qkv + v_src));
    unsigned int dw0 = (unsigned int)vdv[0], dw1 = (unsigned int)vdv[1];
    unsigned int qw0 = (unsigned int)vqv[0], qw1 = (unsigned int)vqv[1];
    float d0 = __builtin_bit_cast(float, (dw0 & 0xffffu) << 16);
    float d1 = __builtin_bit_cast(float, dw0 & 0xffff0000u);
    float d2 = __builtin_bit_cast(float, (dw1 & 0xffffu) << 16);
    float d3 = __builtin_bit_cast(float, dw1 & 0xffff0000u);{dv_add_code}
    {daux_st}
    dsa_loc += d0 * __builtin_bit_cast(float, (qw0 & 0xffffu) << 16)
             + d1 * __builtin_bit_cast(float, qw0 & 0xffff0000u)
             + d2 * __builtin_bit_cast(float, (qw1 & 0xffffu) << 16)
             + d3 * __builtin_bit_cast(float, qw1 & 0xffff0000u);
    {("*((unsigned int *)(dqkv + v_src)) = pack4_bf8(sa * d0, sa * d1, sa * d2, sa * d3);" if is_bf8 else "int2_t vo = {(int)pack2_bf16(sa * d0, sa * d1), (int)pack2_bf16(sa * d2, sa * d3)}; *((int2_t *)(dqkv + v_src)) = vo;")}"""
  else:
    dv_add_code64 = ("""
    unsigned int aw0 = *((const unsigned int *)(dv_add_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_VD + lane * 2));
    d0 += __builtin_bit_cast(float, (aw0 & 0xffffu) << 16);
    d1 += __builtin_bit_cast(float, aw0 & 0xffff0000u);""" if has_dv_add else "")
    daux_st = (
      (f"*((unsigned int *)(d_aux + ((long)t * QKP_H + h) * {aux_stride} + lane * 2)) = pack2_bf16(d0, d1);"
       if has_dv_add else f"*((unsigned int *)(d_aux + ((long)t * QKP_H + h) * {aux_stride} + lane * 2)) = dw0;")
      if has_aux else ""
    )
    daux_z = (
      f"*((unsigned int *)(d_aux + ((long)t * QKP_H + h) * {aux_stride} + 64 + lane * 2)) = 0u;"
      if (has_aux and aux_stride > 64) else ""
    )
    v_bwd_body = f"""
    long v_src = (long)t * QKP_QKVD + (long)(2 * QKP_H * QKP_QKD + h * QKP_VD) + lane * 2;
    unsigned int dw0 = *((const unsigned int *)(dv_ptr + (long)(t_out * QKP_HOUT + h_out) * QKP_VD + lane * 2));
    unsigned int qw0 = *((const unsigned int *)(qkv + v_src));
    float d0 = __builtin_bit_cast(float, (dw0 & 0xffffu) << 16);
    float d1 = __builtin_bit_cast(float, dw0 & 0xffff0000u);{dv_add_code64}
    {daux_st}
    {daux_z}
    dsa_loc += d0 * __builtin_bit_cast(float, (qw0 & 0xffffu) << 16)
             + d1 * __builtin_bit_cast(float, qw0 & 0xffff0000u);
    {("*((unsigned short *)(dqkv + v_src)) = pack2_bf8(sa * d0, sa * d1);" if is_bf8 else "*((unsigned int *)(dqkv + v_src)) = pack2_bf16(sa * d0, sa * d1);")}"""

  if cdna3:
    bwd_tid_init = """int h = tid >> 6;
  int lane64 = tid & 63;
  int half = lane64 >> 5;
  int lane = lane64 & 31;"""
    bwd_loop_hdr = "for (int dt = 0; dt < QKP_TT; dt += 2) {\n    int t = t0 + dt + half;"
    dsa_red = """  #pragma unroll
  for (int off = 32; off > 0; off >>= 1) dsa_loc += shfl_xor64_f(dsa_loc, lane64, off);
  __attribute__((shared, aligned(16))) float s_w[QKP_H];
  if (lane64 == 0) s_w[h] = dsa_loc;"""
  else:
    bwd_tid_init = """int h = tid >> 5;
  int lane = tid & 31;"""
    bwd_loop_hdr = "for (int dt = 0; dt < QKP_TT; dt++) {\n    int t = t0 + dt;"
    dsa_red = """  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dsa_loc += shfl_xor32_f(dsa_loc, lane, off);
  __attribute__((shared, aligned(16))) float s_w[QKP_H];
  if (lane == 0) s_w[h] = dsa_loc;"""

  return hdr + f"""
__attribute__((device)) static inline unsigned int pack2_bf16(float a, float b) {{
  return ((unsigned int)(unsigned short)f32_to_bf16(a)) | (((unsigned int)(unsigned short)f32_to_bf16(b)) << 16);
}}{bf8_helpers}
#define QKP_T {T}
#define QKP_H {H}
#define QKP_HOUT {h_out}
#define QKP_QKD {qk_dim}
#define QKP_VD {v_dim}
#define QKP_QKVD {qkv_d}
#define QKP_NQ {n_q}
#define QKP_TT {t_tile}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_qkv_prep_bwd({dqkv_arg}, float *dsa_wg, {daux_arg}
                       const short *dq_in, const short *dk_in, const short *dv_ptr, const short *qkv, const float *rstd_qk,
                       const short *cos_t, const short *sin_t, const float *sa0_p{dvadd_arg}) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int t0 = wg * QKP_TT;
  int tid = __builtin_amdgcn_workitem_id_x();
  {sc_init}
  {bwd_tid_init}
  int h_out = {h_out_expr};
  float sa = sa0_p[0];
  float dsa_loc = 0.0f;

  {bwd_loop_hdr}
    int t_out = {t_out_expr};
    #pragma unroll
    for (int blk = 0; blk < 2; blk++) {{
      {qk_bwd_body}
    }}
    {v_bwd_body}
  }}
{dsa_red}
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  if (tid == 0) {{
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < QKP_H; k++) s += s_w[k];
    dsa_wg[wg] = s;
  }}
}}
"""

def _qkv_prep_fwd_prg(*uops:UOp, arch:str, T:int, H:int, qkd:int, vd:int, paired:bool, ko_flag:bool, tt:int, cdna3:bool = False, qk_fp8:bool = False):
  tag = f"qkvp3_f_{int(cdna3)}_{int(qk_fp8)}_{T}_{H}_{qkd}_{vd}_{int(paired)}_{int(ko_flag)}_0_{tt}"
  return _compile_hip_uop(tag, _qkv_prep_fwd_code(T, H, qkd, vd, paired, ko_flag, False, vd, tt, cdna3=cdna3, qk_fp8=qk_fp8), arch,
                          uops, (T // tt,), (H * 64 if cdna3 else H * 32,))

def _qkv_prep_fwd_aux_prg(*uops:UOp, arch:str, T:int, H:int, qkd:int, vd:int, paired:bool, ko_flag:bool, aux_st:int, tt:int, cdna3:bool = False, qk_fp8:bool = False):
  tag = f"qkvp3_f_{int(cdna3)}_{int(qk_fp8)}_{T}_{H}_{qkd}_{vd}_{int(paired)}_{int(ko_flag)}_1_{aux_st}_{tt}"
  return _compile_hip_uop(tag, _qkv_prep_fwd_code(T, H, qkd, vd, paired, ko_flag, True, aux_st, tt, cdna3=cdna3, qk_fp8=qk_fp8), arch,
                          uops, (T // tt,), (H * 64 if cdna3 else H * 32,))

def _qkv_prep_bwd_prg(*uops:UOp, arch:str, T:int, H:int, qkd:int, vd:int, paired:bool, ko_flag:bool, tt:int, has_dv_add:bool = False, cdna3:bool = False):
  tag = f"qkvp3_b_{int(cdna3)}_{T}_{H}_{qkd}_{vd}_{int(paired)}_{int(ko_flag)}_0_{tt}_{int(has_dv_add)}"
  return _compile_hip_uop(tag, _qkv_prep_bwd_code(T, H, qkd, vd, paired, ko_flag, False, vd, tt, has_dv_add=has_dv_add, cdna3=cdna3), arch,
                          uops, (T // tt,), (H * 64 if cdna3 else H * 32,))

def _qkv_prep_bwd_aux_prg(*uops:UOp, arch:str, T:int, H:int, qkd:int, vd:int, paired:bool, ko_flag:bool, aux_st:int, tt:int, has_dv_add:bool = False, cdna3:bool = False):
  tag = f"qkvp3_b_{int(cdna3)}_{T}_{H}_{qkd}_{vd}_{int(paired)}_{int(ko_flag)}_1_{aux_st}_{tt}_{int(has_dv_add)}"
  return _compile_hip_uop(tag, _qkv_prep_bwd_code(T, H, qkd, vd, paired, ko_flag, True, aux_st, tt, has_dv_add=has_dv_add, cdna3=cdna3), arch,
                          uops, (T // tt,), (H * 64 if cdna3 else H * 32,))

def _qkv_prep_bwd_bf8_prg(*uops:UOp, arch:str, T:int, H:int, qkd:int, vd:int, paired:bool, ko_flag:bool, tt:int, inv_s:float, has_dv_add:bool = False, cdna3:bool = False):
  tag = f"qkvp3_b8_{int(cdna3)}_{int(inv_s)}_{T}_{H}_{qkd}_{vd}_{int(paired)}_{int(ko_flag)}_0_{tt}_{int(has_dv_add)}"
  return _compile_hip_uop(tag, _qkv_prep_bwd_code(T, H, qkd, vd, paired, ko_flag, False, vd, tt, bf8_inv_s=inv_s, has_dv_add=has_dv_add, cdna3=cdna3), arch,
                          uops, (T // tt,), (H * 64 if cdna3 else H * 32,))

def _qkv_prep_bwd_bf8_aux_prg(*uops:UOp, arch:str, T:int, H:int, qkd:int, vd:int, paired:bool, ko_flag:bool, aux_st:int, tt:int, inv_s:float, has_dv_add:bool = False, cdna3:bool = False):
  tag = f"qkvp3_b8_{int(cdna3)}_{int(inv_s)}_{T}_{H}_{qkd}_{vd}_{int(paired)}_{int(ko_flag)}_1_{aux_st}_{tt}_{int(has_dv_add)}"
  return _compile_hip_uop(tag, _qkv_prep_bwd_code(T, H, qkd, vd, paired, ko_flag, True, aux_st, tt, bf8_inv_s=inv_s, has_dv_add=has_dv_add, cdna3=cdna3), arch,
                          uops, (T // tt,), (H * 64 if cdna3 else H * 32,))

def fast_qkv_prep(qkv: Tensor, cos: Tensor, sin: Tensor, sa0: Tensor, H: int, qk_dim: int, v_dim: int,
                  paired: bool = False, key_offset: bool = False,
                  aux_v: Tensor | None = None,
                  dqkv_bf8_box: list[tuple[Tensor, Tensor]] | None = None,
                  dv_add_buf: Tensor | None = None,
                  qk_fp8: bool = False,
                  qk_meta_out: list[tuple[Tensor, Tensor, int]] | None = None,
                  dqk_box: list[tuple[Tensor, Tensor]] | None = None) -> tuple[Tensor, Tensor, Tensor]:
  """Zero-copy 3-output vectorized fused QKV split + QK-RMSNorm + RoPE (+ key_offset / paired interleave) + V-scale/aux_v!"""
  is_multi = isinstance(qkv.device, tuple)
  ndev = len(qkv.device) if is_multi else 1
  B = qkv.shape[0]
  T = qkv.shape[1]
  B_local = B // ndev if (is_multi and qkv.uop.axis == 0) else B
  single_dev = qkv.device[0] if is_multi else qkv.device
  arch = Device[single_dev].renderer.target.arch
  use_c3 = _is_cdna3(arch) and (T % 16 == 0)
  use_qk_fp8 = qk_fp8 and use_c3 and B_local == 1 and (qk_meta_out is not None) and (dqk_box is not None)
  tt = 32 if (use_c3 and T >= 32768 and T % 32 == 0) else (16 if use_c3 else (4 if (T % 4 == 0) else 1))
  n_wg = T // tt
  qkv_c = qkv.cast(dtypes.bfloat16).contiguous()
  cos_c = cos.cast(dtypes.bfloat16).contiguous()
  sin_c = sin.cast(dtypes.bfloat16).contiguous()
  sa_sh = is_multi and sa0.uop.axis == 0
  sa_f = sa0.float().reshape(ndev, 1).contiguous() if sa_sh else sa0.float().reshape(1).contiguous()
  T_out = 2 * T if paired else T
  H_out = H // 2 if paired else H
  qk_dt = dtypes.uint8 if use_qk_fp8 else dtypes.bfloat16
  q_out = _sharded_empty((B, T_out, H_out, qk_dim), qkv_c, dtype=qk_dt)
  k_out = _sharded_empty((B, T_out, H_out, qk_dim), qkv_c, dtype=qk_dt)
  v_out = _sharded_empty((B, T_out, H_out, v_dim), qkv_c, dtype=dtypes.bfloat16)
  rstd = _sharded_empty((B, 2, T, H), qkv_c, dtype=dtypes.float32)
  extra_outs: tuple[Tensor, ...] = ()
  n_out_slots = 4
  if use_qk_fp8:
    qk_sc = _sharded_empty((B, H_out), qkv_c, dtype=dtypes.float32)
    v_part = _sharded_empty((B, H_out * n_wg), qkv_c, dtype=dtypes.float32)
    extra_outs = (qk_sc, v_part)
    n_out_slots = 6

  def _run_bwd(dq: Tensor, dk: Tensor, dv: Tensor, call: UOp, aux_c: Tensor | None, aux_st: int):
    rs_t = call.src[4].after(call)
    qkv_t = Tensor(call.src[n_out_slots + 1], device=call.src[n_out_slots + 1].device)
    c_t = Tensor(call.src[n_out_slots + 2], device=call.src[n_out_slots + 2].device)
    s_t = Tensor(call.src[n_out_slots + 3], device=call.src[n_out_slots + 3].device)
    sa_t = Tensor(call.src[n_out_slots + 4], device=call.src[n_out_slots + 4].device)
    dsa_wg = _sharded_empty((B, n_wg), qkv_t, dtype=dtypes.float32)
    _dva = (dv_add_buf,) if (dv_add_buf is not None and v_dim in (64, 128)) else ()
    prefix_none = (None,) * n_out_slots
    if aux_c is None:
      if dqkv_bf8_box is not None:
        inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
        dqkv_u8 = _sharded_empty(qkv_t.shape, qkv_t, dtype=dtypes.uint8)
        sc_sh = is_multi and qkv_t.uop.axis == 0
        dqkv_sc = _sharded_empty((ndev, 1), qkv_t, dtype=dtypes.float32) if sc_sh else Tensor.empty(1, dtype=dtypes.float32, device=qkv_t.device)
        dqkv_u8, dqkv_sc, dsa_wg = Tensor.custom_kernel(dqkv_u8, dqkv_sc, dsa_wg, dq, dk, dv, qkv_t, Tensor(rs_t, device=rs_t.device), c_t, s_t, sa_t, *_dva,
          fxn=functools.partial(_qkv_prep_bwd_bf8_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, tt=tt, inv_s=inv_s, has_dv_add=bool(_dva), cdna3=use_c3))[:3]
        dqkv_bf8_box.append((dqkv_u8, dqkv_sc))
        dummy = Tensor.zeros(qkv_t.shape, dtype=dtypes.bfloat16).shard(qkv_t.device, axis=0) if sc_sh else Tensor.zeros(qkv_t.shape, dtype=dtypes.bfloat16, device=qkv_t.device)
        dsa = _fast_sum1_f32(dsa_wg, sa_f.shape, sa_sh, arch)
        return (*prefix_none, dummy.uop, None, None, dsa.uop)
      dqkv = _sharded_empty(qkv_t.shape, qkv_t, dtype=dtypes.bfloat16)
      dqkv, dsa_wg = Tensor.custom_kernel(dqkv, dsa_wg, dq, dk, dv, qkv_t, Tensor(rs_t, device=rs_t.device), c_t, s_t, sa_t, *_dva,
        fxn=functools.partial(_qkv_prep_bwd_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, tt=tt, has_dv_add=bool(_dva), cdna3=use_c3))[:2]
      dsa = _fast_sum1_f32(dsa_wg, sa_f.shape, sa_sh, arch)
      return (*prefix_none, dqkv.uop, None, None, dsa.uop)
    daux = _sharded_empty(aux_c.shape, aux_c, dtype=dtypes.bfloat16)
    if dqkv_bf8_box is not None:
      inv_s = float(os.environ.get("FP8_FIXED_DY_INV", "4194304"))
      dqkv_u8 = _sharded_empty(qkv_t.shape, qkv_t, dtype=dtypes.uint8)
      sc_sh = is_multi and qkv_t.uop.axis == 0
      dqkv_sc = _sharded_empty((ndev, 1), qkv_t, dtype=dtypes.float32) if sc_sh else Tensor.empty(1, dtype=dtypes.float32, device=qkv_t.device)
      dqkv_u8, dqkv_sc, dsa_wg, daux = Tensor.custom_kernel(dqkv_u8, dqkv_sc, dsa_wg, daux, dq, dk, dv, qkv_t, Tensor(rs_t, device=rs_t.device), c_t, s_t, sa_t, *_dva,
        fxn=functools.partial(_qkv_prep_bwd_bf8_aux_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, aux_st=aux_st, tt=tt, inv_s=inv_s, has_dv_add=bool(_dva), cdna3=use_c3))[:4]
      dqkv_bf8_box.append((dqkv_u8, dqkv_sc))
      dummy = Tensor.zeros(qkv_t.shape, dtype=dtypes.bfloat16).shard(qkv_t.device, axis=0) if sc_sh else Tensor.zeros(qkv_t.shape, dtype=dtypes.bfloat16, device=qkv_t.device)
      dsa = _fast_sum1_f32(dsa_wg, sa_f.shape, sa_sh, arch)
      return (*prefix_none, dummy.uop, None, None, dsa.uop, daux.uop)
    dqkv = _sharded_empty(qkv_t.shape, qkv_t, dtype=dtypes.bfloat16)
    dqkv, dsa_wg, daux = Tensor.custom_kernel(dqkv, dsa_wg, daux, dq, dk, dv, qkv_t, Tensor(rs_t, device=rs_t.device), c_t, s_t, sa_t, *_dva,
      fxn=functools.partial(_qkv_prep_bwd_aux_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, aux_st=aux_st, tt=tt, has_dv_add=bool(_dva), cdna3=use_c3))[:3]
    dsa = _fast_sum1_f32(dsa_wg, sa_f.shape, sa_sh, arch)
    return (*prefix_none, dqkv.uop, None, None, dsa.uop, daux.uop)

  if aux_v is None:
    if use_qk_fp8:
      def grad_fxn0_fp8(dv_u: UOp, call: UOp):
        assert dqk_box is not None
        dq, dk = dqk_box.pop()
        dv = Tensor(dv_u, device=dv_u.device).cast(dtypes.bfloat16).contiguous()
        return _run_bwd(dq, dk, dv, call, None, v_dim)
      outs = Tensor.custom_kernel(q_out, k_out, v_out, rstd, *extra_outs, qkv_c, cos_c, sin_c, sa_f,
        fxn=functools.partial(_qkv_prep_fwd_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, tt=tt, cdna3=use_c3, qk_fp8=True),
        grad_fxn=grad_fxn0_fp8)
      assert qk_meta_out is not None
      qk_meta_out.append((outs[4], outs[5], n_wg))
      q, k, v = outs[0], outs[1], outs[2]
    else:
      def grad_fxn0(dq_u: UOp, dk_u: UOp, dv_u: UOp, call: UOp):
        dq = Tensor(dq_u, device=dq_u.device).cast(dtypes.bfloat16).contiguous()
        dk = Tensor(dk_u, device=dk_u.device).cast(dtypes.bfloat16).contiguous()
        dv = Tensor(dv_u, device=dv_u.device).cast(dtypes.bfloat16).contiguous()
        return _run_bwd(dq, dk, dv, call, None, v_dim)
      q, k, v = Tensor.custom_kernel(q_out, k_out, v_out, rstd, qkv_c, cos_c, sin_c, sa_f,
        fxn=functools.partial(_qkv_prep_fwd_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, tt=tt, cdna3=use_c3, qk_fp8=False),
        grad_fxn=grad_fxn0)[:3]
  else:
    aux_c = aux_v.cast(dtypes.bfloat16).contiguous()
    aux_st = aux_c.shape[-1]
    if use_qk_fp8:
      def grad_fxn1_fp8(dv_u: UOp, call: UOp):
        assert dqk_box is not None
        dq, dk = dqk_box.pop()
        dv = Tensor(dv_u, device=dv_u.device).cast(dtypes.bfloat16).contiguous()
        return _run_bwd(dq, dk, dv, call, aux_c, aux_st)
      outs = Tensor.custom_kernel(q_out, k_out, v_out, rstd, *extra_outs, qkv_c, cos_c, sin_c, sa_f, aux_c,
        fxn=functools.partial(_qkv_prep_fwd_aux_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, aux_st=aux_st, tt=tt, cdna3=use_c3, qk_fp8=True),
        grad_fxn=grad_fxn1_fp8)
      assert qk_meta_out is not None
      qk_meta_out.append((outs[4], outs[5], n_wg))
      q, k, v = outs[0], outs[1], outs[2]
    else:
      def grad_fxn1(dq_u: UOp, dk_u: UOp, dv_u: UOp, call: UOp):
        dq = Tensor(dq_u, device=dq_u.device).cast(dtypes.bfloat16).contiguous()
        dk = Tensor(dk_u, device=dk_u.device).cast(dtypes.bfloat16).contiguous()
        dv = Tensor(dv_u, device=dv_u.device).cast(dtypes.bfloat16).contiguous()
        return _run_bwd(dq, dk, dv, call, aux_c, aux_st)
      q, k, v = Tensor.custom_kernel(q_out, k_out, v_out, rstd, qkv_c, cos_c, sin_c, sa_f, aux_c,
        fxn=functools.partial(_qkv_prep_fwd_aux_prg, arch=arch, T=T, H=H, qkd=qk_dim, vd=v_dim, paired=paired, ko_flag=key_offset, aux_st=aux_st, tt=tt, cdna3=use_c3, qk_fp8=False),
        grad_fxn=grad_fxn1)[:3]

  return q, k, v


# =============================================================================
# 17. Fused Value-Embedding Gate: aux_v = 2*sigmoid([attn_in[:6], ve[:6]] @ W.T) * ve
# =============================================================================

def _ve_gate_fwd_code(T: int, H: int, D: int) -> str:
  assert (D // H) == 128 and T % 2 == 0 and H % 2 == 0
  n_thr = H * 32  # 2 tokens/WG x H heads x 16 threads/head (1 int4_t = 8 bf16/thread!)
  return _FA_COMMON_HEADER + f"""
#define VG_T {T}
#define VG_H {H}
#define VG_D {D}
#define VG_D8 {D // 8}
#define VG_H16 {H * 16}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_ve_gate_fwd(short *out, const short *a6, const short *ve, const short *w) {{
  int tid = __builtin_amdgcn_workitem_id_x();
  int lt = tid / VG_H16;
  int rem = tid - lt * VG_H16;
  int h = rem >> 4;
  int sub = rem & 15;
  int t = __builtin_amdgcn_workgroup_id_x() * 2 + lt;
  const short *ap = a6 + (long)t * 6;
  const short *vp = ve + (long)t * VG_D;
  const short *wp = w + h * 12;
  float dot = 0.0f;
  #pragma unroll
  for (int j = 0; j < 6; j++) dot += bf16_to_f32(ap[j]) * bf16_to_f32(wp[j]) + bf16_to_f32(vp[j]) * bf16_to_f32(wp[6 + j]);
  float g = 2.0f * __builtin_amdgcn_rcpf(1.0f + fast_exp2(-dot * 1.4426950408889634f));
  int4_t vv = ((const int4_t *)vp)[h * 16 + sub];
  const short *sv = (const short *)&vv;
  int4_t vo; short *so = (short *)&vo;
  #pragma unroll
  for (int i = 0; i < 8; i++) so[i] = f32_to_bf16(g * bf16_to_f32(sv[i]));
  ((int4_t *)(out + (long)t * VG_D))[h * 16 + sub] = vo;
}}
"""

def _ve_gate_bwd_code(T: int, H: int, D: int, n_wg: int = 512, acc_dve: int = 0) -> str:
  # Vectorized 128-bit int4_t: 16 threads/head (1 int4_t = 8 bf16/thread), 1 token/iter, 4 ds_bpermutes, 192 threads/WG (2 tokens/iter!)
  assert (D // H) == 128 and T % 2 == 0 and H % 2 == 0
  n_thr = H * 32
  BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
  dve_acc_expr = (
    """int4_t vprev = ((const int4_t *)dvep)[h * 16 + sub];
    const short *sp = (const short *)&vprev;
    #pragma unroll
    for (int i = 0; i < 8; i++) sdv[i] = f32_to_bf16(bf16_to_f32(sp[i]) + vg[i]);"""
    if acc_dve else
    """#pragma unroll
    for (int i = 0; i < 8; i++) sdv[i] = f32_to_bf16(vg[i]);"""
  )
  return _FA_COMMON_HEADER + f"""
#define VG_T {T}
#define VG_H {H}
#define VG_D {D}
#define VG_H16 {H * 16}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void fast_ve_gate_bwd(short *da6, short *dve, float *dw_part,
                      const short *dy, const short *a6, const short *ve, const short *w) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lt = tid / VG_H16;
  int rem = tid - lt * VG_H16;
  int h = rem >> 4;
  int sub = rem & 15;
  int lane = tid & 31;
  const short *wp = w + h * 12;
  float w_loc[12];
  #pragma unroll
  for (int j = 0; j < 12; j++) w_loc[j] = bf16_to_f32(wp[j]);
  float acc_w = 0.0f;
  __attribute__((shared, aligned(16))) float s_dz[2][VG_H];
  __attribute__((shared, aligned(16))) float s_dw[VG_H][12];

  for (int t = wg * 2 + lt; t < VG_T; t += {n_wg * 2}) {{
    const short *ap = a6 + (long)t * 6;
    const short *vp = ve + (long)t * VG_D;
    const short *dyp = dy + (long)t * VG_D;
    float dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 6; j++) dot += bf16_to_f32(ap[j]) * w_loc[j] + bf16_to_f32(vp[j]) * w_loc[6 + j];
    float s = __builtin_amdgcn_rcpf(1.0f + fast_exp2(-dot * 1.4426950408889634f));
    float g = 2.0f * s;
    int4_t vv = ((const int4_t *)vp)[h * 16 + sub];
    int4_t vdy = ((const int4_t *)dyp)[h * 16 + sub];
    const short *sv = (const short *)&vv;
    const short *sdy = (const short *)&vdy;
    float dyf[8];
    float dg_loc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {{
      float fdy = bf16_to_f32(sdy[i]);
      dyf[i] = fdy;
      dg_loc += fdy * bf16_to_f32(sv[i]);
    }}
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) dg_loc += shfl_xor32_f(dg_loc, lane, off);
    float dz = dg_loc * 2.0f * s * (1.0f - s);
    if (sub == 0) s_dz[lt][h] = dz;
    if (sub < 6) acc_w += dz * bf16_to_f32(ap[sub]);
    else if (sub < 12) acc_w += dz * bf16_to_f32(vp[sub - 6]);
    {BAR}

    float vg[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) vg[i] = g * dyf[i];
    if (h == 0 && sub == 0) {{
      #pragma unroll
      for (int d = 0; d < 6; d++) {{
        float extra = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < VG_H; hh++) extra += s_dz[lt][hh] * bf16_to_f32(w[hh * 12 + 6 + d]);
        vg[d] += extra;
      }}
    }}
    short *dvep = dve + (long)t * VG_D;
    int4_t vdv; short *sdv = (short *)&vdv;
    {dve_acc_expr}
    ((int4_t *)dvep)[h * 16 + sub] = vdv;

    if (h == 0 && sub < 6) {{
      float da_v = 0.0f;
      #pragma unroll
      for (int hh = 0; hh < VG_H; hh++) da_v += s_dz[lt][hh] * bf16_to_f32(w[hh * 12 + sub]);
      da6[(long)t * 6 + sub] = f32_to_bf16(da_v);
    }}
    {BAR}
  }}
  if (lt == 1 && sub < 12) s_dw[h][sub] = acc_w;
  {BAR}
  if (lt == 0 && sub < 12) dw_part[(wg * VG_H + h) * 12 + sub] = acc_w + s_dw[h][sub];
}}
"""

def _ve_gate_fwd_prg(out:UOp, a6:UOp, ve:UOp, w:UOp, arch:str, T:int, H:int, D:int):
  return _compile_hip_uop(f"veg_fv4_{T}_{H}_{D}", _ve_gate_fwd_code(T, H, D), arch, (out, a6, ve, w), (T // 2,), (H * 32,))

def _ve_gate_bwd_prg(da6:UOp, dve:UOp, dwp:UOp, dy:UOp, a6:UOp, ve:UOp, w:UOp, arch:str, T:int, H:int, D:int, n_wg:int = 512, acc_dve:int = 0):
  return _compile_hip_uop(f"veg_bv4_{T}_{H}_{D}_{n_wg}_{acc_dve}", _ve_gate_bwd_code(T, H, D, n_wg, acc_dve), arch,
                          (da6, dve, dwp, dy, a6, ve, w), (n_wg,), (H * 32,))

def fast_ve_gate(attn_in_6: Tensor, ve: Tensor, w_gate: Tensor, H: int, dve_acc: Tensor | None = None,
                 da6_box: list[Tensor] | None = None) -> Tensor:
  """Single-pass fused VE gate: out = (2*sigmoid([attn_in_6, ve[...,:6]] @ w_gate.T))[..., None] * ve.reshape(...,H,HD)."""
  is_multi = isinstance(ve.device, tuple)
  ndev = len(ve.device) if is_multi else 1
  sharded_0 = is_multi and ve.uop.axis == 0
  B, T, D = ve.shape[0], ve.shape[1], ve.shape[2]
  single_dev = ve.device[0] if is_multi else ve.device
  arch = Device[single_dev].renderer.target.arch
  a6_c = attn_in_6.cast(dtypes.bfloat16).contiguous()
  ve_c = ve.cast(dtypes.bfloat16).contiguous()
  w_c = w_gate.cast(dtypes.bfloat16).contiguous()
  w_sh = is_multi and w_c.uop.axis == 0
  out = _sharded_empty((B, T, H, D // H), ve_c, dtype=dtypes.bfloat16)

  def grad_fxn(dou: UOp, ker: UOp):
    dy = Tensor(dou, device=dou.device).cast(dtypes.bfloat16).contiguous()
    a6_t = Tensor(ker.src[2], device=ker.src[2].device)
    ve_t = Tensor(ker.src[3], device=ker.src[3].device)
    w_t = Tensor(ker.src[4], device=ker.src[4].device)
    da6 = _sharded_empty(a6_t.shape, a6_t, dtype=dtypes.bfloat16)
    dve_dst = dve_acc if dve_acc is not None else _sharded_empty(ve_t.shape, ve_t, dtype=dtypes.bfloat16)
    n_wg = 2048 if (_is_cdna3(arch) and T >= 16384) else 512
    dwp = _sharded_empty((ndev, n_wg, H, 12) if sharded_0 else (n_wg, H, 12), ve_t, dtype=dtypes.float32)
    da6, dve, dwp = Tensor.custom_kernel(da6, dve_dst, dwp, dy, a6_t, ve_t, w_t,
      fxn=functools.partial(_ve_gate_bwd_prg, arch=arch, T=T, H=H, D=D, n_wg=n_wg, acc_dve=(1 if dve_acc is not None else 0)))[:3]
    dw = (dwp.sum(axis=1).reshape(w_c.shape) if w_sh else dwp.sum(axis=(0, 1) if sharded_0 else 0).reshape(w_c.shape)).cast(w_c.dtype).contiguous()
    if da6_box is not None:
      da6_box.append(da6)
      return None, None, dve.uop, dw.uop
    return None, da6.uop, dve.uop, dw.uop

  return Tensor.custom_kernel(out, a6_c, ve_c, w_c,
    fxn=functools.partial(_ve_gate_fwd_prg, arch=arch, T=T, H=H, D=D), grad_fxn=grad_fxn)[0]


def fast_bias_scale(x: Tensor, b: Tensor, scale: Tensor | float, c_out: int) -> Tensor:
  """Pure-tinygrad slice[..., :c_out] + bias add + scalar scale."""
  B = x.shape[0]
  is_multi = isinstance(x.device, tuple)
  b_r = b.float().reshape(B, 1, c_out) if (is_multi and b.uop.axis == 0) else b.float().reshape(1, 1, c_out)
  if isinstance(scale, Tensor):
    s_r: Tensor | float = scale.float().reshape(B, 1, 1) if (is_multi and scale.uop.axis == 0) else scale.float().reshape(1, 1, 1)
  else:
    s_r = float(scale)
  return ((x[..., :c_out].float() + b_r) * s_r).cast(dtypes.bfloat16).contiguous()

# =============================================================================
# Direct-XGMI P2P Collectives for CDNA3 (MI300X, 873 GB/s vs 180 GB/s SDMA!)
# =============================================================================
def _ensure_xgmi_mapped(buf, dst_dev: str) -> int:
  return int(buf.get_buf(dst_dev))

def _xgmi_sum_bf8_code(n_vec4: int, vas: tuple[int, ...], inv_s: float, to_bf16: bool, n_syncs: int) -> str:
  sc = 1.0 / inv_s
  if to_bf16:
    out_ty = "short"
    store = ("int2_t vo; short *so = (short *)&vo; "
             "so[0] = f32_to_bf16(a0 * sc); so[1] = f32_to_bf16(a1 * sc); "
             "so[2] = f32_to_bf16(a2 * sc); so[3] = f32_to_bf16(a3 * sc); "
             "((int2_t *)out)[idx] = vo;")
  else:
    out_ty = "float"
    store = "((float4_t *)out)[idx] = (float4_t){a0 * sc, a1 * sc, a2 * sc, a3 * sc};"
  s_args = "".join(f", const unsigned char *_s{i}" for i in range(n_syncs))
  loads = "\n  ".join(
    f"{{ unsigned int w = ((const unsigned int *)0x{va:x}ULL)[idx]; "
    f"a0 += __builtin_amdgcn_cvt_f32_bf8(w, 0); a1 += __builtin_amdgcn_cvt_f32_bf8(w, 1); "
    f"a2 += __builtin_amdgcn_cvt_f32_bf8(w, 2); a3 += __builtin_amdgcn_cvt_f32_bf8(w, 3); }}"
    for va in vas
  )
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define XG_NV4 {n_vec4}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void xgmi_sum_bf8({out_ty} *out{s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= XG_NV4) return;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  {loads}
  const float sc = {sc:.12e}f;
  {store}
}}
"""

def _xgmi_sum_bf8_prg(out:UOp, *syncs, arch:str, n_vec4:int, vas:tuple[int, ...], inv_s:float, to_bf16:bool):
  h = hash(vas) & 0xffffffff
  return _compile_hip_uop(f"xgmi_s{len(vas)}_bf8_{int(to_bf16)}_{int(inv_s)}_{n_vec4}_{h:x}",
                          _xgmi_sum_bf8_code(n_vec4, vas, inv_s, to_bf16, len(syncs)), arch,
                          (out, *syncs), ((n_vec4 + 255) // 256,), (256,))

def xgmi_sum_bf8_peers(peer_tensors: list[Tensor], owner: int, gpus: tuple[str, ...],
                       byte_offset: int = 0, n_elems: int | None = None,
                       inv_s: float = 4096.0, to_bf16: bool = False,
                       syncs_override: list[Tensor] | None = None,
                       out_buf: Tensor | None = None) -> Tensor:
  """Zero-graph-break Direct-XGMI 8-peer E5M2 ReduceScatter+sum in ring-shifted order."""
  W = len(peer_tensors)
  dst_dev = gpus[owner]
  arch = Device[dst_dev].renderer.target.arch
  n = peer_tensors[owner].numel() if n_elems is None else n_elems
  assert n % 4 == 0
  vas = []
  syncs = list(syncs_override) if syncs_override is not None else []
  for k in range(W):
    p = (owner + k) % W
    buf = peer_tensors[p].uop.buffer
    va = int(buf._buf) if p == owner else _ensure_xgmi_mapped(buf, dst_dev)
    vas.append(va + byte_offset)
    if syncs_override is None and p != owner:
      syncs.append(peer_tensors[p].reshape(-1)[:1].contiguous().to(dst_dev))
  out = out_buf.reshape(n) if out_buf is not None else Tensor.empty(n, dtype=dtypes.bfloat16 if to_bf16 else dtypes.float32, device=dst_dev)
  return Tensor.custom_kernel(out, *syncs,
    fxn=functools.partial(_xgmi_sum_bf8_prg, arch=arch, n_vec4=n // 4, vas=tuple(vas), inv_s=inv_s, to_bf16=to_bf16))[0]

def _xgmi_sum_bf8_scatter_va_code(n_vec4: int, peer_vas: tuple[int, ...],
                                  offs_v4: tuple[int, ...], dst_vas: tuple[int, ...],
                                  inv_s: float, n_dsts: int, n_syncs: int) -> str:
  sc = 1.0 / inv_s
  k_dst = len(dst_vas)
  d_args = ", ".join(f"float *_d{i}" for i in range(n_dsts))
  s_args = "".join(f", const unsigned char *_s{i}" for i in range(n_syncs))
  off_s = ", ".join(str(x) for x in offs_v4)
  dva_s = ", ".join(f"0x{va:x}ULL" for va in dst_vas)
  loads = "\n  ".join(
    f"{{ unsigned int w = ((const unsigned int *)0x{va:x}ULL)[idx]; "
    f"a0 += __builtin_amdgcn_cvt_f32_bf8(w, 0); a1 += __builtin_amdgcn_cvt_f32_bf8(w, 1); "
    f"a2 += __builtin_amdgcn_cvt_f32_bf8(w, 2); a3 += __builtin_amdgcn_cvt_f32_bf8(w, 3); }}"
    for va in peer_vas
  )
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define XGS_NV4 {n_vec4}
#define XGS_KD {k_dst}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void xgmi_sum_bf8_scatter_va({d_args}{s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= XGS_NV4) return;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  {loads}
  const float sc = {sc:.12e}f;
  static const int OFFS[XGS_KD + 1] = {{{off_s}}};
  static const unsigned long long DVAS[XGS_KD] = {{{dva_s}}};
  int lo = 0, hi = XGS_KD - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= idx) lo = mid; else hi = mid - 1;
  }}
  ((float4_t *)DVAS[lo])[idx - OFFS[lo]] = (float4_t){{a0 * sc, a1 * sc, a2 * sc, a3 * sc}};
}}
"""

def _xgmi_sum_bf8_scatter_va_prg(*uops:UOp, arch:str, n_vec4:int, peer_vas:tuple[int, ...],
                                 offs_v4:tuple[int, ...], dst_vas:tuple[int, ...], inv_s:float, n_dsts:int):
  n_syncs = len(uops) - n_dsts
  h = hash((peer_vas, offs_v4, dst_vas)) & 0xffffffff
  return _compile_hip_uop(f"xgmi_s{len(peer_vas)}_bf8sc_{int(inv_s)}_{n_vec4}_{h:x}",
                          _xgmi_sum_bf8_scatter_va_code(n_vec4, peer_vas, offs_v4, dst_vas, inv_s, n_dsts, n_syncs),
                          arch, uops, ((n_vec4 + 255) // 256,), (256,))

def xgmi_sum_bf8_peers_scatter_va(peer_tensors: list[Tensor], owner: int, gpus: tuple[str, ...],
                                  dst_gvs: list[Tensor], offs_v4: tuple[int, ...], dst_vas: tuple[int, ...],
                                  inv_s: float = 4096.0) -> list[Tensor]:
  """Zero-graph-break Direct-XGMI K-peer E5M2 ReduceScatter+sum with direct VA scatter into grp.g_shard buffers."""
  W = len(peer_tensors)
  dst_dev = gpus[owner]
  arch = Device[dst_dev].renderer.target.arch
  n_vec4 = offs_v4[-1]
  peer_vas, syncs = [], []
  for k in range(W):
    p = (owner + k) % W
    buf = peer_tensors[p].uop.buffer
    va = int(buf._buf) if p == owner else _ensure_xgmi_mapped(buf, dst_dev)
    peer_vas.append(va)
    if p != owner:
      syncs.append(peer_tensors[p].reshape(-1)[:1].contiguous().to(dst_dev))
  return list(Tensor.custom_kernel(*dst_gvs, *syncs,
    fxn=functools.partial(_xgmi_sum_bf8_scatter_va_prg, arch=arch, n_vec4=n_vec4, peer_vas=tuple(peer_vas),
                          offs_v4=offs_v4, dst_vas=dst_vas, inv_s=inv_s, n_dsts=len(dst_gvs)))[:len(dst_gvs)])

def _cat_bf16_to_bf8_multi_va_code(tot_v8: int, offs_v8: tuple[int, ...], src_vas: tuple[int, ...],
                                   dst_vas: tuple[int, ...], inv_s: float, n_dsts: int, n_srcs: int) -> str:
  k = len(src_vas)
  d_args = ", ".join(f"unsigned char *_d{i}" for i in range(n_dsts))
  s_args = ", ".join(f"const short *_s{i}" for i in range(n_srcs))
  off_s = ", ".join(str(x) for x in offs_v8)
  sva_s = ", ".join(f"0x{va:x}ULL" for va in src_vas)
  dva_s = ", ".join(f"0x{va:x}ULL" for va in dst_vas)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define CBM_NV8 {tot_v8}
#define CBM_K {k}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void cat_bf16_to_bf8_multi_va({d_args}, {s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= CBM_NV8) return;
  static const int OFFS[CBM_K + 1] = {{{off_s}}};
  static const unsigned long long SVAS[CBM_K] = {{{sva_s}}};
  static const unsigned long long DVAS[CBM_K] = {{{dva_s}}};
  int lo = 0, hi = CBM_K - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= idx) lo = mid; else hi = mid - 1;
  }}
  int loc = idx - OFFS[lo];
  int4_t v = ((const int4_t *)SVAS[lo])[loc];
  const short *s = (const short *)&v;
  const float inv = {inv_s:.1f}f;
  auto cl = [&](short x) -> float {{
    float f = bf16_to_f32(x) * inv;
    return (f > 50000.0f) ? 50000.0f : ((f < -50000.0f) ? -50000.0f : f);
  }};
  unsigned int u0 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s[0]), cl(s[1]), 0, false);
  u0 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s[2]), cl(s[3]), u0, true);
  unsigned int u1 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s[4]), cl(s[5]), 0, false);
  u1 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s[6]), cl(s[7]), u1, true);
  ((uint2_v *)DVAS[lo])[loc] = (uint2_v){{u0, u1}};
}}
"""

def _cat_bf16_to_bf8_multi_va_prg(*uops:UOp, arch:str, tot_v8:int, offs_v8:tuple[int, ...],
                                  src_vas:tuple[int, ...], dst_vas:tuple[int, ...], inv_s:float, n_dsts:int):
  n_srcs = len(uops) - n_dsts
  h = hash((offs_v8, src_vas, dst_vas)) & 0xffffffff
  return _compile_hip_uop(f"catbf8m_{int(inv_s)}_{tot_v8}_{len(src_vas)}_{h:x}",
                          _cat_bf16_to_bf8_multi_va_code(tot_v8, offs_v8, src_vas, dst_vas, inv_s, n_dsts, n_srcs),
                          arch, uops, ((tot_v8 + 255) // 256,), (256,))

def fast_cat_bf16_to_bf8_multi_va(entries: list[tuple[Tensor, list[Tensor]]], inv_s: float = 4096.0) -> list[Tensor]:
  """Fuses all W owner pack+E5M2 quant kernels on a GPU into ONE single VA-packed kernel launch!"""
  dev = entries[0][0].device
  arch = Device[dev].renderer.target.arch
  dst_bufs: list[Tensor] = []
  all_srcs: list[Tensor] = []
  offs_v8 = [0]
  src_vas: list[int] = []
  dst_vas: list[int] = []
  for dst_c, parts in entries:
    dst_bufs.append(dst_c)
    d_base = int(dst_c.uop.buffer.ensure_allocated()._buf)
    d_off_bytes = 0
    for p in parts:
      n_el = p.numel()
      assert n_el % 8 == 0
      all_srcs.append(p)
      src_vas.append(int(p.uop.buffer.ensure_allocated()._buf))
      dst_vas.append(d_base + d_off_bytes)
      offs_v8.append(offs_v8[-1] + n_el // 8)
      d_off_bytes += n_el
  return list(Tensor.custom_kernel(*dst_bufs, *all_srcs,
    fxn=functools.partial(_cat_bf16_to_bf8_multi_va_prg, arch=arch, tot_v8=offs_v8[-1],
                          offs_v8=tuple(offs_v8), src_vas=tuple(src_vas), dst_vas=tuple(dst_vas),
                          inv_s=inv_s, n_dsts=len(dst_bufs)))[:len(dst_bufs)])

def _cat_sk_f32_to_bf8_multi_va_code(tot_v8: int, offs_v8: tuple[int, ...], src_vas: tuple[int, ...],
                                     dst_vas: tuple[int, ...], sks: tuple[int, ...], inv_s: float, n_dsts: int, n_srcs: int,
                                     src_bf16: bool = False) -> str:
  k = len(src_vas)
  d_args = ", ".join(f"unsigned char *_d{i}" for i in range(n_dsts))
  s_ty = "const short" if src_bf16 else "const float"
  s_args = ", ".join(f"{s_ty} *_s{i}" for i in range(n_srcs))
  off_s = ", ".join(str(x) for x in offs_v8)
  sva_s = ", ".join(f"0x{va:x}ULL" for va in src_vas)
  dva_s = ", ".join(f"0x{va:x}ULL" for va in dst_vas)
  sk_s = ", ".join(str(x) for x in sks)
  if src_bf16:
    acc_body = """  long nv8 = (long)(OFFS[lo + 1] - OFFS[lo]);
  const int4_t *pp = (const int4_t *)SVAS[lo];
  int sk = SKS[lo];
  float4_t s0 = (float4_t){0.0f, 0.0f, 0.0f, 0.0f};
  float4_t s1 = (float4_t){0.0f, 0.0f, 0.0f, 0.0f};
  for (int kb = 0; kb < sk; kb += 8) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      int4_t v = pp[(long)(kb + j) * nv8 + loc];
      const short *sv = (const short *)&v;
      s0[0] += bf16_to_f32(sv[0]); s0[1] += bf16_to_f32(sv[1]); s0[2] += bf16_to_f32(sv[2]); s0[3] += bf16_to_f32(sv[3]);
      s1[0] += bf16_to_f32(sv[4]); s1[1] += bf16_to_f32(sv[5]); s1[2] += bf16_to_f32(sv[6]); s1[3] += bf16_to_f32(sv[7]);
    }
  }"""
  else:
    acc_body = """  long nv4 = (long)(OFFS[lo + 1] - OFFS[lo]) * 2;
  const float4_t *pp = (const float4_t *)SVAS[lo];
  int sk = SKS[lo];
  float4_t s0 = (float4_t){0.0f, 0.0f, 0.0f, 0.0f};
  float4_t s1 = (float4_t){0.0f, 0.0f, 0.0f, 0.0f};
  long base = (long)loc * 2;
  for (int kb = 0; kb < sk; kb += 8) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      s0 += pp[(long)(kb + j) * nv4 + base];
      s1 += pp[(long)(kb + j) * nv4 + base + 1];
    }
  }"""
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define CSK_NV8 {tot_v8}
#define CSK_K {k}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void cat_sk_f32_to_bf8_multi_va({d_args}, {s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= CSK_NV8) return;
  static const int OFFS[CSK_K + 1] = {{{off_s}}};
  static const unsigned long long SVAS[CSK_K] = {{{sva_s}}};
  static const unsigned long long DVAS[CSK_K] = {{{dva_s}}};
  static const int SKS[CSK_K] = {{{sk_s}}};
  int lo = 0, hi = CSK_K - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= idx) lo = mid; else hi = mid - 1;
  }}
  int loc = idx - OFFS[lo];
{acc_body}
  const float inv = {inv_s:.1f}f;
  auto cl = [&](float x) -> float {{
    float f = x * inv;
    return (f > 50000.0f) ? 50000.0f : ((f < -50000.0f) ? -50000.0f : f);
  }};
  unsigned int u0 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s0[0]), cl(s0[1]), 0, false);
  u0 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s0[2]), cl(s0[3]), u0, true);
  unsigned int u1 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s1[0]), cl(s1[1]), 0, false);
  u1 = __builtin_amdgcn_cvt_pk_bf8_f32(cl(s1[2]), cl(s1[3]), u1, true);
  ((uint2_v *)DVAS[lo])[loc] = (uint2_v){{u0, u1}};
}}
"""

def _cat_sk_f32_to_bf8_multi_va_prg(*uops:UOp, arch:str, tot_v8:int, offs_v8:tuple[int, ...],
                                    src_vas:tuple[int, ...], dst_vas:tuple[int, ...], sks:tuple[int, ...], inv_s:float, n_dsts:int,
                                    src_bf16:bool = False):
  n_srcs = len(uops) - n_dsts
  h = hash((offs_v8, src_vas, dst_vas, sks, src_bf16)) & 0xffffffff
  return _compile_hip_uop(f"catskbf8m{'b16' if src_bf16 else ''}_{max(sks)}_{int(inv_s)}_{tot_v8}_{len(src_vas)}_{h:x}",
                          _cat_sk_f32_to_bf8_multi_va_code(tot_v8, offs_v8, src_vas, dst_vas, sks, inv_s, n_dsts, n_srcs, src_bf16=src_bf16),
                          arch, uops, ((tot_v8 + 255) // 256,), (256,))

def fast_cat_sk_f32_to_bf8_multi_va(entries: list[tuple[Tensor, list[Tensor]]], sk: int = 0, inv_s: float = 4096.0) -> list[Tensor]:
  """Fuses ALL 36 per-matrix SK-reductions + W-owner pack + E5M2 quant into ONE single VA-packed kernel launch per GPU!"""
  dev = entries[0][0].device
  arch = Device[dev].renderer.target.arch
  src_bf16 = (entries[0][1][0].dtype == dtypes.bfloat16)
  dst_bufs: list[Tensor] = []
  all_srcs: list[Tensor] = []
  offs_v8 = [0]
  src_vas: list[int] = []
  dst_vas: list[int] = []
  sks: list[int] = []
  for dst_c, parts in entries:
    dst_bufs.append(dst_c)
    d_base = int(dst_c.uop.buffer.ensure_allocated()._buf)
    d_off_bytes = 0
    for p in parts:
      sk_i = p.shape[0] if sk <= 0 else sk
      assert p.shape[0] == sk_i and sk_i % 8 == 0
      n_el = p.numel() // sk_i
      assert n_el % 8 == 0
      all_srcs.append(p)
      src_vas.append(int(p.uop.buffer.ensure_allocated()._buf))
      dst_vas.append(d_base + d_off_bytes)
      sks.append(sk_i)
      offs_v8.append(offs_v8[-1] + n_el // 8)
      d_off_bytes += n_el
  return list(Tensor.custom_kernel(*dst_bufs, *all_srcs,
    fxn=functools.partial(_cat_sk_f32_to_bf8_multi_va_prg, arch=arch, tot_v8=offs_v8[-1],
                          offs_v8=tuple(offs_v8), src_vas=tuple(src_vas), dst_vas=tuple(dst_vas),
                          sks=tuple(sks), inv_s=inv_s, n_dsts=len(dst_bufs), src_bf16=src_bf16))[:len(dst_bufs)])

def _cat_bf16_multi_va_code(tot_v8: int, offs_v8: tuple[int, ...], src_vas: tuple[int, ...],
                            dst_vas: tuple[int, ...], n_dsts: int, n_srcs: int) -> str:
  k = len(src_vas)
  d_args = ", ".join(f"short *_d{i}" for i in range(n_dsts))
  s_args = ", ".join(f"const short *_s{i}" for i in range(n_srcs))
  off_s = ", ".join(str(x) for x in offs_v8)
  sva_s = ", ".join(f"0x{va:x}ULL" for va in src_vas)
  dva_s = ", ".join(f"0x{va:x}ULL" for va in dst_vas)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define CBM16_NV8 {tot_v8}
#define CBM16_K {k}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void cat_bf16_multi_va({d_args}, {s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= CBM16_NV8) return;
  static const int OFFS[CBM16_K + 1] = {{{off_s}}};
  static const unsigned long long SVAS[CBM16_K] = {{{sva_s}}};
  static const unsigned long long DVAS[CBM16_K] = {{{dva_s}}};
  int lo = 0, hi = CBM16_K - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= idx) lo = mid; else hi = mid - 1;
  }}
  int loc = idx - OFFS[lo];
  ((int4_t *)DVAS[lo])[loc] = ((const int4_t *)SVAS[lo])[loc];
}}
"""

def _cat_bf16_multi_va_prg(*uops:UOp, arch:str, tot_v8:int, offs_v8:tuple[int, ...],
                           src_vas:tuple[int, ...], dst_vas:tuple[int, ...], n_dsts:int):
  n_srcs = len(uops) - n_dsts
  h = hash((offs_v8, src_vas, dst_vas)) & 0xffffffff
  return _compile_hip_uop(f"catb16m_{tot_v8}_{len(src_vas)}_{h:x}",
                          _cat_bf16_multi_va_code(tot_v8, offs_v8, src_vas, dst_vas, n_dsts, n_srcs),
                          arch, uops, ((tot_v8 + 255) // 256,), (256,))

def fast_cat_bf16_multi_va(entries: list[tuple[Tensor, list[Tensor]]]) -> list[Tensor]:
  """Fuses all W owner BF16 pack kernels on a GPU into ONE single VA-packed kernel launch!"""
  dev = entries[0][0].device
  arch = Device[dev].renderer.target.arch
  dst_bufs: list[Tensor] = []
  all_srcs: list[Tensor] = []
  offs_v8 = [0]
  src_vas: list[int] = []
  dst_vas: list[int] = []
  for dst_c, parts in entries:
    dst_bufs.append(dst_c)
    d_base = int(dst_c.uop.buffer.ensure_allocated()._buf)
    d_off_bytes = 0
    for p in parts:
      n_el = p.numel()
      assert n_el % 8 == 0
      all_srcs.append(p)
      src_vas.append(int(p.uop.buffer.ensure_allocated()._buf))
      dst_vas.append(d_base + d_off_bytes)
      offs_v8.append(offs_v8[-1] + n_el // 8)
      d_off_bytes += n_el * 2
  return list(Tensor.custom_kernel(*dst_bufs, *all_srcs,
    fxn=functools.partial(_cat_bf16_multi_va_prg, arch=arch, tot_v8=offs_v8[-1],
                          offs_v8=tuple(offs_v8), src_vas=tuple(src_vas), dst_vas=tuple(dst_vas),
                          n_dsts=len(dst_bufs)))[:len(dst_bufs)])

def _xgmi_sum_bf16_scatter_va_code(n_vec4: int, peer_vas: tuple[int, ...],
                                   offs_v4: tuple[int, ...], dst_vas: tuple[int, ...],
                                   n_dsts: int, n_syncs: int) -> str:
  k_dst = len(dst_vas)
  d_args = ", ".join(f"float *_d{i}" for i in range(n_dsts))
  s_args = "".join(f", const short *_s{i}" for i in range(n_syncs))
  off_s = ", ".join(str(x) for x in offs_v4)
  dva_s = ", ".join(f"0x{va:x}ULL" for va in dst_vas)
  loads = "\n  ".join(
    f"{{ int2_t w = ((const int2_t *)0x{va:x}ULL)[idx]; const short *s = (const short *)&w; "
    f"a0 += bf16_to_f32(s[0]); a1 += bf16_to_f32(s[1]); a2 += bf16_to_f32(s[2]); a3 += bf16_to_f32(s[3]); }}"
    for va in peer_vas
  )
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define XGS16_NV4 {n_vec4}
#define XGS16_KD {k_dst}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void xgmi_sum_bf16_scatter_va({d_args}{s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= XGS16_NV4) return;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  {loads}
  static const int OFFS[XGS16_KD + 1] = {{{off_s}}};
  static const unsigned long long DVAS[XGS16_KD] = {{{dva_s}}};
  int lo = 0, hi = XGS16_KD - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= idx) lo = mid; else hi = mid - 1;
  }}
  ((float4_t *)DVAS[lo])[idx - OFFS[lo]] = (float4_t){{a0, a1, a2, a3}};
}}
"""

def _xgmi_sum_bf16_scatter_va_prg(*uops:UOp, arch:str, n_vec4:int, peer_vas:tuple[int, ...],
                                  offs_v4:tuple[int, ...], dst_vas:tuple[int, ...], n_dsts:int):
  n_syncs = len(uops) - n_dsts
  h = hash((peer_vas, offs_v4, dst_vas)) & 0xffffffff
  return _compile_hip_uop(f"xgmi_s{len(peer_vas)}_b16sc_{n_vec4}_{h:x}",
                          _xgmi_sum_bf16_scatter_va_code(n_vec4, peer_vas, offs_v4, dst_vas, n_dsts, n_syncs),
                          arch, uops, ((n_vec4 + 255) // 256,), (256,))

def xgmi_sum_bf16_peers_scatter_va(peer_tensors: list[Tensor], owner: int, gpus: tuple[str, ...],
                                   dst_gvs: list[Tensor], offs_v4: tuple[int, ...], dst_vas: tuple[int, ...]) -> list[Tensor]:
  """Zero-graph-break Direct-XGMI/P2P K-peer BF16 ReduceScatter+f32 sum with direct VA scatter into grp.g_shard."""
  W = len(peer_tensors)
  dst_dev = gpus[owner]
  arch = Device[dst_dev].renderer.target.arch
  n_vec4 = offs_v4[-1]
  peer_vas, syncs = [], []
  for k in range(W):
    p = (owner + k) % W
    buf = peer_tensors[p].uop.buffer
    va = int(buf._buf) if p == owner else _ensure_xgmi_mapped(buf, dst_dev)
    peer_vas.append(va)
    if p != owner:
      syncs.append(peer_tensors[p].reshape(-1)[:1].contiguous().to(dst_dev))
  return list(Tensor.custom_kernel(*dst_gvs, *syncs,
    fxn=functools.partial(_xgmi_sum_bf16_scatter_va_prg, arch=arch, n_vec4=n_vec4, peer_vas=tuple(peer_vas),
                          offs_v4=offs_v4, dst_vas=dst_vas, n_dsts=len(dst_gvs)))[:len(dst_gvs)])

def _xgmi_sum_bf16_code(n_vec4: int, vas: tuple[int, ...], to_bf16: bool, n_syncs: int) -> str:
  if to_bf16:
    out_ty = "short"
    store = ("int2_t vo; short *so = (short *)&vo; "
             "so[0] = f32_to_bf16(a0); so[1] = f32_to_bf16(a1); "
             "so[2] = f32_to_bf16(a2); so[3] = f32_to_bf16(a3); "
             "((int2_t *)out)[idx] = vo;")
  else:
    out_ty = "float"
    store = "((float4_t *)out)[idx] = (float4_t){a0, a1, a2, a3};"
  s_args = "".join(f", const short *_s{i}" for i in range(n_syncs))
  loads = "\n  ".join(
    f"{{ int2_t w = ((const int2_t *)0x{va:x}ULL)[idx]; const short *s = (const short *)&w; "
    f"a0 += bf16_to_f32(s[0]); a1 += bf16_to_f32(s[1]); a2 += bf16_to_f32(s[2]); a3 += bf16_to_f32(s[3]); }}"
    for va in vas
  )
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define XG16_NV4 {n_vec4}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void xgmi_sum_bf16({out_ty} *out{s_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= XG16_NV4) return;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  {loads}
  {store}
}}
"""

def _xgmi_sum_bf16_prg(out:UOp, *syncs, arch:str, n_vec4:int, vas:tuple[int, ...], to_bf16:bool):
  h = hash(vas) & 0xffffffff
  return _compile_hip_uop(f"xgmi_s{len(vas)}_b16_{int(to_bf16)}_{n_vec4}_{h:x}",
                          _xgmi_sum_bf16_code(n_vec4, vas, to_bf16, len(syncs)), arch,
                          (out, *syncs), ((n_vec4 + 255) // 256,), (256,))

def xgmi_sum_bf16_peers(peer_tensors: list[Tensor], owner: int, gpus: tuple[str, ...],
                        byte_offset: int = 0, n_elems: int | None = None, to_bf16: bool = True,
                        syncs_override: list[Tensor] | None = None,
                        out_buf: Tensor | None = None) -> Tensor:
  """Zero-graph-break Direct-XGMI/P2P K-peer BF16 ReduceScatter+f32 sum in ring-shifted order."""
  W = len(peer_tensors)
  dst_dev = gpus[owner]
  arch = Device[dst_dev].renderer.target.arch
  n = peer_tensors[owner].numel() if n_elems is None else n_elems
  assert n % 4 == 0
  vas = []
  syncs = list(syncs_override) if syncs_override is not None else []
  for k in range(W):
    p = (owner + k) % W
    buf = peer_tensors[p].uop.buffer
    va = int(buf._buf) if p == owner else _ensure_xgmi_mapped(buf, dst_dev)
    vas.append(va + byte_offset)
    if syncs_override is None and p != owner:
      syncs.append(peer_tensors[p].reshape(-1)[:1].contiguous().to(dst_dev))
  out = out_buf.reshape(n) if out_buf is not None else Tensor.empty(n, dtype=dtypes.bfloat16 if to_bf16 else dtypes.float32, device=dst_dev)
  return Tensor.custom_kernel(out, *syncs,
    fxn=functools.partial(_xgmi_sum_bf16_prg, arch=arch, n_vec4=n // 4, vas=tuple(vas), to_bf16=to_bf16))[0]

def _xgmi_ag_split_bf16_code(peer_specs: tuple[tuple[int, tuple[int, ...]], ...], n_syncs: int) -> str:
  # Swizzled all-links-parallel Direct-P2P AllGather+Split with XCD-balanced peer order!
  n_p = len(peer_specs)
  n_dsts_tot = sum(len(szs) for _, szs in peer_specs)
  ptrs = ", ".join(f"short *p{i}" for i in range(n_dsts_tot))
  s_args = "".join(f", const short *_s{i}" for i in range(n_syncs))
  blocks = []
  p_off = 0
  for k, (va, szs) in enumerate(peer_specs):
    tot_k = sum(szs)
    cond_k = f"if (k == {k})" if k == 0 else (f"else if (k == {k})" if k < n_p - 1 else "else")
    br = []
    off = 0
    for j, sz in enumerate(szs):
      c = f"if (idx < {off + sz})" if j == 0 else (f"else if (idx < {off + sz})" if j < len(szs) - 1 else "else")
      br.append(f"      {c} ((int4_t *)p{p_off + j})[idx - {off}] = v;")
      off += sz
    p_off += len(szs)
    blocks.append(f"  {cond_k} {{\n    if (idx < {tot_k}) {{\n      int4_t v = ((const int4_t *)0x{va:x}ULL)[idx];\n" + "\n".join(br) + "\n    }\n  }")
  body = "\n".join(blocks)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define XGSP_NP {n_p}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void xgmi_ag_split_bf16({ptrs}{s_args}) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int blk = wg / XGSP_NP;
  int k = wg - blk * XGSP_NP;
  int idx = blk * 256 + __builtin_amdgcn_workitem_id_x();
{body}
}}
"""

def _xgmi_ag_split_bf16_prg(*args, arch:str, peer_specs:tuple[tuple[int, tuple[int, ...]], ...], n_dsts:int):
  max_tot = max(sum(szs) for _, szs in peer_specs)
  h = hash(peer_specs) & 0xffffffff
  n_syncs = len(args) - n_dsts
  n_blk = (max_tot + 255) // 256
  return _compile_hip_uop(f"xgmi_agspsw_{len(peer_specs)}_{n_dsts}_{max_tot}_{h:x}_{n_syncs}",
                          _xgmi_ag_split_bf16_code(peer_specs, n_syncs), arch,
                          args, (n_blk * len(peer_specs),), (256,))

def xgmi_allgather_split_bf16(peer_srcs: list[Tensor], peer_dsts: list[list[Tensor]], dst_dev: str) -> list[Tensor]:
  """Single-kernel all-links-parallel Direct-P2P AllGather + Split into all local BF16 parameter tensors on dst_dev."""
  arch = Device[dst_dev].renderer.target.arch
  peer_specs = []
  all_dsts: list[Tensor] = []
  syncs: list[Tensor] = []
  dst_canon = Device.canonicalize(dst_dev)
  for src, dsts in zip(peer_srcs, peer_dsts):
    same_dev = (Device.canonicalize(src.device) == dst_canon)
    va = int(src.uop.buffer._buf) if same_dev else _ensure_xgmi_mapped(src.uop.buffer, dst_dev)
    if not same_dev:
      syncs.append(src.reshape(-1)[:1].contiguous().to(dst_dev))
    peer_specs.append((va, tuple(d.numel() // 8 for d in dsts)))
    all_dsts += dsts
  return list(Tensor.custom_kernel(*all_dsts, *syncs,
    fxn=functools.partial(_xgmi_ag_split_bf16_prg, arch=arch, peer_specs=tuple(peer_specs), n_dsts=len(all_dsts)))[:len(all_dsts)])


# =============================================================================
# Direct-XGMI / Direct-P2P N-gram Pull, Scatter-Add & Fast Zero (128-bit int4_t!)
# =============================================================================
def _xgmi_ngram_pull_i8_code(W: int, D: int, shard_vas: tuple[int, ...], scale_vas: tuple[int, ...], grid_x: int = 64) -> str:
  assert D % 16 == 0
  r_thr = D // 16  # 48 threads per row for D=768 -> 4 rows/WG = 192 threads/WG (3 wave64 / 6 wave32)
  rows_wg = 4
  n_thr = r_thr * rows_wg
  sh_arr = ", ".join(f"0x{va:x}ULL" for va in shard_vas)
  sc_arr = ", ".join(f"0x{va:x}ULL" for va in scale_vas)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define XNG_W {W}
#define XNG_D {D}
#define XNG_D16 {r_thr}
#define XNG_RWG {rows_wg}
#define XNG_GX {grid_x}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void xgmi_ngram_pull_i8(short *cache, const int *ids_pull, const int *cuts) {{
  int p = __builtin_amdgcn_workgroup_id_x();
  int bx = __builtin_amdgcn_workgroup_id_y();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lr = tid / XNG_D16;
  int c16 = tid - lr * XNG_D16;
  int lo = cuts[p];
  int hi = cuts[p + 1];
  if (lo >= hi) return;
  static const unsigned long long SH_VAS[XNG_W] = {{{sh_arr}}};
  static const unsigned long long SC_VAS[XNG_W] = {{{sc_arr}}};
  const signed char *sh = (const signed char *)SH_VAS[p];
  const float *sc_p = (const float *)SC_VAS[p];
  for (int i = lo + bx * XNG_RWG + lr; i < hi; i += XNG_GX * XNG_RWG) {{
    int rid = ids_pull[i];
    float sc = sc_p[rid];
    int4_t vq = ((const int4_t *)(sh + (long)rid * XNG_D))[c16];
    const unsigned int *pq = (const unsigned int *)&vq;
    int4_t vo0, vo1; short *s0 = (short *)&vo0; short *s1 = (short *)&vo1;
    #pragma unroll
    for (int u = 0; u < 2; u++) {{
      unsigned int pk = pq[u];
      s0[u * 4 + 0] = f32_to_bf16((float)(signed char)(pk & 0xffu) * sc);
      s0[u * 4 + 1] = f32_to_bf16((float)(signed char)((pk >> 8) & 0xffu) * sc);
      s0[u * 4 + 2] = f32_to_bf16((float)(signed char)((pk >> 16) & 0xffu) * sc);
      s0[u * 4 + 3] = f32_to_bf16((float)(signed char)((pk >> 24) & 0xffu) * sc);
      unsigned int pk2 = pq[u + 2];
      s1[u * 4 + 0] = f32_to_bf16((float)(signed char)(pk2 & 0xffu) * sc);
      s1[u * 4 + 1] = f32_to_bf16((float)(signed char)((pk2 >> 8) & 0xffu) * sc);
      s1[u * 4 + 2] = f32_to_bf16((float)(signed char)((pk2 >> 16) & 0xffu) * sc);
      s1[u * 4 + 3] = f32_to_bf16((float)(signed char)((pk2 >> 24) & 0xffu) * sc);
    }}
    int4_t *dp = (int4_t *)(cache + (long)i * XNG_D);
    dp[c16 * 2 + 0] = vo0;
    dp[c16 * 2 + 1] = vo1;
  }}
}}
"""

def _xgmi_ngram_pull_i8_prg(cache:UOp, ids_pull:UOp, cuts:UOp, arch:str, W:int, D:int,
                            shard_vas:tuple[int, ...], scale_vas:tuple[int, ...], grid_x:int = 64):
  h = hash((shard_vas, scale_vas)) & 0xffffffff
  return _compile_hip_uop(f"xng_pull5_{W}_{D}_{grid_x}_{h:x}",
                          _xgmi_ngram_pull_i8_code(W, D, shard_vas, scale_vas, grid_x), arch,
                          (cache, ids_pull, cuts), (W, grid_x), ((D // 16) * 4,))

def _xgmi_ngram_scatter_add_fused_code(W: int, D: int, grad_vas: tuple[int, ...], grid_x: int = 32) -> str:
  assert D % 8 == 0
  r_thr = D // 8
  rows_wg = 2
  n_thr = r_thr * rows_wg
  va_arr = ", ".join(f"0x{va:x}ULL" for va in grad_vas)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
typedef __bf16 bf16_2 __attribute__((ext_vector_type(2)));
#define XNSF_W {W}
#define XNSF_D {D}
#define XNSF_D8 {r_thr}
#define XNSF_RWG {rows_wg}
#define XNSF_GX {grid_x}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size({n_thr}, {n_thr})))
void xgmi_ngram_scatter_add_fused(short *owner_grad, const int *ids_upd, const int *meta_upd) {{
  int d = __builtin_amdgcn_workgroup_id_x();
  int bx = __builtin_amdgcn_workgroup_id_y();
  int tid = __builtin_amdgcn_workitem_id_x();
  int lr = tid / XNSF_D8;
  int c8 = tid - lr * XNSF_D8;
  int lo = meta_upd[d * 3 + 0];
  int n  = meta_upd[d * 3 + 1];
  int io = meta_upd[d * 3 + 2];
  if (n <= 0) return;
  static const unsigned long long G_VAS[XNSF_W] = {{{va_arr}}};
  const short *src_base = (const short *)G_VAS[d];
  for (int i = bx * XNSF_RWG + lr; i < n; i += XNSF_GX * XNSF_RWG) {{
    int dst_row = ids_upd[io + i];
    int4_t vs = ((const int4_t *)(src_base + (long)(lo + i) * XNSF_D))[c8];
    const bf16_2 *ss = (const bf16_2 *)&vs;
    bf16_2 *dp = (bf16_2 *)(owner_grad + (long)dst_row * XNSF_D) + c8 * 4;
    #pragma unroll
    for (int k = 0; k < 4; k++) __builtin_amdgcn_global_atomic_fadd_v2bf16(dp + k, ss[k]);
  }}
}}
"""

def _xgmi_ngram_scatter_add_fused_prg(owner_grad:UOp, ids_upd:UOp, meta_upd:UOp, arch:str, W:int, D:int,
                                      grad_vas:tuple[int, ...], grid_x:int = 32):
  h = hash(grad_vas) & 0xffffffff
  return _compile_hip_uop(f"xng_scatf_{W}_{D}_{grid_x}_{h:x}",
                          _xgmi_ngram_scatter_add_fused_code(W, D, grad_vas, grid_x), arch,
                          (owner_grad, ids_upd, meta_upd), (W, grid_x), ((D // 8) * 2,))

def _fast_zero_rows_bf16_code(D: int, W: int, grid_x: int = 2048) -> str:
  assert D % 8 == 0
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define FZR_D8 {D // 8}
#define FZR_W {W}
#define FZR_GX {grid_x}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_zero_rows_bf16(short *buf, const int *cuts) {{
  int n_rows = cuts[FZR_W];
  long tot_v8 = (long)n_rows * FZR_D8;
  int4_t z = {{0, 0, 0, 0}};
  int4_t *bp = (int4_t *)buf;
  long tid = (long)__builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  for (long i = tid; i < tot_v8; i += (long)FZR_GX * 256) bp[i] = z;
}}
"""

def _fast_zero_rows_bf16_prg(buf:UOp, cuts:UOp, arch:str, D:int, W:int, grid_x:int = 2048):
  return _compile_hip_uop(f"fzr_bf16_{D}_{W}_{grid_x}", _fast_zero_rows_bf16_code(D, W, grid_x), arch,
                          (buf, cuts), (grid_x,), (256,))


def _fast_unpack_batch_code(T4: int, n_ng: int) -> str:
  # Single-pass 128-bit BAR->cached-VRAM unpack: replaces fcv4 + 8 separate .contiguous() slice kernels!
  if n_ng > 0:
    outs_sig = "int4_t *o0, int4_t *o1, int4_t *o2, int4_t *o3, int4_t *o4, int4_t *o5, int4_t *o6, int4_t *o7"
    body = f"""  int i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i < {T4}) {{
    o0[i] = src[i];
    o1[i] = src[i + {T4}];
    o2[i] = src[i + {2 * T4}];
    o3[i] = src[i + {3 * T4}];
    o4[i] = src[i + {4 * T4}];
  }}
  if (i < {n_ng * T4}) {{
    o5[i] = src[i + {5 * T4}];
    o6[i] = src[i + {(5 + n_ng) * T4}];
    o7[i] = src[i + {(5 + 2 * n_ng) * T4}];
  }}"""
  else:
    outs_sig = "int4_t *o0, int4_t *o1, int4_t *o2, int4_t *o3, int4_t *o4"
    body = f"""  int i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i < {T4}) {{
    o0[i] = src[i];
    o1[i] = src[i + {T4}];
    o2[i] = src[i + {2 * T4}];
    o3[i] = src[i + {3 * T4}];
    o4[i] = src[i + {4 * T4}];
  }}"""
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void fast_unpack_batch({outs_sig}, const int4_t *src) {{
{body}
}}
"""

def _fast_unpack_batch_prg(*uops: UOp, arch: str, T4: int, n_ng: int):
  n_max = max(T4, n_ng * T4)
  return _compile_hip_uop(f"fub4_{T4}_{n_ng}", _fast_unpack_batch_code(T4, n_ng), arch, uops, ((n_max + 255) // 256,), (256,))

def fast_unpack_batch_i32(p_in: Tensor, t_local: int, n_ng: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None, Tensor | None]:
  """Single-pass BAR int32 batch unpack into 5 (+3 n-gram) cached VRAM tensors (eliminates 8 slice-copy kernels!)."""
  W = p_in.shape[0]
  arch = Device[p_in.device[0] if isinstance(p_in.device, tuple) else p_in.device].renderer.target.arch
  assert t_local % 4 == 0
  T4 = t_local // 4
  outs = [_sharded_empty((W, t_local), p_in, dtype=dtypes.int32) for _ in range(5)]
  if n_ng > 0:
    outs += [_sharded_empty((W, n_ng * t_local), p_in, dtype=dtypes.int32) for _ in range(3)]
    res = Tensor.custom_kernel(*outs, p_in, fxn=functools.partial(_fast_unpack_batch_prg, arch=arch, T4=T4, n_ng=n_ng))
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6], res[7]
  res = Tensor.custom_kernel(*outs, p_in, fxn=functools.partial(_fast_unpack_batch_prg, arch=arch, T4=T4, n_ng=0))
  return res[0], res[1], res[2], res[3], res[4], None, None, None

def fast_copy_cached_i32(x: Tensor) -> Tensor:
  """Copy an uncached BAR int32 tensor into normal L1/L2-cached VRAM (128-bit coalesced)."""
  return (x + 0).contiguous()

def _pack_zero_f32_va_code(n_tot: int, offs: tuple[int, ...], vas: tuple[int, ...]) -> str:
  k = len(vas)
  off_s = ", ".join(str(x) for x in offs)
  va_s = ", ".join(f"0x{va:x}ULL" for va in vas)
  s_args = "".join(f", const float *_s{i}" for i in range(k))
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define PZF_N {n_tot}
#define PZF_K {k}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void pack_zero_f32_va(float *out{s_args}) {{
  int i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i >= PZF_N) return;
  static const int OFFS[PZF_K + 1] = {{{off_s}}};
  static const unsigned long long VAS[PZF_K] = {{{va_s}}};
  int lo = 0, hi = PZF_K - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= i) lo = mid; else hi = mid - 1;
  }}
  float *p = (float *)VAS[lo];
  int loc = i - OFFS[lo];
  out[i] = p[loc];
  p[loc] = 0.0f;
}}
"""

def _pack_zero_f32_va_prg(*uops:UOp, arch:str, n_tot:int, offs:tuple[int, ...], vas:tuple[int, ...]):
  h = hash((offs, vas)) & 0xffffffff
  return _compile_hip_uop(f"pzf_va_{n_tot}_{len(vas)}_{h:x}", _pack_zero_f32_va_code(n_tot, offs, vas), arch,
                          uops, ((n_tot + 255) // 256,), (256,))

def fast_pack_zero_f32_va(out_buf: Tensor, src_tensors: list[Tensor], offs: tuple[int, ...]) -> Tensor:
  arch = Device[out_buf.device].renderer.target.arch
  vas = tuple(int(t.uop.buffer.ensure_allocated()._buf) for t in src_tensors)
  return Tensor.custom_kernel(out_buf, *src_tensors,
    fxn=functools.partial(_pack_zero_f32_va_prg, arch=arch, n_tot=offs[-1], offs=offs, vas=vas))[0]

def _packed_cadam_scatter_va_code(n_tot: int, offs: tuple[int, ...], vas: tuple[int, ...], is_bf16: tuple[int, ...], eps: float) -> str:
  k = len(vas)
  off_s = ", ".join(str(x) for x in offs)
  va_s = ", ".join(f"0x{va:x}ULL" for va in vas)
  bf_s = ", ".join(str(x) for x in is_bf16)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define PCA_N {n_tot}
#define PCA_K {k}
#define PCA_EPS {eps:.12e}f
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void packed_cadam_scatter_va(float *master, float *m_buf, float *v_buf,
                             const float *grad, const float *meta, const float *sc_p) {{
  int i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i >= PCA_N) return;
  float g = grad[i];
  float base_lr = meta[i];
  float wd = meta[PCA_N + i];
  float b1 = meta[2 * PCA_N + i];
  float b2 = meta[3 * PCA_N + i];
  float step = sc_p[4];
  float mn = b1 * m_buf[i] + (1.0f - b1) * g;
  float vn = b2 * v_buf[i] + (1.0f - b2) * (g * g);
  float bc1 = 1.0f - __builtin_exp2f(step * __builtin_log2f(b1));
  float bc2 = 1.0f - __builtin_exp2f(step * __builtin_log2f(b2));
  float upd = (mn / bc1) / (__builtin_sqrtf(vn / bc2) + PCA_EPS);
  float eff_lr = base_lr * sc_p[0];
  float w = master[i];
  if (wd > 0.0f && (upd * w) > 0.0f) w -= wd * eff_lr * eff_lr * w;
  w -= eff_lr * upd;
  m_buf[i] = mn;
  v_buf[i] = vn;
  master[i] = w;
  static const int OFFS[PCA_K + 1] = {{{off_s}}};
  static const unsigned long long VAS[PCA_K] = {{{va_s}}};
  static const int IS_BF16[PCA_K] = {{{bf_s}}};
  int lo = 0, hi = PCA_K - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= i) lo = mid; else hi = mid - 1;
  }}
  int loc = i - OFFS[lo];
  if (IS_BF16[lo]) ((short *)VAS[lo])[loc] = f32_to_bf16(w);
  else ((float *)VAS[lo])[loc] = w;
}}
"""

def _packed_cadam_scatter_va_prg(master:UOp, m_b:UOp, v_b:UOp, grad:UOp, meta:UOp, sc_in:UOp,
                                 arch:str, n_tot:int, offs:tuple[int, ...], vas:tuple[int, ...], is_bf16:tuple[int, ...], eps:float):
  h = hash((offs, vas, is_bf16)) & 0xffffffff
  return _compile_hip_uop(f"pca_va_{n_tot}_{len(vas)}_{h:x}", _packed_cadam_scatter_va_code(n_tot, offs, vas, is_bf16, eps), arch,
                          (master, m_b, v_b, grad, meta, sc_in), ((n_tot + 255) // 256,), (256,))

def fast_packed_cadam_scatter_va(master: Tensor, m_buf: Tensor, v_buf: Tensor, grad: Tensor, meta: Tensor,
                                 sc_in: Tensor, dst_tensors: list[Tensor],
                                 offs: tuple[int, ...], is_bf16: tuple[int, ...], eps: float = 1e-10) -> list[Tensor]:
  arch = Device[master.device].renderer.target.arch
  vas = tuple(int(t.uop.buffer.ensure_allocated()._buf) for t in dst_tensors)
  return list(Tensor.custom_kernel(master, m_buf, v_buf, grad, meta, sc_in,
    fxn=functools.partial(_packed_cadam_scatter_va_prg, arch=arch, n_tot=offs[-1], offs=offs, vas=vas, is_bf16=is_bf16, eps=eps))[:3])

def _packed_cadam_xgmi_scatter_va_code(n_tot: int, peer_vas: tuple[int, ...], offs: tuple[int, ...],
                                       vas: tuple[int, ...], is_bf16: tuple[int, ...], eps: float, n_syncs: int) -> str:
  k = len(vas)
  off_s = ", ".join(str(x) for x in offs)
  va_s = ", ".join(f"0x{va:x}ULL" for va in vas)
  bf_s = ", ".join(str(x) for x in is_bf16)
  s_args = "".join(f", const float *_s{i}" for i in range(n_syncs))
  g_loads = "\n  ".join(f"g += ((const float *)0x{va:x}ULL)[i];" for va in peer_vas)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define PCAX_N {n_tot}
#define PCAX_K {k}
#define PCAX_EPS {eps:.12e}f
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void packed_cadam_xgmi_scatter_va(float *master, float *m_buf, float *v_buf,
                                  const float *meta, const float *sc_p{s_args}) {{
  int i = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (i >= PCAX_N) return;
  float g = 0.0f;
  {g_loads}
  float base_lr = meta[i];
  float wd = meta[PCAX_N + i];
  float b1 = meta[2 * PCAX_N + i];
  float b2 = meta[3 * PCAX_N + i];
  float step = sc_p[4];
  float mn = b1 * m_buf[i] + (1.0f - b1) * g;
  float vn = b2 * v_buf[i] + (1.0f - b2) * (g * g);
  float bc1 = 1.0f - __builtin_exp2f(step * __builtin_log2f(b1));
  float bc2 = 1.0f - __builtin_exp2f(step * __builtin_log2f(b2));
  float upd = (mn / bc1) / (__builtin_sqrtf(vn / bc2) + PCAX_EPS);
  float eff_lr = base_lr * sc_p[0];
  float w = master[i];
  if (wd > 0.0f && (upd * w) > 0.0f) w -= wd * eff_lr * eff_lr * w;
  w -= eff_lr * upd;
  m_buf[i] = mn;
  v_buf[i] = vn;
  master[i] = w;
  static const int OFFS[PCAX_K + 1] = {{{off_s}}};
  static const unsigned long long VAS[PCAX_K] = {{{va_s}}};
  static const int IS_BF16[PCAX_K] = {{{bf_s}}};
  int lo = 0, hi = PCAX_K - 1;
  while (lo < hi) {{
    int mid = (lo + hi + 1) >> 1;
    if (OFFS[mid] <= i) lo = mid; else hi = mid - 1;
  }}
  int loc = i - OFFS[lo];
  if (IS_BF16[lo]) ((short *)VAS[lo])[loc] = f32_to_bf16(w);
  else ((float *)VAS[lo])[loc] = w;
}}
"""

def _packed_cadam_xgmi_scatter_va_prg(*uops:UOp, arch:str, n_tot:int, peer_vas:tuple[int, ...],
                                      offs:tuple[int, ...], vas:tuple[int, ...], is_bf16:tuple[int, ...], eps:float):
  n_syncs = len(uops) - 5
  h = hash((peer_vas, offs, vas, is_bf16)) & 0xffffffff
  return _compile_hip_uop(f"pcax_va_{n_tot}_{len(vas)}_{h:x}",
                          _packed_cadam_xgmi_scatter_va_code(n_tot, peer_vas, offs, vas, is_bf16, eps, n_syncs),
                          arch, uops, ((n_tot + 255) // 256,), (256,))

def fast_packed_cadam_xgmi_scatter_va(master: Tensor, m_buf: Tensor, v_buf: Tensor, peer_packed_g: list[Tensor],
                                      owner: int, gpus: tuple[str, ...], meta: Tensor, sc_in: Tensor,
                                      dst_tensors: list[Tensor], offs: tuple[int, ...], is_bf16: tuple[int, ...],
                                      eps: float = 1e-10) -> list[Tensor]:
  """Fuses Direct-XGMI/P2P W-peer f32 AllReduce + CautiousAdamW + 22-param VA scatter into 1 SINGLE kernel!"""
  W = len(peer_packed_g)
  dst_dev = gpus[owner]
  arch = Device[dst_dev].renderer.target.arch
  peer_vas, syncs = [], []
  for k in range(W):
    p = (owner + k) % W
    buf = peer_packed_g[p].uop.buffer
    va = int(buf._buf) if p == owner else _ensure_xgmi_mapped(buf, dst_dev)
    peer_vas.append(va)
    if p != owner:
      syncs.append(peer_packed_g[p][:1].contiguous().to(dst_dev))
  vas = tuple(int(t.uop.buffer.ensure_allocated()._buf) for t in dst_tensors)
  return list(Tensor.custom_kernel(master, m_buf, v_buf, meta, sc_in, *syncs,
    fxn=functools.partial(_packed_cadam_xgmi_scatter_va_prg, arch=arch, n_tot=offs[-1], peer_vas=tuple(peer_vas),
                          offs=offs, vas=vas, is_bf16=is_bf16, eps=eps))[:3])


def _frob_p1_multi_code(mat_specs: tuple[tuple[int, int, int, int], ...], has_act: bool = False) -> str:
  # mat_specs: ((bucket_idx, n_mats, mat_nv4, wgs_per_mat), ...)
  nb = len(mat_specs)
  in_args = ", ".join(f"const float *X_{k}" for k in range(nb))
  act_args = (", " + ", ".join(f"const float *ACT_{k}" for k in range(nb))) if has_act else ""
  branches = []
  wg_off = 0
  for k, (_, n_m, nv4, wpm) in enumerate(mat_specs):
    tot_w = n_m * wpm
    cond = f"if (wg < {wg_off + tot_w})" if k == 0 else (f"else if (wg < {wg_off + tot_w})" if k < nb - 1 else "else")
    act_chk = f"if (ACT_{k}[m] == 0.0f) return; " if has_act else ""
    branches.append(
      f"  {cond} {{ int l = wg - {wg_off}; int m = l / {wpm}; int sub = l % {wpm}; {act_chk}"
      f"xp = (const float4_t *)(X_{k} + (long)m * {nv4 * 4}); n_v4 = {nv4}; sub_i = sub; sub_n = {wpm}; }}"
    )
    wg_off += tot_w
  sel = "\n".join(branches)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void frob_p1_multi(float *parts, {in_args}{act_args}) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  const float4_t *xp; int n_v4, sub_i, sub_n;
{sel}
  int chunk = (n_v4 + sub_n - 1) / sub_n;
  int lo = sub_i * chunk;
  int hi = lo + chunk; if (hi > n_v4) hi = n_v4;
  float acc = 0.0f;
  for (int i = lo + tid; i < hi; i += 256) {{
    float4_t v = xp[i];
    acc += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
  }}
  __attribute__((shared, aligned(16))) float s[256];
  s[tid] = acc;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  for (int st = 128; st > 0; st >>= 1) {{
    if (tid < st) s[tid] += s[tid + st];
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
  if (tid == 0) parts[wg] = s[0];
}}
"""

def _frob_scale_bf16_multi_code(mat_specs: tuple[tuple[int, int, int, int], ...], margin: float = 1.05, eps: float = 1e-6,
                                has_act: bool = False) -> str:
  nb = len(mat_specs)
  out_args = ", ".join(f"short *O_{k}" for k in range(nb))
  in_args = ", ".join(f"const float *X_{k}" for k in range(nb))
  act_args = (", " + ", ".join(f"const float *ACT_{k}" for k in range(nb))) if has_act else ""
  branches = []
  el_off = 0
  wg_off = 0
  for k, (_, n_m, nv4, wpm) in enumerate(mat_specs):
    tot_v4 = n_m * nv4
    cond = f"if (idx < {el_off + tot_v4})" if k == 0 else (f"else if (idx < {el_off + tot_v4})" if k < nb - 1 else "else")
    act_chk = f"if (ACT_{k}[m] == 0.0f) return; " if has_act else ""
    branches.append(
      f"  {cond} {{ int l = idx - {el_off}; int m = l / {nv4}; int loc = l % {nv4}; {act_chk}"
      f"xp = (const float4_t *)(X_{k} + (long)m * {nv4 * 4}); op = (int2_t *)(O_{k} + (long)m * {nv4 * 4}); "
      f"p_lo = {wg_off} + m * {wpm}; p_n = {wpm}; i_loc = loc; }}"
    )
    el_off += tot_v4
    wg_off += n_m * wpm
  sel = "\n".join(branches)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
#define FSM_TOT {el_off}
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void frob_scale_bf16_multi({out_args}, const float *parts, {in_args}{act_args}) {{
  int idx = __builtin_amdgcn_workgroup_id_x() * 256 + __builtin_amdgcn_workitem_id_x();
  if (idx >= FSM_TOT) return;
  const float4_t *xp; int2_t *op; int p_lo, p_n, i_loc;
{sel}
  float sq = 0.0f;
  for (int j = 0; j < p_n; j++) sq += parts[p_lo + j];
  float inv_d = 1.0f / (__builtin_sqrtf(sq) * {margin:.6f}f + {eps:.10e}f);
  float4_t v = xp[i_loc];
  int2_t vo; short *so = (short *)&vo;
  so[0] = f32_to_bf16(v[0] * inv_d); so[1] = f32_to_bf16(v[1] * inv_d);
  so[2] = f32_to_bf16(v[2] * inv_d); so[3] = f32_to_bf16(v[3] * inv_d);
  op[i_loc] = vo;
}}
"""

def _frob_p1_multi_prg(*uops:UOp, arch:str, mat_specs:tuple[tuple[int, int, int, int], ...], has_act:bool = False):
  tot_w = sum(n_m * wpm for _, n_m, _, wpm in mat_specs)
  h = hash((mat_specs, has_act)) & 0xffffffff
  return _compile_hip_uop(f"frob_p1m_{tot_w}_m{int(has_act)}_{h:x}", _frob_p1_multi_code(mat_specs, has_act=has_act), arch, uops, (tot_w,), (256,))

def _frob_scale_bf16_multi_prg(*uops:UOp, arch:str, mat_specs:tuple[tuple[int, int, int, int], ...], margin:float, eps:float, has_act:bool = False):
  tot_v4 = sum(n_m * nv4 for _, n_m, nv4, _ in mat_specs)
  h = hash((mat_specs, margin, eps, has_act)) & 0xffffffff
  return _compile_hip_uop(f"frob_scm_{tot_v4}_m{int(has_act)}_{h:x}", _frob_scale_bf16_multi_code(mat_specs, margin, eps, has_act=has_act), arch,
                          uops, ((tot_v4 + 255) // 256,), (256,))

def _bgemm_nt_multi_prg(*uops:UOp, arch:str, specs:tuple[tuple[int, int, int, int], ...],
                        add_src:bool = False, alpha:float = 0.0, beta:float = 1.0, has_act:bool = False):
  tot = sum(B * ((M // 64) * (M // 64 + 1) // 2) for B, M, N, _ in specs)
  tag = f"s64_a{int(add_src)}_m{int(has_act)}_{abs(hash((specs, round(alpha, 6), round(beta, 6)))) & 0xffffffff:x}"
  return _compile_hip_uop(f"bgemm_ntm_{tot}_{tag}", cdna3_bgemm_nt_multi_code(specs, add_src=add_src, alpha=alpha, beta=beta, has_act=has_act),
                          arch, uops, (tot,), (256,))

def _bgemm_nn_multi_prg(*uops:UOp, arch:str, specs:tuple[tuple[int, int, int, int], ...], alpha:float = 0.0, beta:float = 1.0, has_act:bool = False):
  tot = sum(B * (M // 64) * (N // 128) for B, M, N, _ in specs)
  tag = f"c64_m{int(has_act)}_{abs(hash((specs, round(alpha, 6), round(beta, 6)))) & 0xffffffff:x}"
  return _compile_hip_uop(f"bgemm_nnm_{tot}_{tag}", cdna3_bgemm_nn_multi_code(specs, alpha=alpha, beta=beta, has_act=has_act),
                          arch, uops, (tot,), (256,))

def fast_anvil_ortho_multi_cdna3(xs: list[Tensor], maps: tuple[tuple[float, float, float], ...],
                                 margin: float = 1.05, eps: float = 1e-6,
                                 act_masks: list[Tensor] | None = None) -> list[Tensor]:
  """Fuses ALL ANVIL buckets (Frobenius norm + 6x3 quintic BGEMMs) into 20 total CDNA3 kernels (was 105)!"""
  nb = len(xs)
  is_multi = isinstance(xs[0].device, tuple)
  ndev = len(xs[0].device) if is_multi else 1
  arch = Device[xs[0].device[0] if is_multi else xs[0].device].renderer.target.arch
  xs_f = [x.float().contiguous() for x in xs]
  has_act = bool(act_masks is not None and len(act_masks) == nb)
  acts = [a.float().contiguous() for a in act_masks] if has_act and act_masks is not None else []
  mat_specs = []
  b_locs = []
  for k, x in enumerate(xs_f):
    B_tot, R, C = x.shape
    B_loc = B_tot // ndev if (is_multi and x.uop.axis == 0) else B_tot
    b_locs.append(B_loc)
    nv4 = (R * C) // 4
    wpm = max(1, (R * C) // 262144)
    mat_specs.append((k, B_loc, nv4, wpm))
  mat_specs_t = tuple(mat_specs)
  tot_w = sum(n_m * wpm for _, n_m, _, wpm in mat_specs_t)
  parts = _sharded_empty((ndev * tot_w,) if (is_multi and xs_f[0].uop.axis == 0) else (tot_w,), xs_f[0], dtype=dtypes.float32)
  parts = Tensor.custom_kernel(parts, *xs_f, *acts, fxn=functools.partial(_frob_p1_multi_prg, arch=arch, mat_specs=mat_specs_t, has_act=has_act))[0]
  x_outs = [_sharded_empty(x.shape, x, dtype=dtypes.bfloat16) for x in xs_f]
  cur_xs = list(Tensor.custom_kernel(*x_outs, parts, *xs_f, *acts,
    fxn=functools.partial(_frob_scale_bf16_multi_prg, arch=arch, mat_specs=mat_specs_t, margin=margin, eps=eps, has_act=has_act))[:nb])
  specs_xx = tuple((b_locs[k], xs_f[k].shape[1], xs_f[k].shape[1], xs_f[k].shape[2]) for k in range(nb))
  specs_aa = tuple((b_locs[k], xs_f[k].shape[1], xs_f[k].shape[1], xs_f[k].shape[1]) for k in range(nb))
  specs_bx = tuple((b_locs[k], xs_f[k].shape[1], xs_f[k].shape[2], xs_f[k].shape[1]) for k in range(nb))
  for a_c, b_c, c_c in maps:
    a_outs = [_sharded_empty((xs_f[k].shape[0], xs_f[k].shape[1], xs_f[k].shape[1]), cur_xs[k], dtype=dtypes.bfloat16) for k in range(nb)]
    a_list = list(Tensor.custom_kernel(*a_outs, *cur_xs, *acts,
      fxn=functools.partial(_bgemm_nt_multi_prg, arch=arch, specs=specs_xx, add_src=False, has_act=has_act))[:nb])
    b_outs = [_sharded_empty((xs_f[k].shape[0], xs_f[k].shape[1], xs_f[k].shape[1]), cur_xs[k], dtype=dtypes.bfloat16) for k in range(nb)]
    b_list = list(Tensor.custom_kernel(*b_outs, *a_list, *acts,
      fxn=functools.partial(_bgemm_nt_multi_prg, arch=arch, specs=specs_aa, add_src=True, alpha=b_c, beta=c_c, has_act=has_act))[:nb])
    xn_outs = [_sharded_empty(xs_f[k].shape, cur_xs[k], dtype=dtypes.bfloat16) for k in range(nb)]
    cur_xs = list(Tensor.custom_kernel(*xn_outs, *b_list, *cur_xs, *acts,
      fxn=functools.partial(_bgemm_nn_multi_prg, arch=arch, specs=specs_bx, alpha=a_c, beta=1.0, has_act=has_act))[:nb])
  return cur_xs


def _anvil_pre_ortho_multi_code(nb: int, ng: int, entries: tuple[tuple[int, int, int, int, int, int, int, int, int, int], ...],
                                slow_beta: float = 0.98, has_act: bool = False) -> str:
  # entries: (gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, tpose)
  # 32x32 tiled with LDS transpose for tpose=1 -> 100% coalesced 128-bit float4_t reads & writes!
  one_m_sb = 1.0 - slow_beta
  x_args = ", ".join(f"float *X_{k}" for k in range(nb))
  vf_args = ", ".join(f"float *VF_{k}" for k in range(ng))
  vs_args = ", ".join(f"float *VS_{k}" for k in range(ng))
  g_args = ", ".join(f"const float *G_{k}" for k in range(ng))
  ac_args = (", " + ", ".join(f"const float *AC_{k}" for k in range(ng))) if has_act else ""
  BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
  branches = []
  t_off = 0
  ne = len(entries)
  for ei, (gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, tpose) in enumerate(entries):
    assert sr % 32 == 0 and cols % 32 == 0
    tr, tc, c4_tot, sr4 = sr // 32, cols // 32, cols // 4, sr // 4
    nt = m_g * cnt * tr * tc
    cond = f"if (wg < {t_off + nt})" if ei == 0 else (f"else if (wg < {t_off + nt})" if ei < ne - 1 else "else")
    if tpose:
      st_x = f"""    s_t[r_loc][c4_loc * 4 + 0] = gn[0]; s_t[r_loc][c4_loc * 4 + 1] = gn[1];
    s_t[r_loc][c4_loc * 4 + 2] = gn[2]; s_t[r_loc][c4_loc * 4 + 3] = gn[3];
    {BAR}
    float4_t gt = {{s_t[c4_loc * 4 + 0][r_loc], s_t[c4_loc * 4 + 1][r_loc], s_t[c4_loc * 4 + 2][r_loc], s_t[c4_loc * 4 + 3][r_loc]}};
    ((float4_t *)X_{b_id})[((long)({b_off} + mj) * {cols} + bx * 32 + r_loc) * {sr4} + by * 8 + c4_loc] = gt;"""
    else:
      st_x = f"    ((float4_t *)X_{b_id})[((long)({b_off} + mj) * {sr} + r) * {c4_tot} + c4] = gn;"
    act_line = f"    if (AC_{gi}[m] == 0.0f) return;\n" if has_act else ""
    branches.append(f"""  {cond} {{
    int l = wg - {t_off};
    int bx = l % {tc}; int tmp = l / {tc}; int by = tmp % {tr}; int mj = tmp / {tr};
    int j = mj % {cnt}; int m = mj / {cnt};
{act_line}    int r = by * 32 + r_loc; int c4 = bx * 8 + c4_loc;
    long m_off = ((long)m * {r_tot} + {row_off} + j * {sr} + r) * {c4_tot} + c4;
    float4_t gv = ((const float4_t *)G_{gi})[m_off];
    float4_t vf = ((const float4_t *)VF_{gi})[m_off];
    float4_t vs = ((const float4_t *)VS_{gi})[m_off];
    float4_t vf_n, vs_n, gn;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{
      float gk = gv[k];
      float vfk = vf[k] * fb + gk * one_m_fb;
      float vsk = vs[k] * {slow_beta:.8f}f + gk * {one_m_sb:.8f}f;
      vf_n[k] = vfk; vs_n[k] = vsk;
      gn[k] = gk * one_m_mom + (fw * vfk + one_m_fw * vsk) * mom;
    }}
    ((float4_t *)VF_{gi})[m_off] = vf_n;
    ((float4_t *)VS_{gi})[m_off] = vs_n;
{st_x}
  }}""")
    t_off += nt
  body = "\n".join(branches)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void anvil_pre_ortho_multi({x_args}, {vf_args}, {vs_args}, {g_args},
                           const float *mom_p, const float *fb_p, const float *fw_p{ac_args}) {{
  __attribute__((shared, aligned(16))) float s_t[32][33];
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int r_loc = tid >> 3; int c4_loc = tid & 7;
  float mom = mom_p[0], fb = fb_p[0], fw = fw_p[0];
  float one_m_fb = 1.0f - fb, one_m_fw = 1.0f - fw, one_m_mom = 1.0f - mom;
{body}
}}
"""

def _anvil_pre_ortho_multi_prg(*uops:UOp, arch:str, nb:int, ng:int,
                               entries:tuple[tuple[int, int, int, int, int, int, int, int, int, int], ...], slow_beta:float,
                               has_act:bool = False):
  tot_t = sum(m_g * cnt * (sr // 32) * (cols // 32) for _, m_g, cnt, sr, _, _, cols, _, _, _ in entries)
  h = hash((nb, ng, entries, round(slow_beta, 6), has_act)) & 0xffffffff
  return _compile_hip_uop(f"anv_premt_{tot_t}_m{int(has_act)}_{h:x}", _anvil_pre_ortho_multi_code(nb, ng, entries, slow_beta, has_act=has_act),
                          arch, uops, (tot_t,), (256,))

def fast_anvil_pre_ortho_multi(b_shapes: list[tuple[int, int, int]], v_fasts: list[Tensor], v_slows: list[Tensor],
                               g_shards: list[Tensor], entries: list[tuple[int, int, int, int, int, int, int, int, int, int]],
                               momentum: Tensor, fast_beta: Tensor, fast_weight: Tensor,
                               slow_beta: float = 0.98, act_masks: list[Tensor] | None = None) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
  """Single-kernel fused v_fast/v_slow EMA + Nesterov + transpose + bucket-pack across ALL ANVIL groups!"""
  nb, ng = len(b_shapes), len(v_fasts)
  ref = g_shards[0]
  single_dev = ref.device[0] if isinstance(ref.device, tuple) else ref.device
  arch = Device[single_dev].renderer.target.arch
  b_outs = [_sharded_empty(sh, ref, dtype=dtypes.float32) for sh in b_shapes]
  gs = [g.float().contiguous() for g in g_shards]
  has_act = bool(act_masks is not None and len(act_masks) == ng)
  acts = [a.float().contiguous() for a in act_masks] if has_act and act_masks is not None else []
  res = Tensor.custom_kernel(
    *b_outs, *v_fasts, *v_slows, *gs,
    momentum.float().contiguous(), fast_beta.float().contiguous(), fast_weight.float().contiguous(), *acts,
    fxn=functools.partial(_anvil_pre_ortho_multi_prg, arch=arch, nb=nb, ng=ng, entries=tuple(entries), slow_beta=slow_beta, has_act=has_act),
  )
  return list(res[:nb]), list(res[nb:nb + ng]), list(res[nb + ng:nb + 2 * ng])


def _anvil_les_multi_code(nb: int, ng: int, entries: tuple[tuple[int, int, int, int, int, int, int, int, int, int], ...], beta2: float) -> str:
  # entries: (gi, cnt, b_id, b_off, m_tot, r_c, c_c, is_row_red, part_off, n_lanes)
  one_m_b2 = 1.0 - beta2
  ne = len(entries)
  le_args = ", ".join(f"float *LE_{k}" for k in range(ne))
  u_args = ", ".join(f"const short *U_{k}" for k in range(nb))
  ac_args = ", ".join(f"const float *AC_{k}" for k in range(ng))
  branches = []
  wg_off = 0
  for ei, (gi, cnt, b_id, b_off, m_tot, r_c, c_c, is_row_red, part_off, n_lanes) in enumerate(entries):
    wpm = r_c if is_row_red else (c_c // 32)
    tot_w = m_tot * wpm
    cond = f"if (wg < {wg_off + tot_w})" if ei == 0 else (f"else if (wg < {wg_off + tot_w})" if ei < ne - 1 else "else")
    if is_row_red:
      branches.append(f"""  {cond} {{
    int l = wg - {wg_off}; int m = l / {wpm}; int row = l % {wpm};
    if (AC_{gi}[m / {cnt}] == 0.0f) return;
    const short *up = U_{b_id} + ((long)({b_off} + m) * {r_c} + row) * {c_c};
    float acc = 0.0f;
    for (int c = tid; c < {c_c}; c += 256) {{ float v = bf16_to_f32(up[c]); acc += v * v; }}
    s_row[tid] = acc;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    for (int st = 128; st > 0; st >>= 1) {{
      if (tid < st) s_row[tid] += s_row[tid + st];
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }}
    if (tid == 0) {{
      float rsq = s_row[0]; float vm = rsq * (1.0f / (float){c_c});
      int li = m * {n_lanes} + row;
      float le_n = LE_{ei}[li] * {beta2:.8f}f + vm * {one_m_b2:.8f}f;
      LE_{ei}[li] = le_n;
      int pi = {part_off} + li;
      part_rsq[pi] = rsq; part_ssq[pi] = rsq / (le_n + 1e-10f);
    }}
  }}""")
    else:
      branches.append(f"""  {cond} {{
    int l = wg - {wg_off}; int m = l / {wpm}; int col_blk = l % {wpm};
    if (AC_{gi}[m / {cnt}] == 0.0f) return;
    int lane = tid & 31; int r0 = tid >> 5; int col = col_blk * 32 + lane;
    const short *um = U_{b_id} + (long)({b_off} + m) * {r_c * c_c};
    float acc = 0.0f;
    for (int r = r0; r < {r_c}; r += 8) {{ float v = bf16_to_f32(um[(long)r * {c_c} + col]); acc += v * v; }}
    s_col[r0][lane] = acc;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    if (r0 == 0) {{
      float rsq = s_col[0][lane]+s_col[1][lane]+s_col[2][lane]+s_col[3][lane]+s_col[4][lane]+s_col[5][lane]+s_col[6][lane]+s_col[7][lane];
      float vm = rsq * (1.0f / (float){r_c});
      int li = m * {n_lanes} + col;
      float le_n = LE_{ei}[li] * {beta2:.8f}f + vm * {one_m_b2:.8f}f;
      LE_{ei}[li] = le_n;
      int pi = {part_off} + li;
      part_rsq[pi] = rsq; part_ssq[pi] = rsq / (le_n + 1e-10f);
    }}
  }}""")
    wg_off += tot_w
  body = "\n".join(branches)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void anvil_les_multi({le_args}, float *part_rsq, float *part_ssq, {u_args}, {ac_args}) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  __attribute__((shared, aligned(16))) float s_row[256];
  __attribute__((shared, aligned(16))) float s_col[8][33];
{body}
}}
"""

def _anvil_nfix_multi_code(nfix_specs: tuple[tuple[int, int, int, int], ...]) -> str:
  # nfix_specs: (m_off, m_tot, part_off, n_lanes)
  ne = len(nfix_specs)
  branches = []
  for ei, (m_off, m_tot, part_off, n_lanes) in enumerate(nfix_specs):
    cond = f"if (wg < {m_off + m_tot})" if ei == 0 else (f"else if (wg < {m_off + m_tot})" if ei < ne - 1 else "else")
    branches.append(f"  {cond} {{ p_off = {part_off} + (wg - {m_off}) * {n_lanes}; nl = {n_lanes}; }}")
  sel = "\n".join(branches)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void anvil_nfix_multi(float *nfix, const float *part_rsq, const float *part_ssq) {{
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int p_off, nl;
{sel}
  const float *pr = part_rsq + p_off;
  const float *ps = part_ssq + p_off;
  float r = 0.0f, q = 0.0f;
  for (int i = tid; i < nl; i += 256) {{ r += pr[i]; q += ps[i]; }}
  __attribute__((shared, aligned(16))) float sr[256];
  __attribute__((shared, aligned(16))) float sq[256];
  sr[tid] = r; sq[tid] = q;
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  for (int st = 128; st > 0; st >>= 1) {{
    if (tid < st) {{ sr[tid] += sr[tid + st]; sq[tid] += sq[tid + st]; }}
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }}
  if (tid == 0) nfix[wg] = __builtin_sqrtf(sr[0] / (sq[0] + 1e-10f));
}}
"""

def _anvil_upd_multi_code(nb: int, ng: int, ne: int,
                          entries: tuple[tuple[int, int, int, int, int, int, int, int, int, int, int, float, float], ...]) -> str:
  # entries: (gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, tpose, nfix_off, base_lr, wd)
  m_args = ", ".join(f"float *M_{k}" for k in range(ng))
  w_args = ", ".join(f"short *W_{k}" for k in range(ng))
  u_args = ", ".join(f"const short *U_{k}" for k in range(nb))
  vs_args = ", ".join(f"const float *VS_{k}" for k in range(ng))
  le_args = ", ".join(f"const float *LE_{k}" for k in range(ne))
  lm_args = ", ".join(f"const float *LM_{k}" for k in range(ng))
  ac_args = ", ".join(f"const float *AC_{k}" for k in range(ng))
  branches = []
  el_off = 0
  BAR = '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");'
  t_off = 0
  for ei, (gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, tpose, nfix_off, base_lr, wd) in enumerate(entries):
    assert sr % 32 == 0 and cols % 32 == 0
    tr, tc, c4_tot, sr4 = sr // 32, cols // 32, cols // 4, sr // 4
    nt = m_g * cnt * tr * tc
    cond = f"if (wg < {t_off + nt})" if ei == 0 else (f"else if (wg < {t_off + nt})" if ei < ne - 1 else "else")
    if tpose:
      u_ld = f"""    int2_t vub = ((const int2_t *)U_{b_id})[((long)({b_off} + mj) * {cols} + bx * 32 + r_loc) * {sr4} + by * 8 + c4_loc];
    const short *sub = (const short *)&vub;
    s_u[r_loc][c4_loc * 4 + 0] = sub[0]; s_u[r_loc][c4_loc * 4 + 1] = sub[1];
    s_u[r_loc][c4_loc * 4 + 2] = sub[2]; s_u[r_loc][c4_loc * 4 + 3] = sub[3];
    {BAR}
    float4_t vu = {{bf16_to_f32(s_u[c4_loc * 4 + 0][r_loc]), bf16_to_f32(s_u[c4_loc * 4 + 1][r_loc]),
                   bf16_to_f32(s_u[c4_loc * 4 + 2][r_loc]), bf16_to_f32(s_u[c4_loc * 4 + 3][r_loc])}};"""
    else:
      u_ld = f"""    int2_t vub = ((const int2_t *)U_{b_id})[((long)({b_off} + mj) * {sr} + r) * {c4_tot} + c4];
    const short *sub = (const short *)&vub;
    float4_t vu = {{bf16_to_f32(sub[0]), bf16_to_f32(sub[1]), bf16_to_f32(sub[2]), bf16_to_f32(sub[3])}};"""
    if sr >= cols:
      upd_loop = f"""    float sc_u = nf * __builtin_amdgcn_rsqf(LE_{ei}[mj * {sr} + r] + 1e-10f);
    float4_t wn; int2_t wb; short *sb = (short *)&wb;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{
      float mv = vm[k];
      float cwd = (vs[k] * mv > 0.0f) ? (ewd * mv) : 0.0f;
      float nv = mv - cwd - elr * (vu[k] * sc_u);
      wn[k] = nv; sb[k] = f32_to_bf16(nv);
    }}"""
    else:
      upd_loop = f"""    float4_t vle = ((const float4_t *)LE_{ei})[(long)mj * {c4_tot} + c4];
    float4_t wn; int2_t wb; short *sb = (short *)&wb;
    #pragma unroll
    for (int k = 0; k < 4; k++) {{
      float mv = vm[k];
      float sc_u = nf * __builtin_amdgcn_rsqf(vle[k] + 1e-10f);
      float cwd = (vs[k] * mv > 0.0f) ? (ewd * mv) : 0.0f;
      float nv = mv - cwd - elr * (vu[k] * sc_u);
      wn[k] = nv; sb[k] = f32_to_bf16(nv);
    }}"""
    branches.append(f"""  {cond} {{
    int l = wg - {t_off};
    int bx = l % {tc}; int tmp = l / {tc}; int by = tmp % {tr}; int mj = tmp / {tr};
    int j = mj % {cnt}; int m = mj / {cnt};
    if (AC_{gi}[m] == 0.0f) return;
    int r = by * 32 + r_loc; int c4 = bx * 8 + c4_loc;
    long m_off = ((long)m * {r_tot} + {row_off} + j * {sr} + r) * {c4_tot} + c4;
{u_ld}
    float4_t vm = ((const float4_t *)M_{gi})[m_off];
    float4_t vs = ((const float4_t *)VS_{gi})[m_off];
    float nf = nfix[{nfix_off} + mj];
    float blr = {base_lr:.10e}f * lsc;
    float elr = blr * LM_{gi}[m];
    float ewd = {wd:.10e}f * blr * elr * AC_{gi}[m];
{upd_loop}
    ((float4_t *)M_{gi})[m_off] = wn;
    ((int2_t *)W_{gi})[m_off] = wb;
  }}""")
    t_off += nt
  body = "\n".join(branches)
  return "/*CDNA3_NATIVE*/\n" + _FA_COMMON_HEADER + f"""
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void anvil_upd_multi({m_args}, {w_args}, {u_args}, {vs_args}, {le_args}, const float *nfix,
                     {lm_args}, {ac_args}, const float *lr_sc) {{
  __attribute__((shared, aligned(16))) short s_u[32][33];
  int wg = __builtin_amdgcn_workgroup_id_x();
  int tid = __builtin_amdgcn_workitem_id_x();
  int r_loc = tid >> 3; int c4_loc = tid & 7;
  float lsc = lr_sc[0];
{body}
}}
"""

def _anvil_les_multi_prg(*uops:UOp, arch:str, nb:int, ng:int,
                         entries:tuple[tuple[int, int, int, int, int, int, int, int, int, int], ...], beta2:float):
  tot_w = sum(m_tot * (r_c if is_rr else (c_c // 32)) for _, _, _, _, m_tot, r_c, c_c, is_rr, _, _ in entries)
  h = hash((nb, ng, entries, round(beta2, 6))) & 0xffffffff
  return _compile_hip_uop(f"anv_lesm_{tot_w}_m1_{h:x}", _anvil_les_multi_code(nb, ng, entries, beta2), arch, uops, (tot_w,), (256,))

def _anvil_nfix_multi_prg(*uops:UOp, arch:str, nfix_specs:tuple[tuple[int, int, int, int], ...]):
  tot_m = sum(m_tot for _, m_tot, _, _ in nfix_specs)
  h = hash(nfix_specs) & 0xffffffff
  return _compile_hip_uop(f"anv_nfixm_{tot_m}_{h:x}", _anvil_nfix_multi_code(nfix_specs), arch, uops, (tot_m,), (256,))

def _anvil_upd_multi_prg(*uops:UOp, arch:str, nb:int, ng:int, ne:int,
                         entries:tuple[tuple[int, int, int, int, int, int, int, int, int, int, int, float, float], ...]):
  tot_t = sum(m_g * cnt * (sr // 32) * (cols // 32) for _, m_g, cnt, sr, _, _, cols, _, _, _, _, _, _ in entries)
  h = hash((nb, ng, ne, entries)) & 0xffffffff
  return _compile_hip_uop(f"anv_updmt_{tot_t}_{h:x}", _anvil_upd_multi_code(nb, ng, ne, entries),
                          arch, uops, (tot_t,), (256,))

def fast_anvil_post_ortho_multi(masters: list[Tensor], w_outs: list[Tensor], u_buckets: list[Tensor],
                                v_slows: list[Tensor], les: list[Tensor], lr_muls: list[Tensor],
                                act_masks: list[Tensor], lr_scale: Tensor,
                                post_entries: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int, float, float]],
                                beta2: float) -> list[Tensor]:
  """3-kernel fused lane-energy + norm_fix + cautious WD + master/bf16 update across ALL ANVIL groups!
  post_entries: (gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, r_c, c_c, tpose, base_lr, wd)
  """
  nb, ng, ne = len(u_buckets), len(masters), len(post_entries)
  ref = masters[0]
  is_multi = isinstance(ref.device, tuple)
  ndev = len(ref.device) if is_multi else 1
  sharded_0 = is_multi and ref.uop.axis == 0
  arch = Device[ref.device[0] if is_multi else ref.device].renderer.target.arch
  les_specs = []
  nfix_specs = []
  upd_specs = []
  part_off = 0
  m_off = 0
  for gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, r_c, c_c, tpose, base_lr, wd in post_entries:
    m_tot = m_g * cnt
    is_rr = 1 if (sr == cols) else 0
    n_lanes = sr if sr >= cols else cols
    les_specs.append((gi, cnt, b_id, b_off, m_tot, r_c, c_c, is_rr, part_off, n_lanes))
    nfix_specs.append((m_off, m_tot, part_off, n_lanes))
    upd_specs.append((gi, m_g, cnt, sr, r_tot, row_off, cols, b_id, b_off, tpose, m_off, base_lr, wd))
    part_off += m_tot * n_lanes
    m_off += m_tot
  part_shape = (ndev * part_off,) if sharded_0 else (part_off,)
  nfix_shape = (ndev * m_off,) if sharded_0 else (m_off,)
  part_rsq = _sharded_empty(part_shape, ref, dtype=dtypes.float32)
  part_ssq = _sharded_empty(part_shape, ref, dtype=dtypes.float32)
  res1 = Tensor.custom_kernel(
    *les, part_rsq, part_ssq, *u_buckets, *act_masks,
    fxn=functools.partial(_anvil_les_multi_prg, arch=arch, nb=nb, ng=ng, entries=tuple(les_specs), beta2=beta2),
  )
  le_us = list(res1[:ne])
  p_rsq_u, p_ssq_u = res1[ne], res1[ne + 1]
  nfix = _sharded_empty(nfix_shape, ref, dtype=dtypes.float32)
  nfix = Tensor.custom_kernel(
    nfix, p_rsq_u, p_ssq_u,
    fxn=functools.partial(_anvil_nfix_multi_prg, arch=arch, nfix_specs=tuple(nfix_specs)),
  )[0]
  res3 = Tensor.custom_kernel(
    *masters, *w_outs, *u_buckets, *v_slows, *le_us, nfix, *lr_muls, *act_masks, lr_scale.float().contiguous(),
    fxn=functools.partial(_anvil_upd_multi_prg, arch=arch, nb=nb, ng=ng, ne=ne, entries=tuple(upd_specs)),
  )
  return le_us + list(res3[:2 * ng])

