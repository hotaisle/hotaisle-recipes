"""ANVIL2-class Modded-NanoGPT model in pure tinygrad (+ custom RDNA3/RDNA4/CDNA3 HIP kernels).

All linear projections are stored as individual contiguous 2D parameter tensors (zero slice/cat
fusion overhead in forward/backward, full WMMA/MFMA Tensor Core utilization), and stacked into
sharded banks inside the ANVIL optimizer step.
"""
from __future__ import annotations
import math, os
import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.device import Buffer, BufferSpec, MultiBuffer
from tinygrad.uop.ops import UOp
from examples.modded_nanogpt.data import VOCAB_SIZE, NGRAM_SIGN_POOL_ROWS
from examples.modded_nanogpt.kernels import (
  flash_attn_rdna3, fused_lm_head_ce_fp8, ngram_embed_lookup_v2,
  fast_embedding, fast_gather_unique, fast_gather_unique_sharded,
  fast_linear_bf16, fast_mlp_fp8, fast_rms_norm, fast_relu2, fast_gelu, fast_lincomb2, fast_lincomb2_add, fast_scale_bf16, fast_mudd_mix10,
  fast_tok_gate_add, fast_tok_gate_mul, fast_xsa, fast_tgate2, fast_tgate3, fast_tgate_add2,
  fast_smear, fast_qkv_prep, fast_ve_gate, fast_bias_scale, _quant_bf16_to_fp8_with_t_into, fast_quant_fp8_weights_va,
)

NUM_LAYERS = 11
NO_ATTN_LAYERS = (4, 6, 7, 9)
NO_MLP_LAYERS = (7,)
ATTN_LAYERS = (0, 1, 2, 3, 5, 8, 10)
LONG_WINDOW_LAYERS = (3, 10)
PAIRED_HEAD_LAYERS = (0, 2, 5)
WIDE_QK_LAYERS = LONG_WINDOW_LAYERS
HALF_V_LAYERS = (1, 8)
NARROW_QK_LAYERS = (0, 2, 5)

ATTN_GATE_LAYERS = (3, 10)
XSA_LAYERS = (1, 3)
VALUE_EMBED_LAYERS = (1, 2, 8, 10)
VALUE_EMBED_GATE_LAYERS = (1, 2, 8)
VALUE_EMBED_GATE_CHANNELS = 6

X0_INJECT_LAYERS = (0, 1, 2, 4, 5, 7)
BIGRAM_INJECT_LAYERS = (0, 1, 4, 5, 9)
POST_GATE_LAYER = 4

PARALLEL_MLP_LAYER = 8
MUDD_GROUPS = 12
LAST_LAYER_MUDD_COEFS = 14
MUDD_GATE_SCALE = 0.1
NARROW_HEAD_DIM = 64
NARROW_ATTN_SCALE = 0.13
WIDE_ATTN_SCALE = 0.085
ROTARY_DIM = 64

def _np_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
  return ((u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)

def _write_buf_direct(b: Buffer, raw: np.ndarray, src: Buffer | None = None, coherent: bool = False) -> Buffer | None:
  if not b.is_allocated():
    b.options = BufferSpec(cpu_access=True)
    b.allocate()
  if not coherent:
    hmv = b._host_mv()
    if hmv is not None:
      hmv[:raw.nbytes] = memoryview(raw).cast("B")
      return src
  if src is None: src = Buffer("NPY", raw.nbytes, opaque=memoryview(raw).cast("B"))
  (b.view(raw.nbytes, 0).ensure_allocated() if raw.nbytes < b.nbytes else b).copy_from(src)
  return src

def _upload_rep(arr: np.ndarray, dt, gpus: tuple[str, ...]) -> Tensor:
  raw = _np_to_bf16_u16(arr) if dt == dtypes.bfloat16 else np.ascontiguousarray(arr, dtype=np.float32 if dt == dtypes.float32 else np.uint8)
  mb = MultiBuffer(gpus, raw.nbytes)
  src = None
  for b in mb.bufs: src = _write_buf_direct(b, raw, src)
  return Tensor(UOp.from_buffer(mb, dt).reshape(arr.shape), dtype=dt, device=gpus)

def _upload_sharded_rep(arr: np.ndarray, dt, gpus: tuple[str, ...]) -> Tensor:
  raw = _np_to_bf16_u16(arr) if dt == dtypes.bfloat16 else np.ascontiguousarray(arr, dtype=np.float32)
  mb = MultiBuffer(gpus, raw.nbytes)
  src = None
  for b in mb.bufs: src = _write_buf_direct(b, raw, src)
  return Tensor(UOp.from_buffer(mb, dt).reshape(1, *arr.shape).unshard(0), dtype=dt, device=gpus)

def rms_norm(x: Tensor, dx_add_buf: Tensor | None = None, dy_add_buf: Tensor | None = None,
             dy_add_box: list[Tensor] | None = None, dy6_box: list[Tensor] | None = None,
             fp8_x_inv: float | None = None, fp8_out_box: list[tuple[Tensor, Tensor]] | None = None,
             dx_add_buf2: Tensor | None = None,
             dx_add_box: list[Tensor] | None = None, dx_add_box2: list[Tensor] | None = None) -> Tensor:
  return fast_rms_norm(x, dx_add_buf=dx_add_buf, dy_add_buf=dy_add_buf, dy_add_box=dy_add_box, dy6_box=dy6_box,
                       fp8_x_inv=fp8_x_inv, fp8_out_box=fp8_out_box, dx_add_buf2=dx_add_buf2,
                       dx_add_box=dx_add_box, dx_add_box2=dx_add_box2)

class YarnRoPE:
  """Dynamic YaRN RoPE tables stored in GPU buffers (rebuilt in-place on window changes)."""
  def __init__(self, head_dim: int, max_seq_len: int, base_attn_scale: float,
               gpus: tuple[str, ...], paired: bool = False):
    self.head_dim = head_dim
    self.max_seq_len = max_seq_len
    self.base_attn_scale = base_attn_scale
    self.gpus = gpus
    self.paired = paired
    width = (head_dim if not paired else 2 * head_dim) // 2
    self.cos = _upload_rep(np.zeros((max_seq_len, width), dtype=np.float32), dtypes.bfloat16, gpus)
    self.sin = _upload_rep(np.zeros((max_seq_len, width), dtype=np.float32), dtypes.bfloat16, gpus)
    self.attn_scale = base_attn_scale
    self._cache: dict[tuple[bytes, int], tuple[np.ndarray, np.ndarray]] = {}
    self.reset()

  def reset(self, seq_len: int | None = None):
    freq = (1.0 / 1024.0) ** np.linspace(0.0, 1.0, ROTARY_DIM // 2, dtype=np.float32)
    if self.head_dim > ROTARY_DIM:
      freq = np.concatenate([freq, np.zeros((self.head_dim - ROTARY_DIM) // 2, dtype=np.float32)])
    self.angular_freq = freq
    self.attn_scale = self.base_attn_scale
    self._rebuild(seq_len=seq_len)

  def apply(self, old_window: int, new_window: int, alpha: float = 1.0, beta: float = 32.0, seq_len: int | None = None):
    rotations = old_window * self.angular_freq / (2.0 * math.pi)
    scaling = old_window / new_window
    w = np.clip((rotations - alpha) / (beta - alpha), 0.0, 1.0)
    self.angular_freq = self.angular_freq * (scaling + w * (1.0 - scaling))
    self.attn_scale *= 0.2 * math.log(new_window / old_window) + 1.0
    self._rebuild(seq_len=seq_len)

  def _rebuild(self, seq_len: int | None = None):
    n = self.max_seq_len if (seq_len is None or seq_len >= self.max_seq_len) else seq_len
    key = (self.angular_freq.tobytes(), n)
    cached = self._cache.get(key)
    if cached is None:
      t = np.arange(n, dtype=np.float32)
      if not self.paired:
        theta = np.outer(t, self.angular_freq)
        c, s = np.cos(theta), np.sin(theta)
      else:
        t0, t1 = 2.0 * t, 2.0 * t + 1.0
        th0, th1 = np.outer(t0, self.angular_freq), np.outer(t1, self.angular_freq)
        c = np.concatenate([np.cos(th0), np.cos(th1)], axis=-1)
        s = np.concatenate([np.sin(th0), np.sin(th1)], axis=-1)
      cached = (_np_to_bf16_u16(c), _np_to_bf16_u16(s))
      self._cache[key] = cached
    raw_c, raw_s = cached
    for ten, raw in ((self.cos, raw_c), (self.sin, raw_s)):
      mb = ten.uop.buffer
      src = None
      for b in (mb.bufs if hasattr(mb, "bufs") else [mb]): src = _write_buf_direct(b, raw, src, coherent=True)

class ModdedGPT:
  def __init__(self, gpus: tuple[str, ...], model_dim: int = 768, num_heads: int = 6,
               head_dim: int = 128, mlp_hdim: int = 2816, max_seq_len: int = 32768,
               use_ngram: bool = True, use_parallel_mlp: bool = True,
               seed: int | None = None, ngram_channels: int = 2):
    self.gpus = gpus
    self.world_size = len(gpus)
    self.vocab_size = VOCAB_SIZE
    self.model_dim = model_dim
    self.num_heads = num_heads
    self.head_dim = head_dim
    self.mlp_hdim = mlp_hdim
    self.use_ngram = use_ngram
    self.ngram_channels = ngram_channels
    self.use_parallel_mlp = use_parallel_mlp
    self.num_layers = NUM_LAYERS
    self.attn_layers = ATTN_LAYERS
    self.wide_qk_layers = WIDE_QK_LAYERS
    self.half_v_layers = HALF_V_LAYERS
    self.narrow_qk_layers = PAIRED_HEAD_LAYERS
    self.paired_head_layers = PAIRED_HEAD_LAYERS
    self.no_mlp_layers = NO_MLP_LAYERS
    self.ve_layers = VALUE_EMBED_LAYERS
    self.ve_gate_layers = VALUE_EMBED_GATE_LAYERS
    self.bg_inject_layers = BIGRAM_INJECT_LAYERS
    self.mudd_groups = model_dim // 64  # 12 for D=768, 8 for D=512
    assert model_dim % 64 == 0 and num_heads * head_dim == model_dim and num_heads % 2 == 0

    rng = np.random.default_rng(seed)
    _init_r: list[Tensor] = []
    def mk_param(arr: np.ndarray, dt=dtypes.bfloat16) -> Tensor:
      return _upload_rep(arr, dt, gpus).is_param_(True)
    def mk_local_param(arr: np.ndarray, dt=dtypes.bfloat16) -> Tensor:
      """Replicated values stored sharded on axis 0 (W, *shape) -> ZERO P2P AllReduce during fwd/bwd!"""
      return _upload_sharded_rep(arr, dt, gpus).is_param_(True)

    def mk_sharded_zeros(local_shape: tuple[int, ...], dt=dtypes.float32) -> Tensor:
      t = Tensor(Tensor.zeros(*local_shape, dtype=dt, device=gpus).contiguous().uop.unshard(0), dtype=dt, device=gpus)
      _init_r.append(t)
      return t

    # 1. Embeddings & LM Head (tied initially)
    lm_w = rng.normal(0.0, 0.005, size=(VOCAB_SIZE, model_dim)).astype(np.float32)
    self.lm_head = mk_param(lm_w, dtypes.bfloat16)
    self.embed = mk_param(lm_w.copy(), dtypes.bfloat16)
    # Local per-GPU fp32 grad accumulators for embed, lm_head (sampled) & 4x value_embeds (ZERO allreduce in fwd+bwd!)
    self.embed_grad_acc = mk_sharded_zeros((1, VOCAB_SIZE, model_dim), dtypes.float32)
    self.embed_sink = mk_sharded_zeros((1, 1), dtypes.float32).is_param_(True)
    self.lm_grad_acc = mk_sharded_zeros((1, VOCAB_SIZE, model_dim), dtypes.float32)
    self.lm_sink = mk_sharded_zeros((1, 1), dtypes.float32).is_param_(True)

    # 2. Value Embeddings (4 individual contiguous (V, D) planes) + local grad accumulators + gates
    self.ve_planes: list[Tensor] = [
      mk_param(rng.normal(0.0, 0.01, size=(VOCAB_SIZE, model_dim)), dtypes.bfloat16)
      for _ in self.ve_layers
    ]
    self.ve_grad_accs: list[Tensor] = [
      mk_sharded_zeros((1, VOCAB_SIZE, model_dim), dtypes.float32)
      for _ in self.ve_layers
    ]
    self.ve_sinks: list[Tensor] = [
      mk_sharded_zeros((1, 1), dtypes.float32).is_param_(True)
      for _ in self.ve_layers
    ]
    self.ve_gates: list[Tensor] = [
      mk_local_param(np.zeros((num_heads, 12)), dtypes.bfloat16) for _ in self.ve_gate_layers
    ]

    # 3. Per-layer contiguous Attention weights (overlapped per-matrix P2P during backward!)
    std = 0.5 * (model_dim ** -0.5)
    bound = (3.0 ** 0.5) * std
    self.attn_qkv: dict[int, Tensor] = {}
    self.attn_o: dict[int, Tensor] = {}
    self.attn_dims: dict[int, tuple[int, int]] = {}
    for layer in self.attn_layers:
      qk_dim = head_dim if layer in self.wide_qk_layers else NARROW_HEAD_DIM
      v_dim = NARROW_HEAD_DIM if layer in self.half_v_layers else head_dim
      self.attn_dims[layer] = (qk_dim, v_dim)
      qkv_rows = num_heads * (2 * qk_dim + v_dim)
      self.attn_qkv[layer] = mk_param(rng.uniform(-bound, bound, size=(qkv_rows, model_dim)), dtypes.bfloat16)
      self.attn_o[layer] = mk_param(rng.uniform(-bound, bound, size=(model_dim, num_heads * v_dim)), dtypes.bfloat16)

    # 4. Per-layer contiguous MLP weights: w_fc (mlp_hdim, D) and w_proj (D, mlp_hdim) (zero-init!)
    self.mlp_slots: list[int] = [i for i in range(self.num_layers) if i not in self.no_mlp_layers]
    if self.use_parallel_mlp:
      self.mlp_slots.append(11)
    self.mlp_fc: dict[int, Tensor] = {}
    self.mlp_proj: dict[int, Tensor] = {}
    self.mlp_post_sc: dict[int, Tensor] = {}
    self._e4_max = 240.0 if Device[gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")) else 448.0
    for slot in self.mlp_slots:
      self.mlp_fc[slot] = mk_param(rng.uniform(-bound, bound, size=(mlp_hdim, model_dim)), dtypes.bfloat16)
      self.mlp_proj[slot] = mk_param(np.zeros((model_dim, mlp_hdim), dtype=np.float32), dtypes.bfloat16)
      self.mlp_post_sc[slot] = _upload_sharded_rep(np.array([8.0 / self._e4_max], dtype=np.float32), dtypes.float32, gpus).reshape(self.world_size, 1)

    # 5. Scalars, Smear, Residual/Post Lambdas (local_rep sharded axis 0 -> ZERO P2P in fwd+bwd!)
    self.smear_gate = mk_local_param(np.zeros((1, 12)), dtypes.bfloat16)
    self.post_lambdas = mk_local_param(np.ones((NUM_LAYERS, 2)), dtypes.float32)
    self.resid_lambdas = mk_local_param(np.full((NUM_LAYERS, 2), 1.1 ** 0.5), dtypes.float32)
    sa_init = np.tile(np.array([0.5, 1.0], dtype=np.float32), NUM_LAYERS)
    sc_init = np.concatenate([sa_init, np.array([0.0, -1.5], dtype=np.float32)])
    self.scalars = mk_local_param(sc_init, dtypes.float32)

    # 6. MUDD (individual contiguous matrices, mudd_dim=128 so w1/w2g use 82-TFLOPS fast_linear_bf16!)
    self._mudd_scale = 0.1
    mudd_dim = 128
    k_bound = 1.0 / math.sqrt(model_dim)
    self.mudd0_w1 = mk_local_param(rng.uniform(-k_bound, k_bound, size=(mudd_dim, model_dim)), dtypes.bfloat16)
    self.mudd0_w2 = mk_local_param(np.zeros((128, mudd_dim)), dtypes.bfloat16)
    bs0 = np.zeros((16,), dtype=np.float32)
    bs0[6] = bs0[7] = 2.0 / self._mudd_scale
    bs0[8] = bs0[12] = (1.1 ** 0.5) / self._mudd_scale
    bs0[9] = bs0[13] = 1.0 / self._mudd_scale
    bs0[11] = 0.05 / self._mudd_scale
    self.mudd0_b2 = mk_local_param(bs0, dtypes.bfloat16)

    self.mudd1_w1 = mk_local_param(rng.uniform(-k_bound, k_bound, size=(mudd_dim, model_dim)), dtypes.bfloat16)
    self.mudd1_w2 = mk_local_param(np.zeros((128, mudd_dim)), dtypes.bfloat16)
    self.mudd1_w2g = mk_local_param(np.zeros((128, mudd_dim)), dtypes.bfloat16)  # 10*mudd_groups (120 or 80) padded to 128
    bs1 = np.zeros((16,), dtype=np.float32)
    bs1[1] = -0.5 / self._mudd_scale
    self.mudd1_b2 = mk_local_param(bs1, dtypes.bfloat16)

    # 7. MUDD Gates (mudd_dim=128 -> fast_linear_bf16 saves 28ms/step!)
    # Pre-gate lanes: 2*H (xsa) + H (attn_gate[3]) + 3 (x0) + 2 (bg) = 3*H + 5 (<= 32)
    # Post-gate lanes: H (attn_gate[10]) + 3 (x0) + 3 (bg) + 1 (skip) = H + 7 (<= 16)
    self._mudd_gate_scale = mk_local_param(np.array([MUDD_GATE_SCALE]), dtypes.float32)
    self.mgate0_w1 = mk_local_param(rng.uniform(-k_bound, k_bound, size=(mudd_dim, model_dim)), dtypes.bfloat16)
    self.mgate0_w2 = mk_local_param(np.zeros((128, mudd_dim)), dtypes.bfloat16)
    gbs0 = np.zeros((32,), dtype=np.float32)
    gbs0[2 * num_heads:3 * num_heads] = 0.25 / MUDD_GATE_SCALE
    gbs0[3 * num_heads + 3:3 * num_heads + 5] = 0.05 / MUDD_GATE_SCALE
    self.mgate0_b2 = mk_local_param(gbs0, dtypes.bfloat16)

    self.mgate1_w1 = mk_local_param(rng.uniform(-k_bound, k_bound, size=(mudd_dim, model_dim)), dtypes.bfloat16)
    self.mgate1_w2 = mk_local_param(np.zeros((128, mudd_dim)), dtypes.bfloat16)
    gbs1 = np.zeros((16,), dtype=np.float32)
    gbs1[0:num_heads] = 0.25 / MUDD_GATE_SCALE
    gbs1[num_heads + 3:num_heads + 6] = 0.05 / MUDD_GATE_SCALE
    gbs1[num_heads + 6] = 0.50 / MUDD_GATE_SCALE
    self.mgate1_b2 = mk_local_param(gbs1, dtypes.bfloat16)

    # 8. Fixed +-1 sign pool for hashed n-gram table
    sp = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(NGRAM_SIGN_POOL_ROWS, model_dim))
    self.ngram_sign_pool = _upload_rep(sp, dtypes.bfloat16, gpus)
    self.ngram_sink = mk_sharded_zeros((1, 1), dtypes.float32).is_param_(True)

    # 9. YaRN RoPE tables & dynamic FA params
    self.fa_params_narrow = _upload_rep(np.array([NARROW_ATTN_SCALE, 128.0], dtype=np.float32), dtypes.float32, gpus)
    self.fa_params_paired = _upload_rep(np.array([NARROW_ATTN_SCALE, 128.0], dtype=np.float32), dtypes.float32, gpus)
    self.fa_params_wide   = _upload_rep(np.array([WIDE_ATTN_SCALE, 384.0], dtype=np.float32), dtypes.float32, gpus)
    self.bit_shifts = _upload_rep(np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 8), dtypes.uint8, gpus)
    if _init_r: Tensor.realize(*_init_r)
    self.yarn_narrow = YarnRoPE(NARROW_HEAD_DIM, max_seq_len, NARROW_ATTN_SCALE, gpus, paired=False)
    self.yarn_paired = YarnRoPE(NARROW_HEAD_DIM, max_seq_len, NARROW_ATTN_SCALE, gpus, paired=True)
    self.yarn_wide   = YarnRoPE(head_dim, max_seq_len, WIDE_ATTN_SCALE, gpus, paired=False)

  def set_windows(self, ws_short: int, ws_long: int, old_short: int | None = None, old_long: int | None = None, seq_len: int | None = None):
    if old_short is not None and ws_short != old_short:
      self.yarn_narrow.apply(old_short, ws_short, seq_len=seq_len)
      self.yarn_paired.apply(old_short, ws_short, seq_len=seq_len)
    if old_long is not None and ws_long != old_long:
      self.yarn_wide.apply(old_long, ws_long, seq_len=seq_len)
    for ten, vals in ((self.fa_params_narrow, (self.yarn_narrow.attn_scale, float(ws_short))),
                      (self.fa_params_paired, (self.yarn_paired.attn_scale, float(ws_short))),
                      (self.fa_params_wide, (self.yarn_wide.attn_scale, float(ws_long)))):
      raw = np.array(vals, dtype=np.float32)
      mb = ten.uop.buffer
      src = None
      for b in (mb.bufs if hasattr(mb, "bufs") else [mb]): src = _write_buf_direct(b, raw, src, coherent=True)

  def reset_yarns(self, ws_short: int, ws_long: int, seq_len: int | None = None):
    self.yarn_narrow.reset(seq_len=seq_len)
    self.yarn_paired.reset(seq_len=seq_len)
    self.yarn_wide.reset(seq_len=seq_len)
    self.set_windows(ws_short, ws_long, seq_len=seq_len)

  def precompute_windows(self, window_seq: list[tuple[int, int]], train_len: int):
    """Precompute and cache CPU bf16 YaRN RoPE tables for all training stages BEFORE timer starts!"""
    if not window_seq: return
    w0s, w0l = window_seq[0]
    self.reset_yarns(w0s, w0l, seq_len=train_len)
    cs, cl = w0s, w0l
    for ws, wl in window_seq[1:]:
      if ws != cs or wl != cl:
        self.set_windows(ws, wl, old_short=cs, old_long=cl, seq_len=train_len)
        cs, cl = ws, wl
    self.reset_yarns(w0s, w0l, seq_len=train_len)

  def sync_yarns_full(self):
    """Upload full-length (val_t_local) YaRN RoPE tables before evaluation (outside train timer)."""
    self.yarn_narrow._rebuild(seq_len=None)
    self.yarn_paired._rebuild(seq_len=None)
    self.yarn_wide._rebuild(seq_len=None)

  def zero_emb_grad_accs(self):
    to_r = [
      self.embed_grad_acc.assign(Tensor.zeros_like(self.embed_grad_acc)),
      self.lm_grad_acc.assign(Tensor.zeros_like(self.lm_grad_acc)),
    ]
    for ga in self.ve_grad_accs:
      to_r.append(ga.assign(Tensor.zeros_like(ga)))
    for sc in self.mlp_post_sc.values():
      to_r.append(sc.assign(Tensor.full((self.world_size, 1), 8.0 / self._e4_max, dtype=dtypes.float32).shard(self.gpus, axis=0)))
    Tensor.realize(*to_r)

  def named_params(self) -> dict[str, Tensor]:
    d: dict[str, Tensor] = {
      "lm_head": self.lm_head, "embed": self.embed,
      "smear_gate": self.smear_gate, "scalars": self.scalars,
      "resid_lambdas": self.resid_lambdas, "post_lambdas": self.post_lambdas,
      "mudd0_w1": self.mudd0_w1, "mudd0_w2": self.mudd0_w2, "mudd0_b2": self.mudd0_b2,
      "mudd1_w1": self.mudd1_w1, "mudd1_w2": self.mudd1_w2, "mudd1_w2g": self.mudd1_w2g, "mudd1_b2": self.mudd1_b2,
      "mgate0_w1": self.mgate0_w1, "mgate0_w2": self.mgate0_w2, "mgate0_b2": self.mgate0_b2,
      "mgate1_w1": self.mgate1_w1, "mgate1_w2": self.mgate1_w2, "mgate1_b2": self.mgate1_b2,
      "_mudd_gate_scale": self._mudd_gate_scale,
    }
    for i, p in enumerate(self.ve_planes): d[f"ve_{i}"] = p
    for i, g in enumerate(self.ve_gates): d[f"ve_gate_{i}"] = g
    for l in self.attn_layers:
      d[f"attn_qkv_{l}"] = self.attn_qkv[l]
      d[f"attn_o_{l}"] = self.attn_o[l]
    for s in self.mlp_slots:
      d[f"mlp_fc_{s}"] = self.mlp_fc[s]
      d[f"mlp_proj_{s}"] = self.mlp_proj[s]
    return d

  def init_anvil_dw_accs(self, sk_part: int = 0, sk_max_mul: int = 4):
    """Allocate per-GPU local grad accumulators for all 2D ANVIL matrices.
    When sk_part > 1 (e.g. 8 on CDNA3 with ga=1), stores (SK, N, K) FP32 partial sums directly so
    all 36 per-layer rsk_acc_bf16 kernels fuse into ONE single ANVIL pack kernel!
    Uses higher SK (up to sk_part*sk_max_mul) on smaller matrices (768x768, 1536x768, etc.) to fill 304 CUs."""
    if hasattr(self, "anvil_dw_accs") and self.anvil_dw_accs:
      return
    to_r: list[Tensor] = []
    def _sh_z(local_shape: tuple[int, ...], dt) -> Tensor:
      t = Tensor(Tensor.zeros(*local_shape, dtype=dt, device=self.gpus).contiguous().uop.unshard(0), dtype=dt, device=self.gpus)
      to_r.append(t)
      return t
    def _sk_for(shape: tuple[int, ...]) -> int:
      if sk_part <= 1: return 0
      m, n = shape
      if m * n <= 768 * 768 and sk_max_mul >= 4: return sk_part * 4
      if m * n <= 1536 * 768 and sk_max_mul >= 2: return sk_part * 2
      return sk_part
    self.anvil_dw_accs: dict[str, Tensor] = {}
    dt_acc = dtypes.bfloat16 if (sk_part <= 1 or os.environ.get("SK_BF16", "1") != "0") else dtypes.float32
    for l in self.attn_layers:
      for k, p in ((f"attn_qkv_{l}", self.attn_qkv[l]), (f"attn_o_{l}", self.attn_o[l])):
        sk_p = _sk_for(p.shape)
        sh = (1, sk_p, *p.shape) if sk_p > 1 else (1, *p.shape)
        self.anvil_dw_accs[k] = _sh_z(sh, dt_acc)
    for s in self.mlp_slots:
      for k, p in ((f"mlp_fc_{s}", self.mlp_fc[s]), (f"mlp_proj_{s}", self.mlp_proj[s])):
        sk_p = _sk_for(p.shape)
        sh = (1, sk_p, *p.shape) if sk_p > 1 else (1, *p.shape)
        self.anvil_dw_accs[k] = _sh_z(sh, dt_acc)
    self.anvil_dw_sink = _sh_z((1, 1), dtypes.float32).is_param_(True)
    Tensor.realize(*to_r)

  def init_fp8_weight_cache(self):
    """Allocate persistent E4M3 quantized copies of all 36 ANVIL weights (~75 MB/GPU) so ga>1 skips 3x redundant quant!"""
    if hasattr(self, "fp8_w_cache") and self.fp8_w_cache:
      return
    from tinygrad import Device
    arch = Device[self.gpus[0]].renderer.target.arch
    self.fp8_w_cache: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    self._fp8_w_arch = arch
    if not (arch.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("FP8", "1") != "0"):
      return
    _ao_fp8 = (os.environ.get("FP8_ATTN_O", "1") != "0")
    to_r: list[Tensor] = []
    for l in self.attn_layers:
      pairs = ((f"attn_qkv_{l}", self.attn_qkv[l]), (f"attn_o_{l}", self.attn_o[l])) if _ao_fp8 else ((f"attn_qkv_{l}", self.attn_qkv[l]),)
      for k, p in pairs:
        wf = Tensor.zeros(*p.shape, dtype=dtypes.uint8, device=self.gpus).contiguous()
        wf_t = Tensor.zeros(p.shape[1], p.shape[0], dtype=dtypes.uint8, device=self.gpus).contiguous()
        ws = Tensor.ones(1, dtype=dtypes.float32, device=self.gpus).contiguous()
        self.fp8_w_cache[k] = (wf, ws, wf_t)
        to_r += [wf, wf_t, ws]
    for s in self.mlp_slots:
      for k, p in ((f"mlp_fc_{s}", self.mlp_fc[s]), (f"mlp_proj_{s}", self.mlp_proj[s])):
        wf = Tensor.zeros(*p.shape, dtype=dtypes.uint8, device=self.gpus).contiguous()
        wf_t = Tensor.zeros(p.shape[1], p.shape[0], dtype=dtypes.uint8, device=self.gpus).contiguous()
        ws = Tensor.ones(1, dtype=dtypes.float32, device=self.gpus).contiguous()
        self.fp8_w_cache[k] = (wf, ws, wf_t)
        to_r += [wf, wf_t, ws]
    if to_r: Tensor.realize(*to_r)
    n_mats = len(self.fp8_w_cache)
    self._fp8_w_parts: list[Tensor] = [Tensor.zeros(n_mats * 8, dtype=dtypes.float32, device=g).realize() for g in self.gpus]
    self.quantize_fp8_weights()

  def quantize_fp8_weights(self):
    if not (hasattr(self, "fp8_w_cache") and self.fp8_w_cache):
      return
    arch = self._fp8_w_arch
    pairs: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    for l in self.attn_layers:
      for k, p in ((f"attn_qkv_{l}", self.attn_qkv[l]), (f"attn_o_{l}", self.attn_o[l])):
        if k not in self.fp8_w_cache: continue
        wf, ws, wf_t = self.fp8_w_cache[k]
        pairs.append((p, wf, wf_t, ws))
    for s in self.mlp_slots:
      for k, p in ((f"mlp_fc_{s}", self.mlp_fc[s]), (f"mlp_proj_{s}", self.mlp_proj[s])):
        wf, ws, wf_t = self.fp8_w_cache[k]
        pairs.append((p, wf, wf_t, ws))
    if not pairs: return
    if os.environ.get("BATCH_FP8_W_QUANT", "1") != "0" and hasattr(self, "_fp8_w_parts"):
      outs: list[Tensor] = []
      def _gv(t: Tensor, r: int) -> Tensor:
        mb = t.uop.buffer
        buf = mb.bufs[r] if hasattr(mb, "bufs") else mb
        return Tensor(UOp.from_buffer(buf, t.dtype)).reshape(t.shape)
      for r in range(len(self.gpus)):
        items_r = [(_gv(p, r), _gv(wf, r), _gv(wft, r), _gv(ws, r)) for p, wf, wft, ws in pairs]
        outs.append(fast_quant_fp8_weights_va(items_r, self._fp8_w_parts[r], arch))
      Tensor.realize(*outs)
      return
    outs = []
    for p, wf, wf_t, ws in pairs:
      o_f, o_ft, o_s = _quant_bf16_to_fp8_with_t_into(p, wf, wf_t, ws, arch)
      outs += [o_f, o_ft, o_s]
    if outs: Tensor.realize(*outs)

  def all_sinks(self) -> list[Tensor]:
    sinks = [self.embed_sink, self.lm_sink, self.ngram_sink] + self.ve_sinks
    if hasattr(self, "anvil_dw_sink") and self.anvil_dw_sink is not None:
      sinks.append(self.anvil_dw_sink)
    return sinks

  def _lin(self, x: Tensor, w: Tensor, name: str, training: bool, scale: Tensor | None = None, fp8: bool = True,
           dw_mode: str = "allreduce", acc_keep: Tensor | None = None,
           resid_x: Tensor | None = None, resid_a: Tensor | None = None, post_c: Tensor | None = None,
           fp8_x_inv: float | None = None, drx_acc: Tensor | None = None,
           dy_bf8_box: list[tuple[Tensor, Tensor]] | None = None,
           x_fp8_pair: tuple[Tensor, Tensor] | None = None,
           dx_box: list[Tensor] | None = None) -> Tensor:
    dw_buf = self.anvil_dw_accs.get(name) if (training and dw_mode != "allreduce" and hasattr(self, "anvil_dw_accs")) else None
    dw_sink = self.anvil_dw_sink if (dw_buf is not None and dw_mode == "accum") else None
    w_pair = self.fp8_w_cache.get(name) if (training and fp8 and scale is None and hasattr(self, "fp8_w_cache")) else None
    return fast_linear_bf16(x, w, sink=dw_sink, dw_buf=dw_buf, scale=scale, fp8=(training and fp8),
                            acc_keep=acc_keep, dw_mode=dw_mode if dw_buf is not None else "allreduce",
                            resid_x=resid_x, resid_a=resid_a, post_c=post_c, fp8_x_inv=fp8_x_inv,
                            w_fp8_pair=w_pair, x_fp8_pair=x_fp8_pair, drx_acc=drx_acc, dy_bf8_box=dy_bf8_box,
                            dx_box=dx_box)

  def _mlp(self, x_in: Tensor, slot: int, training: bool = True, scale: Tensor | None = None, norm_in: bool = False,
           dw_mode: str = "allreduce", acc_keep: Tensor | None = None,
           resid_a: Tensor | None = None, post_c: Tensor | None = None,
           dx_box: list[Tensor] | None = None) -> Tensor:
    if training and os.environ.get("FUSED_MLP_FP8", "1") != "0":
      has_acc = (dw_mode != "allreduce" and hasattr(self, "anvil_dw_accs") and f"mlp_fc_{slot}" in self.anvil_dw_accs)
      dw1_buf = self.anvil_dw_accs[f"mlp_fc_{slot}"] if has_acc else None
      dw2_buf = self.anvil_dw_accs[f"mlp_proj_{slot}"] if has_acc else None
      dw_sink = self.anvil_dw_sink if (has_acc and dw_mode == "accum") else None
      w1_pair = self.fp8_w_cache.get(f"mlp_fc_{slot}") if hasattr(self, "fp8_w_cache") else None
      w2_pair = self.fp8_w_cache.get(f"mlp_proj_{slot}") if (scale is None and hasattr(self, "fp8_w_cache")) else None
      return fast_mlp_fp8(x_in, self.mlp_fc[slot], self.mlp_proj[slot], scale=scale, norm_in=norm_in,
                          dw1_buf=dw1_buf, dw2_buf=dw2_buf, dw_sink=dw_sink, acc_keep=acc_keep,
                          dw_mode=dw_mode if has_acc else "allreduce",
                          post_sc_buf=self.mlp_post_sc[slot],
                          resid_a=resid_a, post_c=post_c,
                          w1_fp8_pair=w1_pair, w2_fp8_pair=w2_pair,
                          dx_box=dx_box)
    x_norm = rms_norm(x_in) if norm_in else x_in
    h = self._lin(x_norm, self.mlp_fc[slot], f"mlp_fc_{slot}", training, dw_mode=dw_mode, acc_keep=acc_keep)
    h2 = fast_relu2(h)
    y = self._lin(h2, self.mlp_proj[slot], f"mlp_proj_{slot}", training, scale=scale, dw_mode=dw_mode, acc_keep=acc_keep)
    return fast_lincomb2(x_in, y, resid_a, post_c) if (resid_a is not None and post_c is not None) else y

  def init_tgate_accs(self, max_t_local: int):
    """Pre-allocate persistent backward accumulator buffers before TinyJit(capture_first=True) capture."""
    if not (os.environ.get("INPLACE_TGATE", "1") != "0" and self.model_dim % 256 == 0): return
    W_sh = len(self.gpus) if isinstance(self.gpus, tuple) else 1
    base = getattr(self, "_tgate_accs_base", None)
    if base is not None and base[0] == W_sh and base[1] >= max_t_local: return
    def _mk_acc(d_sz: int = self.model_dim) -> Tensor:
      return (Tensor.zeros(W_sh, max_t_local, d_sz, dtype=dtypes.bfloat16).shard(self.gpus, axis=0).realize()
              if isinstance(self.gpus, tuple)
              else Tensor.zeros(W_sh, max_t_local, d_sz, dtype=dtypes.bfloat16, device=self.gpus).realize())
    self._tgate_accs_base: tuple[int, int, tuple[Tensor, ...]] = (
      W_sh, max_t_local, tuple(_mk_acc() for _ in range(16)) + (_mk_acc(self.model_dim // 2),)
    )

  def forward_body(self, input_seq: Tensor, doc_ids: Tensor,
                   ngram_cache: Tensor | None = None, ngram_slots: Tensor | None = None,
                   ngram_signs: Tensor | None = None, ngram_grad_buf: Tensor | None = None,
                   training: bool = True, input_order: Tensor | None = None,
                   ngram_order: Tensor | None = None,
                   dw_mode: str = "allreduce", acc_keep: Tensor | None = None) -> Tensor:
    W_sh, T = input_seq.shape
    H, D, dim = self.num_heads, self.head_dim, self.model_dim

    sa_lambdas = self.scalars[:, :2 * NUM_LAYERS].reshape(W_sh, NUM_LAYERS, 2).cast(dtypes.bfloat16)
    smear_lambda = self.scalars[:, 2 * NUM_LAYERS:2 * NUM_LAYERS + 1]
    skip_lambda = self.scalars[:, 2 * NUM_LAYERS + 1:2 * NUM_LAYERS + 2].reshape(W_sh, 1, 1).cast(dtypes.bfloat16)

    # 1. Token embedding (ZERO allreduce in fwd+bwd when training=True!)
    x = fast_embedding(self.embed, input_seq,
                       grad_acc=self.embed_grad_acc if training else None,
                       sink=self.embed_sink if training else None,
                       order=input_order if training else None)

    # 2. Hashed bigram + trigram n-gram embedding
    if self.use_ngram and ngram_cache is not None and ngram_slots is not None and ngram_signs is not None:
      x0_bigram = ngram_embed_lookup_v2(
        ngram_cache, ngram_slots, self.ngram_sign_pool, ngram_signs,
        grad_per_slot=ngram_grad_buf if training else None,
        sink=self.ngram_sink if (training and ngram_grad_buf is not None) else None,
        order=ngram_order if (training and ngram_grad_buf is not None) else None,
        n_ch=self.ngram_channels,
      )
    else:
      x0_bigram = None

    # 3. Value embeddings (4 planes, ZERO allreduce in fwd+bwd!)
    ve: dict[int, Tensor] = {}
    for idx, layer in enumerate(self.ve_layers):
      ve[layer] = fast_embedding(self.ve_planes[idx], input_seq,
                                 grad_acc=self.ve_grad_accs[idx] if training else None,
                                 sink=self.ve_sinks[idx] if training else None,
                                 order=input_order if training else None)

    # 4. Smear 1 token forward (fused single-pass kernel -> eliminates x_prev copy + 2ms bwd reduce!)
    x = x0 = rms_norm(fast_smear(x, self.smear_gate, smear_lambda)).contiguous()

    # 5. Pre-MUDD gates (mudd_dim=128; FP8_MUDD=1 uses 2x-speed FP8 WMMA on the 768->128 w1 projections!)
    _mudd_fp8 = (os.environ.get("FP8_MUDD", "1") != "0")
    _e4_scale = self._e4_max / 448.0
    _arch0 = Device[self.gpus[0] if isinstance(self.gpus, tuple) else self.gpus].renderer.target.arch
    use_ip_tg = (training and os.environ.get("INPLACE_TGATE", "1") != "0" and x0.dtype == dtypes.bfloat16 and self.model_dim % 256 == 0)
    if use_ip_tg:
      if not hasattr(self, "_tgate_accs"): self._tgate_accs: dict[tuple[int, int], tuple[Tensor, ...]] = {}
      tk = (W_sh, T)
      if tk not in self._tgate_accs:
        t_max = max(T, getattr(self, "_tgate_max_t", T))
        if getattr(self, "_tgate_accs_base", None) is None or self._tgate_accs_base[0] != W_sh or self._tgate_accs_base[1] < t_max:
          self.init_tgate_accs(t_max)
        assert self._tgate_accs_base is not None
        _, base_t, base_bufs = self._tgate_accs_base
        if T == base_t:
          self._tgate_accs[tk] = base_bufs
        else:
          from tinygrad.device import MultiBuffer
          from tinygrad.uop.ops import UOp
          views: list[Tensor] = []
          for bt in base_bufs:
            d_sz = bt.shape[-1]
            nbytes = T * d_sz * 2
            if isinstance(self.gpus, tuple):
              mb = MultiBuffer.__new__(MultiBuffer)
              mb.bufs = [b.view(nbytes, 0) for b in bt.uop.buffer.bufs]
              views.append(Tensor(UOp.from_buffer(mb, dtypes.bfloat16).reshape(1, T, d_sz).unshard(0),
                                  dtype=dtypes.bfloat16, device=self.gpus))
            else:
              vb = bt.uop.buffer.view(nbytes, 0)
              views.append(Tensor(UOp.from_buffer(vb, dtypes.bfloat16).reshape(1, T, d_sz),
                                  dtype=dtypes.bfloat16, device=self.gpus))
          self._tgate_accs[tk] = tuple(views)
      (dx0_acc, dbg_acc, dc0_acc, dc3_acc, dc7_acc, dc9_acc, dve10_acc,
       drx_acc, dve1_acc, dve2_acc, dve8_acc, dmlp10_acc, dlai_acc, dxm1_acc, dxmg1_acc, dvxsa_acc, dvxsa1_acc) = self._tgate_accs[tk]
    else:
      dx0_acc = dbg_acc = dc0_acc = dc3_acc = dc7_acc = dc9_acc = dve10_acc = None
      drx_acc = dve1_acc = dve2_acc = dve8_acc = dmlp10_acc = dlai_acc = dxm1_acc = dxmg1_acc = dvxsa_acc = dvxsa1_acc = None

    _fuse_mudd_bwd = (use_ip_tg and os.environ.get("RMS_BWD_ADD", "1") != "0")
    _fuse_mg0 = (_fuse_mudd_bwd and x0_bigram is not None and dx0_acc is not None)
    _fuse_mg1 = (_fuse_mudd_bwd and x0_bigram is not None and dc3_acc is not None)
    _fuse_m1 = (_fuse_mudd_bwd and dxm1_acc is not None)

    h_mg0 = fast_gelu(fast_linear_bf16(x0, self.mgate0_w1, fp8=_mudd_fp8, fp8_x_inv=(56.0 if _mudd_fp8 else None),
                                       dx_acc=dx0_acc if _fuse_mg0 else None, dx_acc_add=True, dx_emit=True))
    pre_g = fast_bias_scale(fast_linear_bf16(h_mg0, self.mgate0_w2, fp8=False), self.mgate0_b2, self._mudd_gate_scale, 32)
    xsa_alphas = {1: pre_g[..., 0:H].contiguous_backward(), 3: pre_g[..., H:2*H].contiguous_backward()}
    attn_gates = {3: pre_g[..., 2*H:3*H]}
    x0_gates   = {0: pre_g[..., 3*H:3*H+1], 1: pre_g[..., 3*H+1:3*H+2], 2: pre_g[..., 3*H+2:3*H+3]}
    bg_gates   = {0: pre_g[..., 3*H+3:3*H+4], 1: pre_g[..., 3*H+4:3*H+5]}
    post_skip_gate = None

    if x0_bigram is not None:
      x = fast_tok_gate_add(x0, x0_bigram, bg_gates[0], dsrc_acc=dbg_acc, dsrc_init=False, dsrc_emit=True,
                            dx_acc=dx0_acc if _fuse_mg0 else None)
    cache: dict[int, Tensor] = {0: x}
    late_attn_in: Tensor | None = None
    _lai_da6_box: list[Tensor] | None = ([] if (training and os.environ.get("RMS_BWD_ADD", "1") != "0") else None)
    _lai_d9_box: list[Tensor] | None = ([] if (training and os.environ.get("RMS_BWD_ADD", "1") != "0") else None)
    _vm0_c0_b: list[Tensor] = []
    _vm0_c7_b: list[Tensor] = []
    _vm0_c9_b: list[Tensor] = []
    _lai_fp8_box: list[tuple[Tensor, Tensor]] | None = None
    doc_ids_paired = doc_ids.unsqueeze(-1).expand(W_sh, T, 2).reshape(W_sh, 2 * T).contiguous()
    ve_gate_map = {layer: idx for idx, layer in enumerate(self.ve_gate_layers)}

    for i in range(NUM_LAYERS):
      mu = None
      if i == POST_GATE_LAYER:
        h_mg1 = fast_gelu(fast_linear_bf16(x, self.mgate1_w1, fp8=_mudd_fp8,
                                           dx_acc=dc3_acc if _fuse_mg1 else None, dx_acc_add=True, dx_emit=True))
        post_g = fast_bias_scale(fast_linear_bf16(h_mg1, self.mgate1_w2, fp8=False), self.mgate1_b2, self._mudd_gate_scale, 16)
        attn_gates[10] = post_g[..., 0:H]
        x0_gates[4], x0_gates[5], x0_gates[7] = post_g[..., H:H+1], post_g[..., H+1:H+2], post_g[..., H+2:H+3]
        bg_gates[4], bg_gates[5], bg_gates[9] = post_g[..., H+3:H+4], post_g[..., H+4:H+5], post_g[..., H+5:H+6]
        post_skip_gate = post_g[..., H+6:H+7]

      # --- Attention / Skip Sublayer ---
      if i == 6:
        assert post_skip_gate is not None
        skip_g = (skip_lambda.sigmoid() * post_skip_gate).contiguous()
        x = fast_tok_gate_add(x, cache[3], skip_g, dsrc_acc=dc3_acc, dsrc_init=False, dsrc_emit=(not _fuse_mg1))
      elif i not in self.attn_layers:
        if i in X0_INJECT_LAYERS and x0_bigram is not None and i in BIGRAM_INJECT_LAYERS and i != 0:
          x = fast_tgate_add2(x, x0, x0_gates[i], x0_bigram, bg_gates[i], x_scale=self.resid_lambdas[:, i, 0],
                              da_acc=dx0_acc, da_init=(i == 7), da_emit=(i == 0 and not _fuse_mg0),
                              db_acc=dbg_acc, db_init=False, db_emit=False,
                              dx_out_buf=(dc3_acc if (i == POST_GATE_LAYER and _fuse_mg1) else None),
                              dx_out_add=(i == POST_GATE_LAYER and _fuse_mg1))
        elif i in X0_INJECT_LAYERS and i in NO_MLP_LAYERS:
          r1 = self.resid_lambdas[:, i, 1]
          x = fast_tok_gate_add(x, x0, (x0_gates[i] * r1.reshape(W_sh, 1, 1).cast(dtypes.bfloat16)).contiguous(),
                                x_scale=self.resid_lambdas[:, i, 0] * r1,
                                dsrc_acc=dx0_acc, dsrc_init=(i == 7), dsrc_emit=(i == 0))
        elif i in X0_INJECT_LAYERS:
          x = fast_tok_gate_add(x, x0, x0_gates[i], x_scale=self.resid_lambdas[:, i, 0],
                                dsrc_acc=dx0_acc, dsrc_init=(i == 7), dsrc_emit=(i == 0))
        elif x0_bigram is not None and i in BIGRAM_INJECT_LAYERS and i != 0:
          x = fast_tok_gate_add(x, x0_bigram, bg_gates[i], x_scale=self.resid_lambdas[:, i, 0],
                                dsrc_acc=dbg_acc, dsrc_init=False, dsrc_emit=False)
        else:
          x = fast_scale_bf16(x, self.resid_lambdas[:, i, 0])
      else:
        # Reuse late_attn_in in forward; use distinct contiguous_backward() per consumer so backward QKV matmuls stay separate WMMA kernels!
        _ao_has_acc = (dw_mode == "accum" and hasattr(self, "anvil_dw_accs") and f"attn_o_{i}" in self.anvil_dw_accs)
        use_attn_drx = (drx_acc is not None and (i != NUM_LAYERS - 1) and _ao_has_acc and (os.environ.get("FUSED_RESID_GEMM", "1") != "0")
                        and (os.environ.get("RMS_BWD_ADD", "1") != "0"))
        _da6_box: list[Tensor] | None = None
        _qkv_x_inv = float(os.environ.get("FP8_ATTN_X_INV", "56.0"))
        _qkv_fp8 = (os.environ.get("FP8_ATTN_QKV", "1") != "0")
        _use_rms_qkv_fp8 = (training and _qkv_fp8 and _qkv_x_inv > 0 and (os.environ.get("FP8", "1") != "0")
                            and _arch0.startswith(("gfx12", "gfx94", "gfx95")))
        _attn_fp8_pair: tuple[Tensor, Tensor] | None = None
        if 7 in cache:
          if late_attn_in is None:
            _use_rba = (os.environ.get("RMS_BWD_ADD", "1") != "0")
            _lai_fp8_box = [] if _use_rms_qkv_fp8 else None
            late_attn_in = rms_norm(cache[7], dx_add_buf=None,
                                    dx_add_buf2=drx_acc if (use_attn_drx and i == 8) else None,
                                    dy_add_buf=dlai_acc if (dlai_acc is not None and _use_rba) else None,
                                    dy_add_box=_lai_d9_box, dy6_box=_lai_da6_box,
                                    fp8_x_inv=(_qkv_x_inv if _lai_fp8_box is not None else None),
                                    fp8_out_box=_lai_fp8_box).contiguous()
          attn_in = late_attn_in.contiguous_backward() if i == 8 else late_attn_in.contiguous_backward().contiguous_backward()
          if i == 8: _da6_box = _lai_da6_box
          if _lai_fp8_box: _attn_fp8_pair = _lai_fp8_box[0]
        else:
          if i in self.ve_layers and i != NUM_LAYERS - 1 and training and os.environ.get("RMS_BWD_ADD", "1") != "0":
            _da6_box = []
          _af8_box: list[tuple[Tensor, Tensor]] | None = ([] if _use_rms_qkv_fp8 else None)
          _l0_dc0 = (dc0_acc if (i == 0 and dc0_acc is not None and os.environ.get("RMS_BWD_ADD", "1") != "0") else None)
          attn_in = rms_norm(x, dx_add_buf=drx_acc if use_attn_drx else None, dx_add_buf2=_l0_dc0,
                             dx_add_box2=(_vm0_c0_b if _l0_dc0 is not None else None), dy6_box=_da6_box,
                             fp8_x_inv=(_qkv_x_inv if _af8_box is not None else None),
                             fp8_out_box=_af8_box).contiguous().contiguous_backward()
          if _af8_box: _attn_fp8_pair = _af8_box[0]

        if i == NUM_LAYERS - 1:
          cache[9] = x
          _fuse_m0 = (_fuse_mudd_bwd and dc9_acc is not None)
          _fuse_vm0 = (_fuse_mudd_bwd and _arch0.startswith(("gfx94", "gfx95"))
                       and dc0_acc is not None and dc7_acc is not None and dc9_acc is not None
                       and os.environ.get("FUSE_VM0", "1") != "0")
          _m0_c9_b: list[Tensor] = []
          _m0_c0_b: list[Tensor] = []
          _m0_c7_b: list[Tensor] = []
          h_m0 = fast_gelu(fast_linear_bf16(x, self.mudd0_w1, fp8=_mudd_fp8,
                                            dx_acc=dc9_acc if _fuse_m0 else None, dx_acc_add=True, dx_emit=True,
                                            dx_acc_box=_vm0_c9_b if _fuse_vm0 else None))
          mu = fast_bias_scale(fast_linear_bf16(h_m0, self.mudd0_w2, fp8=False), self.mudd0_b2, self._mudd_scale, 16)
          v_mudd = fast_tgate3(cache[0], mu[..., 0:1], cache[7], mu[..., 1:2], x, mu[..., 2:3],
                               da_acc=dc0_acc if _fuse_vm0 else None, da_emit=False,
                               db_acc=dc7_acc if _fuse_vm0 else None, db_emit=True,
                               dc_acc=dc9_acc if _fuse_vm0 else None, dc_emit=False,
                               dep_boxes=((_m0_c0_b, _m0_c7_b, _m0_c9_b) if _fuse_vm0 else None),
                               out_boxes=((_vm0_c0_b, _vm0_c7_b, _vm0_c9_b) if _fuse_vm0 else None))
          x = fast_tgate3(x, (1.0 + mu[..., 5:6]).contiguous(), cache[0], mu[..., 3:4], cache[7], mu[..., 4:5],
                          da_acc=dc9_acc, da_emit=(not _fuse_m0),
                          db_acc=dc0_acc, db_emit=(dc0_acc is None or os.environ.get("RMS_BWD_ADD", "1") == "0"),
                          dc_acc=dc7_acc, dc_emit=(not _fuse_vm0),
                          out_boxes=((_m0_c9_b, _m0_c0_b, _m0_c7_b) if _fuse_vm0 else None))
          vg0 = mu[..., 6:7].expand(W_sh, T, H // 2)
          vg1 = mu[..., 7:8].expand(W_sh, T, H // 2)
          ve_g = Tensor.cat(vg0, vg1, dim=-1).reshape(W_sh, T, H, 1)
          aux_v = fast_tok_gate_add(v_mudd.reshape(W_sh, T, H, D), ve[i].reshape(W_sh, T, H, D), ve_g,
                                    dsrc_acc=dve10_acc.reshape(W_sh, T, H, D) if dve10_acc is not None else None,
                                    dsrc_init=False, dsrc_emit=True)
        elif i in self.ve_layers:
          gi = ve_gate_map[i]
          _dve_acc = {1: dve1_acc, 2: dve2_acc, 8: dve8_acc}.get(i)
          aux_v = fast_ve_gate(attn_in[..., :VALUE_EMBED_GATE_CHANNELS], ve[i], self.ve_gates[gi], H, dve_acc=_dve_acc, da6_box=_da6_box)
        else:
          aux_v = None

        qk_dim, v_dim = self.attn_dims[i]
        _dqkv_box: list[tuple[Tensor, Tensor]] | None = (
          [] if (training and _qkv_fp8 and (os.environ.get("FP8", "1") != "0") and (os.environ.get("FP8_QKV_BWD", "1") != "0")
                 and _arch0.startswith(("gfx12", "gfx94", "gfx95"))) else None
        )
        qkv = self._lin(attn_in, self.attn_qkv[i], f"attn_qkv_{i}", training, scale=None,
                        fp8=_qkv_fp8, dw_mode=dw_mode, acc_keep=acc_keep,
                        fp8_x_inv=(_qkv_x_inv if _qkv_x_inv > 0 else None),
                        x_fp8_pair=_attn_fp8_pair,
                        dy_bf8_box=_dqkv_box,
                        dx_box=(_lai_d9_box if (7 in cache and i == NUM_LAYERS - 1) else None))
        _dv_xsa_b = (dvxsa_acc.reshape(W_sh, T, H, v_dim)
                     if (i in XSA_LAYERS and dvxsa_acc is not None and v_dim == 128 and H * v_dim == self.model_dim)
                     else (dvxsa1_acc.reshape(W_sh, T, H, v_dim)
                           if (i in XSA_LAYERS and dvxsa1_acc is not None and v_dim == 64 and H * v_dim == self.model_dim // 2)
                           else None))
        _c3_qk_fp8 = (training and _arch0.startswith(("gfx94", "gfx95")) and T % 128 == 0
                      and os.environ.get("CDNA3_FA_FP8_V2", "1") != "0"
                      and os.environ.get("CDNA3_QKV_FP8", "1") != "0")
        _qk_meta: list[tuple[Tensor, Tensor, int]] | None = [] if _c3_qk_fp8 else None
        _dqk_box: list[tuple[Tensor, Tensor]] | None = [] if _c3_qk_fp8 else None
        if i in WIDE_QK_LAYERS:
          q, k, v = fast_qkv_prep(qkv, self.yarn_wide.cos, self.yarn_wide.sin, self.scalars[:, 2 * i],
                                  H, qk_dim, v_dim, paired=False, key_offset=True, aux_v=aux_v, dqkv_bf8_box=_dqkv_box, dv_add_buf=_dv_xsa_b,
                                  qk_fp8=_c3_qk_fp8, qk_meta_out=_qk_meta, dqk_box=_dqk_box)
          y = flash_attn_rdna3(q, k, v, doc_ids, self.fa_params_wide, fp8=training,
                               qk_meta=(_qk_meta[0] if _qk_meta else None), dqk_box=_dqk_box)
        elif i in self.paired_head_layers:
          assert i not in XSA_LAYERS and i not in ATTN_GATE_LAYERS
          q_p, k_p, v_p = fast_qkv_prep(qkv, self.yarn_paired.cos, self.yarn_paired.sin, self.scalars[:, 2 * i],
                                        H, qk_dim, v_dim, paired=True, key_offset=False, aux_v=aux_v, dqkv_bf8_box=_dqkv_box,
                                        qk_fp8=_c3_qk_fp8, qk_meta_out=_qk_meta, dqk_box=_dqk_box)
          y_p = flash_attn_rdna3(q_p, k_p, v_p, doc_ids_paired, self.fa_params_paired, fp8=training,
                                 qk_meta=(_qk_meta[0] if _qk_meta else None), dqk_box=_dqk_box)
          # PAIRED_HEAD_LAYERS (0,2,5) go straight into attn_o (column-permutation invariant under ANVIL!), so skip transpose!
          y = y_p.reshape(W_sh, T, H, v_dim)
        else:
          q, k, v = fast_qkv_prep(qkv, self.yarn_narrow.cos, self.yarn_narrow.sin, self.scalars[:, 2 * i],
                                  H, qk_dim, v_dim, paired=False, key_offset=False, aux_v=aux_v, dqkv_bf8_box=_dqkv_box, dv_add_buf=_dv_xsa_b,
                                  qk_fp8=_c3_qk_fp8, qk_meta_out=_qk_meta, dqk_box=_dqk_box)
          y = flash_attn_rdna3(q, k, v, doc_ids, self.fa_params_narrow, fp8=training,
                               qk_meta=(_qk_meta[0] if _qk_meta else None), dqk_box=_dqk_box)

        if i in XSA_LAYERS:
          y = fast_xsa(y, v, xsa_alphas[i], dv_acc=_dv_xsa_b)

        if i in ATTN_GATE_LAYERS:
          y = fast_tok_gate_mul(y, attn_gates[i].reshape(W_sh, T, H, 1))

        y = y.reshape(W_sh, T, H * v_dim).contiguous()
        _ao_fp8 = (os.environ.get("FP8_ATTN_O", "1") != "0")
        _ao_x_inv = float(os.environ.get("FP8_ATTN_O_X_INV", "0.0"))
        if mu is not None:
          attn_out = self._lin(y, self.attn_o[i], f"attn_o_{i}", training, scale=None,
                               fp8=_ao_fp8, dw_mode=dw_mode, acc_keep=acc_keep,
                               fp8_x_inv=(_ao_x_inv if (_ao_fp8 and _ao_x_inv > 0) else None))
          sa_o = self.scalars[:, 2 * i + 1:2 * i + 2]
          x = fast_tgate3(x, mu[..., 8:9], attn_out, fast_scale_bf16(mu[..., 9:10], sa_o), cache[0], mu[..., 10:11],
                          dc_acc=dc0_acc, dc_emit=False)
          if x0_bigram is not None:
            x = fast_tok_gate_add(x, x0_bigram, mu[..., 11:12], dsrc_acc=dbg_acc, dsrc_init=True, dsrc_emit=False)
        else:
          x = self._lin(y, self.attn_o[i], f"attn_o_{i}", training, scale=None,
                        fp8=_ao_fp8, dw_mode=dw_mode, acc_keep=acc_keep,
                        resid_x=x, resid_a=self.resid_lambdas[:, i, 0],
                        post_c=self.scalars[:, 2 * i + 1] * self.post_lambdas[:, i, 0],
                        fp8_x_inv=(_ao_x_inv if (_ao_fp8 and _ao_x_inv > 0) else None),
                        drx_acc=drx_acc if use_attn_drx else None)
          if i in X0_INJECT_LAYERS and x0_bigram is not None and i in BIGRAM_INJECT_LAYERS and i != 0:
            x = fast_tgate_add2(x, x0, x0_gates[i], x0_bigram, bg_gates[i],
                                da_acc=dx0_acc, da_init=(i == 7), da_emit=(i == 0 and not _fuse_mg0),
                                db_acc=dbg_acc, db_init=False, db_emit=False)
          else:
            if i in X0_INJECT_LAYERS:
              x = fast_tok_gate_add(x, x0, x0_gates[i], dsrc_acc=dx0_acc, dsrc_init=(i == 7), dsrc_emit=(i == 0 and not _fuse_mg0))
            if x0_bigram is not None and i in BIGRAM_INJECT_LAYERS and i != 0:
              x = fast_tok_gate_add(x, x0_bigram, bg_gates[i], dsrc_acc=dbg_acc, dsrc_init=False, dsrc_emit=False)

      # --- MLP Sublayer ---
      if i in NO_MLP_LAYERS:
        if not (i not in self.attn_layers and i in X0_INJECT_LAYERS and not (x0_bigram is not None and i in BIGRAM_INJECT_LAYERS and i != 0)):
          x = fast_scale_bf16(x, self.resid_lambdas[:, i, 1])
        cache[i] = x
        continue

      if mu is not None:
        use_mlp_drx = (drx_acc is not None and os.environ.get("RMS_BWD_ADD", "1") != "0")
        mlp_in = rms_norm(x, dx_add_buf=drx_acc if use_mlp_drx else None,
                          dy_add_buf=dmlp10_acc if (dmlp10_acc is not None and use_mlp_drx) else None).contiguous()
        mlp_out = self._mlp(mlp_in.contiguous_backward(), i, training=training, dw_mode=dw_mode, acc_keep=acc_keep)
        x = fast_tgate2(x, mu[..., 12:13], mlp_out, mu[..., 13:14], da_acc=drx_acc if use_mlp_drx else None)
      elif i == PARALLEL_MLP_LAYER and self.use_parallel_mlp:
        use_mlp_drx = (drx_acc is not None and os.environ.get("RMS_BWD_ADD", "1") != "0")
        _dmlp8_box: list[Tensor] | None = ([] if (training and use_mlp_drx and dw_mode == "accum" and os.environ.get("FUSED_MLP_FP8", "1") != "0") else None)
        mlp_in = rms_norm(x, dx_add_buf=drx_acc if use_mlp_drx else None, dy_add_box=_dmlp8_box).contiguous()
        mlp_out = self._mlp(mlp_in.contiguous_backward(), i, training=training, scale=None, dw_mode=dw_mode, acc_keep=acc_keep)
        p_out = self._mlp(mlp_in.contiguous_backward().contiguous_backward(), 11, training=training, scale=None, dw_mode=dw_mode, acc_keep=acc_keep, dx_box=_dmlp8_box)
        x = fast_lincomb2_add(x, mlp_out, p_out, self.resid_lambdas[:, i, 1], self.post_lambdas[:, i, 1], dx_acc=drx_acc if use_mlp_drx else None)
      else:
        x = self._mlp(x.contiguous(), i, training=training, scale=None, norm_in=True, dw_mode=dw_mode, acc_keep=acc_keep,
                      resid_a=self.resid_lambdas[:, i, 1], post_c=self.post_lambdas[:, i, 1])

      if i in (3, 7):
        cache[i] = x

    # Post-loop 10-source grouped MUDD mix (100% WMMA + single-pass HIP kernel -> -18ms/step!)
    assert late_attn_in is not None
    sources = [cache[0], cache[7], cache[9], ve[1], cache[3], ve[2], ve[10], ve[8], mlp_in, late_attn_in]
    h_m1 = fast_gelu(fast_linear_bf16(x, self.mudd1_w1, fp8=_mudd_fp8,
                                      dx_acc=dxm1_acc if _fuse_m1 else None, dx_acc_add=True, dx_emit=True))
    mu_post = fast_bias_scale(fast_linear_bf16(h_m1.contiguous_backward(), self.mudd1_w2, fp8=False), self.mudd1_b2, self._mudd_scale, 16)
    deltas_flat = fast_linear_bf16(h_m1, self.mudd1_w2g, fp8=False, scale=self._mudd_scale)
    deltas = deltas_flat[..., :len(sources) * self.mudd_groups].reshape(W_sh, T, len(sources), self.mudd_groups)
    coef10 = (mu_post[..., :10].unsqueeze(-1) + deltas).contiguous()
    _m10_accs = ({0: dc0_acc, 1: dc7_acc, 2: dc9_acc, 3: dve1_acc, 4: dc3_acc, 5: dve2_acc, 6: dve10_acc, 7: dve8_acc,
                  **({8: dmlp10_acc} if (dmlp10_acc is not None and os.environ.get("RMS_BWD_ADD", "1") != "0") else {}),
                  **({9: dlai_acc} if (dlai_acc is not None and os.environ.get("RMS_BWD_ADD", "1") != "0") else {})}
                 if (dc0_acc is not None and dc7_acc is not None and dc9_acc is not None and dc3_acc is not None
                     and dve10_acc is not None and dve1_acc is not None and dve2_acc is not None and dve8_acc is not None) else None)
    mixed = fast_mudd_mix10(x, coef10, sources, dsrc_accs=_m10_accs, dx_out_buf=(dxm1_acc if _fuse_m1 else None))
    return rms_norm(mixed).contiguous()

  def forward_train_loss(self, input_seq: Tensor, target_pos: Tensor, prefix_pos: Tensor,
                         doc_ids: Tensor, loss_weights: Tensor, cand_meta: Tensor,
                         candidates: Tensor | None = None,
                         ngram_cache: Tensor | None = None, ngram_slots: Tensor | None = None,
                         ngram_signs: Tensor | None = None, ngram_grad_buf: Tensor | None = None,
                         input_order: Tensor | None = None, ngram_order: Tensor | None = None,
                         dw_mode: str = "allreduce", acc_keep: Tensor | None = None) -> Tensor:
    h = self.forward_body(input_seq, doc_ids, ngram_cache, ngram_slots, ngram_signs, ngram_grad_buf,
                          training=True, input_order=input_order, ngram_order=ngram_order,
                          dw_mode=dw_mode, acc_keep=acc_keep)
    W_sh, T, dim = h.shape
    if candidates is not None:
      if candidates.ndim == 2:
        w_cand = fast_gather_unique_sharded(self.lm_head, candidates, self.lm_grad_acc, self.lm_sink, cand_meta=cand_meta)
        return fused_lm_head_ce_fp8(h, w_cand, target_pos.reshape(W_sh * T), prefix_pos.reshape(W_sh * T), loss_weights, cand_meta)
      else:
        h_flat = h.reshape(W_sh * T, dim)
        w_cand = fast_gather_unique(self.lm_head, candidates)
        return fused_lm_head_ce_fp8(h_flat, w_cand, target_pos.reshape(W_sh * T), prefix_pos.reshape(W_sh * T), loss_weights, cand_meta)
    # Single-slab zero-allreduce full 50,304-vocab softmax (T<=65536 on gfx94*, T<=16384 on gfx12*)
    from tinygrad import Device
    _arch = Device[self.gpus[0]].renderer.target.arch
    _max_slab = 65536 if _arch.startswith(("gfx94", "gfx95")) else 16384
    if T <= _max_slab:
      return fused_lm_head_ce_fp8(h.reshape(W_sh * T, dim), self.lm_head,
                                  target_pos.reshape(W_sh * T), prefix_pos.reshape(W_sh * T),
                                  loss_weights, cand_meta, grad_acc=self.lm_grad_acc, sink=self.lm_sink)
    n_slabs = max(2, (T + _max_slab - 1) // _max_slab)
    step = T // n_slabs
    losses = []
    for s_i in range(n_slabs):
      lo, hi = s_i * step, (s_i + 1) * step
      losses.append(fused_lm_head_ce_fp8(
        h[:, lo:hi, :].contiguous().reshape(W_sh * step, dim), self.lm_head,
        target_pos[:, lo:hi].contiguous().reshape(W_sh * step),
        prefix_pos[:, lo:hi].contiguous().reshape(W_sh * step), loss_weights, cand_meta,
        grad_acc=self.lm_grad_acc, sink=self.lm_sink,
      ))
    return Tensor.stack(*losses).mean()

  def forward_val_slab(self, h_sl: Tensor, inp_sl: Tensor, tgt_sl: Tensor,
                       vm_sl: Tensor | None = None, canon_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    W_sh, T_sl, _ = h_sl.shape
    raw = fast_linear_bf16(h_sl, self.lm_head, fp8=False)
    logits = (23.0 * ((raw + 5.0) * (1.0 / 7.5)).sigmoid()).float()
    ce_raw = logits.sparse_categorical_crossentropy(tgt_sl, reduction="none")
    l_raw = (ce_raw * vm_sl).sum() if vm_sl is not None else ce_raw.mean()
    if canon_mask is not None:
      packed = canon_mask[inp_sl]
      dropped = (((packed.unsqueeze(-1) >> self.bit_shifts) & 1) != 0).reshape(W_sh, T_sl, self.vocab_size)
      logits_m = dropped.where(-60.0, logits)
      ce_m = logits_m.sparse_categorical_crossentropy(tgt_sl, reduction="none")
      l_m = (ce_m * vm_sl).sum() if vm_sl is not None else ce_m.mean()
      return l_raw, l_m
    return l_raw, l_raw

  def forward_val_loss(self, input_seq: Tensor, target_seq: Tensor, doc_ids: Tensor,
                       ngram_cache: Tensor | None = None, ngram_slots: Tensor | None = None,
                       ngram_signs: Tensor | None = None, canon_mask: Tensor | None = None,
                       valid_mask: Tensor | None = None, slab_rows: int = 2048) -> tuple[Tensor, Tensor]:
    h = self.forward_body(input_seq, doc_ids, ngram_cache, ngram_slots, ngram_signs, None, training=False)
    W_sh, T, dim = h.shape
    raw_losses, masked_losses = [], []
    shifts = self.bit_shifts if canon_mask is not None else None
    for lo in range(0, T, slab_rows):
      hi = min(lo + slab_rows, T)
      raw = fast_linear_bf16(h[:, lo:hi, :], self.lm_head, fp8=False)
      logits = (23.0 * ((raw + 5.0) * (1.0 / 7.5)).sigmoid()).float()
      tgt_sl = target_seq[:, lo:hi]
      ce_raw = logits.sparse_categorical_crossentropy(tgt_sl, reduction="none")
      if valid_mask is not None:
        vm = valid_mask[:, lo:hi]
        l_raw = (ce_raw * vm).sum()
      else:
        l_raw = ce_raw.mean()
      raw_losses.append(l_raw)
      if canon_mask is not None and shifts is not None:
        packed = canon_mask[input_seq[:, lo:hi]]
        dropped = (((packed.unsqueeze(-1) >> shifts) & 1) != 0).reshape(W_sh, hi - lo, self.vocab_size)
        logits_m = dropped.where(-60.0, logits)
        ce_m = logits_m.sparse_categorical_crossentropy(tgt_sl, reduction="none")
        masked_losses.append((ce_m * valid_mask[:, lo:hi]).sum() if valid_mask is not None else ce_m.mean())
      else:
        masked_losses.append(l_raw)
    if valid_mask is not None:
      raw_out = raw_losses[0] if len(raw_losses) == 1 else Tensor.stack(*raw_losses).sum()
      if canon_mask is None:
        return raw_out, raw_out
      masked_out = masked_losses[0] if len(masked_losses) == 1 else Tensor.stack(*masked_losses).sum()
      return raw_out, masked_out
    raw_out = raw_losses[0] if len(raw_losses) == 1 else Tensor.stack(*raw_losses).mean()
    if canon_mask is None:
      return raw_out, raw_out
    masked_out = masked_losses[0] if len(masked_losses) == 1 else Tensor.stack(*masked_losses).mean()
    return raw_out, masked_out
