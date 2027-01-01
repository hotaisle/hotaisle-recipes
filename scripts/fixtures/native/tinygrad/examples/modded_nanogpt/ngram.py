"""Sharded Hashed Bigram + Trigram N-gram Embedding Table on 4x 7900XTX GPUs in tinygrad.

Holds up to 32M+ rows x 768 bf16 sharded evenly across all GPUs, with lazy-replay row-RMS
sparse Adam (beta1=0, 1 fp32 scalar per row, cautious weight decay).

All 4 GPUs execute gather, SDMA P2P ring transfer, and cache-copy / scatter-add in parallel
via separate @TinyJit graphs (strictly ordered across compute & SDMA queues, zero races!).
"""
from __future__ import annotations
import concurrent.futures, ctypes, functools, math, os
import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.uop.ops import UOp
from tinygrad.codegen.allreduce import _can_p2p_allreduce

_NG_H2D_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)
_NG_BAR_ADDRS: dict[int, int | None] = {}

def _bar_addr(buf: Buffer) -> int | None:
  k = id(buf)
  if k not in _NG_BAR_ADDRS:
    hmv = buf.ensure_allocated()._host_mv()
    _NG_BAR_ADDRS[k] = ctypes.addressof(ctypes.c_char.from_buffer(hmv)) if hmv is not None else None
  return _NG_BAR_ADDRS[k]
from examples.modded_nanogpt.data import CyclePlan, prepare_ngram_cycle_np
from examples.modded_nanogpt.kernels import (
  _row_gather_bf16_prg, _row_gather_i8_prg, _row_scatter_add_prg, _slice_f32_bf16_prg,
  _copy_cache_prg, _ngram_adam_prg, _ngram_adam_i8_prg,
  _row_gather_pack_i8_prg, _copy_cache_unpack_i8_prg, _slice_quant_i8_zero_prg,
  _row_scatter_add_unpack_i8_prg, _row_scatter_add_direct_zero_prg,
  _ensure_xgmi_mapped, _xgmi_ngram_pull_i8_prg, _xgmi_ngram_scatter_add_fused_prg, _fast_zero_rows_bf16_prg,
)

CHUNK_BUCKETS = (4096, 8192, 12288, 16384, 20480, 24576, 32768, 40960, 49152, 65536, 98304, 131072, 196608, 262144)
OWNER_BUCKETS = (8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, 327680, 393216, 524288)

def _pick_bucket(n: int, buckets: tuple[int, ...]) -> int:
  for b in buckets:
    if n <= b: return b
  raise ValueError(f"rows {n} exceeds max bucket {buckets[-1]}")

def _single_gpu_bar_tensor(g: str, shape: tuple[int, ...], dtype, fill_val: float | int = 0) -> Tensor:
  nbytes = int(np.prod(shape)) * dtype.itemsize
  try:
    buf = Buffer(g, nbytes, options=BufferSpec(host=True)).allocate()
  except Exception:
    buf = Buffer(g, nbytes, options=BufferSpec(cpu_access=True, uncached=True)).allocate()
  hmv = buf._host_mv()
  if hmv is not None:
    arr = np.full(shape, fill_val, dtype=dtype.fmt if dtype.fmt else np.float32)
    ctypes.memmove(ctypes.addressof(ctypes.c_char.from_buffer(hmv)), arr.ctypes.data, arr.nbytes)
  return Tensor(UOp.from_buffer(buf, dtype)).reshape(shape)

def _single_gpu_view(sharded_t: Tensor, r: int, local_shape: tuple[int, ...]) -> Tensor:
  buf = sharded_t.uop.buffer.bufs[r]
  return Tensor(UOp.from_buffer(buf, sharded_t.dtype)).reshape(local_shape)

class ShardedNgramTable:
  def __init__(self, gpus: tuple[str, ...], vocab_size: int = 12_000_000, dim: int = 768,
               max_cache_rows: int = 262_144, max_chunk_rows: int = 131_072, max_owner_rows: int = 262_144,
               max_events: int = 4096, int8_table: bool = True):
    self.gpus = gpus
    self.world_size = len(gpus)
    assert vocab_size % self.world_size == 0
    self.vocab_size = vocab_size
    self.dim = dim
    self.rows_per_gpu = vocab_size // self.world_size
    self.max_cache_rows = max_cache_rows
    self.max_chunk_rows = max_chunk_rows
    self.max_owner_rows = max_owner_rows
    self.int8_table = int8_table
    self.arch = Device[gpus[0]].renderer.target.arch

    sh_dt = dtypes.int8 if int8_table else dtypes.bfloat16
    self.shards = [Tensor.zeros(self.rows_per_gpu, dim, dtype=sh_dt, device=g) for g in gpus]
    self.row_scales = [Tensor.zeros(self.rows_per_gpu, dtype=dtypes.float32, device=g) for g in gpus] if int8_table else []
    self.exp_avg_sq = [Tensor.zeros(self.rows_per_gpu, dtype=dtypes.float32, device=g) for g in gpus]
    self.last_event = [Tensor.zeros(self.rows_per_gpu, dtype=dtypes.int32, device=g) for g in gpus]
    self.beta2_hist_cpu = np.zeros(max_events + 2, dtype=np.float32)
    self.beta2_hist = [_single_gpu_bar_tensor(g, (max_events + 2,), dtypes.float32, 0.0) for g in gpus]

    self.cache = Tensor(Tensor.zeros(max_cache_rows, dim, dtype=dtypes.bfloat16, device=gpus).contiguous().uop.unshard(0), dtype=dtypes.bfloat16, device=gpus)
    self.grad_per_slot = Tensor(Tensor.zeros(max_cache_rows, dim, dtype=dtypes.bfloat16, device=gpus).contiguous().uop.unshard(0), dtype=dtypes.bfloat16, device=gpus)
    # Zero-initialized reusable scratch buffers: packed INT8+scale (D+16 bytes/row = 2x less P2P traffic!) when int8_table=True
    self.p2p_i8 = bool(int8_table)
    self.use_xgmi = (self.world_size > 1 and int8_table and self.arch.startswith(("gfx94", "gfx95"))
                     and os.environ.get("XGMI_P2P", "1") != "0" and os.environ.get("XGMI_NGRAM", "1") != "0")
    self.use_fused_ring = (self.world_size > 1 and not self.use_xgmi and os.environ.get("FUSED_RING_NGRAM", "1") != "0")
    self.use_ring_p2p = (self.use_fused_ring and _can_p2p_allreduce(gpus))
    self.use_async_stage = (self.use_xgmi or self.use_fused_ring)
    self.p2p_stride = (dim + 16) if self.p2p_i8 else dim
    p2p_dt = dtypes.int8 if self.p2p_i8 else dtypes.bfloat16
    self.p2p_row_bytes = self.p2p_stride * p2p_dt.itemsize
    self.gather_buf = [] if self.use_xgmi else [Tensor.zeros(self.max_chunk_rows, self.p2p_stride, dtype=p2p_dt, device=g) for g in gpus]
    self.recv_buf = [] if (self.use_xgmi or self.use_ring_p2p) else [Tensor.zeros(self.max_chunk_rows, self.p2p_stride, dtype=p2p_dt, device=g) for g in gpus]
    self.owner_grad_buf = [Tensor.zeros(self.max_owner_rows, dim, dtype=dtypes.bfloat16, device=g) for g in gpus]
    Tensor.realize(*self.shards, *self.row_scales, *self.exp_avg_sq, *self.last_event, self.cache, self.grad_per_slot,
                   *self.gather_buf, *self.recv_buf, *self.owner_grad_buf)
    self.cache_views = [_single_gpu_view(self.cache, r, (max_cache_rows, dim)) for r in range(self.world_size)]
    self.grad_views = [_single_gpu_view(self.grad_per_slot, r, (max_cache_rows, dim)) for r in range(self.world_size)]
    self.ids_buf = [_single_gpu_bar_tensor(g, (self.max_owner_rows,), dtypes.int32, 0) for g in gpus]
    self.meta_buf = [_single_gpu_bar_tensor(g, (2,), dtypes.int32, 0) for g in gpus]
    self.meta2_buf = [_single_gpu_bar_tensor(g, (2,), dtypes.int32, 0) for g in gpus]
    self.hparams_buf = [_single_gpu_bar_tensor(g, (6,), dtypes.float32, 0.0) for g in gpus]
    self._id_pad_cpu = np.zeros(self.max_owner_rows, dtype=np.int32)
    if self.use_xgmi:
      self.max_upd_ids = max(self.max_cache_rows + 131072, self.max_owner_rows * 2)
      self.ids_pull_banks = [[_single_gpu_bar_tensor(g, (self.max_cache_rows,), dtypes.int32, 0) for g in gpus] for _ in range(2)]
      self.cuts_pull_banks = [[_single_gpu_bar_tensor(g, (self.world_size + 1,), dtypes.int32, 0) for g in gpus] for _ in range(2)]
      self.ids_pull_buf = self.ids_pull_banks[0]
      self.cuts_pull_buf = self.cuts_pull_banks[0]
      self.ids_upd_buf = [_single_gpu_bar_tensor(g, (self.max_upd_ids,), dtypes.int32, 0) for g in gpus]
      self.meta_upd_buf = [_single_gpu_bar_tensor(g, (self.world_size * 3,), dtypes.int32, 0) for g in gpus]
    elif self.use_fused_ring:
      W = self.world_size
      self._ring_pull_ids = [[_single_gpu_bar_tensor(g, (self.max_chunk_rows,), dtypes.int32, 0) for g in gpus] for _ in range(W)]
      self._ring_pull_m1 = [[_single_gpu_bar_tensor(g, (2,), dtypes.int32, 0) for g in gpus] for _ in range(W)]
      self._ring_pull_m2 = [[_single_gpu_bar_tensor(g, (2,), dtypes.int32, 0) for g in gpus] for _ in range(W)]
      self._ring_upd_ids = [[_single_gpu_bar_tensor(g, (self.max_chunk_rows,), dtypes.int32, 0) for g in gpus] for _ in range(W)]
      self._ring_upd_m1 = [[_single_gpu_bar_tensor(g, (2,), dtypes.int32, 0) for g in gpus] for _ in range(W)]
      self._ring_upd_m2 = [[_single_gpu_bar_tensor(g, (2,), dtypes.int32, 0) for g in gpus] for _ in range(W)]
      self._ring_pull_jits: dict[int, TinyJit] = {}
      self._ring_upd_jits: dict[int, TinyJit] = {}
      self._ring_pull_max_n: int = 0
      self._ring_upd_max_n: int = 0

    self.event_idx = 0
    self._zero_in_flight = False
    self._pull_bank = 0
    self._upd_stage_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    self._upd_stage_fut: concurrent.futures.Future | None = None
    self._upd_staged_ev: int = -1
    self._pull_stage_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    self._pull_stage_fut: concurrent.futures.Future | None = None
    self._pull_staged_plan: CyclePlan | None = None
    self._pull_staged_bank: int = -1
    self.bounds = np.arange(self.world_size + 1, dtype=np.int32) * self.rows_per_gpu

    self._p2p_jits: dict[tuple[int, int], TinyJit] = {}
    self._build_fixed_jits()

  def _build_fixed_jits(self):
    W, D, arch = self.world_size, self.dim, self.arch
    max_chunk, max_owner = self.max_chunk_rows, self.max_owner_rows

    @TinyJit(capture_first=True)
    def _jit_gather_direct():
      outs = [
        (Tensor.custom_kernel(
          self.cache_views[p], self.shards[p], self.row_scales[p], self.ids_buf[p], self.meta_buf[p],
          fxn=functools.partial(_row_gather_i8_prg, arch=arch, max_n=max_chunk, D=D)
        )[0] if self.int8_table else Tensor.custom_kernel(
          self.cache_views[p], self.shards[p], self.ids_buf[p], self.meta_buf[p],
          fxn=functools.partial(_row_gather_bf16_prg, arch=arch, max_n=max_chunk, D=D)
        )[0])
        for p in range(W)
      ]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_gather_to_buf():
      outs = [
        (Tensor.custom_kernel(
          self.gather_buf[p], self.shards[p], self.row_scales[p], self.ids_buf[p], self.meta_buf[p],
          fxn=functools.partial(_row_gather_pack_i8_prg, arch=arch, max_n=max_chunk, D=D)
        )[0] if self.p2p_i8 else Tensor.custom_kernel(
          self.gather_buf[p], self.shards[p], self.ids_buf[p], self.meta_buf[p],
          fxn=functools.partial(_row_gather_bf16_prg, arch=arch, max_n=max_chunk, D=D)
        )[0])
        for p in range(W)
      ]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_copy_cache():
      outs = [
        Tensor.custom_kernel(
          self.cache_views[r], self.recv_buf[r], self.meta2_buf[r],
          fxn=functools.partial(_copy_cache_unpack_i8_prg if self.p2p_i8 else _copy_cache_prg, arch=arch, max_n=max_chunk, D=D)
        )[0]
        for r in range(W)
      ]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_zero_owner_grad():
      Tensor.realize(*[self.owner_grad_buf[p].assign(Tensor.zeros_like(self.owner_grad_buf[p])) for p in range(W)])

    @TinyJit(capture_first=True)
    def _jit_slice_grad():
      outs = [
        Tensor.custom_kernel(
          self.gather_buf[r], self.grad_views[r], self.meta_buf[r],
          fxn=functools.partial(_slice_quant_i8_zero_prg if self.p2p_i8 else _slice_f32_bf16_prg, arch=arch, max_n=max_chunk, D=D)
        )[0]
        for r in range(W)
      ]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_scatter_self():
      outs = [
        Tensor.custom_kernel(
          self.owner_grad_buf[p], self.grad_views[p], self.ids_buf[p], self.meta_buf[p],
          fxn=functools.partial(_row_scatter_add_direct_zero_prg, arch=arch, max_n=max_chunk, D=D)
        )[0]
        for p in range(W)
      ]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_scatter_recv():
      outs = [
        Tensor.custom_kernel(
          self.owner_grad_buf[p], self.recv_buf[p], self.ids_buf[p], self.meta2_buf[p],
          fxn=functools.partial(_row_scatter_add_unpack_i8_prg if self.p2p_i8 else _row_scatter_add_prg, arch=arch, max_n=max_chunk, D=D)
        )[0]
        for p in range(W)
      ]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_ngram_adam():
      outs = []
      for p in range(W):
        if self.int8_table:
          sh_out, rs_out, eas_out, le_out = Tensor.custom_kernel(
            self.shards[p], self.row_scales[p], self.exp_avg_sq[p], self.last_event[p],
            self.ids_buf[p], self.owner_grad_buf[p], self.beta2_hist[p], self.hparams_buf[p],
            fxn=functools.partial(_ngram_adam_i8_prg, arch=arch, max_n=max_owner, D=D)
          )[:4]
          outs += [sh_out, rs_out, eas_out, le_out]
        else:
          sh_out, eas_out, le_out = Tensor.custom_kernel(
            self.shards[p], self.exp_avg_sq[p], self.last_event[p],
            self.ids_buf[p], self.owner_grad_buf[p], self.beta2_hist[p], self.hparams_buf[p],
            fxn=functools.partial(_ngram_adam_prg, arch=arch, max_n=max_owner, D=D)
          )[:3]
          outs += [sh_out, eas_out, le_out]
      Tensor.realize(*outs)

    @TinyJit(capture_first=True)
    def _jit_zero_slot_grad():
      self.grad_per_slot.assign(Tensor.zeros_like(self.grad_per_slot)).realize()

    self._jit_gather_direct = _jit_gather_direct
    self._jit_gather_to_buf = _jit_gather_to_buf
    self._jit_copy_cache = _jit_copy_cache
    self._jit_zero_owner_grad = _jit_zero_owner_grad
    self._jit_slice_grad = _jit_slice_grad
    self._jit_scatter_self = _jit_scatter_self
    self._jit_scatter_recv = _jit_scatter_recv
    self._jit_ngram_adam = _jit_ngram_adam
    self._jit_zero_slot_grad = _jit_zero_slot_grad
    if self.use_xgmi:
      pull_vas = []
      for r in range(W):
        dst_dev = self.gpus[r]
        sh_vas = tuple(int(self.shards[p].uop.buffer._buf) if p == r else _ensure_xgmi_mapped(self.shards[p].uop.buffer, dst_dev) for p in range(W))
        sc_vas = tuple(int(self.row_scales[p].uop.buffer._buf) if p == r else _ensure_xgmi_mapped(self.row_scales[p].uop.buffer, dst_dev) for p in range(W))
        pull_vas.append((sh_vas, sc_vas))
      upd_vas = []
      for p in range(W):
        dst_dev = self.gpus[p]
        g_vas = tuple(
          int(self.grad_views[(p + d) % W].uop.buffer._buf) if d == 0 else _ensure_xgmi_mapped(self.grad_views[(p + d) % W].uop.buffer, dst_dev)
          for d in range(W)
        )
        upd_vas.append(g_vas)

      def _mk_pull_jit(bank: int):
        ids_b = self.ids_pull_banks[bank]
        cuts_b = self.cuts_pull_banks[bank]
        @TinyJit(capture_first=True)
        def _jit_xgmi_pull():
          outs = [
            Tensor.custom_kernel(
              self.cache_views[r], ids_b[r], cuts_b[r],
              fxn=functools.partial(_xgmi_ngram_pull_i8_prg, arch=arch, W=W, D=D,
                                    shard_vas=pull_vas[r][0], scale_vas=pull_vas[r][1])
            )[0]
            for r in range(W)
          ]
          Tensor.realize(*outs)
        return _jit_xgmi_pull

      def _mk_zero_jit(bank: int):
        cuts_b = self.cuts_pull_banks[bank]
        @TinyJit(capture_first=True)
        def _jit_xgmi_zero_slot_grad():
          outs = [
            Tensor.custom_kernel(
              self.grad_views[r], cuts_b[r],
              fxn=functools.partial(_fast_zero_rows_bf16_prg, arch=arch, D=D, W=W)
            )[0]
            for r in range(W)
          ]
          Tensor.realize(*outs)
        return _jit_xgmi_zero_slot_grad

      @TinyJit(capture_first=True)
      def _jit_xgmi_update():
        outs = []
        for p in range(W):
          og = Tensor.custom_kernel(
            self.owner_grad_buf[p], self.ids_upd_buf[p], self.meta_upd_buf[p],
            fxn=functools.partial(_xgmi_ngram_scatter_add_fused_prg, arch=arch, W=W, D=D, grad_vas=upd_vas[p])
          )[0]
          sh_out, rs_out, eas_out, le_out = Tensor.custom_kernel(
            self.shards[p], self.row_scales[p], self.exp_avg_sq[p], self.last_event[p],
            self.ids_buf[p], og, self.beta2_hist[p], self.hparams_buf[p],
            fxn=functools.partial(_ngram_adam_i8_prg, arch=arch, max_n=max_owner, D=D)
          )[:4]
          outs += [sh_out, rs_out, eas_out, le_out]
        Tensor.realize(*outs)

      self._jit_xgmi_pull_banks = [_mk_pull_jit(0), _mk_pull_jit(1)]
      self._jit_xgmi_zero_banks = [_mk_zero_jit(0), _mk_zero_jit(1)]
      self._jit_xgmi_pull = self._jit_xgmi_pull_banks[0]
      self._jit_xgmi_update = _jit_xgmi_update
      self._jit_xgmi_zero_slot_grad = self._jit_xgmi_zero_banks[0]

  def _get_p2p_jit(self, d: int, bucket: int) -> TinyJit:
    """Strictly-ordered parallel multi-GPU SDMA P2P transfer: gather_buf[p][:bucket] -> recv_buf[(p+d)%W][:bucket]."""
    key = (d, bucket)
    if key not in self._p2p_jits:
      W, st = self.world_size, self.p2p_stride
      p2p_dt = dtypes.int8 if self.p2p_i8 else dtypes.bfloat16
      nbytes = bucket * self.p2p_row_bytes
      g_slices = [Tensor(UOp.from_buffer(self.gather_buf[p].uop.buffer.view(nbytes, 0).ensure_allocated(),
                                         p2p_dt)).reshape(bucket, st) for p in range(W)]
      r_slices = [Tensor(UOp.from_buffer(self.recv_buf[r].uop.buffer.view(nbytes, 0).ensure_allocated(),
                                         p2p_dt)).reshape(bucket, st) for r in range(W)]

      @TinyJit(capture_first=True)
      def _p2p_ring():
        p2p_outs = [r_slices[(p + d) % W].assign(g_slices[p].to(self.gpus[(p + d) % W])) for p in range(W)]
        Tensor.realize(*p2p_outs)

      self._p2p_jits[key] = _p2p_ring
    return self._p2p_jits[key]

  def _get_ring_pull_jit(self, bucket: int) -> TinyJit:
    """Single fused multi-round pull JIT (Round 0 + Rounds 1..W-1 SDMA ring, zero inter-round CPU sync!)."""
    if bucket not in self._ring_pull_jits:
      W, D, arch = self.world_size, self.dim, self.arch
      max_chunk = self.max_chunk_rows

      @TinyJit(capture_first=True)
      def _fused_pull():
        outs0 = [
          (Tensor.custom_kernel(
            self.cache_views[p], self.shards[p], self.row_scales[p], self._ring_pull_ids[0][p], self._ring_pull_m1[0][p],
            fxn=functools.partial(_row_gather_i8_prg, arch=arch, max_n=max_chunk, D=D)
          )[0] if self.int8_table else Tensor.custom_kernel(
            self.cache_views[p], self.shards[p], self._ring_pull_ids[0][p], self._ring_pull_m1[0][p],
            fxn=functools.partial(_row_gather_bf16_prg, arch=arch, max_n=max_chunk, D=D)
          )[0])
          for p in range(W)
        ]
        Tensor.realize(*outs0)
        for d in range(1, W):
          g_outs = [
            (Tensor.custom_kernel(
              self.gather_buf[p], self.shards[p], self.row_scales[p], self._ring_pull_ids[d][p], self._ring_pull_m1[d][p],
              fxn=functools.partial(_row_gather_pack_i8_prg, arch=arch, max_n=max_chunk, D=D)
            )[0] if self.p2p_i8 else Tensor.custom_kernel(
              self.gather_buf[p], self.shards[p], self._ring_pull_ids[d][p], self._ring_pull_m1[d][p],
              fxn=functools.partial(_row_gather_bf16_prg, arch=arch, max_n=max_chunk, D=D)
            )[0])
            for p in range(W)
          ]
          Tensor.realize(*g_outs)
          if self.use_ring_p2p:
            cc_outs = [
              Tensor.custom_kernel(
                self.cache_views[r], self.gather_buf[(r - d) % W], self._ring_pull_m2[d][r],
                fxn=functools.partial(_copy_cache_unpack_i8_prg if self.p2p_i8 else _copy_cache_prg, arch=arch, max_n=max_chunk, D=D, p2p=True)
              )[0]
              for r in range(W)
            ]
            Tensor.realize(*cc_outs)
          else:
            p2p_outs = [self.recv_buf[(p + d) % W][:bucket].assign(self.gather_buf[p][:bucket].to(self.gpus[(p + d) % W])) for p in range(W)]
            Tensor.realize(*p2p_outs)
            cc_outs = [
              Tensor.custom_kernel(
                self.cache_views[r], self.recv_buf[r], self._ring_pull_m2[d][r],
                fxn=functools.partial(_copy_cache_unpack_i8_prg if self.p2p_i8 else _copy_cache_prg, arch=arch, max_n=max_chunk, D=D)
              )[0]
              for r in range(W)
            ]
            Tensor.realize(*cc_outs)

      self._ring_pull_jits[bucket] = _fused_pull
    return self._ring_pull_jits[bucket]

  def _get_ring_upd_jit(self, bucket: int) -> TinyJit:
    """Single fused multi-round update + sparse Adam JIT (zero inter-round CPU sync!)."""
    if bucket not in self._ring_upd_jits:
      W, D, arch = self.world_size, self.dim, self.arch
      max_chunk, max_owner = self.max_chunk_rows, self.max_owner_rows

      @TinyJit(capture_first=True)
      def _fused_upd():
        outs0 = [
          Tensor.custom_kernel(
            self.owner_grad_buf[p], self.grad_views[p], self._ring_upd_ids[0][p], self._ring_upd_m1[0][p],
            fxn=functools.partial(_row_scatter_add_direct_zero_prg, arch=arch, max_n=max_chunk, D=D)
          )[0]
          for p in range(W)
        ]
        Tensor.realize(*outs0)
        for d in range(1, W):
          sg_outs = [
            Tensor.custom_kernel(
              self.gather_buf[r], self.grad_views[r], self._ring_upd_m1[d][r],
              fxn=functools.partial(_slice_quant_i8_zero_prg if self.p2p_i8 else _slice_f32_bf16_prg, arch=arch, max_n=max_chunk, D=D)
            )[0]
            for r in range(W)
          ]
          Tensor.realize(*sg_outs)
          if self.use_ring_p2p:
            sr_outs = [
              Tensor.custom_kernel(
                self.owner_grad_buf[p], self.gather_buf[(p - d) % W], self._ring_upd_ids[d][p], self._ring_upd_m2[d][p],
                fxn=functools.partial(_row_scatter_add_unpack_i8_prg if self.p2p_i8 else _row_scatter_add_prg, arch=arch, max_n=max_chunk, D=D, p2p=True)
              )[0]
              for p in range(W)
            ]
            Tensor.realize(*sr_outs)
          else:
            p2p_outs = [self.recv_buf[(p + d) % W][:bucket].assign(self.gather_buf[p][:bucket].to(self.gpus[(p + d) % W])) for p in range(W)]
            Tensor.realize(*p2p_outs)
            sr_outs = [
              Tensor.custom_kernel(
                self.owner_grad_buf[p], self.recv_buf[p], self._ring_upd_ids[d][p], self._ring_upd_m2[d][p],
                fxn=functools.partial(_row_scatter_add_unpack_i8_prg if self.p2p_i8 else _row_scatter_add_prg, arch=arch, max_n=max_chunk, D=D)
              )[0]
              for p in range(W)
            ]
            Tensor.realize(*sr_outs)
        ad_outs = []
        for p in range(W):
          if self.int8_table:
            ad_outs += list(Tensor.custom_kernel(
              self.shards[p], self.row_scales[p], self.exp_avg_sq[p], self.last_event[p],
              self.ids_buf[p], self.owner_grad_buf[p], self.beta2_hist[p], self.hparams_buf[p],
              fxn=functools.partial(_ngram_adam_i8_prg, arch=arch, max_n=max_owner, D=D)
            )[:4])
          else:
            ad_outs += list(Tensor.custom_kernel(
              self.shards[p], self.exp_avg_sq[p], self.last_event[p],
              self.ids_buf[p], self.owner_grad_buf[p], self.beta2_hist[p], self.hparams_buf[p],
              fxn=functools.partial(_ngram_adam_prg, arch=arch, max_n=max_owner, D=D)
            )[:3])
        Tensor.realize(*ad_outs)

      self._ring_upd_jits[bucket] = _fused_upd
    return self._ring_upd_jits[bucket]

  def warm_p2p_buckets(self):
    """Pre-warm all P2P SDMA ring bucket JITs & VFIO BAR0 chunk mappings before the training timer starts."""
    if self.use_xgmi: return
    if self.use_fused_ring:
      z2 = np.zeros(2, dtype=np.int32)
      zh = np.zeros(6, dtype=np.float32)
      for d in range(self.world_size):
        for p in range(self.world_size):
          self._fixed_copyin(self._ring_pull_m1[d][p].uop.buffer, z2)
          self._fixed_copyin(self._ring_pull_m2[d][p].uop.buffer, z2)
          self._fixed_copyin(self._ring_upd_m1[d][p].uop.buffer, z2)
          self._fixed_copyin(self._ring_upd_m2[d][p].uop.buffer, z2)
      for p in range(self.world_size):
        self._fixed_copyin(self.hparams_buf[p].uop.buffer, zh)
      if self.use_ring_p2p:
        self._get_ring_pull_jit(0)()
        self._get_ring_upd_jit(0)()
        for g in self.gpus: Device[g].synchronize()
        return
      for b in CHUNK_BUCKETS:
        if b <= self.max_chunk_rows:
          self._get_ring_pull_jit(b)()
          self._get_ring_upd_jit(b)()
      for g in self.gpus: Device[g].synchronize()
      return
    for b in CHUNK_BUCKETS:
      if b <= self.max_chunk_rows:
        for d in range(1, self.world_size): self._get_p2p_jit(d, b)()
    for g in self.gpus: Device[g].synchronize()

  def reset(self):
    if self._upd_stage_fut is not None:
      self._upd_stage_fut.result()
      self._upd_stage_fut = None
    if self._pull_stage_fut is not None:
      self._pull_stage_fut.result()
      self._pull_stage_fut = None
    self._upd_staged_ev = -1
    self._pull_staged_plan = None
    self._pull_staged_bank = -1
    self._pull_bank = 0
    self._zero_in_flight = False
    self.event_idx = 0
    self.beta2_hist_cpu.fill(0.0)
    to_r: list[Tensor] = []
    for r in range(self.world_size):
      g = self.gpus[r]
      sh_dt = dtypes.int8 if self.int8_table else dtypes.bfloat16
      to_r += [
        self.shards[r].assign(Tensor(0, dtype=sh_dt, device=g).expand(self.shards[r].shape)),
        self.exp_avg_sq[r].assign(Tensor(0.0, dtype=dtypes.float32, device=g).expand(self.exp_avg_sq[r].shape)),
        self.last_event[r].assign(Tensor(0, dtype=dtypes.int32, device=g).expand(self.last_event[r].shape)),
        self.beta2_hist[r].assign(Tensor(0.0, dtype=dtypes.float32, device=g).expand(self.beta2_hist[r].shape)),
        self.cache_views[r].assign(Tensor(0, dtype=dtypes.bfloat16, device=g).expand(self.cache_views[r].shape)),
        self.grad_views[r].assign(Tensor(0, dtype=dtypes.bfloat16, device=g).expand(self.grad_views[r].shape)),
        self.owner_grad_buf[r].assign(Tensor(0, dtype=dtypes.bfloat16, device=g).expand(self.owner_grad_buf[r].shape)),
      ]
      if self.int8_table:
        to_r.append(self.row_scales[r].assign(Tensor(0.0, dtype=dtypes.float32, device=g).expand(self.row_scales[r].shape)))
    Tensor.realize(*to_r)

  def prepare_cycle(self, row_id_steps: list[np.ndarray]) -> CyclePlan:
    return prepare_ngram_cycle_np(row_id_steps, self.world_size, self.bounds,
                                  self.max_cache_rows, self.max_chunk_rows, self.max_owner_rows)

  @staticmethod
  def _fixed_copyin(buf: Buffer, arr: np.ndarray, offset_bytes: int = 0):
    arr_c = np.ascontiguousarray(arr)
    addr = _bar_addr(buf)
    if addr is not None:
      ctypes.memmove(addr + offset_bytes, arr_c.ctypes.data, arr_c.nbytes)
    else:
      mv = memoryview(arr_c).cast("B")
      sub = buf.view(arr_c.nbytes, offset_bytes).ensure_allocated()
      sub.copy_from(Buffer("NPY", arr_c.nbytes, opaque=mv))

  def _copy_ids_bucketed(self, gpu_idx: int, arr: np.ndarray, buckets: tuple[int, ...]):
    n = int(arr.size)
    if n == 0: return
    buf = self.ids_buf[gpu_idx].uop.buffer.ensure_allocated()
    addr = _bar_addr(buf)
    if addr is not None:
      arr_c = np.ascontiguousarray(arr, dtype=np.int32)
      ctypes.memmove(addr, arr_c.ctypes.data, arr_c.nbytes)
      return
    b = _pick_bucket(n, buckets)
    self._id_pad_cpu[:n] = arr
    sub_view = self._id_pad_cpu[:b]
    sub = buf.view(b * 4, 0).ensure_allocated()
    sub.copy_from(Buffer("NPY", b * 4, opaque=memoryview(sub_view).cast("B")))

  def _stage_pull_host(self, plan: CyclePlan, bank: int):
    W = self.world_size
    ids_b = self.ids_pull_banks[bank]
    cuts_b = self.cuts_pull_banks[bank]
    def _stage_pull(r: int):
      cuts = np.ascontiguousarray(plan.req_cuts[r], dtype=np.int32)
      self._fixed_copyin(cuts_b[r].uop.buffer, cuts)
      ibuf = ids_b[r].uop.buffer.ensure_allocated()
      addr = _bar_addr(ibuf)
      if addr is not None:
        off = 0
        for p in range(W):
          arr = plan.req_local_ids[p][r]
          if arr.size > 0:
            if arr.dtype != np.int32 or not arr.flags.c_contiguous: arr = np.ascontiguousarray(arr, dtype=np.int32)
            ctypes.memmove(addr + off * 4, arr.ctypes.data, arr.nbytes)
            off += arr.size
      else:
        parts = [plan.req_local_ids[p][r] for p in range(W) if plan.req_local_ids[p][r].size > 0]
        if parts:
          cat = np.concatenate(parts).astype(np.int32, copy=False) if len(parts) > 1 else np.ascontiguousarray(parts[0], dtype=np.int32)
          self._fixed_copyin(ibuf, cat, offset_bytes=0)
    list(_NG_H2D_POOL.map(_stage_pull, range(W)))

  def _stage_pull_host_ring(self, plan: CyclePlan):
    W = self.world_size
    max_ns = [0] * W
    def _stage_gpu(p: int):
      # Round 0: local p == r
      lo0, hi0 = int(plan.req_cuts[p, p]), int(plan.req_cuts[p, p + 1])
      n0 = hi0 - lo0
      if n0 > 0: self._fixed_copyin(self._ring_pull_ids[0][p].uop.buffer, np.ascontiguousarray(plan.req_local_ids[p][p], dtype=np.int32))
      self._fixed_copyin(self._ring_pull_m1[0][p].uop.buffer, np.array([n0, lo0], dtype=np.int32))
      mn = 0
      for d in range(1, W):
        r_dst = (p + d) % W
        lo_s, hi_s = int(plan.req_cuts[r_dst, p]), int(plan.req_cuts[r_dst, p + 1])
        n_s = hi_s - lo_s
        if n_s > mn: mn = n_s
        if n_s > 0: self._fixed_copyin(self._ring_pull_ids[d][p].uop.buffer, np.ascontiguousarray(plan.req_local_ids[p][r_dst], dtype=np.int32))
        self._fixed_copyin(self._ring_pull_m1[d][p].uop.buffer, np.array([n_s, 0], dtype=np.int32))
        p_src = (p - d) % W
        lo_r, hi_r = int(plan.req_cuts[p, p_src]), int(plan.req_cuts[p, p_src + 1])
        self._fixed_copyin(self._ring_pull_m2[d][p].uop.buffer, np.array([lo_r, hi_r - lo_r], dtype=np.int32))
      max_ns[p] = mn
    list(_NG_H2D_POOL.map(_stage_gpu, range(W)))
    self._ring_pull_max_n = max(max_ns)

  def stage_pull_async(self, plan: CyclePlan):
    """Overlap CPU host-buffer staging for NEXT cycle's pull_cycle while GPU runs current cycle!"""
    if not self.use_async_stage: return
    if self._pull_stage_fut is not None: self._pull_stage_fut.result()
    self._pull_staged_plan = plan
    if self.use_xgmi:
      next_bank = 1 - self._pull_bank
      self._pull_staged_bank = next_bank
      self._pull_stage_fut = self._pull_stage_exec.submit(self._stage_pull_host, plan, next_bank)
    else:
      self._pull_stage_fut = self._pull_stage_exec.submit(self._stage_pull_host_ring, plan)

  def pull_cycle(self, plan: CyclePlan):
    """Pull all requested rows from owner GPUs into each requester GPU's ngram_cache (W-GPU parallel!)."""
    W = self.world_size
    if self.use_xgmi:
      if self._pull_stage_fut is not None and self._pull_staged_plan is plan:
        self._pull_stage_fut.result()
        self._pull_stage_fut = None
        self._pull_staged_plan = None
        self._pull_bank = self._pull_staged_bank
        self._zero_in_flight = False  # Alternate bank does not alias previous cycle's cuts_pull_buf!
      else:
        if self._pull_stage_fut is not None:
          self._pull_stage_fut.result()
          self._pull_stage_fut = None
          self._pull_staged_plan = None
        next_bank = 1 - self._pull_bank
        if self._zero_in_flight:
          # Previous cycle's zero_slot_grad only reads self._pull_bank, so next_bank is completely free!
          self._zero_in_flight = False
        self._stage_pull_host(plan, next_bank)
        self._pull_bank = next_bank
      self._jit_xgmi_pull_banks[self._pull_bank]()
      return

    if self.use_fused_ring:
      if self._pull_stage_fut is not None and self._pull_staged_plan is plan:
        self._pull_stage_fut.result()
        self._pull_stage_fut = None
        self._pull_staged_plan = None
      else:
        if self._pull_stage_fut is not None:
          self._pull_stage_fut.result()
          self._pull_stage_fut = None
          self._pull_staged_plan = None
        self._stage_pull_host_ring(plan)
      bucket = 0 if self.use_ring_p2p else _pick_bucket(max(1, self._ring_pull_max_n), CHUNK_BUCKETS)
      self._get_ring_pull_jit(bucket)()
      for g in self.gpus: Device[g].synchronize()
      return

    # Round 0 (local p == r): gather directly into cache_views[p][lo:hi]
    for p in range(W):
      lo, hi = int(plan.req_cuts[p, p]), int(plan.req_cuts[p, p + 1])
      n = hi - lo
      if n > 0: self._copy_ids_bucketed(p, plan.req_local_ids[p][p], CHUNK_BUCKETS)
      self._fixed_copyin(self.meta_buf[p].uop.buffer, np.array([n, lo], dtype=np.int32))
    self._jit_gather_direct()
    for g in self.gpus: Device[g].synchronize()

    # Rounds 1..W-1: strictly-ordered gather -> P2P SDMA -> copy_cache across all 4 GPUs!
    for d in range(1, W):
      max_n = 0
      for p in range(W):
        r = (p + d) % W
        lo, hi = int(plan.req_cuts[r, p]), int(plan.req_cuts[r, p + 1])
        n = hi - lo
        if n > max_n: max_n = n
        if n > 0: self._copy_ids_bucketed(p, plan.req_local_ids[p][r], CHUNK_BUCKETS)
        self._fixed_copyin(self.meta_buf[p].uop.buffer, np.array([n, 0], dtype=np.int32))
        self._fixed_copyin(self.meta2_buf[r].uop.buffer, np.array([lo, n], dtype=np.int32))
      if max_n == 0: continue
      bucket = _pick_bucket(max_n, CHUNK_BUCKETS)
      self._jit_gather_to_buf()
      self._get_p2p_jit(d, bucket)()
      self._jit_copy_cache()
      for g in self.gpus: Device[g].synchronize()

  def zero_grads(self):
    self._jit_zero_slot_grad()

  def _stage_upd_host(self, plan: CyclePlan, ev: int, lr: float, wd: float, beta2: float, eps: float):
    W = self.world_size
    cum_l2 = float(self.beta2_hist_cpu[ev - 1]) + math.log2(beta2)
    self.beta2_hist_cpu[ev] = cum_l2
    b2_arr = np.array([cum_l2], dtype=np.float32)
    for p in range(W):
      self._fixed_copyin(self.beta2_hist[p].uop.buffer, b2_arr, offset_bytes=ev * 4)
    def _stage_upd(p: int):
      meta = np.zeros(W * 3, dtype=np.int32)
      ubuf = self.ids_upd_buf[p].uop.buffer.ensure_allocated()
      addr = _bar_addr(ubuf)
      off = 0
      parts: list[np.ndarray] = []
      for d in range(W):
        r = (p + d) % W
        lo, hi = int(plan.req_cuts[r, p]), int(plan.req_cuts[r, p + 1])
        n = hi - lo
        meta[d * 3 + 0] = lo
        meta[d * 3 + 1] = n
        meta[d * 3 + 2] = off
        if n > 0:
          if addr is not None:
            arr = plan.owner_merge_idx[p][r]
            if arr.dtype != np.int32 or not arr.flags.c_contiguous: arr = np.ascontiguousarray(arr, dtype=np.int32)
            ctypes.memmove(addr + off * 4, arr.ctypes.data, arr.nbytes)
          else:
            parts.append(plan.owner_merge_idx[p][r])
          off += n
      assert off <= self.max_upd_ids, f"ngram upd ids {off} > {self.max_upd_ids}"
      if addr is None and parts:
        cat = np.concatenate(parts).astype(np.int32, copy=False) if len(parts) > 1 else np.ascontiguousarray(parts[0], dtype=np.int32)
        self._fixed_copyin(ubuf, cat, offset_bytes=0)
      self._fixed_copyin(self.meta_upd_buf[p].uop.buffer, meta)
      n_owner = int(plan.owner_unique_local[p].size)
      if n_owner > 0:
        self._fixed_copyin(self.ids_buf[p].uop.buffer, np.ascontiguousarray(plan.owner_unique_local[p], dtype=np.int32))
      hp = np.array([float(n_owner), float(ev), float(lr), float(wd), float(eps), float(beta2)], dtype=np.float32)
      self._fixed_copyin(self.hparams_buf[p].uop.buffer, hp)
    list(_NG_H2D_POOL.map(_stage_upd, range(W)))

  def _stage_upd_host_ring(self, plan: CyclePlan, ev: int, lr: float, wd: float, beta2: float, eps: float):
    W = self.world_size
    cum_l2 = float(self.beta2_hist_cpu[ev - 1]) + math.log2(beta2)
    self.beta2_hist_cpu[ev] = cum_l2
    b2_arr = np.array([cum_l2], dtype=np.float32)
    max_ns = [0] * W
    def _stage_gpu(p: int):
      self._fixed_copyin(self.beta2_hist[p].uop.buffer, b2_arr, offset_bytes=ev * 4)
      lo0, hi0 = int(plan.req_cuts[p, p]), int(plan.req_cuts[p, p + 1])
      n0 = hi0 - lo0
      self._fixed_copyin(self._ring_upd_m1[0][p].uop.buffer, np.array([lo0, n0], dtype=np.int32))
      if n0 > 0: self._fixed_copyin(self._ring_upd_ids[0][p].uop.buffer, np.ascontiguousarray(plan.owner_merge_idx[p][p], dtype=np.int32))
      mn = 0
      for d in range(1, W):
        # As requester r=p sending to owner p_dst=(p+d)%W
        p_dst = (p + d) % W
        lo_s, hi_s = int(plan.req_cuts[p, p_dst]), int(plan.req_cuts[p, p_dst + 1])
        n_s = hi_s - lo_s
        if n_s > mn: mn = n_s
        self._fixed_copyin(self._ring_upd_m1[d][p].uop.buffer, np.array([lo_s, n_s], dtype=np.int32))
        # As owner p receiving from requester r_src=(p-d)%W
        r_src = (p - d) % W
        lo_r, hi_r = int(plan.req_cuts[r_src, p]), int(plan.req_cuts[r_src, p + 1])
        n_r = hi_r - lo_r
        if n_r > 0: self._fixed_copyin(self._ring_upd_ids[d][p].uop.buffer, np.ascontiguousarray(plan.owner_merge_idx[p][r_src], dtype=np.int32))
        self._fixed_copyin(self._ring_upd_m2[d][p].uop.buffer, np.array([n_r, 0], dtype=np.int32))
      n_owner = int(plan.owner_unique_local[p].size)
      if n_owner > 0: self._fixed_copyin(self.ids_buf[p].uop.buffer, np.ascontiguousarray(plan.owner_unique_local[p], dtype=np.int32))
      hp = np.array([float(n_owner), float(ev), float(lr), float(wd), float(eps), float(beta2)], dtype=np.float32)
      self._fixed_copyin(self.hparams_buf[p].uop.buffer, hp)
      max_ns[p] = mn
    list(_NG_H2D_POOL.map(_stage_gpu, range(W)))
    self._ring_upd_max_n = max(max_ns)

  def stage_update_async(self, plan: CyclePlan, lr: float, wd: float, beta2: float, eps: float = 1e-10):
    """Overlap CPU host-buffer staging for update_cycle with the cycle's GPU forward/backward steps!"""
    if not self.use_async_stage: return
    if self._upd_stage_fut is not None: self._upd_stage_fut.result()
    self._upd_staged_ev = self.event_idx + 1
    fn = self._stage_upd_host if self.use_xgmi else self._stage_upd_host_ring
    self._upd_stage_fut = self._upd_stage_exec.submit(fn, plan, self._upd_staged_ev, lr, wd, beta2, eps)

  def update_cycle(self, plan: CyclePlan, lr: float, wd: float, beta2: float, eps: float = 1e-10):
    """Exchange accumulated slot gradients back to owners, merge, run lazy row-RMS Adam, zero grads."""
    W = self.world_size
    self.event_idx += 1
    ev = self.event_idx

    if self.use_xgmi:
      if self._upd_stage_fut is not None and self._upd_staged_ev == ev:
        self._upd_stage_fut.result()
        self._upd_stage_fut = None
      else:
        if self._upd_stage_fut is not None:
          self._upd_stage_fut.result()
          self._upd_stage_fut = None
        self._stage_upd_host(plan, ev, lr, wd, beta2, eps)
      for g in self.gpus: Device[g].synchronize()
      self._jit_xgmi_update()
      for g in self.gpus: Device[g].synchronize()
      self._jit_xgmi_zero_banks[self._pull_bank]()
      self._zero_in_flight = True
      return

    if self.use_fused_ring:
      if self._upd_stage_fut is not None and self._upd_staged_ev == ev:
        self._upd_stage_fut.result()
        self._upd_stage_fut = None
      else:
        if self._upd_stage_fut is not None:
          self._upd_stage_fut.result()
          self._upd_stage_fut = None
        self._stage_upd_host_ring(plan, ev, lr, wd, beta2, eps)
      bucket = 0 if self.use_ring_p2p else _pick_bucket(max(1, self._ring_upd_max_n), CHUNK_BUCKETS)
      self._get_ring_upd_jit(bucket)()
      for g in self.gpus: Device[g].synchronize()
      return

    cum_l2 = float(self.beta2_hist_cpu[ev - 1]) + math.log2(beta2)
    self.beta2_hist_cpu[ev] = cum_l2
    b2_arr = np.array([cum_l2], dtype=np.float32)
    for p in range(W):
      self._fixed_copyin(self.beta2_hist[p].uop.buffer, b2_arr, offset_bytes=ev * 4)
    # owner_grad_buf and grad_per_slot are zeroed in-place by ngram_adam and slice_grad!

    # Round 0 (local r == p): direct scatter-add + zero from grad_views[p][lo:hi] -> owner_grad_buf[p]
    for p in range(W):
      lo, hi = int(plan.req_cuts[p, p]), int(plan.req_cuts[p, p + 1])
      n = hi - lo
      self._fixed_copyin(self.meta_buf[p].uop.buffer, np.array([lo, n], dtype=np.int32))
      if n > 0: self._copy_ids_bucketed(p, plan.owner_merge_idx[p][p], CHUNK_BUCKETS)
    self._jit_scatter_self()
    for g in self.gpus: Device[g].synchronize()

    # Rounds 1..W-1: strictly-ordered slice -> P2P SDMA -> scatter-add across all 4 GPUs!
    for d in range(1, W):
      max_n = 0
      for r in range(W):
        p = (r + d) % W
        lo, hi = int(plan.req_cuts[r, p]), int(plan.req_cuts[r, p + 1])
        n = hi - lo
        if n > max_n: max_n = n
        self._fixed_copyin(self.meta_buf[r].uop.buffer, np.array([lo, n], dtype=np.int32))
        if n > 0: self._copy_ids_bucketed(p, plan.owner_merge_idx[p][r], CHUNK_BUCKETS)
        self._fixed_copyin(self.meta2_buf[p].uop.buffer, np.array([n, 0], dtype=np.int32))
      if max_n == 0: continue
      bucket = _pick_bucket(max_n, CHUNK_BUCKETS)
      self._jit_slice_grad()
      self._get_p2p_jit(d, bucket)()
      self._jit_scatter_recv()
      for g in self.gpus: Device[g].synchronize()

    # Parallel lazy-replay row-RMS sparse Adam on all 4 owners!
    for p in range(W):
      n_owner = int(plan.owner_unique_local[p].size)
      if n_owner > 0: self._copy_ids_bucketed(p, plan.owner_unique_local[p], OWNER_BUCKETS)
      hp = np.array([float(n_owner), float(ev), float(lr), float(wd), float(eps), float(beta2)], dtype=np.float32)
      self._fixed_copyin(self.hparams_buf[p].uop.buffer, hp)
    self._jit_ngram_adam()
    for g in self.gpus: Device[g].synchronize()
