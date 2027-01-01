#!/usr/bin/env python3
"""Modded-NanoGPT in tinygrad on AMD GPUs (6x R9700 gfx1201, 8x MI300X gfx942, 4x 7900XTX gfx1100).

Target: <= 3.2800 canonical validation loss on the first 10,485,760 tokens of
FineWeb10B (fineweb_val_000000.bin), matching upstream kellerjordan/modded-nanogpt Track 1.

Run (arch-aware defaults auto-detected from GPU):
  # 6x R9700 (gfx1201, 210W power limit, < 5 min):
  PYTHONPATH=. DEV=AMD AM_POWER_LIMIT=210 python3 examples/modded_nanogpt/train.py --data_dir ~/fineweb10B
  # 8x MI300X (gfx942, < 1 min):
  PYTHONPATH=. DEV=AMD python3 examples/modded_nanogpt/train.py --data_dir ~/fineweb10B
"""
from __future__ import annotations
import argparse, concurrent.futures, ctypes, gc, math, multiprocessing as mp, os, threading, time
from dataclasses import dataclass, replace
os.environ.setdefault("ALLREDUCE_CAST", "1")
os.environ.setdefault("CHECK_OOB", "0")
os.environ.setdefault("HCQDEV_WAIT_TIMEOUT_MS", "240000")
import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, BufferSpec, MultiBuffer
from tinygrad.uop.ops import UOp

from examples.modded_nanogpt.data import (
  VOCAB_SIZE, FineWebDataLoader, TrainBatch,
  build_canonical_mask, build_prefix_table, load_val_batches, prefetch_worker_loop, unpack_cycle_shm,
)
from examples.modded_nanogpt.model import ModdedGPT
from examples.modded_nanogpt.kernels import fast_copy_cached_i32, fast_unpack_batch_i32
from examples.modded_nanogpt.ngram import ShardedNgramTable
from examples.modded_nanogpt.optim import (
  RAIL_FAST_BETA, RAIL_FAST_WEIGHT, AnvilListGroup, CautiousAdamParam,
  PackedAnvilRunner, PackedSmallAdam, assign_balanced_slots,
  p2p_reducescatter_bf16_prep, p2p_reducescatter_bf16_finish,
  _zero_shard, _zero_gather,
)

def _free_vram(gpus: tuple[str, ...]):
  """Clear in-memory schedule_cache (which can pin custom_kernel grad_fxn closures -> Buffers) and free VRAM."""
  from tinygrad.codegen import schedule_cache
  schedule_cache.clear()
  gc.collect()
  for g in gpus: Device[g].allocator.free_cache()

def _mk_bar_tensor(shape: tuple[int, ...], dtype, gpus: tuple[str, ...], axis: int | None = None) -> Tensor:
  """Allocate a multi-GPU tensor in CPU-accessible Resizable BAR VRAM for zero-overhead H2D memcpy!"""
  W = len(gpus)
  loc_shape = tuple(s // W if i == axis else s for i, s in enumerate(shape))
  nbytes = int(np.prod(loc_shape)) * dtype.itemsize
  mb = MultiBuffer(gpus, nbytes)
  for b in mb.bufs:
    try:
      b.options = BufferSpec(host=True)
      b.allocate()
    except Exception:
      b.options = BufferSpec(cpu_access=True, uncached=True)
      b.allocate()
    hmv = b._host_mv()
    if hmv is not None:
      ctypes.memset(ctypes.addressof(ctypes.c_char.from_buffer(hmv)), 0, nbytes)
  u = UOp.from_buffer(mb, dtype).reshape(loc_shape)
  if axis is not None: u = u.unshard(axis)
  return Tensor(u, dtype=dtype, device=gpus)

def _copy_to_replicated(t: Tensor, arr: np.ndarray):
  """Zero-overhead host -> replicated multi-GPU buffer copy (direct Resizable BAR memcpy or parallel H2D!)."""
  arr_c = np.ascontiguousarray(arr)
  mv = memoryview(arr_c).cast("B")
  mb = t.uop.buffer
  bufs = mb.bufs if hasattr(mb, "bufs") else [mb]
  if len(bufs) > 1 and arr_c.nbytes >= 4096:
    def _cp_rep(b):
      b = b.ensure_allocated()
      hmv = b._host_mv()
      if hmv is not None: hmv[:] = mv
      else: b.copy_from(Buffer("NPY", arr_c.nbytes, opaque=mv))
    list(_H2D_POOL.map(_cp_rep, bufs))
    return
  src = None
  for b in bufs:
    b = b.ensure_allocated()
    hmv = b._host_mv()
    if hmv is not None:
      hmv[:] = mv
    else:
      if src is None: src = Buffer("NPY", arr_c.nbytes, opaque=mv)
      b.copy_from(src)

_H2D_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8)
_H2D_ADDR_CACHE: dict[int, list[tuple[int, int]] | None] = {}

def _copy_to_sharded(t: Tensor, arr: np.ndarray):
  """Parallel multi-GPU host -> axis-0 sharded copy (Resizable BAR memmove or parallel SDMA copy_from!)."""
  mb = t.uop.buffer
  bufs = mb.bufs if hasattr(mb, "bufs") else [mb]
  n_b = len(bufs)
  if n_b > 1:
    key = id(mb)
    if key not in _H2D_ADDR_CACHE:
      tmp: list[tuple[int, int]] = []
      ok = True
      for b in bufs:
        hmv = b.ensure_allocated()._host_mv()
        if hmv is None:
          ok = False; break
        tmp.append((ctypes.addressof(ctypes.c_char.from_buffer(hmv)), len(hmv)))
      _H2D_ADDR_CACHE[key] = tmp if ok else None
    addrs = _H2D_ADDR_CACHE[key]
    sls = [np.ascontiguousarray(arr[r]) for r in range(n_b)]
    if addrs is not None:
      if arr.nbytes < 1_000_000:
        for r in range(n_b):
          ctypes.memmove(addrs[r][0], sls[r].ctypes.data, sls[r].nbytes)
        return
      def _cp_bar(r: int):
        ctypes.memmove(addrs[r][0], sls[r].ctypes.data, sls[r].nbytes)
      list(_H2D_POOL.map(_cp_bar, range(n_b)))
      return
    for r in range(n_b):
      sl = sls[r]
      bufs[r].ensure_allocated().copy_from(Buffer("NPY", sl.nbytes, opaque=memoryview(sl).cast("B")))
    return
  for r, b in enumerate(bufs):
    sl = np.ascontiguousarray(arr[r])
    mv = memoryview(sl).cast("B")
    b = b.ensure_allocated()
    hmv = b._host_mv()
    if hmv is not None:
      hmv[:] = mv
    else:
      b.copy_from(Buffer("NPY", sl.nbytes, opaque=mv))

@dataclass
class StageSpec:
  name: str
  steps: int
  t_local: int
  ws_short: int
  ws_long: int
  max_seq_len: int
  lr_mul: float
  p_candidates: int
  mtp_start: tuple[float, float, float]
  mtp_end: tuple[float, float, float]
  prefix_weights: tuple[float, ...]
  split_embed: bool = False
  grad_accum: int = 1

def build_default_stages(total_steps: int, t_base: int = 16384, full_bs_scale: int = 2,
                         no_s3_full: bool = False, p_cand: int = 10240, no_mtp: bool = False,
                         full_from_s2: bool = False, s3_steps: int = 0, split_steps: int = 0,
                         ga_schedule: tuple[int, int, int] = (1, 1, 1),
                         t_schedule: tuple[int, int, int] = (), s3_full_t_local: int = 0,
                         s3_t_local: int = 8192, p_s1: int = -1, p_s2: int = -1, s3_taper_steps: int = 0,
                         s3_taper_ga: int = 8, s0_frac: float = 0.24, s1_frac: float = 0.30,
                         p_s2_ramp: tuple[int, ...] = (), lr_s2_cap: float = 1.73) -> list[StageSpec]:
  m0s = (1.0, 0.0, 0.0) if no_mtp else (1.0, 0.5, 0.25)
  m0e = (1.0, 0.0, 0.0) if no_mtp else (1.0, 0.5, 0.0)
  m1s = (1.0, 0.0, 0.0) if no_mtp else (1.0, 0.5, 0.0)
  p0w = (0.0,) if no_mtp else (0.25,)
  p1w = (0.0,) if no_mtp else (0.20, 0.15, 0.10, 0.05)
  p_s1_eff = p_cand if p_s1 < 0 else p_s1
  p_s2_eff = 0 if full_from_s2 else (p_cand if p_s2 < 0 else p_s2)
  t0, t1, t2 = t_schedule if len(t_schedule) == 3 else (t_base, t_base * full_bs_scale, t_base * full_bs_scale)
  t_big = t2
  ga0, ga1, ga2 = ga_schedule
  def _lr_for(eff: float) -> float: return 1.0 if eff <= 1.01 else min(lr_s2_cap, 1.075 * (eff ** 0.5))
  lr0 = _lr_for((t0 * ga0) / t_base)
  lr1 = _lr_for((t1 * ga1) / t_base)
  lr_s2 = _lr_for((t2 * ga2) / t_base)
  if no_s3_full:
    s0 = max(4, round(total_steps * 0.25) & ~1)
    s1 = max(4, round(total_steps * 0.30) & ~1)
    sp = (split_steps & ~1) if split_steps > 0 else 0
    s2 = max(4, (total_steps - s0 - s1 - sp) & ~1)
    stgs = [
      StageSpec("s0_main", s0, t_base, 128, 384, 896, lr0, p_cand, m0s, m0e, p0w, grad_accum=ga0),
      StageSpec("s1_main", s1, t_big, 384, 896, 2048, lr1, p_s1_eff, m1s, (1.0, 0.0, 0.0), p1w, grad_accum=ga1),
      StageSpec("s2_main", s2, t_big, 640, 1408, 3072, lr_s2, p_s2_eff, (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0,), grad_accum=ga2),
    ]
    if sp > 0:
      stgs.append(StageSpec("s2_split", sp, t_big, 768, 1664, 3072, lr_s2, p_s2_eff,
                            (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0,), split_embed=True, grad_accum=ga2))
    return stgs
  s0 = max(4, round(total_steps * s0_frac) & ~1)
  s1 = max(4, round(total_steps * s1_frac) & ~1)
  s3 = (s3_steps & ~1) if s3_steps > 0 else max(4, min(200, round(total_steps * 0.10) & ~1))
  s3t = (s3_taper_steps & ~1) if s3_taper_steps > 0 else 0
  s2 = max(4, (total_steps - s0 - s1 - s3t - s3) & ~1)
  s3_t = min(t_big, s3_t_local)
  if s3_t == 4096:
    s3_ga = max(2, round((t_base * max(1, ga0)) / s3_t)) if ga2 >= 2 else 2
  elif s3_t >= 16384:
    s3_ga = 1
  else:
    s3_ga = max(1, (t_base * (2 if ga2 >= 2 else 1)) // (2 * s3_t)) if s3_t < 8192 else (2 if ga2 >= 2 else 1)
  w1s, w1l = 384, 896
  w2s, w2l = 640, 1408
  wts, wtl = w2s, w2l
  w3s = 768
  stgs = [
    StageSpec("s0_main", s0, t0, 128, 384, 896, lr0, p_cand, m0s, m0e, p0w, grad_accum=ga0),
    StageSpec("s1_main", s1, t1, w1s, w1l, 2048, lr1, p_s1_eff, m1s, (1.0, 0.0, 0.0), p1w, grad_accum=ga1),
  ]
  if p_s2_ramp and not full_from_s2:
    # Split s2_main across equal-fraction P ramp sub-stages (e.g. (14336, 14336, 20480) matching Record #92!)
    n_r = len(p_s2_ramp)
    rem = s2
    for ri, pr in enumerate(p_s2_ramp):
      cnt = (rem if ri == n_r - 1 else max(2, round(s2 / n_r) & ~1))
      rem -= cnt
      if stgs[-1].name.startswith("s2_") and stgs[-1].p_candidates == pr:
        stgs[-1] = replace(stgs[-1], steps=stgs[-1].steps + cnt)
      else:
        stgs.append(StageSpec(f"s2_p{pr//1024}k", cnt, t_big, w2s, w2l, 3072, lr_s2, pr,
                              (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0,), grad_accum=ga2))
  else:
    stgs.append(StageSpec("s2_main", s2, t_big, w2s, w2l, 3072, lr_s2, p_s2_eff,
                          (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0,), grad_accum=ga2))
  if s3t > 0:
    # Record #92 tied full-softmax taper stage before split_embed extension (LR scaled by sqrt(bs_taper/bs_s2))!
    lr_taper = lr_s2 * ((s3_t * s3_taper_ga) / max(1, t_big * ga2)) ** 0.5
    stgs.append(StageSpec("s3_taper", s3t, s3_t, wts, wtl, 3072, lr_taper, 0,
                          (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0,), split_embed=False, grad_accum=s3_taper_ga))
  s3f_t = s3_full_t_local if s3_full_t_local > 0 else s3_t
  s3f_ga = 1 if s3f_t >= 16384 else s3_ga
  stgs.append(StageSpec("s3_full", s3, s3f_t, w3s, 1664, 3072, 1.0, 0,
                        (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0,), split_embed=True, grad_accum=s3f_ga))
  return stgs

def get_rail_beta(step: int, total_steps: int, beta_min: float = 0.85, beta_max: float = 0.93) -> float:
  warmup = max(20, int(total_steps * 0.20))
  cooldown = max(10, int(total_steps * 0.05))
  cd_start = total_steps - cooldown
  if step < warmup: return beta_min + (step / warmup) * (beta_max - beta_min)
  if step > cd_start: return beta_max - ((step - cd_start) / cooldown) * (beta_max - beta_min)
  return beta_max

def get_lr_scale(step: int, scheduled_steps: int, stage_lr_mul: float,
                 cooldown_frac: float = 0.80, lr_floor: float = 0.30) -> float:
  if step >= scheduled_steps: return lr_floor
  cd_start = int(scheduled_steps * (1.0 - cooldown_frac))
  if step < cd_start: return stage_lr_mul
  t = min(1.0, (step - cd_start) / max(1, scheduled_steps - cd_start))
  return stage_lr_mul * (1.0 - t) + lr_floor * t

class TailAverager:
  """Exact Record #360 / #92 4-accumulator FP32 tail averaging + Richardson correction + Frobenius decontraction:
    1. tail-ema (lm_head, embed): Adam steps, last 25% window, compounded rate -> lerp(final, ema, 0.65)
    2. tail-avg (attn_o, mlp): every 4th step, last 21% window, fast rate=4/53 -> 100% replace
    3. value-embed-avg (ve_0..3): VE update steps, last 21% window, fast rate=4/53 -> 100% replace (NO decontraction!)
    4. bank-blend (attn_qkv, attn_o, mlp): every 4th step, last 25% window -> lerp(cur, ema, 0.55 or 0.55 - 0.2007)
  Uses sharded FP32 EMAs for large vocab tables and @TinyJit per accumulator so gc.disable() never leaks!
  """
  def __init__(self, params: dict[str, Tensor], gpus: tuple[str, ...], total_steps: int,
               adam_period: int = 2, skip_lm_before_step: int = 0,
               v_row_start: dict[str, int] | None = None):
    self.params = params
    self.gpus = gpus
    self.total_steps = total_steps
    self.adam_period = adam_period
    self.skip_lm_before_step = skip_lm_before_step
    self.v_row_start = {k: v for k, v in (v_row_start or {}).items() if k in params}
    self.w_ema = max(60, int(total_steps * 0.25)) & ~1
    self.w_avg = max(50, int(total_steps * 0.21))
    self.r_ema_step = 2.0 / (self.w_ema + 1)
    self.r_ema_adam = -math.expm1(adam_period * math.log1p(-self.r_ema_step))
    self.r_avg = 4.0 / max(20.0, self.w_avg * (53.0 / 250.0))
    self.r_bank = 2.0 / (self.w_ema // 4 + 1)
    self.lm_keys = [k for k in ("lm_head", "embed") if k in params]
    self.ve_keys = [k for k in params if k.startswith("ve_") and not k.startswith("ve_gate")]
    self.tail_avg_keys = [k for k in params if k.startswith(("mlp_", "attn_o_"))] + list(self.v_row_start.keys())
    self.bank_keys = [k for k in params if k.startswith(("mlp_", "attn_"))]
    self.decontract_keys = list(dict.fromkeys(self.lm_keys + self.bank_keys))
    self.emas: dict[str, Tensor] = {}
    self.tavg: dict[str, Tensor] = {}
    self.ve_avg: dict[str, Tensor] = {}
    self.bank_ema: dict[str, Tensor] = {}
    self.is_sharded: dict[str, bool] = {}
    self.seeded_ema = False
    self.seeded_tavg = False
    self.seeded_ve = False
    self.seeded_bank = False
    self._jit_ema: TinyJit | None = None
    self._jit_tavg: TinyJit | None = None
    self._jit_ve: TinyJit | None = None
    self._jit_bank: TinyJit | None = None
    self._jit_seed_ema: TinyJit | None = None
    self._jit_seed_tavg: TinyJit | None = None
    self._jit_seed_ve: TinyJit | None = None
    self._jit_seed_bank: TinyJit | None = None
    self._jit_ship: TinyJit | None = None
    self._rate_ema_t: Tensor | None = None

  def _mk_buf(self, k: str, v_slice: bool = False) -> Tensor:
    p = self.params[k]
    if v_slice and k in self.v_row_start:
      return p[self.v_row_start[k]:].float().contiguous()
    W = len(self.gpus)
    sh = (p.ndim >= 2 and p.shape[0] % W == 0 and p.numel() > 2_000_000)
    self.is_sharded[k] = sh
    return _zero_shard(p.float(), self.gpus).contiguous() if sh else p.float().contiguous()

  def _ensure_alloc(self):
    if self.emas or self.bank_ema: return
    to_r: list[Tensor] = []
    for k in self.lm_keys:
      self.emas[k] = self._mk_buf(k); to_r.append(self.emas[k])
    for k in self.ve_keys:
      self.ve_avg[k] = self._mk_buf(k); to_r.append(self.ve_avg[k])
    for k in self.bank_keys:
      self.bank_ema[k] = self._mk_buf(k); to_r.append(self.bank_ema[k])
    for k in self.tail_avg_keys:
      self.tavg[k] = self._mk_buf(k, v_slice=(k in self.v_row_start)); to_r.append(self.tavg[k])
    if to_r: Tensor.realize(*to_r)
    self._rate_ema_t = _mk_bar_tensor((1,), dtypes.float32, self.gpus, axis=None)
    self._last_rate_ema: float | None = None
    _copy_to_replicated(self._rate_ema_t, np.array([self.r_ema_adam], dtype=np.float32))
    self._last_rate_ema = self.r_ema_adam

    def _make_lerp_jit(bufs: dict[str, Tensor], rate_val: float | Tensor, use_v_slice: bool = False) -> TinyJit:
      @TinyJit(capture_first=True)
      def _tick():
        outs = []
        for k, b in bufs.items():
          if use_v_slice and k in self.v_row_start:
            pf = self.params[k][self.v_row_start[k]:].float()
          else:
            pf = self.params[k].float()
            if self.is_sharded[k]: pf = _zero_shard(pf, self.gpus)
          b.assign(b * (1.0 - rate_val) + pf * rate_val)
          outs.append(b)
        if outs: Tensor.realize(*outs)
      return _tick

    def _make_seed_jit(bufs: dict[str, Tensor], use_v_slice: bool = False):
      @TinyJit(capture_first=True)
      def _seed():
        self._seed_dict(bufs, use_v_slice=use_v_slice)
      return _seed

    self._jit_ema = _make_lerp_jit(self.emas, self._rate_ema_t)
    self._jit_tavg = _make_lerp_jit(self.tavg, self.r_avg, use_v_slice=True)
    self._jit_ve = _make_lerp_jit(self.ve_avg, self.r_avg)
    self._jit_bank = _make_lerp_jit(self.bank_ema, self.r_bank)
    self._jit_seed_ema = _make_seed_jit(self.emas)
    self._jit_seed_tavg = _make_seed_jit(self.tavg, use_v_slice=True)
    self._jit_seed_ve = _make_seed_jit(self.ve_avg)
    self._jit_seed_bank = _make_seed_jit(self.bank_ema)

    @TinyJit(capture_first=True)
    def _ship_all():
      self._ship_impl(True, True, True, True)
    self._jit_ship = _ship_all

  def warm_jits(self):
    self._ensure_alloc()
    for jt in (self._jit_seed_ema, self._jit_seed_tavg, self._jit_seed_ve, self._jit_seed_bank,
               self._jit_ema, self._jit_tavg, self._jit_ve, self._jit_bank, self._jit_ship):
      if jt is not None:
        jt()

  def reset(self):
    self.seeded_ema = self.seeded_tavg = self.seeded_ve = self.seeded_bank = False

  def _seed_dict(self, bufs: dict[str, Tensor], use_v_slice: bool = False):
    to_r = []
    for k, b in bufs.items():
      if use_v_slice and k in self.v_row_start:
        pf = self.params[k][self.v_row_start[k]:].float()
      else:
        pf = self.params[k].float()
        if self.is_sharded[k]: pf = _zero_shard(pf, self.gpus)
      b.assign(pf)
      to_r.append(b)
    if to_r: Tensor.realize(*to_r)

  def needs_anvil_bf16(self, step: int) -> bool:
    n = self.total_steps
    return ((step >= n - self.w_avg and (n - 1 - step) % 4 == 0) or
            (step >= n - self.w_ema and (step % 4 == 1 or step >= n - 2)))

  def tick(self, step: int, did_adam: bool = False, did_ve: bool = False, adam_period: int | None = None):
    n = self.total_steps
    # 1. tail-ema (lm_head, embed): seed at max(n - w_ema, skip_lm_before_step), tick on Adam steps
    lm_start = max(n - self.w_ema, self.skip_lm_before_step)
    if step >= lm_start:
      if not self.seeded_ema:
        self._ensure_alloc()
        if getattr(self, "_jit_seed_ema", None) is not None: self._jit_seed_ema()
        else: self._seed_dict(self.emas)
        self.seeded_ema = True
      elif did_adam:
        w_eff = max(16, n - lm_start)
        r_step = 2.0 / (w_eff + 1)
        ap_eff = self.adam_period if adam_period is None else adam_period
        r = r_step if step == n - 1 else -math.expm1(ap_eff * math.log1p(-r_step))
        assert self._rate_ema_t is not None and self._jit_ema is not None
        if self._last_rate_ema != r:
          for g in self.gpus: Device[g].synchronize()
          _copy_to_replicated(self._rate_ema_t, np.array([r], dtype=np.float32))
          self._last_rate_ema = r
        self._jit_ema()
    # 2. tail-avg (attn_o, V-rows of attn_qkv, mlp): every 4th step ending at n-1
    if step >= n - self.w_avg and (n - 1 - step) % 4 == 0:
      if not self.seeded_tavg:
        self._ensure_alloc()
        if getattr(self, "_jit_seed_tavg", None) is not None: self._jit_seed_tavg()
        else: self._seed_dict(self.tavg, use_v_slice=True)
        self.seeded_tavg = True
      else:
        assert self._jit_tavg is not None
        self._jit_tavg()
    # 3. value-embed-avg (ve_0..3): on VE update steps
    if step >= n - self.w_avg and did_ve:
      if not self.seeded_ve:
        self._ensure_alloc()
        if getattr(self, "_jit_seed_ve", None) is not None: self._jit_seed_ve()
        else: self._seed_dict(self.ve_avg)
        self.seeded_ve = True
      else:
        assert self._jit_ve is not None
        self._jit_ve()
    # 4. bank-blend (attn_qkv, attn_o, mlp): every 4th step + final 2
    if step >= n - self.w_ema and (step % 4 == 1 or step >= n - 2):
      if not self.seeded_bank:
        self._ensure_alloc()
        if getattr(self, "_jit_seed_bank", None) is not None: self._jit_seed_bank()
        else: self._seed_dict(self.bank_ema)
        self.seeded_bank = True
      else:
        assert self._jit_bank is not None
        self._jit_bank()

  def ship(self):
    if not (self.seeded_ema or self.seeded_tavg or self.seeded_ve or self.seeded_bank): return
    if self.seeded_ema and self.seeded_tavg and self.seeded_ve and self.seeded_bank and self._jit_ship is not None:
      self._jit_ship()
      return
    self._ship_impl(self.seeded_ema, self.seeded_tavg, self.seeded_ve, self.seeded_bank)

  def _ship_impl(self, do_ema: bool, do_tavg: bool, do_ve: bool, do_bank: bool):
    # Record pre-ship Frobenius norms for DECONTRACTION_LABELS (NOT ve_!)
    norms_before: dict[str, Tensor] = {}
    for k in self.decontract_keys:
      pf = self.params[k].float()
      if self.is_sharded[k]: pf = _zero_shard(pf, self.gpus)
      norms_before[k] = pf.square().sum().sqrt()
    if norms_before: Tensor.realize(*norms_before.values())

    # Ship in exact Record #92 order: tail-ema -> tail-avg -> value-embed-avg -> bank-blend (Richardson!)
    to_r: list[Tensor] = []
    if do_ema:
      for k, avg in self.emas.items():
        p = self.params[k]
        pf = _zero_shard(p.float(), self.gpus) if self.is_sharded[k] else p.float()
        res = (pf * 0.35 + avg * 0.65).cast(p.dtype)
        if self.is_sharded[k]: res = _zero_gather(res)
        p.assign(res); to_r.append(p)
    if do_tavg:
      for k, avg in self.tavg.items():
        p = self.params[k]
        if k in self.v_row_start:
          vs = self.v_row_start[k]
          res = Tensor.cat(p[:vs], avg.cast(p.dtype), dim=0)
        else:
          res = avg.cast(p.dtype)
          if self.is_sharded[k]: res = _zero_gather(res)
        p.assign(res); to_r.append(p)
    if do_ve:
      for k, avg in self.ve_avg.items():
        p = self.params[k]
        res = avg.cast(p.dtype)
        if self.is_sharded[k]: res = _zero_gather(res)
        p.assign(res); to_r.append(p)
    if to_r: Tensor.realize(*to_r)

    if do_bank:
      to_r2: list[Tensor] = []
      for k, avg in self.bank_ema.items():
        p = self.params[k]
        # Richardson correction on tail-avg weights (V-rows, attn_o, mlp): 0.55 - 0.2007 = 0.3493; Q/K: 0.55
        if k in self.v_row_start:
          vs = self.v_row_start[k]
          pf = p.float()
          b_qk, b_v = 0.55, 0.55 - 0.2007
          res = Tensor.cat(
            (pf[:vs] * (1.0 - b_qk) + avg[:vs] * b_qk).cast(p.dtype),
            (pf[vs:] * (1.0 - b_v) + avg[vs:] * b_v).cast(p.dtype),
            dim=0,
          )
        else:
          b = (0.55 - 0.2007) if k in self.tavg else 0.55
          pf = _zero_shard(p.float(), self.gpus) if self.is_sharded[k] else p.float()
          res = (pf * (1.0 - b) + avg * b).cast(p.dtype)
          if self.is_sharded[k]: res = _zero_gather(res)
        p.assign(res); to_r2.append(p)
      if to_r2: Tensor.realize(*to_r2)

    # Restore pre-ship Frobenius norms (decontraction, ONLY on decontract_keys, NOT ve_!)
    to_r3: list[Tensor] = []
    for k in self.decontract_keys:
      p = self.params[k]
      pf = _zero_shard(p.float(), self.gpus) if self.is_sharded[k] else p.float()
      na = pf.square().sum().sqrt()
      ratio = (na > 0.0).where(norms_before[k] / na, 1.0)
      res = (pf * ratio).cast(p.dtype)
      if self.is_sharded[k]: res = _zero_gather(res)
      p.assign(res); to_r3.append(p)
    if to_r3: Tensor.realize(*to_r3)

class Trainer:
  def __init__(self, args):
    self.args = args
    self.gpus = tuple(f"AMD:{i}" for i in range(args.gpus))
    self.world_size = args.gpus
    Device.open_all(self.gpus)
    arch = Device[self.gpus[0]].renderer.target.arch
    if arch.startswith("gfx12"):
      pl = int(os.environ.get("AM_POWER_LIMIT", "0"))
      assert 0 < pl <= 210, f"Safety guard: AM_POWER_LIMIT must be set in (0, 210] on {arch} (got {pl})"
      print(f"Hardware safety check OK: arch={arch}, AM_POWER_LIMIT={pl}W on {args.gpus} GPUs", flush=True)
    ga_parts = tuple(int(x) for x in args.ga_schedule.split(","))
    assert len(ga_parts) == 3 and all(g >= 1 for g in ga_parts), f"Invalid --ga_schedule {args.ga_schedule}"
    t_parts = tuple(int(x) for x in args.t_schedule.split(",") if x.strip()) if args.t_schedule else ()
    p_s2_ramp = tuple(int(x) for x in args.p_s2_ramp.split(",") if x.strip()) if args.p_s2_ramp else ()
    self.stages = build_default_stages(args.steps, t_base=args.t_base, full_bs_scale=args.bs_scale,
                                       no_s3_full=args.no_s3_full, p_cand=args.p_cand, no_mtp=args.no_mtp,
                                       full_from_s2=args.full_from_s2, s3_steps=args.s3_steps,
                                       split_steps=args.split_steps, ga_schedule=ga_parts,
                                       t_schedule=t_parts, s3_full_t_local=args.s3_full_t_local,
                                       s3_t_local=args.s3_t_local, p_s1=args.p_s1, p_s2=args.p_s2,
                                       s3_taper_steps=args.s3_taper_steps, s3_taper_ga=args.s3_taper_ga,
                                       s0_frac=args.s0_frac, s1_frac=args.s1_frac,
                                       p_s2_ramp=p_s2_ramp, lr_s2_cap=args.lr_s2_cap)
    self.total_steps = sum(s.steps for s in self.stages)
    self.scheduled_steps = sum(s.steps for s in self.stages if not s.split_embed) or self.total_steps
    self.max_t_local = max(s.t_local for s in self.stages)
    self.has_ga = any(s.grad_accum > 1 for s in self.stages)

    self.step_stage: list[tuple[StageSpec, float, int]] = []
    for s_idx, st in enumerate(self.stages):
      for k in range(st.steps):
        self.step_stage.append((st, k / max(1, st.steps), s_idx))
    self.rail_engage_step = int(self.total_steps * 0.43)

    total_toks = sum(st.steps * st.t_local * st.grad_accum * self.world_size for st in self.stages)
    print(f"=== Modded-NanoGPT tinygrad on {args.gpus}x AMD ({arch}) ===", flush=True)
    print(f"Total steps={self.total_steps}, total_tokens={total_toks/1e6:.1f}M, D={args.model_dim}, mlp_hdim={args.mlp_hdim}, ngram_vocab={args.ngram_vocab:,}", flush=True)
    for st in self.stages:
      print(f"  {st.name:10s}: {st.steps:4d} steps | gbs={st.t_local*st.grad_accum*self.world_size:7d} (ga={st.grad_accum}) | P={st.p_candidates:5d} | win=({st.ws_short},{st.ws_long}) | seq={st.max_seq_len}", flush=True)

    self.prefix_table = build_prefix_table(VOCAB_SIZE)
    self.canon_mask_np: np.ndarray | None = None
    self._canon_thread: threading.Thread | None = None
    if args.canonical_mask:
      def _build_cm(): self.canon_mask_np = build_canonical_mask(VOCAB_SIZE, cache_dir=args.data_dir)
      self._canon_thread = threading.Thread(target=_build_cm, daemon=True)
      self._canon_thread.start()

    _ti0 = time.perf_counter()
    assert args.model_dim % 128 == 0
    num_heads = args.model_dim // 128
    self.model = ModdedGPT(
      self.gpus, model_dim=args.model_dim, num_heads=num_heads, head_dim=128,
      mlp_hdim=args.mlp_hdim, max_seq_len=max(self.max_t_local, args.val_t_local),
      use_ngram=(args.ngram_vocab > 0), use_parallel_mlp=(not args.no_parallel_mlp),
      seed=args.seed, ngram_channels=args.ngram_channels,
    )
    self.use_packed_anvil = (self.world_size > 1 and os.environ.get("PACKED_ANVIL", "1") != "0")
    if self.has_ga or self.use_packed_anvil:
      sk_anvil = (8 if (arch.startswith(("gfx94", "gfx95")) and self.use_packed_anvil and not self.has_ga
                        and os.environ.get("FP8_ANVIL_RS", "1") != "0" and os.environ.get("XGMI_P2P", "1") != "0"
                        and os.environ.get("FUSED_RSK_ANVIL", "1") != "0"
                        and all(st.t_local % 1024 == 0 for st in self.stages)) else 0)
      sk_max_mul = (4 if all(st.t_local % 4096 == 0 for st in self.stages) else
                    2 if all(st.t_local % 2048 == 0 for st in self.stages) else 1)
      self.model.init_anvil_dw_accs(sk_part=sk_anvil, sk_max_mul=sk_max_mul)
    if self.use_packed_anvil and os.environ.get("FP8_W_CACHE", "1") != "0":
      self.model.init_fp8_weight_cache()
    _ti1 = time.perf_counter()

    self.ngram: ShardedNgramTable | None = None
    if args.ngram_vocab > 0:
      max_chunk = 65_536 if args.ngram_max_cache <= 262_144 else (131_072 if args.ngram_max_cache <= 524_288 else 196_608)
      max_owner = min(1_572_864, max(args.ngram_max_cache, int(args.ngram_max_cache * 1.25)))
      self.ngram = ShardedNgramTable(
        self.gpus, vocab_size=args.ngram_vocab, dim=args.model_dim,
        max_cache_rows=args.ngram_max_cache, max_chunk_rows=max_chunk, max_owner_rows=max_owner,
        int8_table=(not args.no_ngram_int8),
      )
    _ti2 = time.perf_counter()

    # ANVIL groups over per-layer contiguous 2D weights (balanced True P2P ReduceScatter + AllGather!)
    proj_lr_mul = 2.0 * (args.mlp_hdim / args.model_dim) ** 0.5  # match record #360 c_proj LR!
    full_v_layers = [l for l in self.model.attn_layers if l not in self.model.half_v_layers]
    D_m = args.model_dim
    D_n = D_m // 2
    H_m = self.model.num_heads
    hd_w = 2 * self.model.head_dim  # 256 per head-pair (exact Record #92 qk_bank!)
    hd_n = self.model.head_dim      # 128 per narrow head-pair
    grp_specs = [g for g in [
      ([self.model.mlp_fc[s] for s in self.model.mlp_slots], [f"mlp_fc_{s}" for s in self.model.mlp_slots], None, None),
      ([self.model.mlp_proj[s] for s in self.model.mlp_slots], [f"mlp_proj_{s}" for s in self.model.mlp_slots], [proj_lr_mul] * len(self.model.mlp_slots), None),
      ([self.model.attn_qkv[l] for l in self.model.wide_qk_layers], [f"attn_qkv_{l}" for l in self.model.wide_qk_layers], None, (hd_w,) * H_m + (D_m,)),
      ([self.model.attn_qkv[l] for l in self.model.narrow_qk_layers], [f"attn_qkv_{l}" for l in self.model.narrow_qk_layers], None, (hd_n,) * H_m + (D_m,)),
      ([self.model.attn_qkv[l] for l in self.model.half_v_layers], [f"attn_qkv_{l}" for l in self.model.half_v_layers], None, (hd_n,) * H_m + (D_n,)),
      ([self.model.attn_o[l] for l in full_v_layers], [f"attn_o_{l}" for l in full_v_layers], None, None),
      ([self.model.attn_o[l] for l in self.model.half_v_layers], [f"attn_o_{l}" for l in self.model.half_v_layers], [1.0 / (2.0 ** 0.5)] * len(self.model.half_v_layers), None),
    ] if g[0]]
    bal_slots = assign_balanced_slots([(len(ps), ps[0].shape[0], ps[0].shape[1]) for ps, _, _, _ in grp_specs], self.world_size)
    self.anvil_groups: list[AnvilListGroup] = [
      AnvilListGroup(
        ps, self.gpus, lr=args.anvil_lr, wd=args.anvil_wd, lr_muls=lmuls,
        dw_bufs=[self.model.anvil_dw_accs[k] for k in ks] if self.use_packed_anvil else None,
        slot_ids=sids, split_rows=srows,
      )
      for (ps, ks, lmuls, srows), sids in zip(grp_specs, bal_slots)
    ]
    _fp8_w_by_id = (
      {id(p): self.model.fp8_w_cache[k] for ps, ks, _, _ in grp_specs for p, k in zip(ps, ks) if k in self.model.fp8_w_cache}
      if hasattr(self.model, "fp8_w_cache") else None
    )
    self.packed_anvil: PackedAnvilRunner | None = (
      PackedAnvilRunner(self.anvil_groups, self.gpus, fp8_w_cache=_fp8_w_by_id) if self.use_packed_anvil else None
    )
    self._anvil_fp8_ag: bool = bool(self.packed_anvil is not None and self.packed_anvil.use_fp8_ag)
    self._anvil_jit: TinyJit | None = None
    self._anvil_bf16_sync_jit: TinyJit | None = None
    # Sharded bf16 gradient destinations + persistent Direct-P2P staging buffers for Adam ReduceScatter
    self._lm_g_shard = Tensor.zeros(VOCAB_SIZE, args.model_dim, dtype=dtypes.bfloat16).shard(self.gpus, axis=0).realize()
    self._emb_g_shard = Tensor.zeros(VOCAB_SIZE, args.model_dim, dtype=dtypes.bfloat16).shard(self.gpus, axis=0).realize()
    self._ve_g_shards = [Tensor.zeros(VOCAB_SIZE, args.model_dim, dtype=dtypes.bfloat16).shard(self.gpus, axis=0).realize() for _ in self.model.ve_planes]
    _use_p2p_adam = (self.world_size > 1 and arch.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("XGMI_P2P", "1") != "0")
    _adam_rs_dt = dtypes.uint8 if (os.environ.get("FP8_ADAM_RS", "1") != "0") else dtypes.bfloat16
    self._adam_rs_bufs_a: list[Tensor] | None = (
      [Tensor.empty(VOCAB_SIZE * args.model_dim, dtype=_adam_rs_dt, device=g).realize() for g in self.gpus] if _use_p2p_adam else None
    )
    self._adam_rs_bufs_b: list[Tensor] | None = (
      [Tensor.empty(VOCAB_SIZE * args.model_dim, dtype=_adam_rs_dt, device=g).realize() for g in self.gpus] if _use_p2p_adam else None
    )
    self._adam_rs_ve_bufs: list[list[Tensor]] | None = (
      [[Tensor.empty(VOCAB_SIZE * args.model_dim, dtype=_adam_rs_dt, device=g).realize() for g in self.gpus]
       for _ in self.model.ve_planes] if _use_p2p_adam else None
    )

    # Cautious AdamW for lm_head, embed, 4x ve_planes, scalars, MUDD weights/gates
    alr, awd = args.adam_lr, args.adam_wd
    self.adam_lm = CautiousAdamParam(self.model.lm_head, self.gpus, lr=alr, wd=awd * 150.0, b1=0.5, b2=0.95, sharded=True)
    self.adam_embed = CautiousAdamParam(self.model.embed, self.gpus, lr=alr, wd=awd * 150.0, b1=0.5, b2=0.95, sharded=True)
    self.adam_ves = [
      CautiousAdamParam(p, self.gpus, lr=alr * args.ve_lr_mul, wd=awd * 5.0, b1=0.75, b2=0.95, sharded=True)
      for p in self.model.ve_planes
    ]
    self.adam_small: dict[str, CautiousAdamParam] = {
      "scalars":      CautiousAdamParam(self.model.scalars, self.gpus, lr=alr * 5.0, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
      "smear_gate":   CautiousAdamParam(self.model.smear_gate, self.gpus, lr=alr * 0.01, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
      "post_lambdas": CautiousAdamParam(self.model.post_lambdas, self.gpus, lr=alr, wd=0.0, b1=0.9, b2=0.95, local_rep=True),
      "resid_lambdas":CautiousAdamParam(self.model.resid_lambdas, self.gpus, lr=alr * 5.0, wd=0.0, b1=0.9, b2=0.95, local_rep=True),
      "mudd0_w1":     CautiousAdamParam(self.model.mudd0_w1, self.gpus, lr=alr * 0.25, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mudd0_w2":     CautiousAdamParam(self.model.mudd0_w2, self.gpus, lr=alr * 0.25, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mudd0_b2":     CautiousAdamParam(self.model.mudd0_b2, self.gpus, lr=alr * 0.25, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
      "mudd1_w1":     CautiousAdamParam(self.model.mudd1_w1, self.gpus, lr=alr * 0.25, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mudd1_w2":     CautiousAdamParam(self.model.mudd1_w2, self.gpus, lr=alr * 0.25, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mudd1_w2g":    CautiousAdamParam(self.model.mudd1_w2g, self.gpus, lr=alr * 0.25, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mudd1_b2":     CautiousAdamParam(self.model.mudd1_b2, self.gpus, lr=alr * 0.25, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
      "mgate0_w1":    CautiousAdamParam(self.model.mgate0_w1, self.gpus, lr=alr * 0.1, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mgate0_w2":    CautiousAdamParam(self.model.mgate0_w2, self.gpus, lr=alr * 0.1, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mgate0_b2":    CautiousAdamParam(self.model.mgate0_b2, self.gpus, lr=alr * 0.1, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
      "mgate1_w1":    CautiousAdamParam(self.model.mgate1_w1, self.gpus, lr=alr * 0.1, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mgate1_w2":    CautiousAdamParam(self.model.mgate1_w2, self.gpus, lr=alr * 0.1, wd=awd, b1=0.9, b2=0.99, local_rep=True),
      "mgate1_b2":    CautiousAdamParam(self.model.mgate1_b2, self.gpus, lr=alr * 0.1, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
      "_mudd_gate_scale": CautiousAdamParam(self.model._mudd_gate_scale, self.gpus, lr=alr * 0.1, wd=0.0, b1=0.9, b2=0.99, local_rep=True),
    }
    for i, g in enumerate(self.model.ve_gates):
      self.adam_small[f"ve_gate_{i}"] = CautiousAdamParam(g, self.gpus, lr=alr, wd=awd, b1=0.9, b2=0.99, local_rep=True)
    _loc_opts = [opt for opt in self.adam_small.values() if opt.local_rep]
    self.packed_small_adam: PackedSmallAdam | None = (
      PackedSmallAdam(_loc_opts, self.gpus) if (_loc_opts and os.environ.get("PACKED_SMALL_ADAM", "1") != "0") else None
    )
    self.model._tgate_max_t = max(st.t_local for st in self.stages)
    self.model.init_tgate_accs(self.model._tgate_max_t)

    self.named_params = self.model.named_params()
    s3_start = 0
    _acc_s = 0
    for _st in self.stages:
      if _st.p_candidates == 0 and _acc_s > 0:
        s3_start = _acc_s
        break
      _acc_s += _st.steps
    v_row_start = {f"attn_qkv_{l}": 2 * self.model.num_heads * self.model.attn_dims[l][0] for l in self.model.attn_layers}
    self.tail_avg = TailAverager(self.named_params, self.gpus, self.total_steps, adam_period=args.adam_period,
                                 v_row_start=v_row_start)
    self.all_params = list(self.named_params.values()) + self.model.all_sinks()
    _ti3 = time.perf_counter()
    self.init_weights_np = {} if args.no_warmup else {
      k: (v.bitcast(dtypes.uint16).numpy() if v.dtype == dtypes.bfloat16 else v.float().numpy())
      for k, v in self.named_params.items()
    }
    _ti4 = time.perf_counter()
    print(f"Init timing: model={_ti1-_ti0:.1f}s | ngram={_ti2-_ti1:.1f}s | optim={_ti3-_ti2:.1f}s | snap={_ti4-_ti3:.1f}s", flush=True)

    # MULTI-BANK packed scalar buffers in host-pinned/BAR memory -> zero-bubble async pipeline!
    self._use_async_pipe = (self.use_packed_anvil and os.environ.get("ASYNC_PIPE", "1") != "0")
    self._fuse_fwd_anvil = (self._use_async_pipe and not self.has_ga and os.environ.get("FUSE_FWD_ANVIL", "1") != "0")
    self._n_pipe_banks = 8 if self._use_async_pipe else 1
    self.step_scalars_t = [_mk_bar_tensor((16,), dtypes.float32, self.gpus, axis=None) for _ in range(self._n_pipe_banks)]
    self._step_scalars_cpu = np.zeros(16, dtype=np.float32)
    self._keep0_t = Tensor([0.0], dtype=dtypes.float32, device=self.gpus).realize()
    self._keep1_t = Tensor([1.0], dtype=dtypes.float32, device=self.gpus).realize()
    self._pipe_bank = 0
    self._async_in_flight = False
    self._banks_in_flight: set[int] = set()
    self._bank_tl: list[list[int] | None] = [None] * self._n_pipe_banks

    # Reusable per-stage PACKED GPU input buffers (keyed by (t_local, P_buf, ga))
    self._use_dyn_p = (os.environ.get("DYN_P", "1") != "0")
    self._p_buf_map: dict[int, int] = {}
    if self._use_dyn_p:
      for _st in self.stages:
        if _st.p_candidates > 0:
          self._p_buf_map[_st.t_local] = max(self._p_buf_map.get(_st.t_local, 0), _st.p_candidates)
    self.stage_bufs: dict[tuple[int, int, int], tuple[list[Tensor], list[Tensor | None], list[Tensor], np.ndarray]] = {}
    self.fwd_jits: dict[tuple[int, int, int], TinyJit] = {}
    self.active_fwd_key: tuple[int, int, int] | None = None
    self.active_fwd_jit: TinyJit | None = None
    self.adam_jits: dict[tuple[bool, bool], TinyJit] = {}

    self.train_loader = FineWebDataLoader(
      os.path.join(args.data_dir, "fineweb_train_*.bin"),
      self.world_size, max(args.ngram_vocab, 4), self.prefix_table, ngram_channels=args.ngram_channels,
    )

  def _p_buf(self, st: StageSpec) -> int:
    return self._p_buf_map.get(st.t_local, st.p_candidates) if (self._use_dyn_p and st.p_candidates > 0) else st.p_candidates

  def _sync_gpus(self):
    for g in self.gpus: Device[g].synchronize()
    self._async_in_flight = False
    self._banks_in_flight.clear()
    for i in range(len(self._bank_tl)): self._bank_tl[i] = None

  def _wait_bank(self, bank: int):
    tl = self._bank_tl[bank]
    if tl is not None:
      for g, tv in zip(self.gpus, tl):
        d = Device[g]
        d._wait_signal(d.timeline.host.view(fmt="Q"), tv)
      self._bank_tl[bank] = None
      self._banks_in_flight.discard(bank)
    elif bank in self._banks_in_flight:
      self._sync_gpus()

  def _get_stage_bufs(self, t_local: int, P: int, ga: int) -> tuple[list[Tensor], list[Tensor | None], list[Tensor], np.ndarray]:
    n_slots = (self._n_pipe_banks * ga) if self._use_async_pipe else ga
    # Reuse any existing buffer set for the same (t_local, P) with >= n_slots (saves VRAM across ga=1,2,4!)
    for (kt, kp, kn), val in self.stage_bufs.items():
      if kt == t_local and kp == P and kn >= n_slots:
        return val
    key = (t_local, P, n_slots)
    if key not in self.stage_bufs:
      W = self.world_size
      n_ng = self.args.ngram_channels
      n_ch = (5 + 3 * n_ng) if self.ngram is not None else 5
      packed_list = [_mk_bar_tensor((W, n_ch * t_local), dtypes.int32, self.gpus, axis=0) for _ in range(n_slots)]
      cand_list = [_mk_bar_tensor((W, P), dtypes.int32, self.gpus, axis=0) if P > 0 else None for _ in range(n_slots)]
      cmeta_list = [_mk_bar_tensor((W, 3), dtypes.float32, self.gpus, axis=0) for _ in range(n_slots)]
      host_pack = np.empty((W, n_ch * t_local), dtype=np.int32)
      self.stage_bufs[key] = (packed_list, cand_list, cmeta_list, host_pack)
    return self.stage_bufs[key]

  def _get_fwd_bwd_anvil_jit(self, t_local: int, P: int, ga: int = 1) -> TinyJit:
    """Single-JIT fwd+bwd+ANVIL for arbitrary grad_accum=ga (1x activation VRAM, ZERO inter-mb sync!)."""
    key = (t_local, P, ga)
    if self.args.keep_all_jits and key in self.fwd_jits:
      return self.fwd_jits[key]
    if self.active_fwd_key == key and self.active_fwd_jit is not None:
      return self.active_fwd_jit
    if not self.args.keep_all_jits:
      for p in self.all_params: p.grad = None
      if self.active_fwd_jit is not None: self.active_fwd_jit.reset()
      self.active_fwd_jit = None
      self.active_fwd_key = key
      # Evict stale stage_bufs & tgate_accs for other (t_local, P) configs to keep peak VRAM low on 32 GB GPUs
      for sk in [sk for sk in list(self.stage_bufs) if sk[0] != t_local or sk[1] != P]:
        del self.stage_bufs[sk]
      if hasattr(self.model, "_tgate_accs"):
        for tk in [tk for tk in list(self.model._tgate_accs) if tk[1] != t_local]:
          del self.model._tgate_accs[tk]
      _free_vram(self.gpus)

    use_ng = self.ngram is not None
    if self._use_async_pipe:
      assert ga == 1
      def _body(p_in: Tensor, cmeta_in: Tensor, sc_in: Tensor, acc_k: Tensor, cand_in: Tensor | None) -> Tensor:
        W = self.world_size
        lw = sc_in[5:10].contiguous()
        n_ng = self.args.ngram_channels if use_ng else 0
        inp, tgt, pref, doc, ord_t, ng_slots, ng_signs, ng_ord = fast_unpack_batch_i32(p_in, t_local, n_ng)
        cmeta_v = (cmeta_in + 0.0).contiguous()
        cand_v = fast_copy_cached_i32(cand_in) if (P > 0 and cand_in is not None) else None
        for p in self.all_params: p.grad = None
        loss = self.model.forward_train_loss(
          inp, tgt, pref, doc, lw, cmeta_v,
          candidates=cand_v,
          ngram_cache=self.ngram.cache if use_ng else None,
          ngram_slots=ng_slots, ngram_signs=ng_signs,
          ngram_grad_buf=self.ngram.grad_per_slot if use_ng else None,
          input_order=ord_t, ngram_order=ng_ord,
          dw_mode="accum", acc_keep=acc_k,
        )
        loss.backward()
        loss_det = loss.detach()
        to_realize: list[Tensor] = [loss_det]
        for sk in self.model.all_sinks():
          if sk.grad is not None: to_realize.append(sk.grad)
        if self.model.lm_head.grad is not None:
          to_realize += self.adam_lm.schedule_accum(self.model.lm_head.grad)
        for name, opt in self.adam_small.items():
          g = self.named_params[name].grad
          if g is not None:
            to_realize += opt.schedule_accum(g)
        loss_det.realize(*to_realize)
        for p in self.all_params: p.grad = None
        if self._fuse_fwd_anvil and self.packed_anvil is not None:
          self.packed_anvil.run_step(sc_in[0:1], sc_in[1:2], sc_in[2:3], sc_in[3:4])
          if not self._anvil_fp8_ag and hasattr(self.model, "fp8_w_cache") and self.model.fp8_w_cache:
            self.model.quantize_fp8_weights()
        return loss_det
      if P > 0:
        @TinyJit(capture_first=True)
        @Context(TRAINING=1)
        def _fwd_bwd_p(p_in: Tensor, cmeta_in: Tensor, sc_in: Tensor, acc_k: Tensor, cand_in: Tensor) -> Tensor:
          return _body(p_in, cmeta_in, sc_in, acc_k, cand_in)
        _fwd_bwd: TinyJit = _fwd_bwd_p
      else:
        @TinyJit(capture_first=True)
        @Context(TRAINING=1)
        def _fwd_bwd_np(p_in: Tensor, cmeta_in: Tensor, sc_in: Tensor, acc_k: Tensor) -> Tensor:
          return _body(p_in, cmeta_in, sc_in, acc_k, None)
        _fwd_bwd = _fwd_bwd_np
      if self.args.keep_all_jits:
        self.fwd_jits[key] = _fwd_bwd
      else:
        self.active_fwd_jit = _fwd_bwd
      return _fwd_bwd

    packed_list, cand_list, cmeta_list, _ = self._get_stage_bufs(t_local, P, ga)

    @TinyJit(capture_first=True)
    @Context(TRAINING=1)
    def _fwd_bwd() -> Tensor:
      W = self.world_size
      sc0   = self.step_scalars_t[0]
      lr_sc = sc0[0:1]
      mom   = sc0[1:2]
      fb    = sc0[2:3]
      fw    = sc0[3:4]
      lw    = sc0[5:10].contiguous()
      acc_k = sc0[13:14]

      n_ng = self.args.ngram_channels if use_ng else 0
      loss_sum: Tensor | None = None
      for mb_i in range(ga):
        inp, tgt, pref, doc, ord_t, ng_slots, ng_signs, ng_ord = fast_unpack_batch_i32(packed_list[mb_i], t_local, n_ng)
        cand_buf = fast_copy_cached_i32(cand_list[mb_i]) if (P > 0 and cand_list[mb_i] is not None) else None
        cmeta_buf = (cmeta_list[mb_i] + 0.0).contiguous()

        is_last = (mb_i == ga - 1)
        if self.use_packed_anvil:
          dw_mode, keep_t = "accum", acc_k
        elif ga == 1:
          dw_mode, keep_t = "allreduce", None
        elif not is_last:
          dw_mode, keep_t = "accum", (self._keep0_t if mb_i == 0 else self._keep1_t)
        else:
          dw_mode, keep_t = "add_allreduce", self._keep1_t

        for p in self.all_params: p.grad = None
        loss = self.model.forward_train_loss(
          inp, tgt, pref, doc, lw, cmeta_buf,
          candidates=cand_buf if P > 0 else None,
          ngram_cache=self.ngram.cache if use_ng else None,
          ngram_slots=ng_slots, ngram_signs=ng_signs,
          ngram_grad_buf=self.ngram.grad_per_slot if use_ng else None,
          input_order=ord_t, ngram_order=ng_ord,
          dw_mode=dw_mode, acc_keep=keep_t,
        )
        loss.backward()

        loss_det = loss.detach()
        loss_sum = loss_det if loss_sum is None else (loss_sum + loss_det)
        to_realize: list[Tensor] = [loss_sum]
        for sk in self.model.all_sinks():
          if sk.grad is not None: to_realize.append(sk.grad)
        if self.model.lm_head.grad is not None:
          to_realize += self.adam_lm.schedule_accum(self.model.lm_head.grad)
        for name, opt in self.adam_small.items():
          g = self.named_params[name].grad
          if g is not None:
            to_realize += opt.schedule_accum(g)

        if not is_last:
          Tensor.realize(*to_realize)
          for p in self.all_params: p.grad = None
          del loss, inp, tgt, pref, doc, ord_t, ng_slots, ng_signs, to_realize
          gc.collect()
        else:
          if not self.use_packed_anvil:
            for grp in self.anvil_groups:
              to_realize += grp.schedule_step(lr_sc, mom, fb, fw)
          return loss_sum.realize(*to_realize)
      assert loss_sum is not None
      return loss_sum

    if self.args.keep_all_jits:
      self.fwd_jits[key] = _fwd_bwd
    else:
      self.active_fwd_jit = _fwd_bwd
    return _fwd_bwd

  def _get_packed_anvil_jit(self) -> TinyJit:
    if self._anvil_jit is not None:
      return self._anvil_jit
    assert self.packed_anvil is not None
    runner = self.packed_anvil
    @TinyJit(capture_first=True)
    def _anvil_step(sc_in: Tensor) -> Tensor:
      lr_sc = sc_in[0:1]
      mom   = sc_in[1:2]
      fb    = sc_in[2:3]
      fw    = sc_in[3:4]
      res = runner.run_step(lr_sc, mom, fb, fw)
      if not self._anvil_fp8_ag and hasattr(self.model, "fp8_w_cache") and self.model.fp8_w_cache:
        self.model.quantize_fp8_weights()
      return res
    self._anvil_jit = _anvil_step
    return _anvil_step

  def _get_anvil_bf16_sync_jit(self) -> TinyJit:
    if self._anvil_bf16_sync_jit is not None:
      return self._anvil_bf16_sync_jit
    assert self.packed_anvil is not None
    runner = self.packed_anvil
    @TinyJit(capture_first=True)
    def _sync_bf16():
      runner.sync_bf16_weights()
    self._anvil_bf16_sync_jit = _sync_bf16
    return _sync_bf16

  def _get_adam_jit(self, is_split: bool, do_ve: bool = True) -> TinyJit:
    key = (is_split, do_ve)
    if key in self.adam_jits:
      return self.adam_jits[key]

    @TinyJit(capture_first=True)
    @Context(TRAINING=1)
    def _adam_step(sc_in: Tensor) -> Tensor:
      lr_sc = sc_in[0:1]
      astep = sc_in[4:5]
      b1_ve = sc_in[10:11]
      b2_ve = sc_in[11:12]
      wd_ve = sc_in[12:13]
      lm_use_acc = False
      use_p2p_rs = (self.world_size > 1 and os.environ.get("P2P_RS_ADAM", "1") != "0")
      arch_a = Device[self.gpus[0]].renderer.target.arch
      use_xgmi_ag = (use_p2p_rs and arch_a.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("XGMI_P2P", "1") != "0")
      if use_p2p_rs:
        # Phase 1+2 for lm_head / embed + VE planes: realize casts before zeroing to avoid WAR staging copies!
        cast_r: list[Tensor] = []
        zero_r: list[Tensor] = []
        fin_pairs: list[tuple[list[Tensor], Tensor]] = []
        if not is_split:
          lm_loc, z_lm = p2p_reducescatter_bf16_prep(self.model.embed_grad_acc, self.gpus, self.model.lm_grad_acc,
                                                     zero_src=True, out_bufs=self._adam_rs_bufs_a)
          cast_r += lm_loc; zero_r += z_lm
          fin_pairs.append((lm_loc, self._lm_g_shard))
        else:
          emb_loc, z_em = p2p_reducescatter_bf16_prep(self.model.embed_grad_acc, self.gpus,
                                                      zero_src=True, out_bufs=self._adam_rs_bufs_a)
          lm_loc, z_lm = p2p_reducescatter_bf16_prep(self.model.lm_grad_acc, self.gpus,
                                                     zero_src=True, out_bufs=self._adam_rs_bufs_b)
          cast_r += emb_loc + lm_loc; zero_r += z_em + z_lm
          fin_pairs.append((emb_loc, self._emb_g_shard))
          fin_pairs.append((lm_loc, self._lm_g_shard))
        if do_ve and self._adam_rs_ve_bufs is not None:
          for idx in range(len(self.adam_ves)):
            vl, zv = p2p_reducescatter_bf16_prep(self.model.ve_grad_accs[idx], self.gpus,
                                                 zero_src=True, out_bufs=self._adam_rs_ve_bufs[idx])
            cast_r += vl; zero_r += zv
            fin_pairs.append((vl, self._ve_g_shards[idx]))
        Tensor.realize(*cast_r)
        if zero_r: Tensor.realize(*zero_r)
        fin_r: list[Tensor] = []
        W = self.world_size
        rs_syncs: list[list[Tensor]] | None = None
        if len(fin_pairs) > 1 and W > 1 and Device[self.gpus[0]].renderer.target.arch.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("XGMI_P2P", "1") != "0":
          # 1 shared tiny sync token per peer GPU covering ALL tables in fin_pairs (cuts 35 -> 7 SDMA syncs!)
          per_src = [Tensor.cat(*[locs[p].reshape(-1)[:1] for locs, _ in fin_pairs], dim=0).contiguous() for p in range(W)]
          rs_syncs = [[per_src[(owner + k) % W].to(self.gpus[owner]) for k in range(1, W)] for owner in range(W)]
        for locs, dst_sh in fin_pairs:
          fin_r += p2p_reducescatter_bf16_finish(locs, dst_sh, self.gpus, syncs_by_owner=rs_syncs)
        Tensor.realize(*fin_r)
        if do_ve and self._adam_rs_ve_bufs is None:
          for idx in range(len(self.adam_ves)):
            vl, zv = p2p_reducescatter_bf16_prep(self.model.ve_grad_accs[idx], self.gpus, zero_src=True)
            Tensor.realize(*vl)
            if zv: Tensor.realize(*zv)
            rs_v = p2p_reducescatter_bf16_finish(vl, self._ve_g_shards[idx], self.gpus)
            Tensor.realize(*rs_v)

        # Phase 3: Fused Cautious AdamW on sharded bf16 grads + AllGather updated weights!
        to_realize: list[Tensor] = []
        if use_xgmi_ag:
          ag_pairs: list[tuple[Tensor, Tensor]] = []
          sh_outs: list[Tensor] = []
          w_lm, o_lm = self.adam_lm.schedule_step_sharded_only(self._lm_g_shard, lr_sc, astep)
          ag_pairs.append((w_lm, self.model.lm_head)); sh_outs += o_lm
          if is_split:
            w_em, o_em = self.adam_embed.schedule_step_sharded_only(self._emb_g_shard, lr_sc, astep)
            ag_pairs.append((w_em, self.model.embed)); sh_outs += o_em
          if do_ve:
            for idx, opt_ve in enumerate(self.adam_ves):
              w_v, o_v = opt_ve.schedule_step_sharded_only(self._ve_g_shards[idx], lr_sc, astep,
                                                           b1_override=b1_ve, b2_override=b2_ve, wd_mul=wd_ve)
              ag_pairs.append((w_v, opt_ve.param)); sh_outs += o_v
          Tensor.realize(*sh_outs)
          for w_sh, dst_p in ag_pairs:
            # Uses core tinygrad direct-dst handle_p2p_allgather (zero temp buffer, zero custom HIP!)
            dst_p.assign(Tensor(w_sh.uop.copy_to_device(dst_p.device)))
            to_realize.append(dst_p)
          if not is_split:
            self.model.embed.assign(self.model.lm_head)
            to_realize.append(self.model.embed)
        else:
          if not is_split:
            to_realize += self.adam_lm.schedule_step(self._lm_g_shard, lr_sc, astep, use_acc=lm_use_acc)
            self.model.embed.assign(self.model.lm_head)
            to_realize.append(self.model.embed)
          else:
            to_realize += self.adam_lm.schedule_step(self._lm_g_shard, lr_sc, astep, use_acc=lm_use_acc)
            to_realize += self.adam_embed.schedule_step(self._emb_g_shard, lr_sc, astep, use_acc=False)
          if do_ve:
            for idx, opt_ve in enumerate(self.adam_ves):
              to_realize += opt_ve.schedule_step(self._ve_g_shards[idx], lr_sc, astep, use_acc=False,
                                                 b1_override=b1_ve, b2_override=b2_ve, wd_mul=wd_ve)
        # Packed single AllReduce + 1 fused kernel for ALL 22 local_rep adam_small params (269 -> 3 kernels!)
        W = self.world_size
        if self.packed_small_adam is not None:
          to_realize += self.packed_small_adam.schedule_step(sc_in)
        else:
          local_opts = [opt for opt in self.adam_small.values() if opt.local_rep]
          if local_opts:
            packed_small = Tensor.cat(*[opt.grad_acc.reshape(W, -1) for opt in local_opts], dim=1).contiguous()
            summed_small = packed_small.sum(axis=0).contiguous()
            off = 0
            for opt in local_opts:
              sz = int(np.prod(opt.base_shape))
              g_s = summed_small[off:off + sz].reshape(opt.base_shape)
              to_realize += opt.schedule_step(g_s, lr_sc, astep, use_acc=True)
              off += sz
        for opt in self.adam_small.values():
          if not opt.local_rep:
            to_realize += opt.schedule_step(None, lr_sc, astep, use_acc=True)
        return astep.realize(*to_realize)

      to_realize = []
      if not is_split:
        tot_g = (self.model.embed_grad_acc + self.model.lm_grad_acc).cast(dtypes.bfloat16).contiguous().sum(axis=0)
        self.model.embed_grad_acc.assign(Tensor.zeros_like(self.model.embed_grad_acc))
        self.model.lm_grad_acc.assign(Tensor.zeros_like(self.model.lm_grad_acc))
        to_realize += [self.model.embed_grad_acc, self.model.lm_grad_acc]
        to_realize += self.adam_lm.schedule_step(tot_g, lr_sc, astep, use_acc=lm_use_acc)
        self.model.embed.assign(self.model.lm_head)
        to_realize.append(self.model.embed)
      else:
        emb_g = self.model.embed_grad_acc.cast(dtypes.bfloat16).contiguous().sum(axis=0)
        self.model.embed_grad_acc.assign(Tensor.zeros_like(self.model.embed_grad_acc))
        lm_g = self.model.lm_grad_acc.cast(dtypes.bfloat16).contiguous().sum(axis=0)
        self.model.lm_grad_acc.assign(Tensor.zeros_like(self.model.lm_grad_acc))
        to_realize += [self.model.embed_grad_acc, self.model.lm_grad_acc]
        to_realize += self.adam_lm.schedule_step(lm_g, lr_sc, astep, use_acc=lm_use_acc)
        to_realize += self.adam_embed.schedule_step(emb_g, lr_sc, astep, use_acc=False)

      if do_ve:
        for idx, opt_ve in enumerate(self.adam_ves):
          ve_g = self.model.ve_grad_accs[idx].cast(dtypes.bfloat16).contiguous().sum(axis=0)
          self.model.ve_grad_accs[idx].assign(Tensor.zeros_like(self.model.ve_grad_accs[idx]))
          to_realize.append(self.model.ve_grad_accs[idx])
          to_realize += opt_ve.schedule_step(ve_g, lr_sc, astep, use_acc=False,
                                             b1_override=b1_ve, b2_override=b2_ve, wd_mul=wd_ve)

      W = self.world_size
      local_opts = [opt for opt in self.adam_small.values() if opt.local_rep]
      if local_opts:
        packed_small = Tensor.cat(*[opt.grad_acc.reshape(W, -1) for opt in local_opts], dim=1).contiguous()
        summed_small = packed_small.sum(axis=0).contiguous()
        off = 0
        for opt in local_opts:
          sz = int(np.prod(opt.base_shape))
          g_s = summed_small[off:off + sz].reshape(opt.base_shape)
          to_realize += opt.schedule_step(g_s, lr_sc, astep, use_acc=True)
          off += sz
      for opt in self.adam_small.values():
        if not opt.local_rep:
          to_realize += opt.schedule_step(None, lr_sc, astep, use_acc=True)

      return astep.realize(*to_realize)

    self.adam_jits[key] = _adam_step
    return _adam_step

  def copy_lm_adam_to_embed(self):
    # Free old tied Adam JITs (& non-split fwd JITs) to reclaim VRAM on 32GB GPUs unless keep_all_jits/CDNA3 keeps all JITs resident!
    is_cdna3 = Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95"))
    if not is_cdna3 and not self.args.keep_all_jits:
      for k in [k for k in list(self.adam_jits) if not k[0]]:
        self.adam_jits[k].reset()
        del self.adam_jits[k]
      split_keys = {(st.t_local, st.p_candidates, 1 if self.use_packed_anvil else st.grad_accum) for st in self.stages if st.split_embed}
      if self.args.keep_all_jits:
        for k in [k for k in list(self.fwd_jits) if k not in split_keys]:
          self.fwd_jits[k].reset()
          del self.fwd_jits[k]
      elif self.active_fwd_key not in split_keys:
        if self.active_fwd_jit is not None: self.active_fwd_jit.reset()
        self.active_fwd_jit = None
        self.active_fwd_key = None
      gc.collect()
      _free_vram(self.gpus)
    if getattr(self, "_jit_copy_lm_to_embed", None) is not None:
      self._jit_copy_lm_to_embed()
    else:
      self.adam_embed.master.assign(self.adam_lm.master)
      self.adam_embed.m.assign(self.adam_lm.m)
      self.adam_embed.v.assign(self.adam_lm.v)
      self.model.embed.assign(self.model.lm_head)
      Tensor.realize(self.adam_embed.master, self.adam_embed.m, self.adam_embed.v, self.model.embed)

  def reset_state(self, keep_active_jit: bool = True):
    if not keep_active_jit:
      if self.active_fwd_jit is not None: self.active_fwd_jit.reset()
      self.active_fwd_jit = None
      self.active_fwd_key = None
      gc.collect()
      for g in self.gpus: Device[g].allocator.free_cache()
    for k, p in self.named_params.items():
      arr = self.init_weights_np[k]
      mb = p.uop.buffer
      bufs = mb.bufs if hasattr(mb, "bufs") else [mb]
      if isinstance(p.device, tuple) and p.uop.axis == 0:
        for r, b in enumerate(bufs):
          sl = np.ascontiguousarray(arr[r])
          hmv = b.ensure_allocated()._host_mv()
          if hmv is not None: hmv[:] = memoryview(sl).cast("B")
          else: b.copy_from(Buffer("NPY", sl.nbytes, opaque=memoryview(sl).cast("B")))
      else:
        ac = np.ascontiguousarray(arr)
        mv = memoryview(ac).cast("B")
        src = None
        for b in bufs:
          hmv = b.ensure_allocated()._host_mv()
          if hmv is not None: hmv[:] = mv
          else:
            if src is None: src = Buffer("NPY", ac.nbytes, opaque=mv)
            b.copy_from(src)
    self.model.zero_emb_grad_accs()
    if hasattr(self.model, "fp8_w_cache") and self.model.fp8_w_cache:
      self.model.quantize_fp8_weights()
    for grp in self.anvil_groups: grp.reset()
    self.adam_lm.reset(); self.adam_embed.reset()
    for opt in self.adam_ves: opt.reset()
    for opt in self.adam_small.values(): opt.reset()
    if self.packed_small_adam is not None: self.packed_small_adam.reset()
    if self.ngram is not None: self.ngram.reset()
    self.tail_avg.reset()
    self.train_loader.reset()
    st0 = self.stages[0]
    self.model.reset_yarns(st0.ws_short, st0.ws_long, seq_len=self.max_t_local)

  def _update_step_scalars(self, step: int, st: StageSpec, frac: float, adam_step_num: int, bank: int = 0):
    lr_sc = get_lr_scale(step, self.scheduled_steps, st.lr_mul, self.args.cooldown_frac, self.args.lr_floor)
    rb = get_rail_beta(step, self.total_steps)
    fb = RAIL_FAST_BETA if step >= self.rail_engage_step else rb
    fw = RAIL_FAST_WEIGHT if step >= self.rail_engage_step else 1.0
    mtp = [a + (b - a) * frac for a, b in zip(st.mtp_start, st.mtp_end)]
    pw = st.prefix_weights[min(len(st.prefix_weights) - 1, int(frac * len(st.prefix_weights)))]
    inv_toks = 1.0 / (self.world_size * st.t_local * st.grad_accum)

    sc = self._step_scalars_cpu
    slow_ve = (step >= self.args.ve_period_start) and (self.args.ve_period > 2)
    ve_mul = max(1.0, self.args.ve_period / 2.0) if slow_ve else 1.0
    sc[0] = lr_sc; sc[1] = rb; sc[2] = fb; sc[3] = fw; sc[4] = float(max(1, adam_step_num))
    sc[5] = mtp[0]; sc[6] = mtp[1]; sc[7] = mtp[2]; sc[8] = pw; sc[9] = inv_toks
    sc[10] = 0.75 ** ve_mul; sc[11] = 0.95 ** ve_mul; sc[12] = ve_mul
    _copy_to_replicated(self.step_scalars_t[bank], sc)
    return lr_sc

  def _adam_period_for(self, st: StageSpec) -> int:
    return self.args.adam_period

  def _run_one_step(self, step: int, batches: list[TrainBatch], slots_list: list[np.ndarray] | None,
                    st: StageSpec, frac: float, adam_step_num: int, read_loss: bool = False,
                    orders_list: list[np.ndarray] | None = None, sync_after: bool = True) -> float:
    ap = self._adam_period_for(st)
    do_adam = (step % ap == (ap - 1)) or (step + 1 == self.total_steps)
    is_split = st.split_embed
    ga = len(batches)
    assert ga == st.grad_accum
    bank = self._pipe_bank if self._use_async_pipe else 0
    if self._use_async_pipe:
      self._wait_bank(bank)
      self._pipe_bank = (self._pipe_bank + 1) % self._n_pipe_banks
    self._update_step_scalars(step, st, frac, adam_step_num, bank=bank)

    jit_ga = 1 if self.use_packed_anvil else ga
    buf_ga = ga if self._use_async_pipe else jit_ga
    p_b = self._p_buf(st)
    packed_list, cand_list, cmeta_list, host_pack = self._get_stage_bufs(st.t_local, p_b, buf_ga)
    fwd_jit = self._get_fwd_bwd_anvil_jit(st.t_local, p_b, jit_ga)
    T = st.t_local

    def _load_mb(dst_i: int, mb_i: int, batch):
      if isinstance(batch, tuple):
        hp, cands, cmeta = batch
        _copy_to_sharded(packed_list[dst_i], hp)
        _copy_to_sharded(cmeta_list[dst_i], cmeta)
        if cand_list[dst_i] is not None and cands is not None:
          _copy_to_sharded(cand_list[dst_i], cands)
        return
      host_pack[:, 0:T] = batch.inputs
      host_pack[:, T:2*T] = batch.target_pos
      host_pack[:, 2*T:3*T] = batch.prefix_pos
      host_pack[:, 3*T:4*T] = batch.doc_ids
      host_pack[:, 4*T:5*T] = batch.input_order
      if self.ngram is not None and slots_list is not None:
        n_ng = self.args.ngram_channels
        host_pack[:, 5*T:(5+n_ng)*T] = slots_list[mb_i]
        host_pack[:, (5+n_ng)*T:(5+2*n_ng)*T] = batch.ngram_signs
        if orders_list is not None:
          host_pack[:, (5+2*n_ng)*T:(5+3*n_ng)*T] = orders_list[mb_i]
      _copy_to_sharded(packed_list[dst_i], host_pack)
      cmeta = batch.cand_meta
      if self.args.no_log_q:
        cmeta = cmeta.copy(); cmeta[:, 1] = 0.0
      _copy_to_sharded(cmeta_list[dst_i], cmeta)
      if cand_list[dst_i] is not None and batch.candidates is not None:
        _copy_to_sharded(cand_list[dst_i], batch.candidates)

    lv_acc = 0.0
    want_loss = read_loss
    sc_t = self.step_scalars_t[bank]
    if self._use_async_pipe:
      # Stage ALL ga microbatches into free ring bank `bank` WHILE GPU runs previous steps back-to-back (ZERO bubble!)
      base_slot = bank * ga
      for mb_i, batch in enumerate(batches):
        _load_mb(base_slot + mb_i, mb_i, batch)
      for mb_i in range(ga):
        sl = base_slot + mb_i
        keep_t = self._keep0_t if mb_i == 0 else self._keep1_t
        was_uncap = (fwd_jit.cnt < 2)
        loss = (fwd_jit(packed_list[sl], cmeta_list[sl], sc_t, keep_t, cand_list[sl])
                if st.p_candidates > 0 else fwd_jit(packed_list[sl], cmeta_list[sl], sc_t, keep_t))
        if want_loss:
          self._sync_gpus()
          lv_acc += float(loss.item())
        if was_uncap:
          self._sync_gpus()
          for p in self.all_params: p.grad = None
          del loss
          if not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
            _free_vram(self.gpus)
          else:
            gc.collect()
      if not self._fuse_fwd_anvil:
        self._get_packed_anvil_jit()(sc_t)
      if do_adam:
        slow_ve = (step >= self.args.ve_period_start) and (self.args.ve_period > 2)
        do_ve = (step % self.args.ve_period == (self.args.ve_period - 1)) if slow_ve else True
        aj = self._get_adam_jit(is_split, do_ve=do_ve)
        aj_uncap = (aj.cnt < 2)
        aj(sc_t)
        if aj_uncap:
          self._sync_gpus()
          if not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
            _free_vram(self.gpus)
          else:
            gc.collect()
      if sync_after or want_loss:
        self._sync_gpus()
      else:
        self._banks_in_flight.add(bank)
        self._bank_tl[bank] = [int(Device[g].timeline.host.view(fmt="Q")[1]) for g in self.gpus]
        self._async_in_flight = True
    elif self.use_packed_anvil:
      for mb_i, batch in enumerate(batches):
        self._step_scalars_cpu[13] = 0.0 if mb_i == 0 else 1.0
        _copy_to_replicated(sc_t, self._step_scalars_cpu)
        _load_mb(0, mb_i, batch)
        loss = fwd_jit()
        self._sync_gpus()
        if want_loss: lv_acc += float(loss.item())
      if not self._fuse_fwd_anvil:
        self._get_packed_anvil_jit()(sc_t)
      if do_adam:
        slow_ve = (step >= self.args.ve_period_start) and (self.args.ve_period > 2)
        do_ve = (step % self.args.ve_period == (self.args.ve_period - 1)) if slow_ve else True
        self._get_adam_jit(is_split, do_ve=do_ve)(sc_t)
      self._sync_gpus()
    else:
      for mb_i, batch in enumerate(batches):
        _load_mb(mb_i, mb_i, batch)
      loss = fwd_jit()
      if want_loss: lv_acc = float(loss.item())
      if do_adam:
        self._sync_gpus()
        slow_ve = (step >= self.args.ve_period_start) and (self.args.ve_period > 2)
        do_ve = (step % self.args.ve_period == (self.args.ve_period - 1)) if slow_ve else True
        self._get_adam_jit(is_split, do_ve=do_ve)(sc_t)
      self._sync_gpus()
    if not want_loss:
      return 0.0
    lv = lv_acc / ga
    if not math.isfinite(lv):
      raise RuntimeError(f"Non-finite loss {lv} at step {step+1} (stage={st.name})!")
    return lv

  def warmup(self):
    t0 = time.perf_counter()
    seen: set[tuple[int, int, int, bool]] = set()
    configs: list[StageSpec] = []
    for st in self.stages:
      p_b = self._p_buf(st)
      key = (st.t_local, p_b, 1 if self.use_packed_anvil else st.grad_accum, st.split_embed)
      if key not in seen:
        seen.add(key); configs.append(st)
    print(f"Warming up {len(configs)} stage JIT graphs (populates kernel cache)...", flush=True)
    max_ga_by_tp: dict[tuple[int, int], int] = {}
    for st in self.stages:
      tp = (st.t_local, self._p_buf(st))
      g = st.grad_accum if self._use_async_pipe else (1 if self.use_packed_anvil else st.grad_accum)
      max_ga_by_tp[tp] = max(max_ga_by_tp.get(tp, 0), g)
    if self.args.keep_all_jits:
      for (tl, pc), mg in max_ga_by_tp.items():
        self._get_stage_bufs(tl, pc, mg)
    for st in reversed(configs):
      ts = time.perf_counter()
      # When use_packed_anvil=True, fwd_jit is always ga=1 so warming 1 mb/rep captures the exact JIT (8x faster for s3_taper!)
      warm_ga = 1 if self.use_packed_anvil else st.grad_accum
      st_warm = replace(st, grad_accum=warm_ga) if warm_ga != st.grad_accum else st
      p_b = self._p_buf(st)
      for rep in range(1):
        mbs = [self.train_loader.next_batch(st.t_local, st.max_seq_len, st.p_candidates, P_buf=p_b) for _ in range(warm_ga)]
        slots_l = None
        orders_l = None
        if self.ngram is not None:
          plan = self.ngram.prepare_cycle([b.ngram_rows for b in mbs])
          self.ngram.pull_cycle(plan)
          slots_l = plan.slots_per_step
          orders_l = plan.orders_per_step
        self._run_one_step(rep, mbs, slots_l, st_warm, 0.0, 1, read_loss=True, orders_list=orders_l)
        if self.ngram is not None:
          self.ngram.update_cycle(plan, lr=0.1, wd=0.01, beta2=0.95)
      if st.split_embed and not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
        self.adam_jits.clear()
      _free_vram(self.gpus)
      print(f"  warmed {st.name} (T={st.t_local}, P={st.p_candidates}, P_buf={p_b}, ga={st.grad_accum}) in {time.perf_counter()-ts:.1f}s", flush=True)
    # Warm single split adam_jit (do_ve=True) and KEEP it resident (~0.15 GB) -> eliminates 19s split-stage recapture stall!
    # On 32GB GPUs with full-vocab s3_taper at T>=16384, skip keeping split adam_jit resident (evicted before s3_taper).
    is_cdna3 = Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95"))
    need_slow_ve = self.args.ve_period > 2
    if any(st.split_embed for st in self.stages):
      for dv in ((True, False) if need_slow_ve else (True,)):
        self._get_adam_jit(True, do_ve=dv)(self.step_scalars_t[0])
        if not is_cdna3 and not self.args.keep_all_jits:
          self.adam_jits[(True, dv)].reset()
          del self.adam_jits[(True, dv)]
    for dv in ((True, False) if need_slow_ve else (True,)):
      self._get_adam_jit(False, do_ve=dv)(self.step_scalars_t[0])
    # Pre-warm ngram P2P bucket JITs BEFORE timer starts!
    if self.ngram is not None:
      if self.ngram.use_xgmi:
        st0 = self.stages[0]
        w_mbs = [self.train_loader.next_batch(st0.t_local, st0.max_seq_len, st0.p_candidates)]
        w_plan = self.ngram.prepare_cycle([b.ngram_rows for b in w_mbs])
        for _ in range(2):
          self.ngram.pull_cycle(w_plan)
          self.ngram.update_cycle(w_plan, lr=0.1, wd=0.01, beta2=0.95)
      else:
        self.ngram.warm_p2p_buckets()
    # Pre-allocate & warm tail_avg JITs + ship JIT + split copy JIT BEFORE timer starts!
    if any(st.split_embed for st in self.stages):
      @TinyJit(capture_first=True)
      def _copy_lm_to_emb():
        self.adam_embed.master.assign(self.adam_lm.master)
        self.adam_embed.m.assign(self.adam_lm.m)
        self.adam_embed.v.assign(self.adam_lm.v)
        self.model.embed.assign(self.model.lm_head)
        Tensor.realize(self.adam_embed.master, self.adam_embed.m, self.adam_embed.v, self.model.embed)
      self._jit_copy_lm_to_embed = _copy_lm_to_emb
      self._jit_copy_lm_to_embed()
    if self._anvil_fp8_ag:
      self._get_anvil_bf16_sync_jit()()
    if not self.args.no_tail_avg:
      self.tail_avg.warm_jits()
      self.tail_avg.reset()
    if self._canon_thread is not None:
      self._canon_thread.join()
      self._canon_thread = None
    for g in self.gpus: Device[g].synchronize()
    if not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
      _free_vram(self.gpus)
    else:
      gc.collect()
    self.reset_state()
    self.model.precompute_windows([(st.ws_short, st.ws_long) for st in self.stages], self.max_t_local)
    from tinygrad.helpers import GlobalCounters
    vram_gb = GlobalCounters.mem_used_per_device.get("AMD", GlobalCounters.mem_used_per_device.get(self.gpus[0], 0)) / 1e9
    print(f"Warmup + reset complete in {time.perf_counter() - t0:.1f}s (GPU0 VRAM={vram_gb:.2f} GB)", flush=True)

  def free_train_state_for_final_eval(self):
    """Free optimizer states, EMAs, grad accumulators, and training JITs before final eval (saves ~8 GB VRAM!)."""
    for j in list(self.fwd_jits.values()) + list(self.adam_jits.values()) + [self.active_fwd_jit, self._anvil_jit, self._anvil_bf16_sync_jit]:
      if j is not None: j.reset()
    self.active_fwd_jit = None
    self.active_fwd_key = None
    self._anvil_jit = None
    self._anvil_bf16_sync_jit = None
    self.packed_anvil = None
    self.fwd_jits.clear()
    self.adam_jits.clear()
    self._lm_g_shard = None
    self._emb_g_shard = None
    self._ve_g_shards.clear()
    self._adam_rs_bufs = None
    self._adam_rs_bufs_b = None
    self._adam_rs_ve_bufs = None
    if getattr(self, "_jit_copy_lm_to_embed", None) is not None: self._jit_copy_lm_to_embed.reset()
    self._jit_copy_lm_to_embed = None
    self.stage_bufs.clear()
    _H2D_ADDR_CACHE.clear()
    self.tail_avg.emas.clear()
    self.tail_avg.tavg.clear()
    self.tail_avg.ve_avg.clear()
    self.tail_avg.bank_ema.clear()
    for a in ("_jit_ema", "_jit_tavg", "_jit_ve", "_jit_bank",
              "_jit_seed_ema", "_jit_seed_tavg", "_jit_seed_ve", "_jit_seed_bank", "_jit_ship"):
      jt = getattr(self.tail_avg, a, None)
      if jt is not None: jt.reset()
      setattr(self.tail_avg, a, None)
    self.anvil_groups.clear()
    self.adam_ves.clear()
    self.adam_small.clear()
    self.packed_small_adam = None
    self.adam_lm = None
    self.adam_embed = None
    self.model.embed_grad_acc = None
    self.model.lm_grad_acc = None
    self.model.ve_grad_accs.clear()
    if hasattr(self.model, "anvil_dw_accs"):
      self.model.anvil_dw_accs.clear()
    if hasattr(self.model, "fp8_w_cache"):
      self.model.fp8_w_cache.clear()
    if hasattr(self.model, "_tgate_accs"):
      self.model._tgate_accs.clear()
    if hasattr(self.model, "_tgate_accs_base"):
      del self.model._tgate_accs_base
    if self.ngram is not None:
      self.ngram.grad_per_slot = None
      self.ngram.grad_views.clear()
      self.ngram.owner_grad_buf.clear()
      self.ngram.exp_avg_sq.clear()
      self.ngram.last_event.clear()
      self.ngram._jit_zero_owner_grad = None
      self.ngram._jit_slice_grad = None
      self.ngram._jit_scatter_self = None
      self.ngram._jit_scatter_recv = None
      self.ngram._jit_ngram_adam = None
      self.ngram._jit_zero_slot_grad = None
    for p in self.all_params: p.grad = None
    gc.collect()
    if not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
      _free_vram(self.gpus)
    else:
      gc.collect()

  def evaluate(self, use_canon_mask: bool = True, extend_long_ws: int | None = None,
               extend_short_ws: int | None = None, val_tokens: int | None = None) -> tuple[float, float]:
    # Free training JIT pool before eval so plenty of VRAM is free!
    if self.active_fwd_jit is not None: self.active_fwd_jit.reset()
    self.active_fwd_jit = None
    self.active_fwd_key = None
    for j in self.fwd_jits.values(): j.reset()
    self.fwd_jits.clear()
    gc.collect()
    if not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
      _free_vram(self.gpus)
    else:
      gc.collect()

    cur_ws_short = int(float(self.model.fa_params_narrow[1].item()))
    cur_ws_long = int(float(self.model.fa_params_wide[1].item()))
    new_ws_short = extend_short_ws if (extend_short_ws is not None and extend_short_ws > 0) else cur_ws_short
    new_ws_long = extend_long_ws if (extend_long_ws is not None and extend_long_ws > 0) else cur_ws_long
    if new_ws_short != cur_ws_short or new_ws_long != cur_ws_long:
      # Upstream apply_final_ws_ext() widens the sliding-window mask WITHOUT calling yarn.apply()!
      self.model.set_windows(new_ws_short, new_ws_long, old_short=None, old_long=None)
    self.model.sync_yarns_full()

    n_val_toks = self.args.val_tokens if val_tokens is None else val_tokens
    val_batches = load_val_batches(
      os.path.join(self.args.data_dir, "fineweb_val_*.bin"),
      n_val_toks, self.world_size, self.args.val_t_local, max(self.args.ngram_vocab, 4),
      ngram_channels=self.args.ngram_channels,
    )
    cm_t = None
    if use_canon_mask:
      if self._canon_thread is not None: self._canon_thread.join()
      if self.canon_mask_np is not None:
        cm_t = Tensor(self.canon_mask_np, dtype=dtypes.uint8).to(self.gpus).realize()

    W, T_val = self.world_size, self.args.val_t_local
    n_ng = self.args.ngram_channels
    inp_b = Tensor.zeros(W, T_val, dtype=dtypes.int32).shard(self.gpus, axis=0).realize()
    tgt_b = Tensor.zeros(W, T_val, dtype=dtypes.int32).shard(self.gpus, axis=0).realize()
    doc_b = Tensor.zeros(W, T_val, dtype=dtypes.int32).shard(self.gpus, axis=0).realize()
    vm_b = Tensor.zeros(W, T_val, dtype=dtypes.float32).shard(self.gpus, axis=0).realize()
    sl_b = Tensor.zeros(W, n_ng * T_val, dtype=dtypes.int32).shard(self.gpus, axis=0).realize() if self.ngram is not None else None
    sg_b = Tensor.zeros(W, n_ng * T_val, dtype=dtypes.int32).shard(self.gpus, axis=0).realize() if self.ngram is not None else None
    ng_cache = self.ngram.cache if self.ngram is not None else None

    slab_rows = 2048
    h_sl_b = Tensor.zeros(W, slab_rows, self.model.model_dim, dtype=dtypes.bfloat16).shard(self.gpus, axis=0).realize()
    inp_sl_b = Tensor.zeros(W, slab_rows, dtype=dtypes.int32).shard(self.gpus, axis=0).realize()
    tgt_sl_b = Tensor.zeros(W, slab_rows, dtype=dtypes.int32).shard(self.gpus, axis=0).realize()
    vm_sl_b = Tensor.zeros(W, slab_rows, dtype=dtypes.float32).shard(self.gpus, axis=0).realize()

    @TinyJit(capture_first=True)
    @Context(TRAINING=0)
    def _eval_body() -> Tensor:
      return self.model.forward_body(inp_b, doc_b, ng_cache, sl_b, sg_b, None, training=False).contiguous().realize()

    @TinyJit(capture_first=True)
    @Context(TRAINING=0)
    def _eval_slab() -> tuple[Tensor, Tensor]:
      lr, lm = self.model.forward_val_slab(h_sl_b, inp_sl_b, tgt_sl_b, vm_sl=vm_sl_b, canon_mask=cm_t)
      if cm_t is None:
        lr.realize()
        return lr, lr
      Tensor.realize(lr, lm)
      return lr, lm

    raw_sum, masked_sum, tok_sum = 0.0, 0.0, 0.0
    for inp_np, tgt_np, doc_np, ng_rows, ng_signs, vm_np in val_batches:
      if self.ngram is not None and sl_b is not None and sg_b is not None:
        plan = self.ngram.prepare_cycle([ng_rows])
        self.ngram.pull_cycle(plan)
        _copy_to_sharded(sl_b, plan.slots_per_step[0])
        _copy_to_sharded(sg_b, ng_signs)
      _copy_to_sharded(inp_b, inp_np)
      _copy_to_sharded(doc_b, doc_np)
      h = _eval_body()
      for lo in range(0, T_val, slab_rows):
        hi = min(lo + slab_rows, T_val)
        h_sl_b.assign(h[:, lo:hi, :]).realize()
        _copy_to_sharded(inp_sl_b, inp_np[:, lo:hi])
        _copy_to_sharded(tgt_sl_b, tgt_np[:, lo:hi])
        _copy_to_sharded(vm_sl_b, vm_np[:, lo:hi])
        lr, lm = _eval_slab()
        raw_sum += float(lr.item())
        masked_sum += float(lm.item())
      tok_sum += float(vm_np.sum())

    # Free eval JIT & buffers before returning to training
    _eval_body = None
    _eval_slab = None
    h_sl_b = inp_sl_b = tgt_sl_b = vm_sl_b = None
    gc.collect()
    if not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
      _free_vram(self.gpus)
    else:
      gc.collect()

    assert int(round(tok_sum)) == n_val_toks, f"Evaluated {tok_sum} != {n_val_toks} tokens!"
    raw_mean = raw_sum / tok_sum
    masked_mean = masked_sum / tok_sum
    return raw_mean, masked_mean

  def train(self):
    t_wall0 = time.perf_counter()
    if not self.args.no_warmup:
      self.warmup()

    gc.collect()
    gc.disable()

    # Precompute cycle boundaries first so we can size the zero-copy SharedMemory ring buffer exactly!
    cycles: list[tuple[int, int, StageSpec]] = []
    s_cur = 0
    while s_cur < self.total_steps:
      st_c, _, s_idx_c = self.step_stage[s_cur]
      period = self.args.ngram_period if s_cur >= self.args.ngram_period_start else 2
      if self.ngram is not None:
        tok_per_mb = max(4096, st_c.t_local)
        est_u_per_mb = int((24000 if self.args.ngram_channels == 2 else 36000) * (tok_per_mb / 16384.0))
        max_mbs = max(st_c.grad_accum, self.args.ngram_max_cache // max(1, est_u_per_mb))
        period = min(period, max(1, max_mbs // st_c.grad_accum))
      c_end = min(self.total_steps, s_cur + period)
      while c_end > s_cur + 1 and self.step_stage[c_end - 1][2] != s_idx_c:
        c_end -= 1
      cycles.append((s_cur, c_end, st_c))
      s_cur = c_end

    # Allocate zero-copy SharedMemory ring buffer (6 slots) + spawn 24-thread background prefetch process BEFORE timer starts!
    from multiprocessing.shared_memory import SharedMemory
    n_ng = self.args.ngram_channels
    n_ch = (5 + 3 * n_ng) if self.ngram is not None else 5
    W = self.world_size
    plan_bytes = (W * (2 * self.ngram.max_cache_rows + self.ngram.max_owner_rows) * 4 + 256) if self.ngram is not None else 0
    slot_bytes = max(
      (ce - cs) * st_c.grad_accum * (W * (n_ch * st_c.t_local + self._p_buf(st_c)) * 4 + W * 3 * 4) + plan_bytes + 64
      for cs, ce, st_c in cycles
    )
    slot_bytes = ((slot_bytes + 4095) // 4096) * 4096
    n_shm_slots = 10
    pf_shm = SharedMemory(create=True, size=n_shm_slots * slot_bytes)

    ctx_mp = mp.get_context("spawn")
    task_q = ctx_mp.Queue()
    out_q = ctx_mp.Queue(maxsize=n_shm_slots)
    free_q = ctx_mp.Queue()
    ready_ev = ctx_mp.Event()
    for si in range(n_shm_slots): free_q.put(si)
    ng_cfg = (self.ngram.rows_per_gpu, self.ngram.max_cache_rows, self.ngram.max_chunk_rows, self.ngram.max_owner_rows) if self.ngram is not None else None
    data_glob = os.path.join(self.args.data_dir, "fineweb_train_*.bin")
    pf_proc = ctx_mp.Process(
      target=prefetch_worker_loop,
      args=(data_glob, self.world_size, self.args.ngram_vocab, self.prefix_table, ng_cfg, task_q, out_q, self.args.no_log_q,
            pf_shm.name, slot_bytes, free_q, ready_ev, self.args.ngram_channels),
      daemon=True,
    )
    pf_proc.start()
    ready_ev.wait()

    for g in self.gpus: Device[g].synchronize()
    t_train0 = time.perf_counter()
    train_time_s = 0.0

    for (cs, ce, st_c) in cycles:
      task_q.put((st_c.t_local, st_c.max_seq_len, st_c.p_candidates, st_c.grad_accum, ce - cs, self._p_buf(st_c)))
    task_q.put(None)

    cur_ws_short = self.stages[0].ws_short
    cur_ws_long = self.stages[0].ws_long
    adam_step_num = 0
    did_split = False
    pf_wait_s = 0.0

    try:
      prefetched_next = None
      def _fetch_cyc(ci: int, st_step: int):
        nonlocal pf_wait_s
        _t_pf = time.perf_counter()
        while True:
          try:
            item = out_q.get(timeout=5.0)
            break
          except Exception:
            if not pf_proc.is_alive():
              raise RuntimeError(f"Prefetch worker died with exitcode={pf_proc.exitcode} at cycle {ci} (step {st_step})")
        pf_wait_s += time.perf_counter() - _t_pf
        slot_id, tl_c, pc_c, ga_c, ns_c, plan_meta = item
        cb, pl = unpack_cycle_shm(pf_shm.buf, slot_id, slot_bytes, W, n_ch, tl_c, pc_c, ga_c, ns_c, plan_meta=plan_meta)
        return slot_id, cb, pl

      for cyc_idx, (step, cycle_end, st0) in enumerate(cycles):
        if prefetched_next is not None:
          slot_id, cycle_batches, plan = prefetched_next
          prefetched_next = None
        else:
          slot_id, cycle_batches, plan = _fetch_cyc(cyc_idx, step)

        if st0.ws_short != cur_ws_short or st0.ws_long != cur_ws_long:
          if self._async_in_flight: self._sync_gpus()
          self.model.set_windows(st0.ws_short, st0.ws_long, old_short=cur_ws_short, old_long=cur_ws_long, seq_len=self.max_t_local)
          cur_ws_short, cur_ws_long = st0.ws_short, st0.ws_long

        if st0.p_candidates == 0 and not st0.split_embed and st0.t_local >= 16384 and not self.args.keep_all_jits and not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
          evicted = False
          for ak in ((True, True), (False, False)):
            if ak in self.adam_jits:
              if self._async_in_flight: self._sync_gpus()
              self.adam_jits[ak].reset()
              del self.adam_jits[ak]
              evicted = True
          if evicted:
            gc.collect()
            for g in self.gpus: Device[g].allocator.free_cache()

        if st0.split_embed and not did_split:
          if self._async_in_flight: self._sync_gpus()
          if not self.args.keep_all_jits and not Device[self.gpus[0]].renderer.target.arch.startswith(("gfx94", "gfx95")):
            for ak in ((False, False), (False, True)):
              if ak in self.adam_jits:
                self.adam_jits[ak].reset()
                del self.adam_jits[ak]
            _free_vram(self.gpus)
          self.copy_lm_adam_to_embed()
          did_split = True

        _need_ng_stage = False
        if self.ngram is not None and plan is not None:
          if self._async_in_flight: self._sync_gpus()
          self.ngram.pull_cycle(plan)
          _need_ng_stage = True

        for c_i, mbs in enumerate(cycle_batches):
          s = step + c_i
          st, frac, _ = self.step_stage[s]
          ap = self._adam_period_for(st)
          did_adam = (s % ap == (ap - 1)) or (s + 1 == self.total_steps)
          if did_adam: adam_step_num += 1
          slow_ve = (s >= self.args.ve_period_start) and (self.args.ve_period > 2)
          did_ve = did_adam and (((s % self.args.ve_period == (self.args.ve_period - 1)) if slow_ve else True) or (s + 1 == self.total_steps))
          ga = st.grad_accum
          slots_l = None
          orders_l = None
          do_print = ((s + 1) % self.args.print_every == 0 or s + 1 == self.total_steps)
          is_mid_val = (self.args.val_every > 0 and (s + 1) % self.args.val_every == 0)
          is_cyc_end = (c_i + 1 == len(cycle_batches))
          # On async-staged ngram, update_cycle stages host buffers while the last step runs on GPU!
          need_sync = (do_print or is_mid_val or (is_cyc_end and not (self.ngram is not None and self.ngram.use_async_stage)))
          lv = self._run_one_step(s, mbs, slots_l, st, frac, adam_step_num, read_loss=do_print,
                                  orders_list=orders_l, sync_after=need_sync)
          if _need_ng_stage:
            # Overlap ngram update/next-pull CPU staging with c_i=0 GPU execution (eliminates 5ms post-pull idle gap!)
            _need_ng_stage = False
            assert self.ngram is not None and plan is not None
            n_cyc_p = cycle_end - step
            lr_sc_p = get_lr_scale(cycle_end - 1, self.scheduled_steps, st0.lr_mul, self.args.cooldown_frac, self.args.lr_floor)
            self.ngram.stage_update_async(plan, lr=self.args.adam_lr * self.args.ngram_lr_mul * lr_sc_p,
                                          wd=self.args.adam_wd * 5.0 * (n_cyc_p / 2.0), beta2=0.95 ** (n_cyc_p / 2.0), eps=1e-10)
            if self.ngram.use_async_stage and cyc_idx + 1 < len(cycles):
              try:
                n_item = out_q.get_nowait()
                n_sid, n_tl, n_pc, n_ga, n_ns, n_pm = n_item
                n_cb, n_pl = unpack_cycle_shm(pf_shm.buf, n_sid, slot_bytes, W, n_ch, n_tl, n_pc, n_ga, n_ns, plan_meta=n_pm)
                prefetched_next = (n_sid, n_cb, n_pl)
                if n_pl is not None: self.ngram.stage_pull_async(n_pl)
              except Exception:
                pass
          if not self.args.no_tail_avg:
            if self._anvil_fp8_ag and self.tail_avg.needs_anvil_bf16(s):
              self._get_anvil_bf16_sync_jit()()
            self.tail_avg.tick(s, did_adam=did_adam, did_ve=did_ve, adam_period=ap)

          if do_print:
            for g in self.gpus: Device[g].synchronize()
            elapsed = train_time_s + (time.perf_counter() - t_train0)
            print(f"step {s+1:4d}/{self.total_steps} ({st.name:8s}) | loss={lv:.4f} | "
                  f"train_time={elapsed:6.1f}s ({elapsed/(s+1)*1000:5.1f}ms/step)", flush=True)
            if not math.isfinite(lv):
              for k, p in self.named_params.items():
                v = p.float().numpy()
                n_bad = int((~np.isfinite(v)).sum())
                if n_bad > 0 or float(np.max(np.abs(v))) > 50.0:
                  print(f"  DIAG param {k:20s}: non_finite={n_bad}/{v.size} max_abs={float(np.nanmax(np.abs(v))) if n_bad < v.size else float('nan'):.4g}", flush=True)
              if self.ngram is not None:
                for r in range(self.world_size):
                  cv = self.ngram.cache_views[r].float().numpy()
                  nb = int((~np.isfinite(cv)).sum())
                  if nb > 0: print(f"  DIAG ngram cache[{r}]: non_finite={nb}/{cv.size}", flush=True)
              raise RuntimeError(f"Non-finite loss {lv} at step {s+1}!")

          if self.args.val_every > 0 and (s + 1) % self.args.val_every == 0 and (s + 1) < self.total_steps:
            if self._anvil_fp8_ag: self._get_anvil_bf16_sync_jit()()
            for g in self.gpus: Device[g].synchronize()
            train_time_s += time.perf_counter() - t_train0
            raw_vl, _ = self.evaluate(use_canon_mask=False, val_tokens=self.args.mid_val_tokens)
            print(f"  [MID VAL step {s+1}] val_loss={raw_vl:.4f} ({self.args.mid_val_tokens:,} toks) | train_time={train_time_s:.1f}s", flush=True)
            if self.ngram is not None and plan is not None and c_i + 1 < len(cycle_batches):
              self.ngram.pull_cycle(plan)
            for g in self.gpus: Device[g].synchronize()
            t_train0 = time.perf_counter()

        if self.ngram is not None and plan is not None:
          n_cyc = cycle_end - step
          lr_sc = get_lr_scale(cycle_end - 1, self.scheduled_steps, st0.lr_mul, self.args.cooldown_frac, self.args.lr_floor)
          b2 = 0.95 ** (n_cyc / 2.0)
          wd_mul = 5.0 * (n_cyc / 2.0)
          self.ngram.update_cycle(plan, lr=self.args.adam_lr * self.args.ngram_lr_mul * lr_sc,
                                  wd=self.args.adam_wd * wd_mul, beta2=b2, eps=1e-10)
          self._async_in_flight = False
          self._banks_in_flight.clear()
          for i in range(len(self._bank_tl)): self._bank_tl[i] = None
        # All microbatches + ngram update for this cycle have finished -> return SharedMemory slot to worker!
        free_q.put(slot_id)
    finally:
      pf_proc.join(timeout=5)
      if pf_proc.is_alive(): pf_proc.terminate()
      pf_shm.close()
      try: pf_shm.unlink()
      except FileNotFoundError: pass

    if self._anvil_fp8_ag:
      self._get_anvil_bf16_sync_jit()()

    _t_sh = time.perf_counter()
    if not self.args.no_tail_avg:
      self.tail_avg.ship()
    for g in self.gpus: Device[g].synchronize()
    ship_s = time.perf_counter() - _t_sh
    train_time_s += time.perf_counter() - t_train0
    gc.enable()
    print(f"Timing summary: train_time={train_time_s:.2f}s | pf_wait={pf_wait_s:.2f}s | tail_ship={ship_s:.2f}s", flush=True)

    print(f"\n=== FINAL EVALUATION ({self.args.val_tokens:,} FineWeb val tokens) ===", flush=True)
    cycle_batches = mbs = plan = None
    self.free_train_state_for_final_eval()
    raw_vl, masked_vl = self.evaluate(use_canon_mask=self.args.canonical_mask, extend_long_ws=self.args.eval_long_ws,
                                      extend_short_ws=(self.args.eval_short_ws if self.args.eval_short_ws > 0 else None))
    total_wall = time.perf_counter() - t_wall0
    print(f"FINAL RESULT | raw_val_loss={raw_vl:.4f} | canon_val_loss={masked_vl:.4f} | "
          f"train_time={train_time_s:.2f}s ({train_time_s/60:.2f}m) | total_wall={total_wall:.2f}s", flush=True)

def _apply_arch_defaults(args: argparse.Namespace) -> argparse.Namespace:
  arch = Device["AMD:0"].renderer.target.arch
  if arch.startswith(("gfx94", "gfx95")):
    defaults = dict(
      gpus=8, steps=1200, t_base=16384, bs_scale=1, t_schedule="16384,32768,49152", ga_schedule="1,1,1",
      s0_frac=0.268, s1_frac=0.300, p_cand=10240, p_s1=10240, p_s2_ramp="14336,14336,24576",
      s3_taper_steps=68, s3_taper_ga=1, s3_t_local=40960, s3_full_t_local=16384, s3_steps=20, split_steps=20,
      ngram_vocab=84_602_880, ngram_max_cache=450_000, ngram_period=6, ngram_period_start=120,
      ve_period=8, ve_period_start=120, val_t_local=262144, print_every=100, keep_all_jits=True,
    )
  elif arch.startswith("gfx12"):
    defaults = dict(
      gpus=6, steps=1170, t_base=16384, bs_scale=1, t_schedule="", ga_schedule="1,3,4",
      s0_frac=0.238, s1_frac=0.30, p_cand=8192, p_s1=-1, p_s2_ramp="10240,14336,24576",
      s3_taper_steps=52, s3_taper_ga=3, s3_t_local=16384, s3_full_t_local=0, s3_steps=20, split_steps=20,
      ngram_vocab=84_602_880, ngram_max_cache=360_000, ngram_period=6, ngram_period_start=60,
      ve_period=8, ve_period_start=40, val_t_local=65536, print_every=100, keep_all_jits=True,
    )
  else:
    defaults = dict(
      gpus=4, steps=1200, t_base=16384, bs_scale=2, t_schedule="", ga_schedule="1,1,1",
      s0_frac=0.24, s1_frac=0.30, p_cand=10240, p_s1=-1, p_s2_ramp="",
      s3_taper_steps=0, s3_taper_ga=8, s3_t_local=8192, s3_full_t_local=0, s3_steps=60, split_steps=60,
      ngram_vocab=84_602_880, ngram_max_cache=304_000, ngram_period=4, ngram_period_start=200,
      ve_period=4, ve_period_start=240, val_t_local=65536, print_every=20, keep_all_jits=False,
    )
  for k, v in defaults.items():
    if getattr(args, k) is None:
      setattr(args, k, v)
  return args

def main():
  p = argparse.ArgumentParser()
  p.add_argument("--data_dir", type=str, default=os.path.expanduser("~/fineweb10B"))
  p.add_argument("--gpus", type=int, default=None)
  p.add_argument("--steps", type=int, default=None)
  p.add_argument("--t_base", type=int, default=None)
  p.add_argument("--bs_scale", type=int, default=None)
  p.add_argument("--model_dim", type=int, default=768)
  p.add_argument("--mlp_hdim", type=int, default=2816)
  p.add_argument("--no_parallel_mlp", action="store_true")
  p.add_argument("--ngram_vocab", type=int, default=None)
  p.add_argument("--no_ngram_int8", action="store_true")
  p.add_argument("--ngram_channels", type=int, default=2)
  p.add_argument("--ngram_max_cache", type=int, default=None)
  p.add_argument("--ngram_period", type=int, default=None)
  p.add_argument("--ngram_period_start", type=int, default=None)
  p.add_argument("--anvil_lr", type=float, default=0.023)
  p.add_argument("--anvil_wd", type=float, default=2.25)
  p.add_argument("--adam_lr", type=float, default=0.008)
  p.add_argument("--adam_wd", type=float, default=0.005)
  p.add_argument("--cooldown_frac", type=float, default=0.80)
  p.add_argument("--lr_floor", type=float, default=0.30)
  p.add_argument("--val_tokens", type=int, default=10_485_760)
  p.add_argument("--mid_val_tokens", type=int, default=1_048_576)
  p.add_argument("--val_t_local", type=int, default=None)
  p.add_argument("--val_every", type=int, default=0)
  p.add_argument("--print_every", type=int, default=None)
  p.add_argument("--seed", type=int, default=1234)
  p.add_argument("--canonical_mask", action="store_true", default=True)
  p.add_argument("--no_canonical_mask", dest="canonical_mask", action="store_false")
  p.add_argument("--no_warmup", action="store_true")
  p.add_argument("--no_tail_avg", action="store_true")
  p.add_argument("--keep_all_jits", action="store_true", default=None)
  p.add_argument("--no_keep_all_jits", dest="keep_all_jits", action="store_false")
  p.add_argument("--no_s3_full", action="store_true")
  p.add_argument("--s3_steps", type=int, default=None)
  p.add_argument("--s3_taper_steps", type=int, default=None)
  p.add_argument("--s3_taper_ga", type=int, default=None)
  p.add_argument("--split_steps", type=int, default=None)
  p.add_argument("--full_from_s2", action="store_true")
  p.add_argument("--no_log_q", action="store_true", default=True)
  p.add_argument("--use_log_q", dest="no_log_q", action="store_false")
  p.add_argument("--no_mtp", action="store_true")
  p.add_argument("--p_cand", type=int, default=None)
  p.add_argument("--p_s1", type=int, default=None)
  p.add_argument("--p_s2", type=int, default=-1)
  p.add_argument("--p_s2_ramp", type=str, default=None, help="Comma-separated P schedule across s2 (e.g. 14336,14336,24576)")
  p.add_argument("--eval_long_ws", type=int, default=2560)
  p.add_argument("--eval_short_ws", type=int, default=0)
  p.add_argument("--s3_t_local", type=int, default=None)
  p.add_argument("--s3_full_t_local", type=int, default=None)
  p.add_argument("--t_schedule", type=str, default=None, help="Per-stage t_local for s0,s1,s2 (e.g. 16384,32768,49152)")
  p.add_argument("--ve_period", type=int, default=None)
  p.add_argument("--ve_period_start", type=int, default=None)
  p.add_argument("--adam_period", type=int, default=2)
  p.add_argument("--ve_lr_mul", type=float, default=70.0)
  p.add_argument("--ngram_lr_mul", type=float, default=70.0)
  p.add_argument("--ga_schedule", type=str, default=None, help="Per-stage grad_accum for s0,s1,s2 (e.g. 1,3,4)")
  p.add_argument("--s0_frac", type=float, default=None)
  p.add_argument("--s1_frac", type=float, default=None)
  p.add_argument("--lr_s2_cap", type=float, default=1.73)
  args = _apply_arch_defaults(p.parse_args())
  Trainer(args).train()

if __name__ == "__main__":
  main()
