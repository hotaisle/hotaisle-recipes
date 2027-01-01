"""ANVIL + Cautious AdamW + Tail Weight Averaging for Modded-NanoGPT in tinygrad.

Implements the exact optimizer stack from modded-nanogpt record #360 (ANVIL2):
  - ANVIL for 2D projection banks (qk_bank, vo_bank, mlp_bank), sharded across 4 GPUs:
      * Twin-rail momentum (fast rail on scheduled beta, slow rail beta=0.98, blended after engage_step)
      * Nesterov lookahead + Frobenius normalization + 6-step ANVIL quintic spectral cascade in BF16
      * NorMuon per-lane energy equalizer (beta2=0.9) at fixed Frobenius norm
      * Cautious weight decay gated on slow-rail sign
      * Exact FP32 master weights (sharded -> tiny memory footprint!)
  - Cautious AdamW for embeddings, lm_head, value_embeds, scalars, MUDD weights/gates:
      * Stepped on odd steps (every 2 steps, accumulating gradients losslessly across even+odd)
      * Embed tied to lm_head until split_step, then untied with Adam state copied!
  - Tail Weight Averaging (EMA + tail-avg + bank-blend + value-embed-avg + norm decontraction).
"""
from __future__ import annotations
import os
import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import UOp, AxisType
from examples.modded_nanogpt.kernels import (
  fast_batched_gemm_bf16, fast_cautious_adam_bf16, fast_sum_bf16_list, fast_f32_to_bf16_zero, fast_f32_to_bf8_zero,
  fast_cat_bf16, fast_cat_bf16_multi_va, fast_cat_bf16_to_bf8, fast_cat_bf16_to_bf8_multi_va, fast_cat_sk_f32_to_bf8_multi_va, fast_sum_bf8_list, fast_split_copy_bf16,
  xgmi_sum_bf8_peers, xgmi_sum_bf8_peers_scatter_va, xgmi_sum_bf16_peers, xgmi_sum_bf16_peers_scatter_va, xgmi_allgather_split_bf16,
  fast_quant_pack_fp8_owner_va, xgmi_ag_fp8_qt_va,
  fast_anvil_ortho_multi_cdna3,
  fast_anvil_pre_ortho_multi, fast_anvil_post_ortho_multi,
  fast_pack_zero_f32_va, fast_packed_cadam_scatter_va, fast_packed_cadam_xgmi_scatter_va,
)

def _single_gpu_view(t: Tensor, r: int, local_shape: tuple[int, ...]) -> Tensor:
  mb = t.uop.buffer
  buf = mb.bufs[r] if hasattr(mb, "bufs") else mb
  return Tensor(UOp.from_buffer(buf, t.dtype)).reshape(local_shape)

def _zero_shard(t: Tensor, gpus: tuple[str, ...]) -> Tensor:
  """Turn a replicated multi-GPU tensor (or single-device tensor) into an axis-0 sharded tensor."""
  if not isinstance(t.device, tuple):
    return t.shard(gpus, axis=0)
  if t.uop.axis == 0:
    return t
  return Tensor(t.uop._shard(0, UOp.range(len(gpus), 0, AxisType.DEVICE)).unshard(0))

def _zero_gather(t: Tensor) -> Tensor:
  """All-gather an axis-0 sharded tensor back to a replicated multi-GPU tensor."""
  if not isinstance(t.device, tuple) or t.uop.axis != 0:
    return t
  n, sz = len(t.device), t.shape[0] // len(t.device)
  return Tensor.cat(*[t[p * sz:(p + 1) * sz] for p in range(n)], dim=0)

# Six quintic spectral maps from modded-nanogpt record #360 (ANVIL2)
ANVIL_MAPS = (
  (3.923798038567, -6.095026865488, 3.905234618423),
  (3.278126713798, -3.328923386476, 0.989127286973),
  (3.505298394150, -5.137358782410, 1.968325560615),
  (2.815058591845, -3.685181239622, 1.417196497642),
  (2.245503932403, -2.443826979899, 0.963091710461),
  (2.256537145403, -2.166840097229, 0.929501253245),
)

RAIL_FAST_BETA = 0.85
RAIL_SLOW_BETA = 0.98
RAIL_FAST_WEIGHT = 0.4385
FROBENIUS_MARGIN = 1.05
FROBENIUS_EPS = 1e-6

def anvil_orthogonalize(g: Tensor) -> Tensor:
  """6-step ANVIL quintic spectral cascade on batched 2D matrices (B, R, C) in bf16 using 82-TFLOPS WMMA!"""
  X = g.cast(dtypes.bfloat16)
  is_tall = X.shape[-2] > X.shape[-1]
  frob = X.float().square().sum(axis=(-2, -1), keepdim=True).sqrt()
  d = frob * FROBENIUS_MARGIN + FROBENIUS_EPS
  X = (X.float() / d).cast(dtypes.bfloat16).contiguous()

  if is_tall:
    # Tall (R > C): A = X^T @ X (symmetric!), B = b*A + c*(A @ A^T), X = a*X + X @ B^T (B symmetric!)
    for a, b, c in ANVIL_MAPS:
      A = fast_batched_gemm_bf16(X, X, "tn")
      B = fast_batched_gemm_bf16(A, A, "nt", add_src=A, alpha=b, beta=c)
      X = fast_batched_gemm_bf16(X, B, "nt", add_src=X, alpha=a, beta=1.0)
  else:
    # Wide (R <= C): A = X @ X^T (symmetric!), B = b*A + c*(A @ A^T), X = a*X + B @ X
    for a, b, c in ANVIL_MAPS:
      A = fast_batched_gemm_bf16(X, X, "nt")
      B = fast_batched_gemm_bf16(A, A, "nt", add_src=A, alpha=b, beta=c)
      X = fast_batched_gemm_bf16(B, X, "nn", add_src=X, alpha=a, beta=1.0)
  return X

class AnvilListGroup:
  """Sharded ANVIL optimizer over a list of equal-shaped 2D parameters (ZERO slicing in fwd/bwd!).
  Pads the list to a multiple of len(gpus) internally for even multi-GPU sharding.
  """
  def __init__(self, params: list[Tensor], gpus: tuple[str, ...], lr: float, wd: float,
               beta2: float = 0.9, lr_muls: list[float] | None = None,
               dw_bufs: list[Tensor] | None = None, slot_ids: list[int] | None = None,
               split_rows: tuple[int, ...] | None = None):
    self.params = params
    self.dw_bufs = dw_bufs
    self.gpus = gpus
    self.n_real = len(params)
    self.rows, self.cols = params[0].shape
    assert all(p.shape == (self.rows, self.cols) for p in params)
    self.split_rows = split_rows
    if split_rows is not None:
      assert sum(split_rows) == self.rows
    W = len(gpus)
    self.n_pad = ((self.n_real + W - 1) // W) * W
    self.mats_per_gpu = self.n_pad // W
    self.slot_ids = list(range(self.n_real)) if slot_ids is None else list(slot_ids)
    assert len(self.slot_ids) == self.n_real and len(set(self.slot_ids)) == self.n_real
    assert all(0 <= s < self.n_pad for s in self.slot_ids)
    self.slot_to_real = {s: i for i, s in enumerate(self.slot_ids)}
    self.base_lr = lr
    self.wd = wd
    self.beta2 = beta2
    eff_rows = max(split_rows) if split_rows is not None else self.rows
    self.shape_mult = max(1.0, eff_rows / self.cols) ** 0.5
    self.red_dim = -1 if eff_rows >= self.cols else -2

    # Build initial stacked master (n_pad, R, C) sharded axis 0 across gpus
    self.master = _zero_shard(self._stack_params(), gpus).contiguous().realize()
    self.v_fast = Tensor.zeros(self.n_pad, self.rows, self.cols, dtype=dtypes.float32).shard(gpus, axis=0).realize()
    self.v_slow = Tensor.zeros(self.n_pad, self.rows, self.cols, dtype=dtypes.float32).shard(gpus, axis=0).realize()
    self.split_runs: list[tuple[int, int, int]] = []
    if split_rows is not None:
      off, idx_k = 0, 0
      while idx_k < len(split_rows):
        sr = split_rows[idx_k]
        end_k = idx_k + 1
        while end_k < len(split_rows) and split_rows[end_k] == sr: end_k += 1
        cnt = end_k - idx_k
        self.split_runs.append((off, sr, cnt))
        off += cnt * sr
        idx_k = end_k
      self.lane_energies: list[Tensor] = [
        Tensor.zeros(self.n_pad, cnt, sr if sr >= self.cols else 1, 1 if sr >= self.cols else self.cols,
                     dtype=dtypes.float32).shard(gpus, axis=0).realize()
        for _, sr, cnt in self.split_runs
      ]
      self.lane_energy = self.lane_energies[0]
    else:
      lane_shape = (self.n_pad, self.rows, 1) if self.rows >= self.cols else (self.n_pad, 1, self.cols)
      self.lane_energy = Tensor.zeros(*lane_shape, dtype=dtypes.float32).shard(gpus, axis=0).realize()
      self.lane_energies = [self.lane_energy]
    self.g_shard = Tensor.zeros(self.n_pad, self.rows, self.cols, dtype=dtypes.float32).shard(gpus, axis=0).realize() if dw_bufs is not None else None
    self.w_shard = Tensor.zeros(self.n_pad, self.rows, self.cols, dtype=dtypes.bfloat16).shard(gpus, axis=0).realize() if dw_bufs is not None else None

    muls = [0.0] * self.n_pad
    act = [0.0] * self.n_pad
    for i, s in enumerate(self.slot_ids):
      muls[s] = self.shape_mult * (lr_muls[i] if lr_muls else 1.0)
      act[s] = 1.0
    self.lr_mul_t = Tensor(np.array(muls, dtype=np.float32).reshape(self.n_pad, 1, 1)).shard(gpus, axis=0).realize()
    self.active_mask = Tensor(np.array(act, dtype=np.float32).reshape(self.n_pad, 1, 1)).shard(gpus, axis=0).realize()

  def _stack_params(self) -> Tensor:
    items = [Tensor.zeros(self.rows, self.cols, dtype=dtypes.float32, device=self.gpus) for _ in range(self.n_pad)]
    for i, s in enumerate(self.slot_ids):
      items[s] = self.params[i].float()
    return Tensor.stack(*items, dim=0)

  def reset(self):
    self.master.assign(_zero_shard(self._stack_params(), self.gpus).contiguous())
    self.v_fast.assign(Tensor.zeros_like(self.v_fast))
    self.v_slow.assign(Tensor.zeros_like(self.v_slow))
    outs = [self.master, self.v_fast, self.v_slow]
    for le_t in self.lane_energies:
      le_t.assign(Tensor.zeros_like(le_t))
      outs.append(le_t)
    if self.g_shard is not None:
      self.g_shard.assign(Tensor.zeros_like(self.g_shard))
      outs.append(self.g_shard)
    Tensor.realize(*outs)

  def schedule_step_from_shard(self, g_shard: Tensor, lr_scale: Tensor, momentum: Tensor,
                               fast_beta: Tensor, fast_weight: Tensor,
                               w_out: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
    """Run ANVIL update on already-sharded gradient (n_pad, R, C) -> returns (w_new_bf16_sharded, state_outs)."""
    g = g_shard.float()
    vf = self.v_fast * fast_beta + g * (1.0 - fast_beta)
    vs = self.v_slow * RAIL_SLOW_BETA + g * (1.0 - RAIL_SLOW_BETA)
    blend = fast_weight * vf + (1.0 - fast_weight) * vs
    g_nesterov = g * (1.0 - momentum) + blend * momentum

    le_outs: list[Tensor] = []
    if self.split_rows is not None:
      u_parts: list[Tensor] = []
      for ri, (off, sr, cnt) in enumerate(self.split_runs):
        rdim = -1 if sr >= self.cols else -2
        sl = g_nesterov[:, off:off + cnt * sr, :].reshape(self.n_pad * cnt, sr, self.cols)
        uk = anvil_orthogonalize(sl).float().reshape(self.n_pad, cnt, sr, self.cols)
        uk_sq = uk.square()
        vm = uk_sq.mean(axis=rdim, keepdim=True)
        lek = self.lane_energies[ri] * self.beta2 + vm * (1.0 - self.beta2)
        ssq = (uk_sq / (lek + 1e-10)).sum(axis=(-2, -1), keepdim=True)
        rsq = uk_sq.sum(axis=(-2, -1), keepdim=True)
        nfix = (rsq / (ssq + 1e-10)).sqrt()
        u_parts.append((uk * (lek + 1e-10).rsqrt() * nfix).reshape(self.n_pad, cnt * sr, self.cols))
        self.lane_energies[ri].assign(lek)
        le_outs.append(self.lane_energies[ri])
      u_eq = Tensor.cat(*u_parts, dim=1)
    else:
      u = anvil_orthogonalize(g_nesterov).float()
      u_sq = u.square()
      v_mean = u_sq.mean(axis=self.red_dim, keepdim=True)
      le = self.lane_energy * self.beta2 + v_mean * (1.0 - self.beta2)
      step_sq = (u_sq / (le + 1e-10)).sum(axis=(-2, -1), keepdim=True)
      raw_sq = u_sq.sum(axis=(-2, -1), keepdim=True)
      norm_fix = (raw_sq / (step_sq + 1e-10)).sqrt()
      u_eq = u * (le + 1e-10).rsqrt() * norm_fix
      self.lane_energy.assign(le)
      le_outs.append(self.lane_energy)

    eff_lr = self.base_lr * lr_scale * self.lr_mul_t
    eff_wd = self.wd * (self.base_lr * lr_scale) * eff_lr * self.active_mask
    cwd_mask = ((vs * self.master) > 0.0).float()
    w_new = self.master - eff_wd * cwd_mask * self.master - eff_lr * u_eq

    self.v_fast.assign(vf)
    self.v_slow.assign(vs)
    self.master.assign(w_new)
    return w_new.cast(self.params[0].dtype), [self.v_fast, self.v_slow, self.master] + le_outs

  def schedule_step(self, lr_scale: Tensor, momentum: Tensor,
                    fast_beta: Tensor, fast_weight: Tensor) -> list[Tensor]:
    # Stack per-param gradients (each already bf16 allreduced by tinygrad!)
    g_items = [Tensor.zeros(self.rows, self.cols, dtype=dtypes.float32, device=self.gpus) for _ in range(self.n_pad)]
    for i, s in enumerate(self.slot_ids):
      g_items[s] = self.params[i].grad.float()
    g = _zero_shard(Tensor.stack(*g_items, dim=0), self.gpus)
    w_bf16, out = self.schedule_step_from_shard(g, lr_scale, momentum, fast_beta, fast_weight)
    gathered = _zero_gather(w_bf16)
    for i, s in enumerate(self.slot_ids):
      self.params[i].assign(gathered[s])
      out.append(self.params[i])
    return out

def assign_balanced_slots(group_shapes: list[tuple[int, int, int]], W: int) -> list[list[int]]:
  """Greedy load-balanced slot assignment for AnvilListGroups across W GPUs (equalizes bytes & compute/GPU!)."""
  loads = [0] * W
  out: list[list[int]] = []
  for n_real, rows, cols in group_shapes:
    n_pad = ((n_real + W - 1) // W) * W
    m_g = n_pad // W
    numel = rows * cols
    # Assign slots by picking the least-loaded owners with free capacity
    cap = [m_g] * W
    slots: list[int] = []
    for _ in range(n_real):
      owner = min((r for r in range(W) if cap[r] > 0), key=lambda r: (loads[r], r))
      local_j = m_g - cap[owner]
      cap[owner] -= 1
      loads[owner] += numel
      slots.append(owner * m_g + local_j)
    out.append(slots)
  return out

class PackedAnvilRunner:
  """Balanced True P2P ReduceScatter + Sharded ANVIL + True P2P AllGather for all 36 ANVIL matrices!
  Replaces 580+ fragmented per-matrix AllReduces/AllGathers with 2*W*(W-1) bulk ~20MB P2P transfers (~10ms total!).
  """
  def __init__(self, groups: list[AnvilListGroup], gpus: tuple[str, ...],
               fp8_w_cache: dict[int, tuple[Tensor, Tensor, Tensor]] | None = None):
    self.groups = groups
    self.gpus = gpus
    self.fp8_w_cache = fp8_w_cache or {}
    W = len(gpus)
    # Build per-owner ordered list of real matrices: (grp_idx, local_j, real_idx, off, end)
    self.owner_items: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(W)]
    self.owner_len: list[int] = [0] * W
    for gi, grp in enumerate(groups):
      assert grp.dw_bufs is not None and grp.g_shard is not None and grp.w_shard is not None
      m_g, numel = grp.mats_per_gpu, grp.rows * grp.cols
      for ri, s in enumerate(grp.slot_ids):
        owner, local_j = s // m_g, s % m_g
        off = self.owner_len[owner]
        self.owner_items[owner].append((gi, local_j, ri, off, off + numel))
        self.owner_len[owner] = off + numel
    # Persistent Direct-P2P staging buffers (mapped ONCE per GPU -> zero AM PTE re-map & zero KFD pin growth!)
    arch = Device[gpus[0]].renderer.target.arch
    use_p2p = (arch.startswith(("gfx12", "gfx94", "gfx95")) and W > 1 and os.environ.get("XGMI_P2P", "1") != "0")
    use_bf8_rs = (arch.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("FP8_ANVIL_RS", "1") != "0")
    all_have_fp8 = (bool(self.fp8_w_cache) and all(
      id(grp.params[ri]) in self.fp8_w_cache and grp.rows % 64 == 0 and grp.cols % 64 == 0
      for grp in groups for ri in range(len(grp.params))
    ))
    self.use_fp8_ag = (use_p2p and all_have_fp8 and os.environ.get("FP8_ANVIL_AG", "1") != "0")
    self._rs_chunks: list[list[Tensor | None]] = [[None] * W for _ in range(W)]
    self._w_send: list[Tensor | None] = [None] * W
    self._w_send_fp8: list[Tensor | None] = [None] * W
    self._w_send_sc: list[Tensor | None] = [None] * W
    self._w_send_part: list[Tensor | None] = [None] * W
    if use_p2p:
      init_b: list[Tensor] = []
      rs_dt = dtypes.uint8 if use_bf8_rs else dtypes.bfloat16
      for owner in range(W):
        if self.owner_len[owner] == 0: continue
        ws_b = Tensor.empty(self.owner_len[owner], dtype=dtypes.bfloat16, device=gpus[owner])
        self._w_send[owner] = ws_b; init_b.append(ws_b)
        if self.use_fp8_ag:
          wf_b = Tensor.empty(self.owner_len[owner], dtype=dtypes.uint8, device=gpus[owner])
          wsc_b = Tensor.empty(len(self.owner_items[owner]), dtype=dtypes.float32, device=gpus[owner])
          wp_b = Tensor.zeros(len(self.owner_items[owner]) * 8, dtype=dtypes.float32, device=gpus[owner])
          self._w_send_fp8[owner] = wf_b; self._w_send_sc[owner] = wsc_b; self._w_send_part[owner] = wp_b
          init_b += [wf_b, wsc_b, wp_b]
        for r in range(W):
          cb = Tensor.empty(self.owner_len[owner], dtype=rs_dt, device=gpus[r])
          self._rs_chunks[r][owner] = cb; init_b.append(cb)
      if init_b: Tensor.realize(*init_b)
    # Pre-allocate cross-group active masks before TinyJit(capture_first=True) capture
    if len(self.groups) > 1 and all(g.cols % 32 == 0 and g.params[0].dtype == dtypes.bfloat16 and g.beta2 == self.groups[0].beta2 for g in self.groups):
      b_keys: list[tuple[int, int]] = []
      b_idx_map: dict[tuple[int, int], int] = {}
      b_counts: list[int] = []
      pre_entries: list[tuple[int, int, int, int, int]] = []
      for gi, grp in enumerate(self.groups):
        runs = grp.split_runs if grp.split_rows is not None else [(0, grp.rows, 1)]
        for _, sr, cnt in runs:
          tpose = 1 if sr > grp.cols else 0
          key = (grp.cols, sr) if tpose else (sr, grp.cols)
          if key not in b_idx_map:
            b_idx_map[key] = len(b_keys); b_keys.append(key); b_counts.append(0)
          b_id = b_idx_map[key]
          pre_entries.append((gi, grp.mats_per_gpu, cnt, b_id, b_counts[b_id]))
          b_counts[b_id] += grp.mats_per_gpu * cnt
      if arch.startswith(("gfx94", "gfx95")) and len(b_keys) > 1 and all(r_c <= c_c and r_c % 128 == 0 and c_c % 128 == 0 for r_c, c_c in b_keys):
        b_acts_np = [np.zeros((W, b_counts[bi]), dtype=np.float32) for bi in range(len(b_keys))]
        for gi, m_g, cnt, b_id, b_off in pre_entries:
          for s_id in self.groups[gi].slot_ids:
            r_o, m_o = s_id // m_g, s_id % m_g
            b_acts_np[b_id][r_o, b_off + m_o * cnt:b_off + (m_o + 1) * cnt] = 1.0
        self._b_act_masks: list[Tensor] = [
          Tensor(arr.reshape(W * b_counts[bi]), dtype=dtypes.float32).shard(self.gpus, axis=0).realize()
          for bi, arr in enumerate(b_acts_np)
        ]

  def run_step(self, lr_scale: Tensor, momentum: Tensor, fast_beta: Tensor, fast_weight: Tensor) -> Tensor:
    W = len(self.gpus)
    arch = Device[self.gpus[0]].renderer.target.arch
    use_bf8_rs = (arch.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("FP8_ANVIL_RS", "1") != "0")
    use_xgmi = (arch.startswith(("gfx12", "gfx94", "gfx95")) and W > 1 and os.environ.get("XGMI_P2P", "1") != "0")
    # Phase 1: Pack each GPU's local dw_bufs per owner -> ONE contiguous chunk per (r, owner)
    chunks: list[list[Tensor | None]] = [[None] * W for _ in range(W)]
    pack_outs: list[Tensor] = []
    if use_xgmi:
      dw0 = self.groups[0].dw_bufs[0]
      is_sk_f32 = (dw0.ndim == 4)
      for r in range(W):
        entries_r: list[tuple[Tensor, list[Tensor]]] = []
        owners_r: list[int] = []
        for owner in range(W):
          items = self.owner_items[owner]
          if not items: continue
          parts = [
            _single_gpu_view(self.groups[gi].dw_bufs[ri], r,
                             (self.groups[gi].dw_bufs[ri].shape[1], self.groups[gi].rows * self.groups[gi].cols)
                             if is_sk_f32 else (self.groups[gi].rows * self.groups[gi].cols,))
            for (gi, _, ri, _, _) in items
          ]
          dst_c = self._rs_chunks[r][owner]
          assert dst_c is not None
          entries_r.append((dst_c, parts))
          owners_r.append(owner)
        if entries_r:
          if is_sk_f32:
            assert use_bf8_rs
            res_r = fast_cat_sk_f32_to_bf8_multi_va(entries_r)
          else:
            res_r = fast_cat_bf16_to_bf8_multi_va(entries_r) if use_bf8_rs else fast_cat_bf16_multi_va(entries_r)
          for owner, c in zip(owners_r, res_r):
            chunks[r][owner] = c
            pack_outs.append(c)
    else:
      for owner in range(W):
        items = self.owner_items[owner]
        if not items: continue
        for r in range(W):
          parts = [_single_gpu_view(self.groups[gi].dw_bufs[ri], r, (self.groups[gi].rows * self.groups[gi].cols,))
                   for (gi, _, ri, _, _) in items]
          dst_c = self._rs_chunks[r][owner] if (use_xgmi and use_bf8_rs) else None
          c = fast_cat_bf16_to_bf8(parts, out=dst_c) if use_bf8_rs else fast_cat_bf16(parts)
          chunks[r][owner] = c
          pack_outs.append(c)
    Tensor.realize(*pack_outs)

    # Phase 2: True Direct P2P ReduceScatter -> single-pass fused K-way FP32 sum -> direct VA scatter into grp.g_shard!
    g_outs: list[Tensor] = []
    if use_xgmi:
      for owner in range(W):
        items = self.owner_items[owner]
        if not items: continue
        peer_cs = [chunks[r][owner] for r in range(W)]
        assert all(c is not None for c in peer_cs)
        gv_by_gi: dict[int, Tensor] = {}
        offs_v4 = [0]
        dst_vas: list[int] = []
        for gi, local_j, _, off, end in items:
          grp = self.groups[gi]
          assert grp.g_shard is not None
          if gi not in gv_by_gi:
            gv_by_gi[gi] = _single_gpu_view(grp.g_shard, owner, (grp.mats_per_gpu, grp.rows, grp.cols))
          base_va = int(gv_by_gi[gi].uop.buffer.ensure_allocated()._buf)
          dst_vas.append(base_va + local_j * grp.rows * grp.cols * 4)
          offs_v4.append(end // 4)
        if use_bf8_rs:
          g_outs += xgmi_sum_bf8_peers_scatter_va(
            peer_cs, owner, self.gpus, list(gv_by_gi.values()), tuple(offs_v4), tuple(dst_vas), inv_s=4096.0)  # type: ignore[arg-type]
        else:
          g_outs += xgmi_sum_bf16_peers_scatter_va(
            peer_cs, owner, self.gpus, list(gv_by_gi.values()), tuple(offs_v4), tuple(dst_vas))  # type: ignore[arg-type]
      Tensor.realize(*g_outs)
    else:
      recv_all: list[list[Tensor]] = [[] for _ in range(W)]
      p2p_outs: list[Tensor] = []
      for owner in range(W):
        items = self.owner_items[owner]
        if not items: continue
        for r in range(W):
          cr = chunks[r][owner]
          assert cr is not None
          if r == owner:
            recv_all[owner].append(cr)
          else:
            rc = cr.to(self.gpus[owner])
            recv_all[owner].append(rc)
            p2p_outs.append(rc)
      if p2p_outs: Tensor.realize(*p2p_outs)
      for owner in range(W):
        items = self.owner_items[owner]
        if not items: continue
        acc = fast_sum_bf8_list(recv_all[owner]) if use_bf8_rs else fast_sum_bf16_list(recv_all[owner], to_bf16=False)
        by_grp = {}
        for gi, local_j, _, off, end in items:
          grp = self.groups[gi]
          by_grp.setdefault(gi, {})[local_j] = acc[off:end].reshape(grp.rows, grp.cols)
        for gi, slot_map in by_grp.items():
          grp = self.groups[gi]
          assert grp.g_shard is not None
          if grp.mats_per_gpu == 1:
            loc_g = slot_map[0].reshape(1, grp.rows, grp.cols)
          else:
            mats = [slot_map[j] if j in slot_map else Tensor.zeros(grp.rows, grp.cols, dtype=dtypes.float32, device=self.gpus[owner])
                    for j in range(grp.mats_per_gpu)]
            loc_g = Tensor.stack(*mats, dim=0)
          gv = _single_gpu_view(grp.g_shard, owner, (grp.mats_per_gpu, grp.rows, grp.cols))
          gv.assign(loc_g)
          g_outs.append(gv)
      Tensor.realize(*g_outs)

    # Phase 3: Sharded ANVIL update on all groups with cross-group shape batching
    st_outs: list[Tensor] = []
    if len(self.groups) > 1 and all(g.cols % 32 == 0 and g.params[0].dtype == dtypes.bfloat16 and g.beta2 == self.groups[0].beta2 for g in self.groups):
      b_keys: list[tuple[int, int]] = []
      b_idx_map: dict[tuple[int, int], int] = {}
      b_counts: list[int] = []
      pre_entries: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
      post_entries: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int, float, float]] = []
      les_list: list[Tensor] = []
      for gi, grp in enumerate(self.groups):
        runs = grp.split_runs if grp.split_rows is not None else [(0, grp.rows, 1)]
        for ri, (off, sr, cnt) in enumerate(runs):
          tpose = 1 if sr > grp.cols else 0
          r_c, c_c = (grp.cols, sr) if tpose else (sr, grp.cols)
          key = (r_c, c_c)
          if key not in b_idx_map:
            b_idx_map[key] = len(b_keys)
            b_keys.append(key)
            b_counts.append(0)
          b_id = b_idx_map[key]
          b_off = b_counts[b_id]
          b_counts[b_id] += grp.mats_per_gpu * cnt
          pre_entries.append((gi, grp.mats_per_gpu, cnt, sr, grp.rows, off, grp.cols, b_id, b_off, tpose))
          post_entries.append((gi, grp.mats_per_gpu, cnt, sr, grp.rows, off, grp.cols, b_id, b_off, r_c, c_c, tpose, grp.base_lr, grp.wd))
          les_list.append(grp.lane_energies[ri] if grp.split_rows is not None else grp.lane_energy)
      b_shapes = [(W * b_counts[bi], b_keys[bi][0], b_keys[bi][1]) for bi in range(len(b_keys))]
      b_cats, vf_us, vs_us = fast_anvil_pre_ortho_multi(
        b_shapes, [g.v_fast for g in self.groups], [g.v_slow for g in self.groups],
        [g.g_shard for g in self.groups], pre_entries, momentum, fast_beta, fast_weight, RAIL_SLOW_BETA,  # type: ignore[misc]
        act_masks=[g.active_mask for g in self.groups],
      )
      st_outs += vf_us + vs_us
      use_multi_c3 = (arch.startswith(("gfx94", "gfx95")) and len(b_keys) > 1
                      and all(r_c <= c_c and r_c % 128 == 0 and c_c % 128 == 0 for r_c, c_c in b_keys))
      if use_multi_c3 and not hasattr(self, "_b_act_masks"):
        b_acts_np = [np.zeros((W, b_counts[bi]), dtype=np.float32) for bi in range(len(b_keys))]
        for gi, m_g, cnt, _, _, _, _, b_id, b_off, _ in pre_entries:
          for s_id in self.groups[gi].slot_ids:
            r_o, m_o = s_id // m_g, s_id % m_g
            b_acts_np[b_id][r_o, b_off + m_o * cnt:b_off + (m_o + 1) * cnt] = 1.0
        self._b_act_masks: list[Tensor] = [
          Tensor(arr.reshape(W * b_counts[bi]), dtype=dtypes.float32).shard(self.gpus, axis=0).realize()
          for bi, arr in enumerate(b_acts_np)
        ]
      u_buckets = (fast_anvil_ortho_multi_cdna3(b_cats, ANVIL_MAPS, FROBENIUS_MARGIN, FROBENIUS_EPS,
                                                act_masks=getattr(self, "_b_act_masks", None))
                   if use_multi_c3 else [anvil_orthogonalize(ci) for ci in b_cats])
      st_outs += fast_anvil_post_ortho_multi(
        [g.master for g in self.groups], [g.w_shard for g in self.groups], u_buckets, vs_us,  # type: ignore[misc]
        les_list, [g.lr_mul_t for g in self.groups], [g.active_mask for g in self.groups],
        lr_scale, post_entries, self.groups[0].beta2,
      )
    else:
      for grp in self.groups:
        assert grp.g_shard is not None and grp.w_shard is not None
        w_bf16, outs = grp.schedule_step_from_shard(grp.g_shard, lr_scale, momentum, fast_beta, fast_weight, w_out=grp.w_shard)
        if w_bf16 is not grp.w_shard and not any(o is w_bf16 for o in outs):
          grp.w_shard.assign(w_bf16)
          st_outs.append(grp.w_shard)
        st_outs += outs
    Tensor.realize(*st_outs)

    # Phase 4+5: Fast FP8-only owner quant + 2x-smaller xGMI AllGather with fused 64x64 LDS transpose into fp8_w_cache!
    if self.use_fp8_ag:
      fp8_send: list[Tensor | None] = [None] * W
      sc_send: list[Tensor | None] = [None] * W
      ws_outs_f8: list[Tensor] = []
      for owner in range(W):
        items = self.owner_items[owner]
        if not items: continue
        mat_specs: list[tuple[int, int]] = []
        dep_map: dict[int, Tensor] = {}
        for gi, local_j, _, _, _ in items:
          grp = self.groups[gi]
          assert grp.w_shard is not None
          if gi not in dep_map:
            dep_map[gi] = _single_gpu_view(grp.w_shard, owner, (grp.mats_per_gpu, grp.rows * grp.cols))
          w_va = int(grp.w_shard.uop.buffer.bufs[owner].ensure_allocated()._buf)
          nel = grp.rows * grp.cols
          mat_specs.append((w_va + local_j * nel * 2, nel))
        dst_fp8 = self._w_send_fp8[owner]
        dst_sc = self._w_send_sc[owner]
        part_b = self._w_send_part[owner]
        assert dst_fp8 is not None and dst_sc is not None and part_b is not None
        o_fp8, o_sc = fast_quant_pack_fp8_owner_va(mat_specs, list(dep_map.values()), dst_fp8, dst_sc, part_b, arch)
        fp8_send[owner] = o_fp8
        sc_send[owner] = o_sc
        ws_outs_f8 += [o_fp8, o_sc]
      Tensor.realize(*ws_outs_f8)
      p_outs_f8: list[Tensor] = []
      for r in range(W):
        p_fp8_srcs: list[Tensor] = []
        p_sc_srcs: list[Tensor] = []
        p_items_r: list[list[tuple[Tensor, Tensor, Tensor, int, int, int]]] = []
        for k in range(W):
          owner = (r + k) % W
          sf = fp8_send[owner]
          ss = sc_send[owner]
          if sf is None or ss is None: continue
          mats_k: list[tuple[Tensor, Tensor, Tensor, int, int, int]] = []
          for (gi, _, ri, off, _) in self.owner_items[owner]:
            grp = self.groups[gi]
            wf, ws_t, wft = self.fp8_w_cache[id(grp.params[ri])]
            mats_k.append((
              _single_gpu_view(wf, r, wf.shape),
              _single_gpu_view(wft, r, wft.shape),
              _single_gpu_view(ws_t, r, ws_t.shape),
              grp.rows, grp.cols, off,
            ))
          p_fp8_srcs.append(sf); p_sc_srcs.append(ss); p_items_r.append(mats_k)
        if p_fp8_srcs:
          p_outs_f8 += xgmi_ag_fp8_qt_va(p_fp8_srcs, p_sc_srcs, p_items_r, self.gpus[r])
      Tensor.realize(*p_outs_f8)
      return lr_scale

    # Phase 4: Pack real updated bf16 weights per owner -> ONE contiguous ~20MB send buf per owner
    self.sync_bf16_weights()
    return lr_scale

  def sync_bf16_weights(self):
    """Gather all 36 BF16 ANVIL weights from owner w_shard buffers into replicated params (used by tail_avg & eval)."""
    W = len(self.gpus)
    arch = Device[self.gpus[0]].renderer.target.arch
    use_xgmi = (arch.startswith(("gfx12", "gfx94", "gfx95")) and W > 1 and os.environ.get("XGMI_P2P", "1") != "0")
    w_send: list[Tensor | None] = [None] * W
    ws_outs: list[Tensor] = []
    for owner in range(W):
      items = self.owner_items[owner]
      if not items: continue
      parts = []
      for gi, local_j, _, _, _ in items:
        grp = self.groups[gi]
        assert grp.w_shard is not None
        wv = _single_gpu_view(grp.w_shard, owner, (grp.mats_per_gpu, grp.rows * grp.cols))
        parts.append(wv[local_j])
      ws = fast_cat_bf16(parts, out=self._w_send[owner] if use_xgmi else None)
      w_send[owner] = ws
      ws_outs.append(ws)
    Tensor.realize(*ws_outs)

    p_outs: list[Tensor] = []
    if use_xgmi:
      for r in range(W):
        p_srcs: list[Tensor] = []
        p_dsts: list[list[Tensor]] = []
        for k in range(W):
          owner = (r + k) % W
          ws = w_send[owner]
          if ws is None: continue
          items = self.owner_items[owner]
          dsts = [_single_gpu_view(self.groups[gi].params[ri], r, (self.groups[gi].rows * self.groups[gi].cols,))
                  for (gi, _, ri, _, _) in items]
          p_srcs.append(ws); p_dsts.append(dsts)
        if p_srcs:
          p_outs += xgmi_allgather_split_bf16(p_srcs, p_dsts, self.gpus[r])
      Tensor.realize(*p_outs)
    else:
      w_recv: list[list[Tensor | None]] = [[None] * W for _ in range(W)]
      ag_outs: list[Tensor] = []
      for owner in range(W):
        ws = w_send[owner]
        if ws is None: continue
        for r in range(W):
          if r == owner:
            w_recv[r][owner] = ws
          else:
            wr = ws.to(self.gpus[r])
            w_recv[r][owner] = wr
            ag_outs.append(wr)
      if ag_outs: Tensor.realize(*ag_outs)
      for owner in range(W):
        items = self.owner_items[owner]
        if not items: continue
        for r in range(W):
          w_r = w_recv[r][owner]
          assert w_r is not None
          dsts = [_single_gpu_view(self.groups[gi].params[ri], r, (self.groups[gi].rows * self.groups[gi].cols,))
                  for (gi, _, ri, _, _) in items]
          p_outs += fast_split_copy_bf16(w_r, dsts)
      Tensor.realize(*p_outs)

def p2p_reducescatter_bf16_prep(src_sharded: Tensor, gpus: tuple[str, ...],
                                src2_sharded: Tensor | None = None,
                                zero_src: bool = False,
                                out_bufs: list[Tensor] | None = None) -> tuple[list[Tensor], list[Tensor]]:
  """Phase 1 of True P2P ReduceScatter: local f32->E5M2/bf16 cast (or sum+cast) into (W, V_sh, D) per GPU, optionally zeroing src in-place!"""
  W = len(gpus)
  V, D = src_sharded.shape[1], src_sharded.shape[2]
  assert V % W == 0
  V_sh = V // W
  arch = Device[gpus[0]].renderer.target.arch
  use_bf8 = (zero_src and arch.startswith(("gfx12", "gfx94", "gfx95")) and os.environ.get("FP8_ADAM_RS", "1") != "0")
  out: list[Tensor] = []
  z_outs: list[Tensor] = []
  for r in range(W):
    v1 = _single_gpu_view(src_sharded, r, (V, D))
    v2 = _single_gpu_view(src2_sharded, r, (V, D)) if src2_sharded is not None else None
    if use_bf8:
      loc_flat, zs = fast_f32_to_bf8_zero(v1, v2, inv_s=16384.0, out=(out_bufs[r] if out_bufs is not None else None))
      out.append(loc_flat.reshape(W, V_sh, D))
      z_outs += zs
    elif zero_src:
      loc_flat, zs = fast_f32_to_bf16_zero(v1, v2, out=(out_bufs[r] if out_bufs is not None else None))
      out.append(loc_flat.reshape(W, V_sh, D))
      z_outs += zs
    elif v2 is not None:
      out.append((v1 + v2).cast(dtypes.bfloat16).reshape(W, V_sh, D).contiguous())
    else:
      out.append(v1.cast(dtypes.bfloat16).reshape(W, V_sh, D).contiguous())
  return out, z_outs

def p2p_reducescatter_bf16_finish(local_bf16: list[Tensor], dst_sharded: Tensor, gpus: tuple[str, ...],
                                  syncs_by_owner: list[list[Tensor]] | None = None) -> list[Tensor]:
  """Phase 2 of True P2P ReduceScatter: peer P2P copy (or Direct-XGMI/P2P) + single-pass fused K-way sum."""
  W = len(gpus)
  V, D = dst_sharded.shape
  V_sh = V // W
  is_bf8 = (local_bf16[0].dtype == dtypes.uint8)
  arch = Device[gpus[0]].renderer.target.arch
  use_xgmi = (arch.startswith(("gfx12", "gfx94", "gfx95")) and W > 1 and os.environ.get("XGMI_P2P", "1") != "0")
  rs_outs: list[Tensor] = []
  if use_xgmi:
    n_elems = V_sh * D
    for owner in range(W):
      dv = _single_gpu_view(dst_sharded, owner, (V_sh, D))
      s_ov = syncs_by_owner[owner] if syncs_by_owner is not None else None
      if is_bf8:
        s = xgmi_sum_bf8_peers(local_bf16, owner, gpus, byte_offset=owner * n_elems, n_elems=n_elems,
                               inv_s=16384.0, to_bf16=True, syncs_override=s_ov, out_buf=dv)
      else:
        s = xgmi_sum_bf16_peers(local_bf16, owner, gpus, byte_offset=owner * n_elems * 2, n_elems=n_elems,
                                to_bf16=True, syncs_override=s_ov, out_buf=dv)
      rs_outs.append(s)
    return rs_outs
  for owner in range(W):
    xs = [local_bf16[owner][owner] if r == owner else local_bf16[r][owner].to(gpus[owner]) for r in range(W)]
    dv = _single_gpu_view(dst_sharded, owner, (V_sh, D))
    dv.assign(fast_sum_bf8_list(xs, inv_s=16384.0, to_bf16=True) if is_bf8 else fast_sum_bf16_list(xs, to_bf16=True))
    rs_outs.append(dv)
  return rs_outs

class CautiousAdamParam:
  """Cautious AdamW state & step for a single parameter (replicated, sharded, or local_rep on axis 0)."""
  def __init__(self, param: Tensor, gpus: tuple[str, ...], lr: float, wd: float,
               b1: float, b2: float, eps: float = 1e-10, sharded: bool = False, local_rep: bool = False):
    self.param = param
    self.gpus = gpus
    self.base_lr = lr
    self.wd = wd
    self.b1 = b1
    self.b2 = b2
    self.eps = eps
    self._b1_t = Tensor([b1], dtype=dtypes.float32, device=gpus).realize()
    self._b2_t = Tensor([b2], dtype=dtypes.float32, device=gpus).realize()
    self._one_t = Tensor([1.0], dtype=dtypes.float32, device=gpus).realize()
    self.local_rep = local_rep and isinstance(param.device, tuple) and param.uop.axis == 0
    self.sharded = (not self.local_rep) and sharded and (param.ndim >= 1 and param.shape[0] % len(gpus) == 0)
    if self.local_rep:
      self.base_shape = param.shape[1:]
      self.master = Tensor(param[0].float().numpy(), dtype=dtypes.float32, device=gpus).realize()
      self.m = Tensor.zeros(*self.base_shape, dtype=dtypes.float32, device=gpus).realize()
      self.v = Tensor.zeros(*self.base_shape, dtype=dtypes.float32, device=gpus).realize()
      self.grad_acc = Tensor(Tensor.zeros(1, *self.base_shape, dtype=dtypes.float32, device=gpus).contiguous().uop.unshard(0), dtype=dtypes.float32, device=gpus).realize()
    elif self.sharded:
      self.base_shape = param.shape
      self.master = _zero_shard(param.float(), gpus).contiguous().realize()
      self.m = Tensor.zeros(*param.shape, dtype=dtypes.float32).shard(gpus, axis=0).realize()
      self.v = Tensor.zeros(*param.shape, dtype=dtypes.float32).shard(gpus, axis=0).realize()
      self.grad_acc = Tensor.zeros(*param.shape, dtype=dtypes.float32).shard(gpus, axis=0).realize()
      self._w_bf16_sharded: Tensor | None = (
        Tensor.empty(*param.shape, dtype=dtypes.bfloat16).shard(gpus, axis=0).realize()
        if param.dtype == dtypes.bfloat16 else None
      )
    else:
      self.base_shape = param.shape
      self.master = param.float().contiguous().realize()
      self.m = Tensor.zeros(*param.shape, dtype=dtypes.float32, device=gpus).realize()
      self.v = Tensor.zeros(*param.shape, dtype=dtypes.float32, device=gpus).realize()
      self.grad_acc = Tensor.zeros(*param.shape, dtype=dtypes.float32, device=gpus).realize()

  def reset(self):
    if self.local_rep:
      self.master.assign(Tensor(self.param[0].float().numpy(), dtype=dtypes.float32, device=self.gpus))
    elif self.sharded:
      self.master.assign(_zero_shard(self.param.float(), self.gpus).contiguous())
    else:
      self.master.assign(self.param.float().contiguous())
    self.m.assign(Tensor.zeros_like(self.m))
    self.v.assign(Tensor.zeros_like(self.v))
    self.grad_acc.assign(Tensor.zeros_like(self.grad_acc))
    Tensor.realize(self.master, self.m, self.v, self.grad_acc)

  def schedule_accum(self, grad: Tensor) -> list[Tensor]:
    g = _zero_shard(grad.float(), self.gpus) if self.sharded else grad.float()
    self.grad_acc.assign(self.grad_acc + g)
    return [self.grad_acc]

  def schedule_step_sharded_only(self, grad: Tensor, lr_scale: Tensor, step_t: Tensor,
                                 b1_override: Tensor | None = None, b2_override: Tensor | None = None,
                                 wd_mul: Tensor | None = None) -> tuple[Tensor, list[Tensor]]:
    """Run fused sharded CautiousAdamW and return (w_bf16_sharded, state_outs) for batched Direct-XGMI AllGather."""
    g_sh = _zero_shard(grad, self.gpus)
    b1_t = self._b1_t if b1_override is None else b1_override
    b2_t = self._b2_t if b2_override is None else b2_override
    wdm_t = self._one_t if wd_mul is None else wd_mul
    w_bf16, m_out, mv_out, vv_out = fast_cautious_adam_bf16(
      self.master, self.m, self.v, g_sh, lr_scale, step_t, b1_t, b2_t, wdm_t,
      self.base_lr, self.wd, self.eps, w_out=getattr(self, "_w_bf16_sharded", None),
    )
    return w_bf16, [w_bf16, m_out, mv_out, vv_out]

  def schedule_step(self, grad: Tensor | None, lr_scale: Tensor, step_t: Tensor,
                    use_acc: bool = True, b1_override: Tensor | None = None,
                    b2_override: Tensor | None = None, wd_mul: Tensor | None = None) -> list[Tensor]:
    if (self.sharded and not use_acc and grad is not None and grad.dtype == dtypes.bfloat16
        and self.param.dtype == dtypes.bfloat16 and (self.param.numel() // len(self.gpus)) % 4 == 0):
      g_sh = _zero_shard(grad, self.gpus)
      b1_t = self._b1_t if b1_override is None else b1_override
      b2_t = self._b2_t if b2_override is None else b2_override
      wdm_t = self._one_t if wd_mul is None else wd_mul
      w_bf16, m_out, mv_out, vv_out = fast_cautious_adam_bf16(
        self.master, self.m, self.v, g_sh, lr_scale, step_t, b1_t, b2_t, wdm_t,
        self.base_lr, self.wd, self.eps,
      )
      self.param.assign(_zero_gather(w_bf16))
      return [m_out, mv_out, vv_out, self.param]
    if self.local_rep:
      g = grad.float() if grad is not None else self.grad_acc.sum(axis=0)
    elif grad is not None:
      g = _zero_shard(grad.float(), self.gpus) if self.sharded else grad.float()
      if use_acc: g = self.grad_acc + g
    else:
      g = self.grad_acc
    b1 = self.b1 if b1_override is None else b1_override
    b2 = self.b2 if b2_override is None else b2_override
    m_new = b1 * self.m + (1.0 - b1) * g
    v_new = b2 * self.v + (1.0 - b2) * (g * g)
    # Bias corrections: 1 - b1^t, 1 - b2^t
    bc1 = 1.0 - (b1 ** step_t)
    bc2 = 1.0 - (b2 ** step_t)
    m_hat = m_new / bc1
    v_hat = v_new / bc2
    upd = m_hat / (v_hat.sqrt() + self.eps)
    eff_lr = self.base_lr * lr_scale
    w = self.master
    if self.wd > 0.0:
      eff_wd = (self.wd if wd_mul is None else self.wd * wd_mul) * eff_lr * eff_lr
      cwd_mask = ((upd * w) > 0.0).float()
      w = w - eff_wd * cwd_mask * w
    w = w - eff_lr * upd
    self.m.assign(m_new)
    self.v.assign(v_new)
    self.master.assign(w)
    if use_acc:
      self.grad_acc.assign(Tensor.zeros_like(self.grad_acc))
    if self.local_rep:
      w_loc = Tensor(w.cast(self.param.dtype).reshape(1, *self.base_shape).contiguous().uop.unshard(0), dtype=self.param.dtype, device=self.gpus)
      self.param.assign(w_loc)
    elif self.sharded:
      self.param.assign(_zero_gather(w.cast(self.param.dtype)))
    else:
      self.param.assign(w.cast(self.param.dtype))
    out = [self.m, self.v, self.master, self.param]
    if use_acc: out.append(self.grad_acc)
    return out


class PackedSmallAdam:
  """Packs all local_rep CautiousAdamParam small params into 1 pack+zero kernel + 1 AllReduce + 1 fused Adam+scatter kernel (269 -> 3 kernels!)."""
  def __init__(self, opts: list[CautiousAdamParam], gpus: tuple[str, ...]):
    self.opts = opts
    self.gpus = gpus
    self.W = len(gpus)
    offs = [0]
    is_bf16 = []
    for o in opts:
      offs.append(offs[-1] + int(np.prod(o.base_shape)))
      is_bf16.append(1 if o.param.dtype == dtypes.bfloat16 else 0)
    self.offs = tuple(offs)
    self.is_bf16 = tuple(is_bf16)
    self.n_tot = offs[-1]
    self.eps = opts[0].eps if opts else 1e-10
    meta_np = np.empty((4, self.n_tot), dtype=np.float32)
    master_np = np.empty(self.n_tot, dtype=np.float32)
    for i, o in enumerate(opts):
      a, b = self.offs[i], self.offs[i + 1]
      meta_np[0, a:b] = o.base_lr
      meta_np[1, a:b] = o.wd
      meta_np[2, a:b] = o.b1
      meta_np[3, a:b] = o.b2
      master_np[a:b] = o.param[0].float().numpy().reshape(-1)
    self.meta = [Tensor(meta_np, dtype=dtypes.float32, device=g).realize() for g in gpus]
    self.master = [Tensor(master_np, dtype=dtypes.float32, device=g).realize() for g in gpus]
    self.m = [Tensor.zeros(self.n_tot, dtype=dtypes.float32, device=g).realize() for g in gpus]
    self.v = [Tensor.zeros(self.n_tot, dtype=dtypes.float32, device=g).realize() for g in gpus]
    self.packed_g = Tensor(Tensor.zeros(1, self.n_tot, dtype=dtypes.float32, device=gpus).contiguous().uop.unshard(0), dtype=dtypes.float32, device=gpus).realize()
    self._sc_buf = Tensor.zeros(16, dtype=dtypes.float32, device=gpus).realize()

  def reset(self):
    master_np = np.concatenate([o.param[0].float().numpy().reshape(-1) for o in self.opts]).astype(np.float32)
    to_r = []
    for r, g in enumerate(self.gpus):
      to_r.append(self.master[r].assign(Tensor(master_np, dtype=dtypes.float32, device=g)))
      to_r.append(self.m[r].assign(Tensor.zeros(self.n_tot, dtype=dtypes.float32, device=g)))
      to_r.append(self.v[r].assign(Tensor.zeros(self.n_tot, dtype=dtypes.float32, device=g)))
    for o in self.opts:
      to_r.append(o.grad_acc.assign(Tensor.zeros_like(o.grad_acc)))
    Tensor.realize(*to_r)

  def schedule_step(self, sc_in: Tensor) -> list[Tensor]:
    arch = Device[self.gpus[0]].renderer.target.arch
    use_xgmi = (arch.startswith(("gfx12", "gfx94", "gfx95")) and self.W > 1 and os.environ.get("XGMI_P2P", "1") != "0")
    # Phase 1: per-GPU fused pack + zero of all 22 grad_acc buffers (+ stage dynamic JIT sc_in into fixed buffer!)
    pk_outs: list[Tensor] = []
    peer_pgs: list[Tensor] = []
    for r in range(self.W):
      dst = _single_gpu_view(self.packed_g, r, (self.n_tot,))
      srcs = [_single_gpu_view(o.grad_acc, r, (int(np.prod(o.base_shape)),)) for o in self.opts]
      out_r = fast_pack_zero_f32_va(dst, srcs, self.offs)
      pk_outs.append(out_r)
      peer_pgs.append(out_r)
    if use_xgmi:
      self._sc_buf.assign(sc_in)
      Tensor.realize(*pk_outs, self._sc_buf)
      # Phase 2+3 FUSED: Direct-XGMI/P2P W-peer f32 sum + CautiousAdamW + 22-param VA scatter in 1 kernel!
      outs: list[Tensor] = []
      for r in range(self.W):
        scv = _single_gpu_view(self._sc_buf, r, (16,))
        dsts = [_single_gpu_view(o.param, r, (int(np.prod(o.base_shape)),)) for o in self.opts]
        outs += fast_packed_cadam_xgmi_scatter_va(self.master[r], self.m[r], self.v[r], peer_pgs, r, self.gpus,
                                                  self.meta[r], scv, dsts, self.offs, self.is_bf16, self.eps)
      return outs
    Tensor.realize(*pk_outs)
    # Fallback Phase 2: single 1.9MB AllReduce across all GPUs (+ stage dynamic JIT sc_in into fixed buffer!)
    summed = self.packed_g.sum(axis=0).contiguous()
    self._sc_buf.assign(sc_in)
    Tensor.realize(summed, self._sc_buf)
    # Phase 3: per-GPU fused CautiousAdamW + scatter directly into all 22 param VAs!
    outs = []
    for r in range(self.W):
      gv = _single_gpu_view(summed, r, (self.n_tot,))
      scv = _single_gpu_view(self._sc_buf, r, (16,))
      dsts = [_single_gpu_view(o.param, r, (int(np.prod(o.base_shape)),)) for o in self.opts]
      outs += fast_packed_cadam_scatter_va(self.master[r], self.m[r], self.v[r], gv, self.meta[r], scv,
                                           dsts, self.offs, self.is_bf16, self.eps)
    return outs


