"""Offline source/CPU contracts; no torch, Triton, model weights or GPU required.

Python is needed here to parse and exercise the actual Python function bodies.
Only selected functions are compiled, with dummy buffers and kernel recorders.
Run in an offline container with this checkout read-only and TMPDIR on tmpfs.
"""

from __future__ import annotations

import array
import ast
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "scripts/fixtures/native"
ASSETS = ROOT / "public/assets/recipes/experiments"
HISTORY = (ROOT / "src/data/recipes/public-history.json").read_text()


def source(family, path):
    return (FIXTURES / family / path).read_text()


def function(text, name):
    return copy.deepcopy(next(n for n in ast.walk(ast.parse(text))
                              if isinstance(n, ast.FunctionDef) and n.name == name))


def load(node, env):
    node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "<isolated source contract>", "exec"), env)
    return env[node.name]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Launch:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
        return record


class Tensor:
    def __init__(self, shape, strides=None, dtype="bf16"):
        self.shape, self.ndim, self.dtype, self.device = shape, len(shape), dtype, "dummy"
        self.strides = strides or tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))

    def stride(self, axis=None):
        return self.strides if axis is None else self.strides[axis]

    def is_contiguous(self):
        return self.strides == tuple(math.prod(self.shape[i + 1:]) for i in range(self.ndim))


TORCH = NS(empty=lambda shape, **kw: Tensor(shape, dtype=kw.get("dtype", "bf16")))


class Fixtures(unittest.TestCase):
    def test_all_sources_are_pinned_and_unchanged(self):
        entries = json.loads((FIXTURES / "manifest.json").read_text())
        for entry in entries:
            with self.subTest(fixture=entry["fixture"]):
                self.assertRegex(entry["revision"], r"^[a-f0-9]{40}$")
                self.assertEqual(digest(FIXTURES / entry["fixture"]), entry["sha256"])
        pins = json.loads((ASSETS / "safe/vllm.json").read_text())["files"]
        for path, expected in pins.items():
            if path.startswith("aiter/"):
                self.assertEqual(digest(FIXTURES / "aiter" / path), expected)

    def test_real_inference_patches_match_published_result_hashes(self):
        cases = [
            ("model/inkling-block.patch", "vllm/models/inkling/amd/moe.py"),
            ("model/inkling-dynamic.patch", "vllm/models/inkling/amd/moe.py"),
            ("model/inkling-small.patch", "vllm/models/inkling/amd/moe.py"),
            ("model/hunyuan-fp8.patch", "vllm/model_executor/models/transformers/moe.py"),
            ("router/gemma_int2.py.patch", "vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py"),
            ("router/gemma_scales.py.patch", "vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa8o8.py"),
            ("router/router_flint.py.patch", "vllm/models/flint/model.py"),
            ("router/router_laguna.py.patch", "vllm/model_executor/models/laguna.py"),
            ("router/laguna_int4.py.patch", "vllm/model_executor/models/laguna.py"),
        ]
        for patch, original in cases:
            with self.subTest(patch=patch), tempfile.TemporaryDirectory() as work:
                target = Path(work) / "target.py"
                shutil.copyfile(FIXTURES / "vllm" / original, target)
                subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", str(target),
                                str(ASSETS / patch)], check=True, capture_output=True, timeout=5)
                self.assertIn(digest(target), HISTORY)
                ast.parse(target.read_text())
        with tempfile.TemporaryDirectory() as work:
            tree = Path(work)
            shutil.copytree(FIXTURES / "sglang/python", tree / "python")
            for patch in ("60656.patch", "60887.patch"):
                subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1",
                                "-i", str(ASSETS / "safe" / patch)], cwd=tree,
                               check=True, capture_output=True, timeout=5)
            for file in tree.rglob("*.py"):
                if file.name != "forward_mla.py":
                    self.assertIn(digest(file), HISTORY)
                ast.parse(file.read_text())


class Number(float):
    def to(self, _dtype):
        return self


class Position(int):
    def to(self, _dtype):
        return self


class Pointer:
    def __init__(self, data, offset=0, kind="cache"):
        self.data, self.offset, self.kind = data, offset, kind

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset, self.kind)


class ScalarTL:
    int64, float32 = "int64", "float32"

    def __init__(self, frequency, token=0):
        self.frequency, self.token, self.reads = frequency, token, []

    def program_id(self, _axis):
        return self.token

    def arange(self, _start, _stop):
        return self.frequency

    @staticmethod
    def where(condition, yes, no):
        return yes if condition else no

    @staticmethod
    def abs(value):
        assert value != -(1 << 63), "INT64_MIN reached abs"
        return abs(value)

    def load(self, pointer, mask=True, other=0):
        if not mask:
            return Number(other)
        assert pointer.offset in pointer.data, f"unallocated {pointer.kind} address {pointer.offset}"
        self.reads.append((pointer.kind, pointer.offset))
        return pointer.data[pointer.offset]


class Bailing(unittest.TestCase):
    def test_actual_cache_loads_use_bounded_rows_and_preserve_signed_rotation(self):
        text = (ASSETS / "model/bailing_mrope.py").read_text()
        kernel = function(text, "_triton_bailing_mrope_forward")
        # Exercise every actual address/mask statement through the two cache
        # loads; stop before the Q/K arithmetic that needs a real GPU compiler.
        body = []
        for statement in kernel.body:
            body.append(statement)
            if isinstance(statement, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "sin_row" for t in statement.targets
            ) and isinstance(statement.value, ast.Call) and isinstance(statement.value.func, ast.Attribute) and statement.value.func.attr == "where":
                break
        kernel.body = body + [ast.Return(value=ast.Tuple(elts=[
            ast.Name(id="cos_row", ctx=ast.Load()), ast.Name(id="sin_row", ctx=ast.Load())], ctx=ast.Load()))]
        rows, width, row_stride, dim_stride = 8, 6, 19, 2
        cache = {r * row_stride + d * dim_stride: Number(100 * r + d + 1)
                 for r in range(rows) for d in range(width)}
        values = [0, 1, -1, rows - 1, 1 - rows, rows, -rows,
                  (1 << 31) - 1, -(1 << 31), (1 << 63) - 1, -(1 << 63)]
        for value in values:
            for axis in range(3):
                coordinates = [1, 1, 1]
                coordinates[axis] = value
                for frequency in range(4):
                    with self.subTest(value=value, axis=axis, frequency=frequency):
                        tl = ScalarTL(frequency, token=2)
                        env = {"tl": tl}
                        load(function(text, "_bailing_cache_row"), env)
                        run = load(copy.deepcopy(kernel), env)
                        args = dict.fromkeys(inspect.signature(run).parameters)
                        args.update(positions_ptr=Pointer({a * 13 + 4: Position(p) for a, p in enumerate(coordinates)}, kind="positions"),
                                    cos_sin_cache_ptr=Pointer(cache), positions_stride_axis=13,
                                    positions_stride_token=2, cache_stride_position=row_stride,
                                    cache_stride_dim=dim_stride, cache_rows=rows, rotary_dim=width,
                                    pad_half_rotary_dim=4, spatial_size=2)
                        cos, sin = run(**args)
                        selected = coordinates[[1, 2, 0][frequency % 3]]
                        if frequency == 3 or not -rows < selected < rows:
                            self.assertTrue(math.isnan(cos) and math.isnan(sin))
                            self.assertFalse(any(kind == "cache" for kind, _ in tl.reads))
                        else:
                            self.assertEqual(cos, cache[abs(selected) * row_stride + frequency * dim_stride])
                            expected = cache[abs(selected) * row_stride + (frequency + width // 2) * dim_stride]
                            self.assertEqual(sin, -expected if selected < 0 else expected)

    def test_launch_uses_actual_cache_capacity(self):
        node = function((ASSETS / "model/bailing_mrope.py").read_text(), "triton_bailing_mrope")
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)]
        self.assertEqual(len(calls), 1)
        self.assertIn("cos_sin_cache.shape[0]", [ast.unparse(arg) for arg in calls[0].args])
        self.assertNotIn(".item()", ast.unparse(node))

    def test_cache_metadata_is_checked_before_nonempty_launches(self):
        text = (ASSETS / "model/bailing_mrope.py").read_text()
        node = function(text, "triton_bailing_mrope")
        body = []
        for statement in node.body:
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == "query_3d":
                break
            body.append(statement)
        node.body = body + [ast.Return(value=ast.Constant(value=True))]
        env = {"torch": NS(int32="int32", int64="int64")}
        load(function(text, "_validate_bailing_positions"), env)
        run = load(node, env)
        for dtype in ("int32", "int64"):
            positions = Tensor((3, 1), dtype=dtype)
            self.assertTrue(run(None, None, positions, Tensor((8, 64)), spatial_size=48, head_size=64, rotary_dim=64))
            for shape in ((0, 64), (8, 63), (64,)):
                with self.assertRaises(ValueError):
                    run(None, None, positions, Tensor(shape), spatial_size=48, head_size=64, rotary_dim=64)
        self.assertEqual(run(None, None, Tensor((3, 0), dtype="int32"), Tensor((0,)), spatial_size=48, head_size=64, rotary_dim=64), (None, None))

    def test_pinned_native_positions_use_grids_instead_of_timestamp_values(self):
        text = source("bailing", "vllm/models/bailing_v3/common/multimodal.py")
        position = function(text, "_get_bailing_mrope_positions")
        fields = [n.value for n in ast.walk(position) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        self.assertFalse(any("timestamp" in field for field in fields))
        self.assertIn("_grid_thw", ast.unparse(position))
        config = json.loads(source("bailing", "model-config.json"))
        self.assertEqual(config["text_config"]["mrope_section"], [8, 12, 12])
        self.assertEqual(config["text_config"]["qk_rope_head_dim"], 64)


class InferenceLayouts(unittest.TestCase):
    def test_inkling_epilogue_preserves_strided_gamma_rows(self):
        text = source("vllm", "vllm/models/inkling/amd/ops/silu_and_mul.py")
        for tokens in (0, 1, 3):
            for width in (1, 3, 768, 1536):
                kernel = Launch()
                run = load(function(text, "sink_silu_mul_epilogue"), {"torch": TORCH, "_sink_epilogue_kernel": kernel})
                raw, gamma, unit = Tensor((tokens, 2 * width), (2 * width + 8, 1)), Tensor((tokens, 1), (2, 1)), Tensor((1,))
                result = run(raw, unit, gamma, unit, 1, "bf16")
                self.assertEqual(result.shape, (tokens, width))
                if not tokens:
                    self.assertFalse(kernel.calls)
                    continue
                grid, args, options = kernel.calls[0]
                self.assertEqual(args[-2:], (raw.stride(0), gamma.stride(0)))
                self.assertEqual(grid, (tokens, width // options["BLOCK_F"]))
                self.assertEqual(grid[1] * options["BLOCK_F"], width)
        with self.assertRaises(AssertionError):
            run(Tensor((1, 6)), unit, Tensor((1, 1), (4, 2)), unit, 1, "bf16")

    def test_flint_no_cache_path_uses_zero_slots_and_preserves_qkv(self):
        text = source("vllm", "vllm/models/flint/ops/qk_norm_rope.py")
        kernel = Launch()
        run = load(function(text, "qk_norm_rope_cache"), {"torch": TORCH, "triton": NS(cdiv=lambda x, y: (x + y - 1) // y),
                    "_BLOCK_T": 16, "_qk_norm_rope_cache_kernel": kernel})
        qkv = Tensor((3, 512))
        result = run(qkv, Tensor((3,)), Tensor((64,)), Tensor((64,)), 1e-6,
                     Tensor((8, 64)), None, None, None, 4, 2, 64)
        _, args, _ = kernel.calls[0]
        self.assertEqual(result.shape, (3, 256))
        self.assertEqual(args[10], 0)
        self.assertIs(args[11], qkv)
        self.assertEqual(args[13:16], (0, 0, 0))
        body = ast.unparse(function(text, "_qk_norm_rope_cache_kernel"))
        self.assertIn("mask=tokens < num_slots, other=-1", body)
        self.assertIn("k_mask = (slot >= 0) & is_k", body)
        self.assertIn("v_mask = (slot >= 0) & is_v", body)

    def test_packed_moe_allocations_match_n_first_checkpoint_units(self):
        text = source("vllm", "vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_wna16.py")
        run = load(function(text, "get_weight_shape"), {})
        for bits, group in ((4, 32), (4, 128), (8, 128)):
            owner = NS(moe=NS(is_act_and_mul=True), packed_factor=32 // bits)
            hidden, intermediate = 2560, 768
            w13 = run(owner, "w13_weight", 512, hidden, intermediate)
            w2 = run(owner, "w2_weight", 512, hidden, intermediate)
            self.assertEqual(w13, (512, 2 * intermediate, hidden * bits // 32))
            self.assertEqual(w2, (512, hidden, intermediate * bits // 32))
            self.assertEqual(run(owner, "w13_scale", 512, hidden, intermediate,
                                 intermediate // group, hidden // group), (512, 1536, hidden // group))

    def test_sglang_finish_applies_the_gate_before_projection_in_each_return_mode(self):
        text = source("sglang", "python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py")
        events = []
        def gate(_owner, value, weight):
            events.append("gate")
            return value * weight
        def project(value):
            events.append("project")
            return value + 1, None
        run = load(function(text, "_finish_absorb_output"), {"_apply_attention_output_gate": gate})
        for skip in (None, False, True):
            events.clear()
            owner = NS(next_skip_topk=skip, o_proj=project)
            self.assertEqual(run(owner, 2, 3, "indices"), 7 if skip is None else (7, "indices" if skip else None))
            self.assertEqual(events, ["gate", "project"])

    def test_aiter_tuned_key_preserves_architecture_shape_and_layout_fields(self):
        text = source("aiter", "aiter/moev2/dispatch/tuned.py")
        module = ast.parse(text)
        columns = next(ast.literal_eval(n.value) for n in module.body if isinstance(n, ast.Assign)
                       and ast.unparse(n.targets[0]) == "INDEX_COLUMNS")
        keys = ("gfx942", 304, 16, 6144, 256, 257, 9, "Silu", "bf16", "fp8", "fp8", "per_1x128", True, False)
        self.assertEqual(len(columns), len(keys))
        run = load(function(text, "lookup_keys"), {"_ACT_TYPE_DISABLED_KEY": "__ignore__"})
        original, fallback = run(NS(log_keys=lambda: keys))
        self.assertEqual(original, keys)
        self.assertEqual([column for column, a, b in zip(columns, original, fallback, strict=True) if a != b], ["act_type"])


class INT2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "kernel.py"
            shutil.copyfile(FIXTURES / "vllm/vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py", target)
            subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", str(target),
                            str(ASSETS / "router/gemma_int2.py.patch")],
                           check=True, capture_output=True, timeout=5)
            cls.text = target.read_text()

    def test_actual_unpack_expands_each_int32_to_sixteen_two_bit_values(self):
        node = function(self.text, "triton_w4a16_gemm_kernel")
        loop = next(n for n in node.body if isinstance(n, ast.For))
        body, started = [], False
        for statement in loop.body:
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == "b":
                started = True
            if not started:
                continue
            body.append(statement)
            if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.BinOp) and isinstance(statement.value.op, ast.BitAnd):
                break
        class Vector(list):
            def __rshift__(self, shifts):
                return Vector(x >> shift for x, shift in zip(self, shifts, strict=True))
            def __and__(self, mask):
                return Vector(x & mask for x in self)
        code = compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), "<actual unpack>", "exec")
        for bits in (2, 4, 8):
            count, mask = 32 // bits, (1 << bits) - 1
            for words in ((0,), (-1,), (0x76543210, 0xFEDCBA98)):
                env = {"tl": NS(interleave=lambda left, right: Vector(x for pair in zip(left, right, strict=True) for x in pair)),
                       "b_packed": Vector(words), "BITS": bits, "MASK": mask,
                       "shifts": Vector(i * bits for _ in words for i in range(count))}
                exec(code, env)
                self.assertEqual(env["b"], [(word >> (i * bits)) & mask for word in words for i in range(count)])

    def test_int2_wrapper_rejects_incompatible_scale_and_zero_point_layouts(self):
        node = function(self.text, "_triton_w4a16_gemm_impl")
        body = []
        for statement in node.body:
            if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == "c":
                break
            body.append(statement)
        node.body = body + [ast.Return(value=ast.Constant(value=True))]
        run = load(node, {})
        for k in (1, 31, 32, 33):
            for packed_n in (1, 4, 5):
                a, b, scales = Tensor((3, k)), Tensor((k, packed_n)), Tensor((1, 16 * packed_n))
                self.assertTrue(run(a, b, scales, None, k, zp_bias=2, bits=2))
                for zeros, group, bias in ((Tensor((1, packed_n)), k, 2), (None, k + 1, 2), (None, k, 8)):
                    with self.assertRaises(ValueError):
                        run(a, b, scales, zeros, group, zp_bias=bias, bits=2)
                with self.assertRaises(AssertionError):
                    run(a, b, Tensor((1, 16 * packed_n + 1)), None, k, zp_bias=2, bits=2)


class Trainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.work = Path(cls.tmp.name)
        cls.trainer = cls.work / "tinygrad/examples/modded_nanogpt"
        shutil.copytree(FIXTURES / "tinygrad/examples/modded_nanogpt", cls.trainer)
        # The runner's main guard prevents preparation, downloads and training.
        result = subprocess.run(["bash", "-c", 'source "$1"; adapt_width; adapt_one_rank', "contracts",
                                 str(ROOT / "public/assets/tinygrad/anvil2-a9129bd8.sh")],
                                cwd=cls.work, check=True, capture_output=True, timeout=15)
        cls.output = result.stdout.decode()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_both_real_rewrite_stages_match_their_published_hashes(self):
        self.assertEqual(self.output.count(": OK"), 11)
        shell = (ROOT / "public/assets/tinygrad/anvil2-a9129bd8.sh").read_text()
        for file in self.trainer.glob("*.py"):
            self.assertIn(digest(file), shell)
            ast.parse(file.read_text())

    def test_one_rank_copy_checks_capacity_before_allocation_or_copy(self):
        node = function((self.trainer / "ngram.py").read_text(), "_copy_ids_bucketed")
        calls = []
        class IDs(array.array):
            @property
            def size(self):
                return len(self)
            @property
            def nbytes(self):
                return len(self) * 4
            @property
            def ctypes(self):
                return NS(data=123)
        class Buffer:
            def ensure_allocated(self):
                calls.append("allocated")
                return self
            def view(self, size, offset):
                assert 0 <= size <= 16 * 4 and offset == 0
                calls.append(("view", size))
                return self
            def copy_from(self, other):
                calls.append(("copy", other.size))
        for direct in (False, True):
            env = {"_bar_addr": lambda _: 456 if direct else None,
                   "np": NS(ascontiguousarray=lambda arr, **_: arr, int32="int32"),
                   "ctypes": NS(memmove=lambda _dst, _src, count: calls.append(("memmove", count))),
                   "Buffer": lambda _device, size, **_: NS(size=size)}
            run = load(copy.deepcopy(node), env)
            owner = NS(max_owner_rows=16, ids_buf=[NS(uop=NS(buffer=Buffer()))], _id_pad_cpu=IDs("i", [0] * 16))
            for count in (0, 1, 15, 16, 17):
                calls.clear()
                ids = IDs("i", range(count))
                if count > 16:
                    with self.assertRaises(AssertionError):
                        run(owner, 0, ids, (2, 4, 8))
                    self.assertEqual(calls, [])
                else:
                    run(owner, 0, ids, (2, 4, 8))
                    if count == 0:
                        self.assertEqual(calls, [])
                    else:
                        self.assertIn(("memmove" if direct else "copy", count * 4), calls)

    def test_one_rank_sampled_embedding_preserves_leading_rank_dimension(self):
        node = function((self.trainer / "kernels.py").read_text(), "ngram_embed_lookup_v2")
        assignment = next(n for n in node.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "out_shape")
        expression = compile(ast.Expression(assignment.value), "<actual shape expression>", "eval")
        for shape in ((12,), (1, 12), (2, 12), (8, 12)):
            self.assertEqual(eval(expression, {"slots": NS(shape=shape), "T_local": 6, "D": 256}), (*shape[:-1], 6, 256))

    def test_fp8_and_linear_selectors_keep_rank_shapes_on_a_scalar_device(self):
        text = (self.trainer / "kernels.py").read_text()
        def assignment(name, target):
            node = function(text, name)
            value = next(n.value for n in node.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == target)
            return compile(ast.Expression(value), "<actual dispatch predicate>", "eval")
        for name in ("fast_mlp_fp8", "fused_lm_head_ce_fp8", "fast_linear_bf16"):
            predicate = assignment(name, "sharded_0")
            for count, multi, axis, expected in ((1, False, None, True), (2, True, 0, True), (2, True, 1, False)):
                tensor = NS(uop=NS(axis=axis))
                self.assertEqual(eval(predicate, {"ndev": count, "is_multi": multi, "x": tensor, "h": tensor}), expected)
        predicate = assignment("_quant_bf16_to_fp8_with_t_into", "sharded_0")
        for dims in (2, 3):
            self.assertEqual(eval(predicate, {"x": NS(ndim=dims)}), dims == 3)
        predicate = assignment("fused_lm_head_ce_fp8", "w_sharded")
        for dims in (2, 3):
            self.assertEqual(eval(predicate, {"w": NS(ndim=dims)}), dims == 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
