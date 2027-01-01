# Pinned native-code review fixtures

These are inert upstream sources for `bun run test:native`. They close the
missing-source gaps from the Daybreak pass: inference overlay callees, the INT2
GEMM base, and the tinygrad SDMA/FP8 trainer. The Bailing fixtures include the
actual multimodal position producer, rotary selector, cache allocator and model
configuration.

`manifest.json` records every original path, immutable revision and SHA256.
vLLM and SGLang files were retrieved through `gh api`'s Contents endpoint at the
recorded revisions. The AITER files were located by matching the existing
`public/assets/recipes/experiments/safe/vllm.json` pins against upstream history;
their individual revisions differ, but all four file digests match the runtime
guard. Tinygrad came from its pinned upstream's raw API:

```
https://git.tinygrad.win/api/v1/repos/geohot/tinygrad/raw/PATH?ref=REVISION
```

The Ling model configuration came from Hugging Face's `resolve/REVISION/config.json`
endpoint and matches the original configuration digest in the launcher.
There are no model weights, credentials, downloaded packages or compiled kernels.
Each project's license is included; the vLLM license also covers `bailing/vllm`.
Keep fixture bytes unchanged. An upstream update requires reviewing the new
callers and callees, updating the manifest, and checking the launcher's original
and patched hashes together. Do not refresh pins simply to make a test pass.

The tests hash every fixture, apply all eleven inference patches with zero fuzz,
compare their outputs with published pins, and apply the real trainer adaptation
functions, checking both stages' original/result pins. Isolated Python function
bodies exercise cache addressing, strides, packing, allocation units, row-copy
capacity, and single-rank shape selection with dummy buffers. The runner's main
function is never called. Tests require Python 3.12+, Bash, GNU patch, sed and
sha256sum; the CI Ubuntu image supplies these without extra Python packages.

CPU contracts do not validate Triton compilation, generated GPU instructions,
ROCm faults or performance. Those require an exclusive MI300X/gfx942 test host.
