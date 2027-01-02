# Reproduce an inference benchmark

Use the [agent guide](../AGENTS.md) to identify the recipe and its exact launch. The [benchmark client](https://github.com/hotaisle/hotaisle-recipes/blob/main/scripts/recipe_benchmark.py) reproduces the **random 512-input, 128-output completion sweep** on one already running server. It does not rent a machine, launch or validate a model, change its settings or stop billing.

## Check the client offline

From the checkout root, use Python 3.10 or newer. The client and its [offline tests](https://github.com/hotaisle/hotaisle-recipes/blob/main/scripts/test_recipe_benchmark.py) use only the Python standard library. This command needs no model, server, ROCm installation or GPU:

```sh
python3 -B scripts/test_recipe_benchmark.py
```

A passing test checks the measurement code, not the performance or correctness of a recipe. This client does **not** replay the older 38–40-token warm workload, InferenceX traces, task-specific checks (such as audio or embeddings) or training runs. Compare only like workloads. If the original model, build or launch settings are missing, label a new run as a new baseline, not an exact reproduction.

## Plan a performance comparison

Use [UCCL's Distributed ML Systems course](https://uccl-project.github.io/distml/) to turn the observed bottleneck into a testable change. Link the relevant chapter and upstream implementation in the experiment notes. Record which observation would disprove the hypothesis.

- **Data movement:** Map each rank to its CPU, GPU, local links and network adapter. Separate xGMI traffic from inter-server RDMA. Check per-rail bytes, congestion, retries and slow ranks before blaming kernels. Compare against the actual interconnect, not another accelerator's peak.
- **Collectives and parallelism:** Identify the operation, message sizes and frequency. Check the selected RCCL or expert routing backend, not just its launch flags. Look for uneven expert loads, synchronization stalls and idle pipeline stages before changing how weights, inputs or context are divided.
- **Overlap and fusion:** Look for exposed communication on a trace collected separately from scored runs. Check launch order, buffer dependencies and competition for compute units. For [two-batch overlap](https://uccl-project.github.io/distml/kernel-fusion/two-batch-overlapping/), verify model and backend support for prefill and decode separately. Splitting a small batch can slow the expert kernels more than it hides communication.

Compare one change at a time with the same inputs, seeds, cache state, hardware, warmup and repeat policy. For overlap, compare off and on across low and high concurrency. Record prefill and decode separately where measurable, plus end-to-end throughput, tail latency, memory, energy and correctness. Time through completion; adding overlapping kernel durations double-counts time. Report where the tradeoff reverses, regressions and unsupported cases. Keep diagnostic traces and different workload shapes out of the baseline.

## Before using hardware

**Stop unless the operator has separately approved this machine, workload, spending limit, duration and cleanup plan.** Use an idle server on that machine, not a shared service, proxy or forwarded port. For each stock, nightly or patched run:

- [ ] Match the selection, model revision and weight files, image digest, engine build, ROCm version, GPU model and count, VM or bare metal, and exact launch command. Record UTC start time, launcher and patch hashes, upstream commits and PRs, precision, context, parallelism, cache flags and relevant non-secret settings.
- [ ] Check readiness and the recipe's functional test separately. Verify the exact served model ID (including any adapter alias) against the loaded model and `/v1/models`. Confirm the server accepts token IDs and the requested generation settings. Record startup time, validation results and failures. Random completions do not establish model quality.
- [ ] Match the engine's actual GPU assignments to the full PCI addresses (BDFs) in `amd-smi list`. Check visibility remapping and every worker. Use **only** the assigned GPUs, not every installed device. Confirm they have no unrelated workloads. Don't assume an engine ordinal is a physical GPU ID.
- [ ] For power measurements, use the trusted local ROCm `libamd_smi.so` on Linux with readable [AMD SMI energy counters](https://rocm.docs.amd.com/projects/amdsmi/en/latest/reference/amdsmi-cpp-api/functions.html#c.amdsmi_get_energy_count). Record the library version. A VM guest may not expose these counters. Do not elevate privileges or change device permissions to get a measurement.

## Run the approved sweep

Run on the **server host**. With the checkout, use the command below; alternatively copy just `scripts/recipe_benchmark.py` and use its local path. Set `PORT` to the verified local port, `SERVED_MODEL` to the exact served ID, `GPU_BDF` to the assigned PCI address (`dddd:bb:dd.f`) and `RUN_DIR` to a **new private directory outside the checkout**. This example is for **one bare-metal GPU and vLLM**:

```sh
python3 scripts/recipe_benchmark.py \
  --engine vllm --port "${PORT:?}" --model "${SERVED_MODEL:?}" \
  --bare-metal --gpu-bdf "${GPU_BDF:?}" --out "${RUN_DIR:?}"
```

- Use `--engine sglang` or `--engine llama.cpp` for those servers. Omit `--bare-metal` on a VM. Only `127.0.0.1` is contacted.
- Repeat `--gpu-bdf` once per assigned GPU (1–8 distinct addresses). For example, add `--gpu-bdf "${SECOND_GPU_BDF:?}"` for a two-GPU run. This selects counters, **not** the GPUs the engine runs on.
- If verified, add `--scheduler-slots` with the effective maximum simultaneous running requests. Use `--scheduler-model` only if the exact `model_name` label on `/metrics` differs from the served ID. Never use the offered batch size as scheduler capacity.
- If energy is unavailable, **stop**. Only for an explicitly approved incomplete run, replace all `--gpu-bdf` options with `--no-energy-reason "${REASON:?}"` and record the specific cause. The summary then contains `noEnergyReason` and no energy values. Do not publish it as a complete result.

## What the client measures

Both passes send **1, 16 and 64 concurrent requests**, in order. Each load has one warm-up burst (0) and three measured bursts (1–3). Batch size means requests sent together, not the engine's internal batch size. Each request uses 512 random token IDs from 1,000 through 29,999, temperature 0, `ignore_eos=true` and a 128-token output limit. The server must report 512 input tokens (513 with an added token) and exactly 128 generated tokens. A wrong model, failed request or invalid usage stops the run.

1. **Throughput** (`random-512-in-128-out-v1`, seed 47): non-streaming `/v1/completions`. The client measures wall time from dispatch through completion of the entire burst, including queueing, prompt processing and local HTTP overhead. It selects the median of the three **unrounded aggregate rates**. Ties retain burst order.
2. **Latency** (`streaming-512-in-128-out-v1`, seed 48): a fresh prompt sequence avoids intentionally replaying cached prefixes. The client requests streamed token IDs and usage, using native `/completion` for llama.cpp. It pools measured requests and intervals by load and reports nearest-rank p50, p95, p99 and counts. Time to first token and time per output token after the first use observed deliveries; text-only streams report first text instead. A gap between grouped chunks is not an individual token gap. Missing timings stay unknown.

The streaming pass polls `/metrics` at a nominal 100 ms interval for running and queued requests, peaks and scheduler utilization. Inspect scrape failures, sample counts and partial coverage. Record GPU memory use, KV cache utilization and missing telemetry separately; the client does not collect them.

### Match power and energy to throughput

The client reads each assigned GPU before, during (nominal 5 ms polling) and after each throughput burst. It timestamps reads at their midpoint on the same monotonic clock as the requests. It linearly interpolates cumulative counts at both burst boundaries, multiplies each difference by that GPU's reported microjoules per count, divides by 1,000,000 and sums the joules. Timing is approximate. This includes prefill and idle draw on those GPUs, not the rest of the host.

Missing or reset counters, inconsistent resolution, unbracketed windows or implausible power stop the sweep. Reads, sampling gaps and stalled counters are bounded at 40 ms; the nearest sample to each boundary must be within 2% of the burst duration. Each GPU must contribute positive energy at less than 1,500 W average, and total power must be at least 0.5 W. These are rejection checks, **not** substitute readings.

Use the **same median-rate burst** for every calculation at a given batch size. Never take separate medians for energy or power.

| Metric                                   | Calculation                                                                                        |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------- |
| Aggregate output tokens/s                | Validated generated tokens across all requests ÷ elapsed seconds                                   |
| Average GPU power (W)                    | Summed GPU joules ÷ elapsed seconds                                                                |
| Energy per output token (J/token)        | Summed GPU joules ÷ generated tokens                                                               |
| Equivalent USD per million output tokens | Hourly USD for the equivalent rentable GPU count × 1,000,000 ÷ (3,600 × aggregate output tokens/s) |

Watts divided by output tokens/s should equal J/token before rounding. The price comparison assumes sustained throughput at the published batch rate. Use the hourly rate for the whole equivalent rental, not a per-GPU price or a second GPU-count multiplier. It is **not an invoice**: it excludes startup, idle time between bursts, minimum charges and other billing adjustments.

### Read estimated model FLOPs utilization (MFU)

MFU estimates the share of theoretical matrix throughput used for useful model work. It does **not** measure GPU busy time. A GPU can be busy moving weights, routing tokens or waiting on another pipeline stage without approaching peak arithmetic throughput.

For a fixed request, let _F8_ and _F16_ be its FP8 and BF16-reference operations. Divide the measured **aggregate** output tokens/s by generated tokens per request to get requests/s. Using [AMD's dense MI300X peaks](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-data-sheet.pdf), the estimate in percent is:

```text
100 × requests/s × (F8 / 2.6149e15 + F16 / 1.3074e15) / assigned GPUs
```

Count the nominal input (excluding an optional start token), then one fewer decode forward than output tokens: the prompt produces the first sample. Include all sampled logits, causal attention and active experts, not every expert in the checkpoint. Count a multiply-add as two operations. The reference uses the pinned model, not a trace of which kernels the runtime actually chose. Quantized storage alone does not imply FP8 math.

The site calculates `mfu` by concurrency when publishing history, including future retests. Don't enter it in the raw results. Under **Files & checksums → History**, `mfuBasis` gives the token counts and FLOPs per request for each precision. For example, the Qwen3.8 2.4T FP8 run used 59.18 TFLOPs of FP8 work and 58.78 TFLOPs of BF16 work per 512-in/128-out request. At 2,855.12 output tokens/s on 16 GPUs, that gives 9.42% MFU.

For new weights, match the exact `checkpoint@revision` in [model-work.json](../src/data/recipes/model-work.json). Use its source URL templates to review the pinned text decoder, layer schedule, active experts and projection dtypes before adding a pin. FP16 and BF16 use the same peak. Weight-only quantization with 16-bit activations uses the BF16 reference, including GPT-OSS MXFP4. Unknown layouts, unmatched workloads, variable-length replays and warm prompts with unmeasured cache reuse have no estimate. **History** explains why under **MFU unavailable** (`mfuUnavailable` in the download). Adding verified model data backfills eligible runs without rerunning inference. Compare like workloads and precision policies.

For [Qwen4](https://github.com/huggingface/transformers/blob/0a7fae5c1c7203f07e77e7fbe77b231350fa1211/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), [Qwen3.8 Flash Next](https://github.com/huggingface/transformers/blob/0a7fae5c1c7203f07e77e7fbe77b231350fa1211/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py) and [GLM-5.3 Flash](https://github.com/huggingface/transformers/blob/c7965fa96761e91b547751dadd3c65fb6d50dbb3/src/transformers/models/glm5_next/modeling_glm5_next.py), count complete four-token blocks for indexing and keep the unfinished tail in attention. [GLM-5.4](https://github.com/huggingface/transformers/blob/7f39a4171bc0e987efe0ca008300bd5e73d42dae/src/transformers/models/glm_loop/modeling_glm_loop.py) executes 28 layers twice, reusing the first pass’s indices and adding a 128-token window on the second pass. Ling and Ring 2.6 use seven linear attention layers per full attention layer; count both the recurrent state update and read.

For sustained streaming tests, each client submits a new request when the previous one finishes. Report the full interval, including fill and drain. Keep each seed and request count separate from the median-of-three burst benchmark. In `sustained.points`, `duration` is seconds, `ttft` is time to first nonempty text, `tpot` is time per subsequent output token, and `p50Ms`/`p95Ms`/`p99Ms` are end-to-end request times. GPU busy percentage and power are samples across both servers. Approximate J/token is sampled GPU watts divided by aggregate output tokens/s, not the burst energy counter.

For non-streaming runs, use end-to-end latency. Time to first text and time per subsequent token are unavailable, not zero. In the two-server Qwen3.8 study, select SGLang, vLLM or ATOM, then **History**. One launch can have separate entries for bursts, sustained load and repeats. Match the attempt ID to the full study and sample downloads. Never compare a synchronized burst with steady traffic.

## Review the files and publish all sanitized results

Show every attempt in its engine’s history, including failures and exclusions with their reasons. Keep an engine without a reviewed launcher available as results only. For the two-server Qwen3.8 study, append attempts to `qwen38-study.json` in order, not a second copy in `experiments.json`. Keep the published attempt IDs and links stable.

- `rates.jsonl` contains each throughput burst's monotonic `startNs` and `endNs`, seconds, token counts, rate and raw `energySamples` by GPU. `measure.json` records the workload, UTC completion time, seed, prompt digest, rates and `points[].medianBurst`. Match every `energy` entry to that burst's `energyBursts` evidence and the raw window. Never use a partial GPU sum, rated power, zero or a reading from another run.
- `latency.jsonl` contains per-request timings and scheduler samples. `latency.json` contains the streaming summary and its own timestamp, seed and prompt digest. The throughput summary is saved first; if streaming fails, record that failure rather than attaching another run's latency.
- Before an authorized release, verify all three batch sizes for **each** configuration. Copy the files, launch evidence and checksums to approved storage and verify the copies. Releasing the machine erases local files. Keep raw logs, GPU addresses, private paths, machine identifiers and credentials out of the repository.

For an authorized Hot Aisle run, follow the [agent guide](../AGENTS.md) and the [history record types](https://github.com/hotaisle/hotaisle-recipes/blob/main/src/lib/fit-history.ts). Outside contributors should submit sanitized evidence for review, not certify a Hot Aisle run. In [recipe data](https://github.com/hotaisle/hotaisle-recipes/tree/main/src/data/recipes):

1. For a standard published command (except [Ajax](#retesting-ajax)), map `measure.json` fields `testedAt`, `workload` and `benchmark` (including `bareMetal` and numeric `outputTokensPerSecond`) to `test-runs.json`. Supply the verified launch, pins, hardware and build separately. Append the matching event to the selection's array in `retests.json` with `measuredAt = testedAt` and the original publication `at`. A different launch belongs in `experiments.json` with its own configuration, outcome and measurement time, not in the stock recipe's test record.
2. For this sweep, set the history event's `workloadId` to `b204e653db0c19a4` (the first 16 hex digits of SHA-256 of the JSON-encoded workload name) and `workload` to `Completion · 512 input tokens + 128 output tokens = 640 tokens per request · median of 3 batches`. Don't reuse this ID for different inputs. Map rates to `throughput` pairs `[batchSize, formattedRate]` in ascending order. Format rates with two decimal places, `energy[batchSize].watts` as whole watts and `energy[batchSize].joulesPerToken` with up to three significant digits, using US number formatting and strings. Only carry over measured values. Do not store a derived price as a measurement.
3. From `latency.json`, copy only `testedAt`, `schedulerPollMs` and `points` into that event's `streaming`. Record functional validation separately. Check **History → Compare runs** at every batch size against the saved evidence, including the build, configuration and patch links. Leave unknown historical settings and measurements unknown.

## Retesting Ajax

Ajax generation recipes use their own verified launcher. Use `Ajax` as the served model, not `ajax-base`. The published tests used one MI300X on bare metal. Ajax Router is a classifier, not a completions endpoint; use its four routing checks instead of this benchmark.

For an exact retest, verify the launcher checksum, weight revision, precision and engine version against the selection in `src/data/recipes/ajax.json`. Update that row's `at` with the new `testedAt` and `rates` with the numeric `outputTokensPerSecond`. In `ajax-history.json`, mark the old current event `previous` and insert a new `current` catalog event with a new configuration number and the same publication `at`. Use the new `measuredAt`, formatted throughput, energy, streaming and validation evidence. Keep Ajax's literal `workloadId` of `random-512-in-128-out-v1` so earlier runs remain comparable. Don't change the launcher pins to fit a different run. Record a modified launch as an experiment instead.
