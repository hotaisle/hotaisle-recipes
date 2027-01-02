import { upstreamSource } from '@/lib/tinygrad-results.ts';

interface Reference {
	href: string;
	label: string;
}

export interface GlossaryTerm extends Reference {
	description: string;
}

const reference = (label: string, href: string): Reference => ({ label, href });
const term = (id: string, label: string, description: string, source: Reference) => ({
	id,
	label,
	description,
	source,
});

const vllm = 'https://docs.vllm.ai/en/stable';
const transformers = 'https://huggingface.co/docs/transformers/en';
const rocm = 'https://rocm.docs.amd.com';
const tinygrad = 'https://docs.tinygrad.org';

const protocol = reference('Hot Aisle benchmark protocol', '/docs/inference-benchmarks.md');
const methodology = reference('How we benchmark', '/docs#methodology');
const estimates = reference('How we calculate estimates', '/docs#estimates');
const latency = reference('vLLM metrics', `${vllm}/design/metrics/`);
const tuning = reference('vLLM optimization and tuning', `${vllm}/configuration/optimization/`);
const vocabulary = reference('Transformers glossary', `${transformers}/glossary`);
const tokenizer = reference('Transformers tokenizers', `${transformers}/main_classes/tokenizer`);
const cache = reference('How caching works', `${transformers}/cache_explanation`);
const attention = reference('Attention and memory', `${transformers}/llm_tutorial_optimization`);
const quantization = reference(
	'Quantization concepts',
	`${transformers}/quantization/concept_guide`
);
const precision = reference(
	'AMD precision support',
	`${rocm}/en/latest/reference/precision-support.html`
);
const gguf = reference('Hugging Face GGUF formats', 'https://huggingface.co/docs/hub/en/gguf');
const architecture = reference(
	'AMD GPU specifications',
	`${rocm}/en/latest/reference/gpu-specs.html`
);
const hardware = reference(
	'MI300X architecture',
	`${rocm}/en/latest/reference/gpu-arch/mi300.html`
);
const hip = reference('HIP programming', `${rocm}/en/latest/reference/hip-programming.html`);
const telemetry = reference(
	'AMD SMI counters',
	`${rocm}/projects/amdsmi/en/latest/reference/amdsmi-cpp-api/functions.html`
);
const compiler = reference(
	'AMD HIP runtime compiler',
	`${rocm}/projects/HIP/en/latest/how-to/hip_rtc.html`
);
const topology = reference(
	'AMD Instinct workload optimization',
	`${rocm}/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html`
);
const network = reference(
	'AMD multi-node networking guide',
	`${rocm}/projects/primus/en/latest/04-technical-guides/multi-node-networking.html`
);
const parallel = reference('vLLM distributed serving', `${vllm}/serving/parallelism_scaling/`);
const quickStart = reference('Hot Aisle Quick Start', 'https://hotaisle.xyz/quick-start');
const containers = reference(
	'ROCm Docker containers',
	`${rocm}/projects/install-on-linux/en/latest/how-to/docker.html`
);
const image = reference(
	'Docker image digests',
	'https://docs.docker.com/dhi/core-concepts/digests/'
);
const experiment = reference('tinygrad training experiment', upstreamSource);
const training = reference('Hot Aisle training results', '/training/tinygrad?tab=history');

export const glossarySections = [
	{
		id: 'measurements',
		title: 'Benchmark metrics',
		entries: [
			term(
				'batch',
				'Batch size',
				'In a burst test, the number of requests sent together. Batch 16 offers 16 requests even if the engine can run only eight at a time.',
				methodology
			),
			term(
				'concurrency',
				'Concurrency',
				'The number of requests in flight, including those waiting in a queue. In a sustained test each client replaces a finished request to maintain the load.',
				reference('Comparing workloads', '/docs#compare')
			),
			term(
				'throughput',
				'Output throughput',
				'Generated tokens across all requests divided by elapsed seconds. The clock includes prompt processing, but the token count excludes the prompt.',
				methodology
			),
			term(
				'tps',
				'Tokens per second (TPS)',
				'A token processing rate, also written tok/s. Check whether it covers one stream, one GPU or the whole server, and whether it includes input tokens.',
				protocol
			),
			term(
				'latency',
				'Latency',
				'Elapsed time between two events. A server can finish many requests per second yet make each user wait a long time for the first token.',
				latency
			),
			term(
				'ttft',
				'Time to first token (TTFT)',
				'Time from sending a request until the first output token arrives. It includes queueing and prompt processing. Lower means generation starts sooner.',
				protocol
			),
			term(
				'first-text',
				'Time to first text',
				'Time until the first nonempty text arrives. When the server sends text without token IDs, we can time that delivery but cannot identify the first token boundary.',
				protocol
			),
			term(
				'tpot',
				'Time per output token (TPOT)',
				'For one request, the time from first to last output divided by the number of tokens after the first. This average can hide a long pause mid-answer.',
				protocol
			),
			term(
				'itl',
				'Inter-token latency (ITL)',
				'Time between consecutive output tokens. We measure individual gaps only when the stream delivers one token at a time.',
				protocol
			),
			term(
				'inter-chunk',
				'Inter-chunk latency',
				'Time between consecutive output chunks in a stream. A chunk can contain multiple tokens, so this measures delivery cadence rather than individual token timing.',
				protocol
			),
			term(
				'e2e',
				'End-to-end latency (E2E)',
				'Time from sending one request through the end of its response, including queueing, prompt processing and all generated output. Our local test excludes the internet round trip.',
				methodology
			),
			term(
				'p50',
				'50th percentile (p50)',
				'The middle of a distribution. In our nearest-rank measurements, at least half of the observations are at or below this value.',
				methodology
			),
			term(
				'p90',
				'90th percentile (p90)',
				'The threshold at or below which at least 90% of observations fall. For latency, it shows a longer wait than the median when requests vary widely.',
				methodology
			),
			term(
				'p95',
				'95th percentile (p95)',
				'At least 95% of observations are at or below this value. A p95 first-token time of two seconds means at most 5% of measured requests waited longer.',
				methodology
			),
			term(
				'p99',
				'99th percentile (p99)',
				'At least 99% of observations are at or below this value. With fewer than 100 samples our nearest-rank p99 selects the maximum, so check the sample count.',
				methodology
			),
			term(
				'power',
				'GPU power (W)',
				'Energy used per second, in watts. For our standard test we divide the assigned GPUs’ total joules by the duration of the median-throughput burst.',
				methodology
			),
			term(
				'energy',
				'Energy per output token (J/token)',
				'GPU energy in joules divided by generated tokens. It includes prompt processing and baseline GPU draw during the measurement but excludes the rest of the server.',
				methodology
			),
			term(
				'cost',
				'Cost per million output tokens',
				'Estimated rental cost to generate one million tokens at the measured aggregate rate and current hourly price. Startup, idle time and rental minimums are extra.',
				estimates
			),
			term(
				'flops',
				'Floating-point operations (FLOPs)',
				'A count of arithmetic work. One multiply followed by an add counts as two operations. FLOP/s measures how quickly that work gets done.',
				protocol
			),
			term(
				'tflops',
				'Teraflops (TFLOP/s)',
				'Trillions of floating-point operations per second. Compare peaks at the same precision and check whether a figure assumes sparse or dense matrices.',
				hardware
			),
			term(
				'mfu',
				'Model FLOPs utilization (MFU)',
				'The estimated share of peak GPU math throughput used for the model’s useful work. It accounts for precision and active experts, not just time spent busy.',
				estimates
			),
			term(
				'gpu-busy',
				'GPU busy',
				'The fraction of sampled time the GPU reports activity. Kernels can keep the device busy waiting on memory or communication without approaching peak math throughput.',
				telemetry
			),
		],
	},
	{
		id: 'models',
		title: 'Models and tokens',
		entries: [
			term(
				'inference',
				'Inference',
				'Using trained weights to produce an answer or prediction. Generating a reply changes the request’s state, not the model’s learned weights.',
				vocabulary
			),
			term(
				'llm',
				'Large language model (LLM)',
				'A neural network trained on large amounts of text. A generative LLM uses the tokens it has seen to predict what should come next.',
				vocabulary
			),
			term(
				'checkpoint',
				'Checkpoint',
				'A saved set of learned weights. Two checkpoints with the same architecture may have different training, precision or instructions for formatting prompts.',
				reference('Loading models', `${transformers}/models`)
			),
			term(
				'revision',
				'Model revision',
				'A specific version of the model files. Pinning a commit identifies the weights, tokenizer and configuration even after a publisher updates the default branch.',
				reference(
					'Hugging Face file revisions',
					'https://huggingface.co/docs/huggingface_hub/en/guides/download'
				)
			),
			term(
				'token',
				'Token',
				'One unit the model reads or generates. It might be part of a word, punctuation or a special marker. Two models can count the same text differently.',
				tokenizer
			),
			term(
				'tokenizer',
				'Tokenizer',
				'The model-specific mapping between text and integer token IDs. Use the tokenizer from the same revision to count the input and output consistently.',
				tokenizer
			),
			term(
				'eos',
				'End of sequence (EOS)',
				'A special token that normally tells the engine to stop. Our fixed-length benchmark ignores it so every request generates the same number of tokens.',
				tokenizer
			),
			term(
				'context',
				'Context window',
				'The number of tokens a sequence can hold, including instructions, conversation history, the new prompt and the answer. Leave room for output when sizing a prompt.',
				cache
			),
			term(
				'weights',
				'Model weights',
				'Numbers learned during training. Their count and storage format determine much of the memory needed before the first request arrives.',
				quantization
			),
			term(
				'attention',
				'Attention',
				'The operation that lets a token draw information from other tokens in context. It scores keys against a query and combines the corresponding values.',
				cache
			),
			term(
				'mha',
				'Multi-head attention (MHA)',
				'Several attention heads process different projections in parallel. Each query head has its own keys and values, which increases cache size compared with shared heads.',
				attention
			),
			term(
				'mqa',
				'Multi-query attention (MQA)',
				'All query heads in a layer share one set of keys and values. This reduces KV cache memory compared with separate keys and values for each head.',
				attention
			),
			term(
				'gqa',
				'Grouped-query attention (GQA)',
				'Groups of query heads share keys and values, reducing the memory needed to keep each token in the attention cache.',
				attention
			),
			term(
				'mla',
				'Multi-head latent attention (MLA)',
				'An attention design that caches a compressed representation for each token. Its memory footprint differs from a cache holding full keys and values.',
				reference('Transformers attention backends', `${transformers}/attention_interface`)
			),
			term(
				'rope',
				'Rotary position embedding (RoPE)',
				'Encodes token positions by rotating parts of queries and keys. Changing the scaling alters how the model treats distances, especially in long contexts.',
				reference('Transformers RoPE parameters', `${transformers}/internal/rope_utils`)
			),
			term(
				'moe',
				'Mixture of experts (MoE)',
				'A router sends each token through a subset of expert networks. Active parameters drive much of the math per token, but the other experts still need storage.',
				reference('vLLM expert parallelism', `${vllm}/serving/expert_parallel_deployment/`)
			),
			term(
				'lora',
				'Low-rank adaptation (LoRA)',
				'Small trainable matrices that adjust a base model’s behavior. One serving engine can switch adapters without loading a full copy of every fine-tuned model.',
				reference('Serving LoRA adapters', `${vllm}/features/lora/`)
			),
		],
	},
	{
		id: 'serving',
		title: 'Serving requests',
		entries: [
			term(
				'prefill',
				'Prefill',
				'The initial pass over a prompt. It builds the cache and produces the prediction for the first output token. A long prompt can make this phase dominate the initial wait.',
				cache
			),
			term(
				'decode',
				'Decode',
				'The generation steps after prefill. Each step uses saved context and newly generated tokens to predict what comes next.',
				cache
			),
			term(
				'kv-cache',
				'Key-value cache (KV cache)',
				'Attention data saved for earlier tokens so the model can reuse it during generation. Longer contexts and more simultaneous sequences usually require more GPU memory.',
				cache
			),
			term(
				'prefix-cache',
				'Automatic prefix caching (APC)',
				'Reuses cached work for an identical sequence of opening tokens across requests. This can shorten prefill for repeated system prompts but does not remove decoding work.',
				reference(
					'vLLM automatic prefix caching',
					`${vllm}/features/automatic_prefix_caching/`
				)
			),
			term(
				'chunked-prefill',
				'Chunked prefill',
				'Processing a long prompt in smaller pieces so a scheduler can interleave it with ongoing generation. This can reduce pauses for users already receiving answers.',
				tuning
			),
			term(
				'scheduler',
				'Scheduler',
				'The part of an engine that decides which waiting or active requests get to run next, subject to token, sequence and memory limits.',
				reference('vLLM engine architecture', `${vllm}/design/arch_overview/`)
			),
			term(
				'preemption',
				'Preemption',
				'Pausing a running request to free resources. If the engine has to recompute its cached context later, the user waits longer and the GPU repeats work.',
				tuning
			),
			term(
				'active-share',
				'Active share',
				'Running requests divided by running plus queued requests at a busy scheduler sample. A high share means little observed queueing, even if the server has spare capacity.',
				protocol
			),
			term(
				'slot-utilization',
				'Batch slot utilization',
				'Running requests as a share of the engine’s verified sequence slots. Unlike active share, the denominator is capacity rather than current demand.',
				protocol
			),
			term(
				'speculative-decoding',
				'Speculative decoding',
				'A draft mechanism proposes several tokens and the target model verifies them together. Speed depends on how often proposals are accepted and the cost of producing them.',
				reference('vLLM speculative decoding', `${vllm}/features/speculative_decoding/`)
			),
			term(
				'mtp',
				'Multi-token prediction (MTP)',
				'A model trained to predict several future positions can use those predictions as drafts. The engine must support the model’s prediction layers.',
				reference(
					'vLLM multi-token prediction',
					`${vllm}/features/speculative_decoding/mtp/`
				)
			),
		],
	},
	{
		id: 'precision',
		title: 'Precision and formats',
		entries: [
			term(
				'quantization',
				'Quantization',
				'Representing numbers with fewer bits, usually with scale factors. Smaller weights can reduce memory traffic, but speed depends on kernels and accuracy can change.',
				quantization
			),
			term(
				'dtype',
				'Data type (dtype)',
				'The representation of a number in memory. Weights, intermediate activations, accumulation and the KV cache can all use different precision in the same model.',
				precision
			),
			term(
				'fp32',
				'32-bit floating point (FP32)',
				'Single precision, using four bytes per value. Training often keeps selected accumulations or optimizer state in FP32 even when the main matrix operations use fewer bits.',
				precision
			),
			term(
				'fp16',
				'16-bit floating point (FP16)',
				'Half precision, using two bytes per value. It retains more significant bits than BF16 but has a narrower range, which can lead to overflow.',
				precision
			),
			term(
				'bf16',
				'Brain floating point (BF16)',
				'A 16-bit format with the exponent width of FP32. It uses two bytes per value and covers a wider range than FP16, with fewer bits of precision.',
				precision
			),
			term(
				'fp8',
				'8-bit floating point (FP8)',
				'One byte per value before scales. FP8 weights, FP8 matrix operations and an FP8 KV cache are separate choices. A checkpoint label alone doesn’t establish all three.',
				precision
			),
			term(
				'fp4',
				'4-bit floating point (FP4)',
				'A family of floating-point formats packing two values into a byte. Most formats also store scales, and a kernel may expand values before doing the math.',
				precision
			),
			term(
				'mxfp4',
				'Microscaling FP4 (MXFP4)',
				'A block of 32 four-bit floating-point values shares an eight-bit scale. A recipe may use this only for expert weights and keep other layers in higher precision.',
				reference('Transformers MXFP4', `${transformers}/quantization/mxfp4`)
			),
			term(
				'mxfp8',
				'Microscaling FP8 (MXFP8)',
				'Groups of eight-bit floating-point values share a power-of-two scale. Support for ordinary FP8 kernels does not establish that a build can execute MXFP8.',
				reference('vLLM quantization kernels', `${vllm}/features/quantization/kernels/`)
			),
			term(
				'nvfp4',
				'NVIDIA FP4 (NVFP4)',
				'A four-bit format with floating-point scales for small blocks plus a wider scale. The layout differs from MXFP4, so an engine needs compatible loading and compute paths.',
				reference('Transformers NVFP4', `${transformers}/quantization/nvfp4`)
			),
			term(
				'int8',
				'8-bit integer (INT8)',
				'One byte per integer. Quantization maps a range of real values to integer codes using scales and sometimes a zero point. This is different from FP8.',
				quantization
			),
			term(
				'int4',
				'4-bit integer (INT4)',
				'Sixteen possible integer codes per value, often used for weights. Allow extra storage for scales and any layers that remain in higher precision.',
				quantization
			),
			term(
				'awq',
				'Activation-aware weight quantization (AWQ)',
				'A method that uses sample inputs to identify weights that need extra protection from rounding error. It is often used for four-bit checkpoints.',
				reference('Transformers AWQ', `${transformers}/quantization/awq`)
			),
			term(
				'gptq',
				'GPTQ',
				'A method that quantizes weights layer by layer. It uses calibration data to adjust remaining weights to compensate for rounding errors.',
				reference('Transformers GPTQ', `${transformers}/quantization/gptq`)
			),
			term(
				'safetensors',
				'Safetensors',
				'A file format that stores tensors without executable Python objects. A separate model configuration or launcher may still require code from the publisher.',
				reference('Safetensors format', 'https://huggingface.co/docs/safetensors/en/index')
			),
			term(
				'gguf',
				'GGUF model file',
				'A binary format used by llama.cpp to package tensors and metadata. GGUF identifies the container, not the precision of every tensor in it.',
				gguf
			),
			term(
				'q4-k-m',
				'Q4_K_M',
				'A llama.cpp quantization preset using mainly four-bit K-block weights, with some tensors kept at higher precision. File size exceeds four bits per parameter.',
				gguf
			),
		],
	},
	{
		id: 'engines',
		title: 'Engines and kernels',
		entries: [
			term(
				'vllm',
				'vLLM',
				'An inference engine that schedules requests together and manages the KV cache in blocks. Its serve command exposes model, memory and parallelism options.',
				reference('vLLM serve reference', `${vllm}/cli/serve/`)
			),
			term(
				'sglang',
				'SGLang',
				'A serving runtime for language and multimodal models. Its scheduler can reuse common prompt prefixes and batch work across requests.',
				reference(
					'SGLang server arguments',
					'https://docs.sglang.io/docs/advanced_features/server_arguments'
				)
			),
			term(
				'llama-cpp',
				'llama.cpp',
				'A C and C++ inference runtime that loads GGUF models. It can place layers on a CPU or GPU and serve requests over HTTP.',
				reference(
					'llama.cpp HTTP server',
					'https://github.com/ggml-org/llama.cpp/tree/master/tools/server'
				)
			),
			term(
				'atom',
				'AITER Optimized Model (ATOM)',
				'AMD’s inference engine built around AITER operators. Check the supported model, GPU and build together before applying an ATOM recipe.',
				reference('AMD ATOM documentation', `${rocm}/projects/atom/en/latest/`)
			),
			term(
				'pytorch',
				'PyTorch',
				'A tensor and machine learning framework used by several engines. Its ROCm build uses the torch.cuda interface even when the GPU is an AMD device.',
				reference('PyTorch on HIP', 'https://docs.pytorch.org/docs/stable/notes/hip.html')
			),
			term(
				'rocm',
				'AMD ROCm',
				'AMD’s GPU computing software stack, including runtimes, compilers and math libraries. The host driver, container libraries and engine build have to work together.',
				reference('What is ROCm?', `${rocm}/en/latest/about/what-is-rocm.html`)
			),
			term(
				'hip',
				'Heterogeneous-compute Interface for Portability (HIP)',
				'A C++ programming interface and runtime for GPU code. On AMD hardware, HIP launches compiled kernels and manages device memory and transfers.',
				hip
			),
			term(
				'kernel',
				'GPU kernel',
				'A function that many GPU threads execute in parallel. Replacing a kernel can change speed and memory use without changing the model weights.',
				hip
			),
			term(
				'gemm',
				'General matrix multiplication (GEMM)',
				'The operation behind many neural network layers. The best kernel depends on matrix dimensions, data types and how the data is laid out.',
				reference(
					'AMD rocBLAS level 3 operations',
					`${rocm}/projects/rocBLAS/en/latest/reference/level-3.html`
				)
			),
			term(
				'aiter',
				'AI Tensor Engine for ROCm (AITER)',
				'AMD’s library of optimized operations, including attention and mixture-of-experts kernels. An engine can select AITER for some layers and other kernels for the rest.',
				reference(
					'AMD ATOM model operations',
					`${rocm}/projects/atom/en/latest/model_ops_guide.html`
				)
			),
			term(
				'triton',
				'Triton',
				'A language and compiler for writing GPU kernels in Python. Here Triton refers to kernel generation, not the similarly named inference server.',
				reference(
					'Triton kernel tutorials',
					'https://triton-lang.org/main/getting-started/tutorials/index.html'
				)
			),
			term(
				'jit',
				'Just-in-time compilation (JIT)',
				'Preparing executable code at runtime. The first call may pay for compilation or recording, while later calls with matching shapes can reuse the work.',
				reference('tinygrad JIT execution', `${tinygrad}/quickstart/`)
			),
			term(
				'comgr',
				'AMD Code Object Manager (COMGR)',
				'The ROCm library for compiling, linking and inspecting GPU code objects. Changing its version can change generated kernels even with identical source code.',
				compiler
			),
			term(
				'cold-cache',
				'Cold compiler cache',
				'A run that starts without reusable compiled kernels. Compilation can lengthen startup or warm-up even if the timed training loop is unchanged.',
				compiler
			),
			term(
				'warm-cache',
				'Warm compiler cache',
				'A run that can reuse compiled kernels from an earlier run. This saves setup work and is separate from caching prompt tokens during inference.',
				compiler
			),
		],
	},
	{
		id: 'hardware',
		title: 'GPU hardware',
		entries: [
			term(
				'gpu',
				'Graphics processing unit (GPU)',
				'A processor that runs many operations in parallel. On Hot Aisle, each MI300X contributes compute and its own memory to a recipe.',
				hardware
			),
			term(
				'cpu',
				'Central processing unit (CPU)',
				'The host processor. It handles tasks such as tokenizing text, serving HTTP requests and launching GPU work. It can become a bottleneck at high request rates.',
				hip
			),
			term(
				'mi300x',
				'AMD Instinct MI300X',
				'The CDNA 3 accelerator used in these recipes. Each device has 192 GB of high-bandwidth memory. Eight devices make up a full Hot Aisle GPU server.',
				reference('Hot Aisle MI300X hardware', 'https://hotaisle.xyz/mi300x')
			),
			term(
				'vram',
				'Video random-access memory (VRAM)',
				'Memory local to a GPU. Weights, cached tokens and temporary buffers compete for this space. Multiple GPUs do not automatically act as one large memory pool.',
				hardware
			),
			term(
				'hbm',
				'High-bandwidth memory (HBM)',
				'Stacked memory close to the GPU compute dies. MI300X uses HBM3. Capacity affects what fits, while bandwidth affects how fast the GPU can read the weights.',
				hardware
			),
			term(
				'oom',
				'Out of memory (OOM)',
				'An allocation failed. A model may load successfully but run out of memory when more requests arrive, contexts grow or the engine prepares additional buffers.',
				reference('Conserving GPU memory', `${vllm}/configuration/conserving_memory/`)
			),
			term(
				'cdna',
				'AMD CDNA',
				'AMD’s compute-focused GPU architecture family for Instinct accelerators. MI300X belongs to the third generation, CDNA 3.',
				architecture
			),
			term(
				'rdna',
				'AMD RDNA',
				'AMD’s graphics-oriented architecture family used in Radeon GPUs. An RDNA build or result does not establish compatibility or performance on CDNA hardware.',
				architecture
			),
			term(
				'gfx942',
				'gfx942',
				'The compiler target for MI300X and other CDNA 3 GPUs. A cache entry with this tag identifies the target instruction set, not how often the kernel ran.',
				architecture
			),
			term(
				'spx',
				'Single partition mode (SPX)',
				'All compute chiplets on a physical GPU appear to the runtime as a single logical device. Changing partition mode can change the visible device count.',
				reference(
					'AMD GPU partitioning',
					`${rocm}/projects/amdsmi/en/latest/conceptual/partition.html`
				)
			),
			term(
				'amd-smi',
				'AMD System Management Interface (AMD SMI)',
				'The library and command-line tool for inspecting AMD GPUs. The benchmark reads hardware energy counters through this interface when available.',
				telemetry
			),
			term(
				'vm',
				'Virtual machine (VM)',
				'An isolated operating system with assigned hardware. Hot Aisle offers VM configurations with one, two or four MI300X GPUs.',
				quickStart
			),
			term(
				'bare-metal',
				'Bare metal',
				'A dedicated physical machine. On an eight-GPU server you pay for the entire machine even if your process uses only four GPUs.',
				reference('Hot Aisle rental pricing', 'https://hotaisle.xyz/pricing')
			),
		],
	},
	{
		id: 'distributed',
		title: 'Parallelism and networking',
		entries: [
			term(
				'tp',
				'Tensor parallelism (TP)',
				'Splits a layer’s tensors across GPUs that compute parts of the same operation. This reduces weight memory per device but adds frequent communication.',
				parallel
			),
			term(
				'pp',
				'Pipeline parallelism (PP)',
				'Assigns different groups of layers to different stages. Each stage passes its output forward. Too few requests can leave some stages idle.',
				parallel
			),
			term(
				'ep',
				'Expert parallelism (EP)',
				'Distributes the experts of a mixture-of-experts model across GPUs. Each token goes to its selected experts, making routing and load balance important.',
				reference('vLLM expert parallelism', `${vllm}/serving/expert_parallel_deployment/`)
			),
			term(
				'tbo',
				'Two-batch overlap (TBO)',
				'Splits a batch in two so the GPU can compute one half while data for the other travels between GPUs. At low concurrency, the smaller batches can cost more time than the overlap saves.',
				reference(
					'UCCL: Two-Batch Overlapping',
					'https://uccl-project.github.io/distml/kernel-fusion/two-batch-overlapping/'
				)
			),
			term(
				'dp',
				'Data parallelism (DP)',
				'Distributes different inputs across model replicas. In serving, more replicas can handle more requests at once without necessarily speeding up a single stream.',
				reference('vLLM data parallelism', `${vllm}/serving/data_parallel_deployment/`)
			),
			term(
				'node',
				'Node',
				'One machine in a distributed job. Two eight-GPU nodes have 16 GPUs, but transfers between machines use a network rather than the local GPU links.',
				parallel
			),
			term(
				'xgmi',
				'AMD xGMI',
				'The high-speed Infinity Fabric links connecting GPUs inside an MI300X server. These links carry peer transfers such as the exchanges in tensor parallelism.',
				topology
			),
			term(
				'pcie',
				'Peripheral Component Interconnect Express (PCIe)',
				'The bus connecting host processors, GPUs and network adapters. The physical arrangement of devices can affect the bandwidth available for transfers.',
				topology
			),
			term(
				'rccl',
				'ROCm Communication Collectives Library (RCCL)',
				'AMD’s library for exchanging and combining data among GPUs. An all-reduce, for example, combines partial results and returns the combined result to every participant.',
				reference('AMD RCCL documentation', `${rocm}/projects/rccl/en/latest/`)
			),
			term(
				'nccl',
				'NVIDIA Collective Communications Library (NCCL)',
				'NVIDIA’s library for collective GPU operations. RCCL accepts many NCCL-prefixed environment variables too, so these names can appear in AMD launch commands.',
				reference(
					'RCCL environment variables',
					`${rocm}/projects/rccl/en/latest/api-reference/env-variables.html`
				)
			),
			term(
				'nic',
				'Network interface card (NIC)',
				'The adapter that connects a server to a network. Choosing a management interface instead of a high-speed data interface can slow a multi-node run.',
				network
			),
			term(
				'rdma',
				'Remote direct memory access (RDMA)',
				'Lets a network adapter transfer data directly between registered memory regions on different machines with little CPU involvement. Both ends need compatible networking.',
				network
			),
			term(
				'roce',
				'RDMA over Converged Ethernet (RoCE)',
				'Transports RDMA operations over Ethernet. It requires compatible adapters and network configuration; an ordinary Ethernet connection alone is not enough.',
				network
			),
			term(
				'infiniband',
				'InfiniBand (IB)',
				'A high-speed network fabric that supports RDMA. An IB setting in a communication library can also apply to RoCE through the shared verbs interface.',
				network
			),
			term(
				'api',
				'Application programming interface (API)',
				'The contract a client uses to talk to a service. An OpenAI-compatible API accepts familiar request formats at your chosen server address.',
				reference(
					'vLLM online serving',
					`${vllm}/serving/online_serving/openai_compatible_server/`
				)
			),
			term(
				'ssh',
				'Secure Shell (SSH)',
				'An encrypted connection to a remote machine. Verify the host key against the rental details before connecting. A tunnel can forward a private model endpoint to your computer.',
				quickStart
			),
		],
	},
	{
		id: 'deployment',
		title: 'Launch files and tools',
		entries: [
			term(
				'cli',
				'Command-line interface (CLI)',
				'The commands and options a program accepts in a terminal. The same option name can have different defaults across engine versions.',
				reference('Recipe launch options', '/docs/settings')
			),
			term(
				'cloud-init',
				'cloud-init',
				'A tool that applies instructions when a machine first boots. Review the file before provisioning because it can install packages and execute commands automatically.',
				reference(
					'Introduction to cloud-init',
					'https://cloudinit.readthedocs.io/en/latest/explanation/introduction.html'
				)
			),
			term(
				'docker',
				'Docker container',
				'A running environment created from an image. The image can supply the engine and ROCm libraries, but the host still supplies the GPU driver and devices.',
				containers
			),
			term(
				'kfd',
				'Kernel Fusion Driver (KFD)',
				'The Linux driver interface used for AMD GPU computing. Container launches need access to /dev/kfd and the render devices for the selected GPUs.',
				containers
			),
			term(
				'digest',
				'Image digest',
				'A content identifier for a container image. Pinning the digest keeps a recipe on the same image even if its publisher reuses a tag like latest.',
				image
			),
			term(
				'sha256',
				'Secure Hash Algorithm 256 (SHA-256)',
				'A 256-bit fingerprint of a file. Matching a trusted checksum confirms you have the expected bytes. It does not establish that the code is safe to run.',
				reference('Checking recipe downloads', '/security#downloads')
			),
		],
	},
	{
		id: 'training-runs',
		title: 'Training runs',
		entries: [
			term(
				'training',
				'Training',
				'Updating model parameters to reduce prediction error on examples. Unlike inference, training needs memory for gradients and optimizer state in addition to weights.',
				reference('tinygrad training tutorial', `${tinygrad}/mnist/`)
			),
			term(
				'tinygrad',
				'tinygrad',
				'A neural network framework that turns tensor operations into executable kernels. Our training recipe pins the framework revision alongside the model and dataset.',
				reference('tinygrad Quickstart', `${tinygrad}/quickstart/`)
			),
			term(
				'anvil2',
				'ANVIL2',
				'The 11-layer modded-NanoGPT model in our tinygrad experiment. It starts with random weights and trains on FineWeb10B toward a fixed validation loss target.',
				experiment
			),
			term(
				'optimizer',
				'Optimizer',
				'The algorithm that uses gradients to update weights. Changing the optimizer, its learning rate or its saved state can change the final validation loss.',
				reference('tinygrad optimizers', `${tinygrad}/nn/`)
			),
			term(
				'step',
				'Training step',
				'One optimizer update. When batch sizes change during training, multiply the steps in each stage by that stage’s global token count to compare total work.',
				experiment
			),
			term(
				'microbatch',
				'Microbatch',
				'A portion of a training batch processed at a time. Accumulating gradients over more microbatches lets fewer GPUs train with the same number of tokens per update.',
				training
			),
			term(
				'seed',
				'Random seed',
				'The starting value for a pseudorandom sequence. Matching it helps reproduce initial weights or benchmark prompts, but does not guarantee identical results across devices or builds.',
				reference('tinygrad random initialization', `${tinygrad}/tensor/creation/`)
			),
			term(
				'validation-loss',
				'Validation loss',
				'Prediction error on held-out data. In our training runs this is the average negative log probability of the correct next token, in nats per token. Lower is better.',
				training
			),
			term(
				'canonical-loss',
				'Canonical loss',
				'The validation score after masking output positions outside the GPT-2 vocabulary. The ANVIL2 target applies to this score, not to the unmasked raw loss.',
				experiment
			),
			term(
				'training-time',
				'Training time',
				'The elapsed time for the measured training steps, excluding warm-up and validation. Training throughput divides the number of training tokens by this duration.',
				training
			),
			term(
				'wall-time',
				'Wall time',
				'Elapsed time on a clock, including waits. Trainer time includes warm-up and validation. Python wall time also includes startup and initialization, but not rental setup.',
				training
			),
		],
	},
];

const byId = new Map<string, GlossaryTerm>();
for (const section of glossarySections) {
	for (const { id, label, description } of section.entries) {
		byId.set(id, { label, description, href: `/docs/glossary#${id}` });
	}
}

export function glossaryTerm(id: string) {
	return byId.get(id);
}
