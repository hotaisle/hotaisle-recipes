import { commandSettings } from '@/scripts/command-parameters.ts';

// Run history records more than engine arguments. Keep the build, hardware
// and request fields separate so readers won't paste them into a server CLI.
function entries(source: string, descriptions: Record<string, string>) {
	return Object.entries(descriptions).map(([name, description]) => ({
		name,
		description,
		source,
	}));
}

const atom =
	'https://github.com/ROCm/ATOM/blob/3bdd51ef95fac8cc5e50a3b165d343c45bfadaa9/atom/config.py';
const rccl = 'https://rocm.docs.amd.com/projects/rccl/en/latest/api-reference/env-variables.html';
const nccl = 'https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html';
const omni = 'https://docs.vllm.ai/projects/vllm-omni/en/latest/';
const ajax = 'https://huggingface.co/pewdsiepie/Ajax-9B';
const vllmPatch = 'https://github.com/vllm-project/vllm/pull/';
const aiterPatch = 'https://github.com/ROCm/aiter/pull/';

export const measuredSettings = [
	{
		name: 'ATOM',
		settings: [
			...entries(`${atom}#L2668-L2795`, {
				'--max-model-len':
					'Caps prompt and generated tokens together per request. Set it for the longest conversation you need, not the total batch.',
				'--max-num-batched-tokens':
					'Limits how many tokens ATOM schedules in one step across requests. A bigger budget can finish long prompts faster but delay replies already streaming.',
				'--max-num-seqs':
					'Caps sequences in a scheduling step. Higher limits let more requests share work but increase cache demand.',
				'--gpu-memory-utilization':
					'Fraction of GPU memory ATOM can budget for inference. Increasing it can fit more cached tokens but leaves less room for temporary allocations.',
				'--kv-cache-dtype':
					'Precision of cached keys and values. A narrower format can fit more context per GPU; check the attention backend and answer quality before changing it.',
				'--tensor-parallel-size':
					'Number of GPUs sharing each layer across the whole group. Splitting a layer over more GPUs reduces the weights per GPU but requires communication on every layer.',
				'--enable-chunked-prefill':
					'Splits long prompts across scheduling steps so shorter requests and replies can make progress between chunks.',
				'--enable-prefix-caching':
					'Reuses work on identical prompt prefixes. Repeated instructions benefit; unrelated prompts still have to run from the start.',
				'--state-checkpoint-interval-tokens':
					'Spacing between saved recurrent states. Short intervals give more places to resume a shared prompt at the cost of memory. Zero turns off checkpoints in this build.',
			}),
			...entries(`${atom}#L1235`, {
				'--tensor-parallel-size-local':
					'GPUs in the tensor-parallel group on each server. A size of 8 locally and 16 overall splits a layer across two eight-GPU machines.',
			}),
			...entries(`${atom}#L172`, {
				'--cudagraph-capture-sizes':
					'Batch sizes to record for GPU graph replay. More sizes can reduce padding at runtime but cost startup time and memory, including on ROCm.',
			}),
		],
	},
	{
		name: 'PyTorch',
		settings: [
			...commandSettings('PyTorch'),
			...entries('https://huggingface.co/pewdsiepie/Ajax-Router', {
				'Base model':
					'The original checkpoint and revision that the adapters modify. A different revision may accept the same shapes but produce different predictions.',
				Adapters:
					'Small sets of trained weight updates. The Ajax router selects tools; the think router separately decides whether to use reasoning.',
				'Updated projections':
					'Number of linear projections the adapter modifies. This counts affected matrices, not the rank of each update.',
				'Precision for merging':
					'Number formats used to add the adapter changes to the base weights and then store them. Merging in FP32 reduces rounding during addition at the cost of temporary memory.',
				'Tool choices':
					'Actions the router could select in the test. Choosing between six tools and two conversational actions is a different task from selecting among a full tool catalog.',
				'Reasoning threshold':
					'Score cutoff for routing a prompt to the reasoning path. Lowering it sends more prompts through that path and can increase response time.',
			}),
			...entries(
				'https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html',
				{
					Attention:
						'Implementation of scaled dot-product attention. PyTorch can choose a fused implementation when the inputs, device and data type support it.',
				}
			),
			...entries('https://huggingface.co/docs/transformers/index', {
				Transformers:
					'Version of the Hugging Face library used to load and run the model. Match this when comparing tokenization and model behavior.',
			}),
		],
	},
	{
		name: 'Runtime',
		settings: [
			...entries(
				'https://docs.docker.com/reference/cli/docker/image/pull/#pull-an-image-by-digest-immutable-identifier',
				{
					'Image digest':
						'Content identifier of the container image. A tag can move to a newer build; the same digest selects the same image contents.',
				}
			),
			...entries('https://github.com/linux-rdma/rdma-core', {
				'Network per server':
					'Number and rated bandwidth of network ports on each machine. This is hardware capacity, not measured inference traffic.',
				'rdma-core':
					'User-space drivers and libraries for RDMA. The container needs a provider that can use the network adapters exposed by the host.',
			}),
			...entries('https://docs.docker.com/engine/containers/resource_constraints/#cpu', {
				'CPU affinity':
					'Which host cores a worker may run on. Keeping workers close to the GPUs they drive can reduce cross-socket traffic, but too few cores can slow tokenization.',
			}),
			...entries('https://docs.pytorch.org/docs/stable/cpp_extension.html', {
				MAX_JOBS:
					'Maximum simultaneous build jobs for native extensions. More jobs can shorten startup during compilation but need more host RAM.',
			}),
			...entries('https://github.com/ROCm/aiter#installation', {
				GPU_ARCHS:
					'GPU architectures to compile kernels for. Targeting only the architecture on the machine shortens the build but makes the resulting binaries less portable.',
			}),
			...entries('https://github.com/ROCm/ATOM/pull/4902', {
				HSA_USERPTR_FOR_PAGED_MEM:
					'Controls how ROCm backs host memory. RDMA adapters may fail to register driver-owned memory; user-backed pages can instead incur migration stalls.',
			}),
			...entries(rccl, {
				NCCL_SOCKET_FAMILY:
					'Selects IPv4 or IPv6 for setup sockets. Use the address family reachable by all participating machines.',
				NCCL_IB_GID_INDEX:
					'Selects the RDMA port’s global identifier, including the address and RoCE mode. The correct index depends on the network configuration.',
				NCCL_RMA_DISABLE:
					'Turns off the network proxy for one-sided remote memory operations. This is separate from disabling the RDMA transport for collectives.',
				RCCL_FORCE_ENABLE_DMABUF:
					'Requests the DMA-BUF path for sharing GPU buffers with the network adapter. This is build-specific; confirm the selected path in RCCL logs.',
				RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING:
					'Build-specific control for making incoming direct GPU writes visible when PCIe relaxed ordering is off. Check the runtime and network driver before changing flush behavior.',
			}),
			...entries('https://github.com/ROCm/rocm-systems/issues/17323', {
				NCCL_GRAPH_MIXING_SUPPORT:
					'Controls coordination between captured and ordinary collective operations. On affected RCCL versions, overlapping both on one communicator can stall the job.',
			}),
			...entries(nccl, {
				NCCL_NET:
					'Chooses the network transport. IB uses the verbs interface, including for RoCE; Socket uses TCP. A forced transport must be available on every host.',
				NCCL_IB_DISABLE:
					'Disables InfiniBand and RoCE transport when set to 1. Allowing it with 0 does not prove the job used RDMA.',
				NCCL_CROSS_NIC:
					'Controls whether a ring or tree can use different network adapters on different hosts. Keeping the same rails can help on physically separate networks.',
				NCCL_IB_SL:
					'InfiniBand service level. The fabric maps it to a traffic class; match the switch policy rather than assuming a larger number is faster.',
				NCCL_IB_TC:
					'Traffic class for RDMA packets. Match the network’s quality-of-service and congestion settings on all machines.',
				NCCL_IB_TIMEOUT:
					'Exponent for the verbs acknowledgement timeout. Increasing it tolerates longer network delays but also takes longer to detect a fault.',
				NCCL_IB_QPS_PER_CONNECTION:
					'Queue pairs per connection. More pairs can spread traffic over more network paths, but splitting small messages can add latency.',
				NCCL_NET_GDR_LEVEL:
					'Maximum hardware distance at which the network adapter may directly access GPU memory. A wider allowance can route traffic across slower PCIe or CPU links.',
				NCCL_NET_GDR_READ:
					'Lets the network adapter read outgoing data directly from GPU memory instead of staging it through the CPU. The faster path depends on PCIe topology.',
				NCCL_DMABUF_ENABLE:
					'Allows DMA-BUF handles for registering GPU memory with the network adapter. Both the kernel and the device drivers need to support it.',
			}).map((setting) => {
				const anchor =
					setting.name === 'NCCL_NET_GDR_LEVEL'
						? 'nccl-net-gdr-level-formerly-nccl-ib-gdr-level'
						: setting.name.toLowerCase().replaceAll('_', '-');
				return { ...setting, source: `${nccl}#${anchor}` };
			}),
		],
	},
	{
		name: 'Measured builds',
		settings: [
			...entries('https://docs.vllm.ai/en/latest/cli/serve/', {
				Flags: 'Switches passed to the engine without a separate value. A missing switch leaves the choice to the engine’s defaults, which can change with the version.',
				Execution:
					'How the server ran this workload. Eager execution skips graph replay; text-only mode skips the multimodal encoder. Both choices affect memory use.',
				Launcher:
					'How the server was started. Match the launcher as well as the flags: wrapper scripts may configure the environment before starting the engine.',
			}),
			...entries('https://docs.vllm.ai/en/latest/getting_started/installation/gpu/', {
				Build: 'Software revision or package used in the run. Two builds can accept identical options yet use different kernels and memory layouts.',
				Patch: 'Source change applied on top of the base build. The original or control measurement omits the named change; compare runs at the same load.',
				'MI300X patches':
					'Changes applied specifically for the AMD MI300X. They can affect both correctness and speed and may not be needed in a newer release.',
			}),
			...entries('https://github.com/sgl-project/sglang/pulls', {
				'SGLang patch':
					'Local change to SGLang, such as a model loading fix or attention optimization. Use the linked change in the run, not just the base image, for reproduction.',
			}),
			...entries('https://github.com/vllm-project/vllm/pulls', {
				'vLLM patch':
					'Change to vLLM or its compiled extensions beyond the original image. An adapted patch can differ from the final upstream version.',
			}),
			...entries('https://github.com/ROCm/ATOM#serving', {
				'Local TP patch base':
					'ATOM revision used as the starting point for the local tensor-parallel change. The unmodified revision alone does not reproduce this build.',
			}),
			...entries(`${vllmPatch}76953`, {
				'Grouped top-k routing':
					'Chooses expert groups before selecting the experts for each token. The tested change optimizes that selection, not the number of experts in the model.',
			}),
			...entries(`${vllmPatch}70309`, {
				'Mixed-batch attention':
					'Tests separate attention launches for prompt chunks and decoding tokens. Each can use a better-suited kernel, at the cost of an extra launch.',
			}),
			...entries(`${vllmPatch}77715`, {
				'MoE projection':
					'Tests skipping padded zeros in expert matrix multiplications. Savings depend on how much padding the model needs at this parallelism.',
			}),
			...entries(`${vllmPatch}75273`, {
				'wvSplitK kernel':
					'Tests a different way to split small matrix products across the GPU. It targets specific layer shapes and very small token batches.',
			}),
			...entries(`${aiterPatch}10225`, {
				'AITER GEMM tuning':
					'Selects kernels for particular matrix sizes. This change targets repeatable output for selected FP8 shapes, so compare numerical behavior as well as speed.',
			}),
			...entries(`${aiterPatch}9687`, {
				'AITER unified attention':
					'Version of the kernel that handles prompt and decoding attention. Some changes reuse compiled code across batch sizes and mainly affect warmup.',
			}),
			...entries(`${aiterPatch}9383`, {
				'AITER fused MoE':
					'Tests how the fused expert kernel divides a multiplication into partial results. Avoiding the extra reduction can help for certain token counts and layer sizes.',
			}),
			...entries(ajax, {
				'Quantized kernel':
					'Implementation that multiplies quantized weights by activations. W4A16 means four-bit weights and sixteen-bit activations; the speedup depends on the GPU kernel.',
				Conversion:
					'How the weights were converted for this engine. Expanding a quantized checkpoint into BF16 takes more memory without restoring the discarded precision.',
				'Adapter conversion':
					'How the adapter was translated between formats. Check the target layers, rank and scaling before comparing results across engines.',
			}),
		],
	},
	{
		name: 'Generation checks',
		settings: [
			...entries('https://huggingface.co/docs/diffusers/api/pipelines/qwenimage', {
				Steps: 'Denoising iterations for one generated sample. Increasing steps costs more computation and may improve detail, though some models train for a fixed short schedule.',
				Guidance:
					'Strength of the prompt signal during generation. Higher values can improve prompt adherence but may reduce variety or introduce artifacts.',
				'True CFG':
					'Classifier-free guidance strength using a negative or unconditioned prediction. When active, that extra prediction can make each step more expensive.',
			}),
			...entries('https://huggingface.co/docs/diffusers/using-diffusers/reusing_seeds', {
				Seed: 'Starting value for random sampling. Fixing it makes two settings easier to compare but does not guarantee identical output on different builds or hardware.',
			}),
			...entries(
				'https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete',
				{
					'Flow shift':
						'Changes where the denoising steps fall along the noise schedule. The same number of steps can produce a different result at a different shift.',
					'Audio flow shift':
						'Noise schedule shift specifically for the audio stream. Keep it separate from the video schedule when comparing synchronized output.',
				}
			),
			...entries(omni, {
				'Minimum area':
					'Lower bound for image area when choosing a resolution. A larger image generally costs more computation and GPU memory.',
				'Requested seconds':
					'Target duration of generated media, not how long the server took. Compare actual output duration when measuring generation speed.',
			}),
			...entries('https://github.com/QwenLM/Qwen3-TTS#usage', {
				Language:
					'Language requested from the speech model. Tokenization and pronunciation vary by language, so use the same text for a timing comparison.',
				'Voice mode':
					'Speech model variant. Base can use reference audio for voice cloning; CustomVoice uses a supported speaker and optional style instructions.',
			}),
			...entries('https://rocm.docs.amd.com/projects/amdsmi/en/latest/', {
				'GPU memory samples':
					'Number of memory readings collected during the check. A sampled maximum can miss brief peaks between readings.',
				'Sample interval':
					'Time between memory readings. A shorter interval catches more short-lived peaks but adds monitoring overhead.',
			}),
		],
	},
];
