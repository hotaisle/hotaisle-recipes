import type { ServingBenchmark } from '@/lib/serving-recipes.ts';
import { formatThroughput } from '@/lib/serving-recipes.ts';

const LOCAL_TIME = new Intl.DateTimeFormat(undefined, { dateStyle: 'short', timeStyle: 'medium' });
export const BATCH_METHOD =
	'Batch size is the number of requests sent together. The engine can queue requests or combine them into different batches.';
export const ENERGY_METHOD =
	'Average watts and joules per output token cover all assigned GPUs, including idle draw, not the whole server. We interpolate GPU energy counters over the burst with the median output rate, including prompt processing. Timing is approximate. A dash means there was not enough coverage.';
export const BATCH_HEADER = 'Batch (requests)';
export const POWER_HEADER = 'Avg GPU W';
export const ENERGY_HEADER = 'J/output token';

export function requestContext(min: number, output: number, max = min) {
	const range = (extra: number) =>
		min === max ? String(min + extra) : `${min + extra}–${max + extra}`;
	return `${range(0)} input tokens + ${output} output tokens = ${range(output)} tokens per request`;
}

export function benchmarkContext(workload?: string) {
	switch (workload) {
		case 'random-512-in-128-out-v1':
			return requestContext(512, 128);
		case 'warm-38-40-in-128-out-v1':
			return requestContext(38, 128, 40);
		default:
			return '';
	}
}

export function batchLabel(count: number) {
	return `Batch of ${count} ${count === 1 ? 'request' : 'requests'}`;
}

// Public, read-only projection. Never send launch commands, host identifiers or logs.
export interface HistoryPercentiles {
	count: number;
	p50: number;
	p95: number;
	p99: number;
}

export interface StreamingPoint {
	concurrency: number;
	endToEndMs: HistoryPercentiles;
	firstTextMs: HistoryPercentiles | null;
	interChunkMs: HistoryPercentiles | null;
	interTokenMs: HistoryPercentiles | null;
	scheduler: {
		status: 'sampled' | 'partial' | 'unavailable' | 'no active requests observed';
		scrapes: number;
		schedulerSlots: number | null;
		running: HistoryPercentiles | null;
		peakRunning: number | null;
		queued: HistoryPercentiles | null;
		peakQueued: number | null;
		activeSharePct: HistoryPercentiles | null;
		batchSlotUtilizationPct: HistoryPercentiles | null;
	};
	tokenResolvedRequests: number;
	tpotMs: HistoryPercentiles | null;
	ttftMs: HistoryPercentiles | null;
}

export interface StreamingMeasurement {
	points: StreamingPoint[];
	schedulerPollMs: number;
	testedAt: string;
}

// Continuous arrivals, including fill and drain. Sampled power is not burst counter data.
interface SustainedPoint {
	approxGpuJPerOutput: number;
	duration: number;
	headCpuThreads: number;
	inputSha256: string;
	maxMs: number;
	meanGpuBusy: number;
	p50Ms: number;
	p95Ms: number;
	p99Ms: number;
	peakJunctionC: number;
	peakVramGiB: number;
	peerCpuThreads: number;
	railFaults: number;
	requests: number;
	sampledGpuW: number;
	sampledPreemptionsDelta: number | null;
	textChunkGapP50Ms: number | null;
	textChunkGapP95Ms: number | null;
	textChunkGapP99Ms: number | null;
	tpotP50Ms: number | null;
	tpotP95Ms: number | null;
	tpotP99Ms: number | null;
	ttftP50Ms: number | null;
	ttftP95Ms: number | null;
	ttftP99Ms: number | null;
}

export interface ValidationResult {
	endpoint?: string;
	facts: [label: string, value: string][];
	settings?: [label: string, value: string][];
	task: string;
}

interface SampleFile {
	bytes: number;
	path: string;
	sha256: string;
}

export interface ReplaySample {
	points: {
		at: string;
		concurrency: number;
		duration: number;
		endToEnd: number;
		firstToken: number;
		inputTokens: number;
		output: number;
		outputPerGpu: number;
		outputTokens: number;
		totalPerGpu: number;
	}[];
	task: 'agentic-coding' | 'fixed-seq-len';
}

export interface HistoryEvent {
	at: string;
	bareMetal?: boolean;
	blocker?: 'access' | 'missing' | 'multiNode' | 'unsupported';
	build?: string;
	checkpoint: string;
	// Local to one selection; distinguishes launches without publishing their contents.
	configuration?: number;
	configurationLabel?: string;
	context?: number;
	detail?: string;
	energy?: Record<number, { joulesPerToken: string; watts: string }>;
	engine: string;
	gpu?: string;
	indexPatch?: { component: string; project: string; pr: number };
	kind: 'catalog' | 'experiment' | 'historical';
	latestExperiment?: true;
	// Reviewed options from this measurement, never a reconstruction from the current recipe.
	launchSettings?: Record<string, string>;
	measuredAt?: string;
	metrics?: string[];
	// Estimated percent of dense GPU peak, by submitted concurrency.
	mfu?: Record<number, number>;
	mfuBasis?: {
		inputTokens: number;
		outputTokens: number;
		fp8FlopsPerRequest: number;
		bf16FlopsPerRequest: number;
	};
	mfuUnavailable?: string;
	modelScope?: true;
	precision?: string;
	previousWeights?: RevisionSource;
	rawSamples?: SampleFile;
	revision: string;
	sample?: ReplaySample;
	status:
		| 'current'
		| 'previous'
		| 'retired'
		| 'passed'
		| 'failed'
		| 'skipped'
		| 'unavailable'
		| 'untested';
	streaming?: StreamingMeasurement;
	studyRun?: { id: string; samples?: SampleFile };
	supplemental?: boolean;
	sustained?: {
		protocol: 'stream' | 'nonstream';
		// Non-streaming passes varied the number of requests per slot by load level.
		waves: number | null;
		seed: number;
		points: Record<number, SustainedPoint>;
	};
	throughput?: [concurrency: number, tokensPerSecond: string][];
	validation?: ValidationResult;
	workload?: string;
	// Opaque identity: distinct test inputs can share the same public workload label.
	workloadId?: string;
}

// A planned chat check isn't evidence that the server answered a request.
export function workloadDescription({ workload, validation, status }: HistoryEvent) {
	if (workload === validation?.task || (status === 'failed' && workload === 'Chat')) {
		return;
	}
	return workload;
}

export function validationTitle({ task }: ValidationResult) {
	return task === 'Chat' ? 'Chat API checks' : task;
}

// Imported llama.cpp runs include the file format; the launch command records just the quantization.
export function benchmarkPrecision({
	engine,
	precision,
}: Pick<HistoryEvent, 'engine' | 'precision'>) {
	return engine === 'llama.cpp' && precision?.startsWith('GGUF ')
		? precision.slice(5)
		: precision;
}

export type RevisionSource = Pick<HistoryEvent, 'checkpoint' | 'revision' | 'modelScope'>;

export interface ThroughputUpdate {
	at: string;
	bareMetal?: boolean;
	energy?: HistoryEvent['energy'];
	mfu?: HistoryEvent['mfu'];
	mfuUnavailable?: string;
	throughput: NonNullable<HistoryEvent['throughput']>;
}

export interface BenchmarkUpdates {
	retest: ThroughputUpdate;
	testedLauncher?: { command: string; path: string };
}

export function benchmarkRates(
	benchmark: ServingBenchmark,
	updates?: BenchmarkUpdates
): ThroughputUpdate['throughput'] {
	return (
		updates?.retest.throughput ??
		Object.entries(benchmark.outputTokensPerSecond).map(([count, rate]) => [
			Number(count),
			formatThroughput(rate),
		])
	);
}

const VLLM_NIGHTLY = /^(?<release>\d+\.\d+\.\d+)rc\d+\.dev\d+\+g[a-f\d]+(?:\.rocm\d+)?$/u;
const ZERO_PATCH = /\.0$/u;

// A matching stock nightly is evidence for the release series, not the pinned image.
export function testedNightly(current: HistoryEvent, events: HistoryEvent[]) {
	if (
		current.engine !== 'vLLM' ||
		current.measuredAt ||
		!current.build ||
		!current.revision ||
		!current.gpu
	) {
		return;
	}
	const runs = events.filter(
		(event) =>
			event.kind === 'experiment' &&
			event.status === 'passed' &&
			event.engine === current.engine &&
			event.checkpoint === current.checkpoint &&
			event.revision === current.revision &&
			event.throughput?.length &&
			event.build &&
			VLLM_NIGHTLY.exec(event.build)?.groups?.release === current.build
	);
	const run = runs.find((event) => event.gpu === current.gpu);
	if (!run) {
		return;
	}
	const devices = new Set<string>();
	for (const event of runs) {
		if (event.build === run.build && event.gpu) {
			devices.add(event.gpu);
		}
	}
	const hardware = new Intl.ListFormat('en-US').format([...devices].sort());
	const label = `vLLM ${current.build.replace(ZERO_PATCH, '')} nightly`;
	return {
		run,
		label,
		description: `We tested ${label} on ${hardware}. The upstream command uses the ${current.build} release image instead.`,
	};
}

export function testAttribution(events: HistoryEvent[]) {
	return events.some(
		({ measuredAt, status }) => measuredAt || status === 'passed' || status === 'failed'
	)
		? 'Our team ran these tests on Hot Aisle’s MI300X GPUs.'
		: '';
}

// Publication is metadata for a measured run, not its place in the timeline.
export function historyDate({ at, measuredAt }: HistoryEvent) {
	return measuredAt ?? at;
}

export function measurementDate(at: string) {
	return LOCAL_TIME.format(Date.parse(at));
}

export interface FitHistory {
	checkpoint: string;
	comparisons: (
		| string
		| { label: string; source: RevisionSource; gpu?: string; workload?: string }
	)[];
	configurations?: Record<number, string[]>;
	eligibility?: HistoryEvent[];
	events: HistoryEvent[];
	selection: string;
}
