import study from '@/data/recipes/qwen38-study.json';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import type { HistoryEvent, StreamingMeasurement, ValidationResult } from '@/lib/fit-history.ts';
import { formatThroughput } from '@/lib/serving-recipes.ts';
import { SWEEP_CONTEXT, SWEEP_ID, sustainedWorkload } from './recipe_measurements.ts';

type Attempt = (typeof study.runs)[number];
type Burst = NonNullable<Attempt['burst']>;
type Point = Attempt['sustained'][number];
type Measurement = Pick<
	HistoryEvent,
	'at' | 'workload' | 'workloadId' | 'throughput' | 'energy' | 'streaming' | 'sustained'
>;

// ATOM has hardware evidence but no reviewed launcher. Keep it out of the launch directory.
export const atomResults: ModelChoice = {
	checkpoint: study.model,
	id: 'atom-qwen3-8-2-4t-a95b-fp8',
	label: study.model.split('/')[1],
	detail: 'ATOM',
	resultsOnly: 'ATOM',
	bareMetalNodes: study.hardware.servers,
	value: '/recipe-history/qwen38-mi300x.json',
};

const joules = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 });
const selections = new Map([
	['SGLang', 'sglang-qwen3-8-2-4t-a95b-fp8'],
	['vLLM', 'vllm-qwen-qwen3.8-2.4t-a95b-fp8'],
	['ATOM', atomResults.id],
]);

function build({ engine, id }: Attempt) {
	switch (engine) {
		case 'SGLang':
			return study.software.SGLang;
		case 'ATOM':
			return id === 'at1' ? 'unpatched' : 'with local TP validation patch';
		case 'vLLM':
			return id === 'vl11' || id === 'vl14' ? '0.36.0 (patched)' : study.software.vLLM;
		default:
			throw new Error(`Missing build for ${id}`);
	}
}

function settingsFor({ settings, id, engine }: Attempt) {
	const { image, features, tune, ...options } = settings;
	const fields: Record<string, string> = {
		'Image digest': `sha256:${image}`,
		'Network per server': '8 × 400 Gb/s RoCE',
	};
	if (id === 'sg1' || id === 'sg2') {
		fields['AITER kernels'] =
			id === 'sg1' ? 'Prebuilt' : 'Rebuilt for the installed PyTorch on gfx942';
	}
	if (engine === 'ATOM' && id !== 'at1') {
		fields['Local TP patch base'] = study.patches['atom-tp-local.patch'];
	}
	if (id === 'vl11' || id === 'vl14') {
		fields['rdma-core'] = study.rdmaCore;
		fields['CPU affinity'] = 'NUMA-local workers';
		fields['AITER kernels'] =
			`0.1.31.post1 with CK and FlyDSL ${study.flydsl}, AITER PR #9366 (${study.aiterFlydslSource})`;
	}
	for (const [key, value] of Object.entries(options)) {
		fields[`--${key}`] = Array.isArray(value) ? value.join(', ') : String(value);
	}
	fields.Flags = features.join(' ');
	for (const variable of tune) {
		const separator = variable.indexOf('=');
		fields[variable.slice(0, separator)] = variable.slice(separator + 1);
	}
	return fields;
}

function checks({ chat, cache, retrieval }: Attempt): ValidationResult | undefined {
	const facts: ValidationResult['facts'] = [];
	if (chat) {
		facts.push(['Chat', `${chat.correct}/${chat.requests}`]);
	}
	for (const { correct, checks: count } of cache) {
		facts.push(['Shared prefix', `${correct}/${count}`]);
	}
	if (retrieval) {
		facts.push([
			'Retrieval',
			`${retrieval.correct}/${retrieval.requests} through ${retrieval.maxPromptTokens.toLocaleString('en-US')} prompt tokens`,
		]);
	}
	return facts.length ? { task: 'Functional checks', facts } : undefined;
}

function burstMeasurement({ points, streaming, testedAt }: Burst): Measurement {
	const latency: StreamingMeasurement = {
		testedAt: streaming.testedAt,
		schedulerPollMs: streaming.schedulerPollMs,
		points: streaming.points.map(({ scheduler, ...point }) => {
			const { status } = scheduler;
			if (status !== 'sampled') {
				throw new Error(`Review scheduler coverage at ${testedAt}`);
			}
			return { ...point, scheduler: { ...scheduler, status } };
		}),
	};
	return {
		at: testedAt,
		workload: SWEEP_CONTEXT,
		workloadId: SWEEP_ID,
		throughput: points.map(({ concurrency, medianTps }) => [
			concurrency,
			formatThroughput(medianTps),
		]),
		energy: Object.fromEntries(
			points.map(({ concurrency, watts, joulesPerToken }) => [
				concurrency,
				{
					watts: Math.round(watts).toLocaleString('en-US'),
					joulesPerToken: joules.format(joulesPerToken),
				},
			])
		),
		streaming: latency,
	} satisfies Partial<HistoryEvent>;
}

// A seed can recur at the same concurrency with different prompts (vl4mix). Never
// overwrite the first observation or merge a repeat into the preceding sweep.
function* passes(points: Point[]) {
	let pass: Point[] = [];
	for (const point of points) {
		const previous = pass.at(-1);
		if (
			previous &&
			(point.protocol !== previous.protocol ||
				point.seed !== previous.seed ||
				point.concurrency <= previous.concurrency)
		) {
			yield pass;
			pass = [];
		}
		pass.push(point);
	}
	if (pass.length) {
		yield pass;
	}
}

function sustainedMeasurement(pass: Point[]) {
	const { protocol, seed, requests, concurrency } = pass[0];
	if (protocol !== 'stream' && protocol !== 'nonstream') {
		throw new Error(`Unknown study protocol: ${protocol}`);
	}
	const sustained: NonNullable<HistoryEvent['sustained']> = {
		protocol,
		seed,
		waves: protocol === 'stream' ? requests / concurrency : null,
		points: Object.fromEntries(pass.map((point) => [point.concurrency, point])),
	};
	const finish = pass.at(-1)?.finishUtc;
	if (!finish) {
		throw new Error(`Missing finish time for sustained pass with seed ${seed}`);
	}
	return {
		at: new Date(Math.floor(finish) * 1000).toISOString().replace('.000Z', 'Z'),
		...sustainedWorkload(sustained),
		throughput: pass.map((point) => [point.concurrency, formatThroughput(point.overallTps)]),
		sustained,
	} satisfies Partial<HistoryEvent>;
}

function* measurements(run: Attempt): Generator<Measurement> {
	if (run.failure) {
		yield { at: run.start };
	}
	if (run.burst) {
		yield burstMeasurement(run.burst);
	}
	for (const pass of passes(run.sustained)) {
		yield sustainedMeasurement(pass);
	}
}

function passNotes(event: Measurement) {
	if (event.streaming) {
		return 'One warm-up per batch size, then three synchronized bursts (seed 47). Streaming latency comes from a separate pass (seed 48).';
	}
	if (event.sustained) {
		const points = Object.values(event.sustained.points);
		const requests = points.reduce((total, point) => total + point.requests, 0);
		const clean = points.every(
			(point) => point.railFaults === 0 && point.sampledPreemptionsDelta === 0
		);
		return `${requests.toLocaleString('en-US')} requests including ramp-up, prefill and drain.${clean ? ' No network rail faults or scheduler preemptions were observed.' : ''}`;
	}
}

function experimentInfo(run: Attempt) {
	const { id, engine, settings, samples } = run;
	const metrics = run.cache.map(
		({ cold, warm }) =>
			`Separate shared-prefix test: median time to first text was ${cold.p50FirstMs.toFixed(2)} ms cold (${cold.requests} requests) and ${warm.p50FirstMs.toFixed(2)} ms warm (${warm.requests} requests, median ${warm.p50Cached.toLocaleString('en-US')} cached tokens).`
	);
	return {
		kind: 'experiment',
		studyRun: { id, samples: samples ?? undefined },
		engine,
		build: build(run),
		checkpoint: study.model,
		revision: study.revision,
		gpu: '16 × MI300X',
		bareMetal: true,
		precision: 'FP8',
		context: Number(
			'context-length' in settings ? settings['context-length'] : settings['max-model-len']
		),
		configurationLabel: id,
		launchSettings: settingsFor(run),
		validation: checks(run),
		metrics: metrics.length ? metrics : undefined,
	} satisfies Omit<HistoryEvent, 'at' | 'status'>;
}

function originalConfig(id: string, measurement: Measurement): number | undefined {
	if (id === 'vl11') {
		return measurement.streaming ? 1 : 2;
	}
	if (id === 'vl14') {
		return 3;
	}
}

// Configs 1–3 and their timestamps are part of existing vLLM permalinks. Assign
// the remaining configurations in append-only study order, separately per engine.
export function qwenExperiments() {
	const experiments = new Map<string, HistoryEvent[]>();
	let nextVllm = 4;
	for (const run of study.runs) {
		const { id, engine, failure, excluded, change, repeatNote } = run;
		const selection = selections.get(engine);
		if (!(selection && (failure || run.burst || run.sustained.length))) {
			throw new Error(`Review two-server result: ${id}`);
		}
		const events = experiments.get(selection) ?? [];
		experiments.set(selection, events);
		const info = experimentInfo(run);
		for (const measurement of measurements(run)) {
			let configuration = originalConfig(id, measurement);
			if (!configuration && engine === 'vLLM') {
				configuration = nextVllm;
				nextVllm += 1;
			}
			events.push({
				...info,
				status: measurement.throughput ? 'passed' : 'failed',
				configuration: configuration ?? events.length + 1,
				detail: [change, failure, excluded, repeatNote, run.mode, passNotes(measurement)]
					.filter(Boolean)
					.join(' '),
				...measurement,
			});
		}
	}
	return experiments;
}
