import data from '@/data/recipes/model-work.json';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { requestContext } from '@/lib/fit-history.ts';
import { mi300xCount } from '@/lib/output-cost.ts';
import { modelWork } from './model_work.ts';
import { streamDimensions } from './recipe_measurements.ts';

// Dense matrix peaks, not the 2:4 sparsity figures. See the MI300X data sheet linked in the guide.
const FP8_PEAK = 2614.9e12;
const BF16_PEAK = 1307.4e12;
const RATE = /^(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$/u;
const BURSTS: Record<string, [input: number, output: number, trials: number]> = {
	'random-512-in-128-out-v1': [512, 128, 3],
	b204e653db0c19a4: [512, 128, 3],
	'4153d6ed732bca1f': [1024, 64, 5],
	'38488e8bbb037413': [512, 64, 5],
	'61c3bd800127b376': [512, 64, 5],
};

// Match protocol identities, not just similar-looking labels. A cached prefix or a
// variable number of generated tokens would change the work behind the same rate.
function dimensions(run: HistoryEvent) {
	const { workload, workloadId, sustained } = run;
	if (sustained) {
		return streamDimensions(run);
	}
	if (workloadId && Object.hasOwn(BURSTS, workloadId)) {
		const burst = BURSTS[workloadId];
		const [input, output, trials] = burst;
		if (
			workload ===
			`Completion · ${requestContext(input, output)} · median of ${trials} batches`
		) {
			return burst;
		}
	}
}

const unavailable = new Map<string, string>();
for (const [reason, pins] of Object.entries(data.unavailable)) {
	for (const pin of pins) {
		unavailable.set(pin, reason);
	}
}

export function missingMfuReason(event: HistoryEvent) {
	if (event.sample) {
		return 'The replay records token totals, not the lengths of individual requests';
	}
	if (event.workloadId === '20b337228a0c28a6') {
		return 'These warm prompts vary in length and cache reuse was not measured';
	}
	if (!dimensions(event)) {
		return 'This workload has no verified count of uncached input and generated tokens';
	}
	return (
		unavailable.get(`${event.checkpoint}@${event.revision}`) ??
		'No verified work estimate matches this revision, precision and measurement'
	);
}

export function estimateMfu(event: HistoryEvent) {
	if (event.status !== 'passed' && event.status !== 'current' && event.status !== 'previous') {
		return;
	}
	const { checkpoint, revision, gpu, throughput, precision } = event;
	const shape = dimensions(event);
	const gpus = gpu && mi300xCount(gpu);
	if (!(shape && gpus && gpus > 0 && throughput?.length)) {
		return;
	}
	const [input, output] = shape;
	const work = modelWork(checkpoint, revision, input, output);
	if (!work || (precision === 'BF16' && work.fp8) || (precision === 'FP8' && !work.fp8)) {
		return;
	}
	// Aggregate output tokens/s already includes concurrency, prefill and wall-clock stalls.
	const peakSeconds = work.fp8 / FP8_PEAK + work.bf16 / BF16_PEAK;
	const perToken = (100 * peakSeconds) / (output * gpus);
	let estimates: HistoryEvent['mfu'];
	for (const [count, text] of throughput) {
		if (!(count > 0 && Number.isSafeInteger(count) && RATE.test(text))) {
			continue;
		}
		const percent = Number(text.replaceAll(',', '')) * perToken;
		if (percent > 0 && percent <= 100) {
			estimates ??= {};
			estimates[count] = percent;
		}
	}
	if (estimates) {
		return {
			mfu: estimates,
			mfuBasis: {
				inputTokens: input,
				outputTokens: output,
				fp8FlopsPerRequest: work.fp8,
				bf16FlopsPerRequest: work.bf16,
			},
		};
	}
}
