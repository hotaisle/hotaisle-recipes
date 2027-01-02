import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import {
	benchmarkContext,
	benchmarkPrecision,
	benchmarkRates,
	historyDate,
} from '@/lib/fit-history.ts';
import type { ServingBenchmark, ServingRecipe } from '@/lib/serving-recipes.ts';
import { formatThroughput } from '@/lib/serving-recipes.ts';
import { pinnedRevision } from '@/worker/recipe-commands.ts';
import type { TestRun } from '@/worker/recipe-tests.ts';
import { latestRecipeTest } from '@/worker/recipe-tests.ts';

function checkConfiguration(history: FitHistory, run: HistoryEvent) {
	const { configuration } = run;
	if (
		run.checkpoint !== history.checkpoint ||
		configuration === undefined ||
		!Number.isSafeInteger(configuration) ||
		configuration < 1 ||
		history.configurations?.[configuration] ||
		history.events.some((event) => event.configuration === configuration)
	) {
		throw new Error(`Review configuration ${configuration} for ${history.selection}`);
	}
	return configuration;
}

const SWEEP = 'random-512-in-128-out-v1';
export const SWEEP_ID = createHash('sha256')
	.update(JSON.stringify(SWEEP))
	.digest('hex')
	.slice(0, 16);
export const SWEEP_CONTEXT = `Completion · ${benchmarkContext(SWEEP)} · median of 3 batches`;
const BATCHES = [1, 16, 64];

function completeSweep(run: HistoryEvent) {
	return (
		typeof run.bareMetal === 'boolean' &&
		run.workload === SWEEP_CONTEXT &&
		run.throughput?.length === BATCHES.length &&
		run.throughput.every(([batch, text], index) => {
			const rate = Number(text.replaceAll(',', ''));
			return (
				batch === BATCHES[index] &&
				rate > 0 &&
				Number.isFinite(rate) &&
				formatThroughput(rate) === text
			);
		})
	);
}

export function matchesSweep(run: HistoryEvent, benchmark: ServingBenchmark) {
	return (
		completeSweep(run) &&
		run.bareMetal === benchmark.bareMetal &&
		Object.values(benchmark.outputTokensPerSecond).every(
			(rate) => Number.isFinite(rate) && rate > 0
		) &&
		isDeepStrictEqual(run.throughput, benchmarkRates(benchmark))
	);
}

function matchesBenchmark(recipe: ServingRecipe, run: HistoryEvent, tests: readonly TestRun[]) {
	const revision = pinnedRevision(recipe.checkpoint);
	const test = tests.find(
		(entry) =>
			entry.source === recipe.source &&
			entry.testedAt === run.measuredAt &&
			entry.command &&
			latestRecipeTest([entry], recipe, revision)
	);
	return (
		test?.benchmark &&
		test.workload === SWEEP &&
		run.workloadId === SWEEP_ID &&
		run.kind === 'catalog' &&
		run.status === 'current' &&
		run.revision === revision &&
		run.build === test.testedVersion &&
		run.engine === test.engine &&
		run.gpu === `${test.gpus} × MI300X` &&
		(test.precision === undefined || benchmarkPrecision(run) === benchmarkPrecision(test)) &&
		matchesSweep(run, test.benchmark)
	);
}

export function sustainedWorkload({
	protocol,
	waves,
	seed,
	points,
}: NonNullable<HistoryEvent['sustained']>) {
	if (protocol === 'nonstream') {
		// Same seed does not imply the same prompts when the order of load levels changes.
		const inputs = Object.values(points).map((point) => point.inputSha256);
		const digest = createHash('sha256')
			.update(JSON.stringify(inputs))
			.digest('hex')
			.slice(0, 16);
		return {
			workloadId: `nonstream-512-in-128-out-seed${seed}-${digest}`,
			workload: `Non-streaming · 512 random input tokens + 128 output tokens · seed ${seed}`,
		};
	}
	return {
		workloadId: `stream-512-in-128-out-${waves}x-seed${seed}-v1`,
		workload: `Streaming · 512 random input tokens + 128 output tokens · ${waves} requests per slot · seed ${seed}`,
	};
}

export function streamDimensions({
	sustained,
	workloadId,
	workload,
}: HistoryEvent): readonly [512, 128] | undefined {
	if (sustained) {
		const expected = sustainedWorkload(sustained);
		if (workloadId === expected.workloadId && workload === expected.workload) {
			return [512, 128] as const;
		}
	}
}

function completeStream(run: HistoryEvent) {
	const { sustained, throughput, energy } = run;
	const shape = streamDimensions(run);
	if (!(shape && sustained && throughput?.length) || energy) {
		return false;
	}
	const { points, waves, protocol } = sustained;
	let previous = 0;
	return (
		(protocol === 'stream'
			? waves !== null && Number.isSafeInteger(waves) && waves > 0
			: waves === null) &&
		Object.keys(points).length === throughput.length &&
		throughput.every(([count, rate]) => {
			const point = points[count];
			if (!(point && Number.isSafeInteger(count)) || count <= previous) {
				return false;
			}
			previous = count;
			return (
				point.requests > 0 &&
				Number.isSafeInteger(point.requests / count) &&
				(waves === null
					? point.ttftP95Ms === null
					: point.requests === count * waves && point.ttftP95Ms !== null) &&
				point.duration > 0 &&
				formatThroughput((point.requests * shape[1]) / point.duration) === rate
			);
		})
	);
}

function validExperiment(run: HistoryEvent) {
	if (run.kind !== 'experiment' || run.status === 'current') {
		return false;
	}
	if (run.status !== 'passed') {
		return true;
	}
	if (
		run.sustained ||
		run.workloadId?.startsWith('stream-512-in-128-out-') ||
		run.workloadId?.startsWith('nonstream-512-in-128-out-')
	) {
		return completeStream(run);
	}
	const standard = run.workloadId === SWEEP_ID || run.workloadId === SWEEP;
	return !standard || completeSweep(run);
}

// The streaming protocol permits partial sweeps. Only shared load levels must agree.
// Keep the published workload IDs (also used in run links) stable.
function validateStreamPrompts(history: FitHistory) {
	const prompts = new Map<string, string>();
	for (const { workloadId, sustained } of history.events) {
		if (sustained?.protocol !== 'stream') {
			continue;
		}
		for (const [count, { inputSha256 }] of Object.entries(sustained.points)) {
			const key = `${workloadId}:${count}`;
			const previous = prompts.get(key);
			if (!inputSha256 || (previous && previous !== inputSha256)) {
				throw new Error(`Review streaming prompts for ${history.selection} at ${key}`);
			}
			prompts.set(key, inputSha256);
		}
	}
}

interface LocalMeasurements {
	choice: Pick<ModelChoice, 'id' | 'checkpoint'>;
	experiments?: HistoryEvent[];
	imported?: FitHistory;
	recipe?: ServingRecipe;
	retests?: HistoryEvent[];
	tests: readonly TestRun[];
}

export function mergeMeasurements({
	choice,
	imported,
	recipe,
	retests = [],
	experiments = [],
	tests,
}: LocalMeasurements) {
	const { id: selection, checkpoint } = choice;
	const history: FitHistory = imported ?? { selection, checkpoint, events: [], comparisons: [] };
	let current = history.events.find((event) => event.status === 'current');
	let original: { configuration: number; event: HistoryEvent } | undefined;
	for (const run of retests) {
		const configuration = checkConfiguration(history, run);
		if (
			!recipe ||
			recipe.checkpoint !== checkpoint ||
			!run.measuredAt ||
			!Number.isFinite(Date.parse(run.measuredAt)) ||
			!Number.isFinite(Date.parse(run.at)) ||
			(current &&
				(run.at !== current.at ||
					run.revision !== current.revision ||
					run.engine !== current.engine ||
					run.gpu !== current.gpu)) ||
			(current?.measuredAt && Date.parse(run.measuredAt) <= Date.parse(current.measuredAt)) ||
			!matchesBenchmark(recipe, run, tests)
		) {
			throw new Error(`Review retest for ${selection} at ${run.measuredAt}`);
		}
		if (current?.measuredAt) {
			current.status = 'previous';
		} else if (current) {
			// The first measurement inherits the publication's original permalink, even after another retest.
			original = { configuration, event: current };
			history.events.splice(history.events.indexOf(current), 1);
		}
		current = run;
		history.events.push(run);
	}
	if (retests.length && current?.measuredAt !== recipe?.testedAt) {
		throw new Error(`Missing latest measurement for ${selection}`);
	}
	for (const run of experiments) {
		checkConfiguration(history, run);
		if (!validExperiment(run)) {
			throw new Error(`Review experiment ${selection} at ${run.at}`);
		}
		history.events.push(run);
	}
	validateStreamPrompts(history);
	history.events.sort((a, b) => Date.parse(historyDate(b)) - Date.parse(historyDate(a)));
	return { history, original };
}
