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
const SWEEP_ID = createHash('sha256').update(JSON.stringify(SWEEP)).digest('hex').slice(0, 16);
const SWEEP_CONTEXT = `Completion · ${benchmarkContext(SWEEP)} · median of 3 batches`;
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

function validExperiment(run: HistoryEvent) {
	if (run.kind !== 'experiment' || run.status === 'current') {
		return false;
	}
	const standard = run.workloadId === SWEEP_ID || run.workloadId === SWEEP;
	return run.status !== 'passed' || !standard || completeSweep(run);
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
	history.events.sort((a, b) => Date.parse(historyDate(b)) - Date.parse(historyDate(a)));
	return { history, original };
}
