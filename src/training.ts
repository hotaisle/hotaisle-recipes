import { readFileSync } from 'node:fs';
import history from '@/data/training/tinygrad.json';
import replication from '@/data/training/tinygrad-replication.json';
import type { ChartView, Reading } from '@/lib/fit-chart-data.ts';
import { MI300X_BARE_METAL_CENTS, MI300X_MINIMUM_MINUTES, MI300X_VM_CENTS } from '@/lib/pricing.ts';
import { snapshot, upstreamFeed, upstreamSource } from '@/lib/tinygrad-results.ts';
import { sha256 } from '@/manifest.ts';
import { origin } from '@/site.ts';

export const trainingPage = {
	path: '/training',
	title: 'Training recipes',
	description: 'Compare training times, validation loss and rental costs on AMD MI300X GPUs.',
};
const tinygradPath = `${trainingPage.path}/tinygrad`;
export const { parameters } = history.workloads[0];
const [, run] = history.runs;
const recordedRevision = history.revisions.find((item) => item.id === run.revisionId);
if (!recordedRevision) {
	throw new Error(`Missing tinygrad revision ${run.revisionId}`);
}
export const revision = recordedRevision;
const runs = [...history.runs, ...replication.runs];
export const attempts = runs.toReversed();
export const [originalRunner, diagnosticPatch, rocm721Patch, experiment] = replication.artifacts;
export const replicationNotes = replication.notes;
function readMetric(attempt: (typeof runs)[number]) {
	return (key: string) => {
		const entry = attempt.metrics.find(({ name }) => name === key);
		if (!entry) {
			throw new Error(`Missing ${key} for ${attempt.id}`);
		}
		return entry.value;
	};
}
const commits = [...new Set(replication.runs.map(({ reference }) => reference.head))].reverse();
export const replications = commits.map((commit) => {
	const trials = replication.runs.filter(({ reference }) => reference.head === commit);
	const seeds = [...new Set(trials.map(({ seed }) => seed))];
	const scores = seeds.flatMap((seed) => {
		const matches = trials.filter((trial) => trial.seed === seed);
		const { reported } = matches[0].reference;
		return [
			...matches.toReversed().map((attempt) => {
				const metric = readMetric(attempt);
				return {
					hardware: attempt.variant,
					seed,
					training: metric('trainTime'),
					command: metric('cliWallTime'),
					raw: metric('rawValidationLoss'),
					canonical: metric('canonicalValidationLoss'),
					samples: attempt.evidence.gpuSamples,
				};
			}),
			{
				hardware: 'geohot',
				seed,
				training: reported.trainTime,
				command: reported.cliWallTime,
				raw: reported.rawValidationLoss,
				canonical: reported.canonicalValidationLoss,
				samples: null,
			},
		];
	});
	return { commit, scores, seeds };
});
export const trainingTokens = parameters.stages.reduce(
	(sum, stage) => sum + stage.steps * stage.batchTokens,
	0
);
const dollars = (cents: number) => `$${(cents / 100).toFixed(2)}`;
export const whole = (value: number) => Math.round(value).toLocaleString('en-US');
const minutesPerHour = 60;
const secondsPerHour = 3600;
const measurements = history.runs.slice(1); // The initial vLLM image predates the slim Python runner.

function measured(gpus: keyof typeof MI300X_MINIMUM_MINUTES, label: string, bareMetal = false) {
	const minimumMinutes = MI300X_MINIMUM_MINUTES[bareMetal ? 8 : gpus];
	const attempt = measurements.find(
		({ status, system, workloadId }) =>
			status === 'passed' &&
			workloadId === run.workloadId &&
			system.bareMetal === bareMetal &&
			system.accelerator.count === gpus
	);
	if (!attempt) {
		throw new Error(`No passing ANVIL2 measurement for ${label}`);
	}
	const metric = readMetric(attempt);
	const training = metric('trainTime');
	const command = metric('cliWallTime');
	// The subset experiment still occupies the entire bare-metal allocation.
	const hourly = bareMetal
		? run.system.accelerator.count * MI300X_BARE_METAL_CENTS
		: gpus * MI300X_VM_CENTS;
	const subset = bareMetal ? `${gpus}-of-8` : String(gpus);
	const size = gpus === 8 ? undefined : subset;
	return {
		label,
		gpus,
		bareMetal,
		allocated: bareMetal ? 8 : gpus,
		size,
		path: size ? `${tinygradPath}/${size}` : tinygradPath,
		training,
		command,
		testedAt: attempt.testedAt,
		trainer: metric('trainerWallTime'),
		raw: metric('rawValidationLoss'),
		canonical: metric('canonicalValidationLoss'),
		throughput: whole(trainingTokens / training),
		hourly: dollars(hourly),
		commandCost: dollars((hourly * command) / secondsPerHour),
		minimum: dollars((hourly * minimumMinutes) / minutesPerHour),
		minimumMinutes,
		duration:
			minimumMinutes < minutesPerHour
				? `${minimumMinutes} min`
				: `${minimumMinutes / minutesPerHour} hr`,
	};
}

export const one = measured(1, '1× VM');
export const two = measured(2, '2× VM');
const four = measured(4, '4× VM');
export const eight = measured(8, '8× server', true);
export const rows = [one, two, four, measured(4, '4 of 8', true), eight];
type Result = typeof one;
const numeric = (value: number, digits: number, suffix = '') => ({
	value,
	text: `${value.toFixed(digits)}${suffix}`,
});
const price = (text: string) => ({ value: Number(text.slice(1)), text });
const view = (
	label: string,
	series: string[],
	values: (row: Result) => Reading[],
	note: (row: Result) => string
): ChartView => ({
	label,
	axis: 'MI300X allocation',
	series,
	columns: rows.map((row) => ({
		x: row.label,
		title: row.label,
		values: values(row),
		note: note(row),
	})),
});
const elapsed = (row: Result) =>
	`${row.training.toFixed(2)} s training · ${(one.training / row.training).toFixed(2)}× versus one GPU`;
export const performanceCharts = [
	view(
		'Training tokens/s',
		['Tokens/s'],
		(row) => [{ value: trainingTokens / row.training, text: row.throughput }],
		elapsed
	),
	view(
		'Elapsed time (s)',
		['Training', 'Trainer', 'Python'],
		(row) => [row.training, row.trainer, row.command].map((time) => numeric(time, 2, ' s')),
		(row) => `${row.throughput} tokens/s`
	),
	view(
		'Training speedup',
		['Versus one GPU'],
		(row) => [numeric(one.training / row.training, 2, '×')],
		(row) => `${row.training.toFixed(2)} s training · ${row.throughput} tokens/s`
	),
];
const costNote = (row: Result) => `${row.hourly}/hour · ${row.minimum} minimum (${row.duration})`;
export const costCharts = [
	view('Python command (USD)', ['Command'], (row) => [price(row.commandCost)], costNote),
	view(
		'Minimum charge (USD)',
		['Minimum'],
		(row) => [price(row.minimum)],
		(row) => `${row.duration} at ${row.hourly}/hour · ${row.commandCost} command`
	),
	view(
		'Hourly rate (USD)',
		['Per hour'],
		(row) => [price(row.hourly)],
		(row) => `${row.minimum} minimum (${row.duration}) · ${row.commandCost} command`
	),
];
export const runner = `/assets/tinygrad/anvil2-${revision.engine.commit.slice(0, 8)}.sh`;
export const historyPath = '/recipe-history/tinygrad.json';
export const historyBody = `${JSON.stringify(
	{
		...history,
		workloads: [...history.workloads, ...replication.workloads],
		revisions: [...history.revisions, ...replication.revisions],
		runs,
		replicationNotes,
		upstream: { ...snapshot, source: upstreamSource, feed: upstreamFeed },
	},
	null,
	2
)}\n`;
export const digest = sha256(readFileSync(`public${runner}`, 'utf8'));
export const download = `curl -qfsS --proto '=https' --max-time 60 -o train.sh '${origin}${runner}'`;
export const verify = `printf '%s  train.sh\\n' '${digest}' | sha256sum -c -`;
export const manifestPath = '/manifest/tinygrad.json';
const artifacts = [
	{ label: 'Training script', path: runner, sha256: digest },
	{ label: 'Run history', path: historyPath, sha256: sha256(historyBody) },
	...replication.artifacts,
];
export const training = rows.map((row) => ({
	url: origin + row.path,
	engine: 'tinygrad',
	model: 'modded-NanoGPT / ANVIL2',
	gpus: row.gpus,
	billedGPUs: row.allocated,
	bareMetal: row.bareMetal,
	command: `bash train.sh ${row.gpus}`,
	commandSha256: sha256(`bash train.sh ${row.gpus}`),
}));
export const manifestBody = `${JSON.stringify(
	{
		configurations: training,
		experiment: {
			source: upstreamSource,
			commit: replications[0].commit,
			runner: experiment,
			earlier: {
				commit: replications[1].commit,
				runner: originalRunner,
				rocm721Patch,
				diagnosticPatch,
			},
			gpus: 8,
			commands: replications[0].seeds.map((seed) => `bash experiment.sh ${seed}`),
			upstreamFeed,
		},
		artifacts,
		image: revision.engine.image,
		source: revision.source,
		commit: revision.engine.commit,
		parameters,
		download,
		verify,
		downloadSha256: sha256(download),
		verifySha256: sha256(verify),
	},
	null,
	2
)}\n`;
export const info = {
	path: manifestPath,
	sha256: sha256(manifestBody),
	artifacts,
	images: [revision.engine.image],
	revision: revision.engine.commit,
	revisionHref: `https://git.tinygrad.win/geohot/tinygrad/commit/${revision.engine.commit}`,
};
export const datasetHref = `https://huggingface.co/datasets/${parameters.dataset}/tree/${parameters.revision}`;
