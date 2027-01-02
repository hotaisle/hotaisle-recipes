import type { Configuration } from '@/catalog.ts';
import work from '@/data/recipes/model-work.json';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { benchmarkPrecision, historyDate } from '@/lib/fit-history.ts';

type Source = Pick<Configuration, 'id' | 'path' | 'history' | 'engine'>;

export interface Execution {
	at: string;
	count: number;
	event: HistoryEvent;
	id: string;
	mode: 'Burst' | 'Streaming' | 'Non-streaming' | 'Replay';
	path: string;
	rate: number;
}

export function runLabel(event: HistoryEvent) {
	return (
		event.studyRun?.id ?? (event.configuration ? `Config ${event.configuration}` : event.build)
	);
}

export function loadLabel({ mode, count }: Execution) {
	return mode === 'Burst' ? `Batch of ${count}` : `${mode} · ${count} concurrent`;
}

function modeFor({ sustained }: HistoryEvent) {
	if (!sustained) {
		return 'Burst';
	}
	return sustained.protocol === 'stream' ? 'Streaming' : 'Non-streaming';
}

function successful({ status }: HistoryEvent) {
	return status === 'passed' || status === 'current' || status === 'previous';
}

function* points({ history, engine, path, id }: Source): Generator<Execution> {
	if (!history) {
		return;
	}
	for (const event of history.events) {
		if (
			event.supplemental ||
			event.checkpoint !== history.checkpoint ||
			event.engine !== engine ||
			!event.gpu ||
			!successful(event)
		) {
			continue;
		}
		const mode = modeFor(event);
		for (const [count, text] of event.throughput ?? []) {
			const rate = Number(text.replaceAll(',', ''));
			if (rate > 0 && Number.isFinite(rate)) {
				yield { event, path, id, count, rate, mode, at: historyDate(event) };
			}
		}
		for (const { at, concurrency, output } of event.sample?.points ?? []) {
			if (output > 0 && Number.isFinite(output)) {
				yield { event, path, id, count: concurrency, rate: output, mode: 'Replay', at };
			}
		}
	}
}

function faster(point: Execution, other?: Execution) {
	return (
		!other ||
		point.rate > other.rate ||
		(point.rate === other.rate && Date.parse(point.at) > Date.parse(other.at))
	);
}

export function bestExecution(source: Source) {
	let best: Execution | undefined;
	for (const point of points(source)) {
		if (faster(point, best)) {
			best = point;
		}
	}
	return best;
}

// Some launchers use the checkpoint's native weight format without a flag.
const pins: Record<string, { format: string }> = work.checkpoints;

export function weightFormat(event: HistoryEvent) {
	const recorded = benchmarkPrecision(event) ?? event.launchSettings?.['Weight quantization'];
	const format = recorded ?? pins[`${event.checkpoint}@${event.revision}`]?.format;
	return format?.toUpperCase();
}

// A sustained workload ID describes the whole sweep. Two sweeps can have
// different lengths but identical prompts and request counts at one load.
function matchKey({ event, mode, count }: Execution) {
	const { checkpoint, revision, gpu, bareMetal, workloadId, sustained } = event;
	if (
		!(workloadId && revision) ||
		revision === 'Unpinned' ||
		bareMetal === undefined ||
		mode === 'Replay'
	) {
		return;
	}
	const precision = weightFormat(event);
	const point = sustained?.points[count];
	if (!precision || (sustained && !point?.inputSha256)) {
		return;
	}
	return JSON.stringify([
		checkpoint,
		revision,
		event.modelScope,
		gpu,
		bareMetal,
		precision,
		mode,
		count,
		sustained ? [sustained.seed, point?.requests, point?.inputSha256] : workloadId,
	]);
}

function record(group: Map<string, Execution>, point: Execution) {
	const { engine } = point.event;
	if (faster(point, group.get(engine))) {
		group.set(engine, point);
	}
}

interface Match {
	count: number;
	mode: Execution['mode'];
	results: Execution[];
	winner?: string;
}

function matchedRuns(groups: Map<string, Map<string, Execution>>) {
	const matches: Match[] = [];
	for (const group of groups.values()) {
		if (group.size < 2) {
			continue;
		}
		const results = [...group.values()].sort((a, b) => b.rate - a.rate);
		const [first, second] = results;
		const winner = first.rate === second.rate ? undefined : first.event.engine;
		matches.push({ results, winner, count: first.count, mode: first.mode });
	}
	return matches.sort((a, b) => b.count - a.count || a.mode.localeCompare(b.mode));
}

export function compareEngines(configs: Configuration[]) {
	const peaks = new Map<string, Execution>();
	const groups = new Map<string, Map<string, Execution>>();
	for (const config of configs) {
		const { gpu, nodes } = config.hardware;
		if (!(config.best && gpu)) {
			continue;
		}
		for (const point of points(config)) {
			if (point.event.gpu !== `${gpu * nodes} × MI300X`) {
				continue;
			}
			record(peaks, point);
			const key = matchKey(point);
			if (key) {
				const group = groups.get(key) ?? new Map<string, Execution>();
				record(group, point);
				groups.set(key, group);
			}
		}
	}
	if (peaks.size < 2) {
		return;
	}
	const matches = matchedRuns(groups);
	const [lead] = matches;
	const top = matches.filter((match) => match.count === lead.count);
	const covered = new Set(
		top.flatMap(({ results }) => results.map((point) => point.event.engine))
	);
	const winner =
		covered.size === peaks.size && top.every((match) => match.winner === lead.winner)
			? lead.winner
			: undefined;
	const recipes = [...peaks.values()].map((point) => {
		const best = configs.find((config) => config.id === point.id)?.best;
		return { ...point, isSelectionBest: best?.event === point.event };
	});
	return { peaks: recipes, matches, winner };
}
