import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import { benchmarkPrecision, historyDate } from '@/lib/fit-history.ts';

type Fact = [string, string];
interface ConfigurationRow {
	differences: Fact[];
	event?: HistoryEvent;
	note?: string;
	number: number;
}

interface RunReport {
	changes?: { label: string; from: string; to: string }[];
	note?: string;
	options: Fact[];
	reference?: HistoryEvent;
}

// Older exports combine machine metadata, patches and selected launch flags in one list.
// Exact run evidence takes precedence; never borrow flags from a different measurement.
function recordedOptions(settings: string[], event?: HistoryEvent) {
	const options = new Map<string, string>();
	for (const setting of settings) {
		const colon = setting.indexOf(': ');
		if (colon > 0) {
			options.set(setting.slice(0, colon), setting.slice(colon + 2));
		} else if (setting.includes('#')) {
			options.set('Patch', setting);
		}
	}
	for (const [key, value] of Object.entries(event?.launchSettings ?? {})) {
		options.set(key, value);
	}
	return options;
}

function machineFacts(settings: string[], event?: HistoryEvent) {
	const facts = new Map<string, string>();
	for (const setting of settings) {
		if (setting.endsWith(' × MI300X')) {
			facts.set('GPUs', setting);
		} else if (setting === 'Bare metal' || setting === 'VM') {
			facts.set('Machine', setting);
		}
	}
	if (!event) {
		return facts;
	}
	facts.set('Engine', event.engine);
	if (event.build) {
		facts.set('Build', event.build);
	}
	if (event.gpu) {
		facts.set('GPUs', event.gpu);
	}
	if (event.bareMetal !== undefined) {
		facts.set('Machine', event.bareMetal ? 'Bare metal' : 'VM');
	}
	const precision = benchmarkPrecision(event);
	if (precision) {
		facts.set('Precision', precision);
	}
	if (event.context) {
		facts.set('Resolved context', `${event.context.toLocaleString('en-US')} tokens`);
	}
	return facts;
}

function settingsNote(event: HistoryEvent | undefined, options: Map<string, string>) {
	if (options.size) {
		return;
	}
	return event?.launchSettings
		? 'No additional launch options were published for this run.'
		: 'Launch arguments weren’t recorded in this public result.';
}

function snapshot(settings: string[], event?: HistoryEvent) {
	const options = recordedOptions(settings, event);
	const facts = machineFacts(settings, event);
	for (const [label, value] of options) {
		facts.set(label, value);
	}
	return { facts, options, note: settingsNote(event, options) };
}

function compareRuns(
	before: Map<string, string>,
	after: Map<string, string>,
	reference: HistoryEvent,
	event: HistoryEvent
) {
	if (reference.configurationLabel && event.configurationLabel) {
		before.set('Variant', reference.configurationLabel);
		after.set('Variant', event.configurationLabel);
	}
	const changes: NonNullable<RunReport['changes']> = [];
	for (const [label, to] of after) {
		const from = before.get(label);
		if (from !== undefined && from !== to) {
			changes.push({ label, from, to });
		}
	}
	if (event.workloadId && reference.workloadId && event.workloadId !== reference.workloadId) {
		if (reference.workload && event.workload && reference.workload !== event.workload) {
			changes.push({ label: 'Benchmark', from: reference.workload, to: event.workload });
		} else {
			changes.push({
				label: 'Benchmark',
				from: `Config ${reference.configuration}`,
				to: 'Different test inputs',
			});
		}
	}
	return changes;
}

function representativeRuns(events: HistoryEvent[]) {
	const runs = new Map<number, HistoryEvent>();
	for (const event of events) {
		if (event.configuration === undefined) {
			continue;
		}
		const previous = runs.get(event.configuration);
		if (
			!previous ||
			event.status === 'current' ||
			(previous.status !== 'current' &&
				Date.parse(historyDate(event)) > Date.parse(historyDate(previous)))
		) {
			runs.set(event.configuration, event);
		}
	}
	return runs;
}

export function configurationReport(history: FitHistory) {
	const runs = representativeRuns(history.events);
	const numbers = new Set([
		...Object.keys(history.configurations ?? {}).map(Number),
		...runs.keys(),
	]);
	const entries = Array.from(numbers)
		.sort((a, b) => a - b)
		.map((number) => {
			const event = runs.get(number);
			const { facts, note } = snapshot(history.configurations?.[number] ?? [], event);
			return { number, event, facts, note };
		});
	const shared: Fact[] = [];
	if (entries.length > 1) {
		for (const [label, value] of entries[0].facts) {
			if (entries.every(({ facts }) => facts.get(label) === value)) {
				shared.push([label, value]);
				for (const { facts } of entries) {
					facts.delete(label);
				}
			}
		}
	}
	const fields = new Set(entries.flatMap(({ facts }) => Array.from(facts.keys())));
	const rows: ConfigurationRow[] = entries.map(({ facts, ...row }) => {
		if (!row.note && facts.size < fields.size) {
			const missing = Array.from(fields).filter((key) => !facts.has(key));
			row.note = `Not recorded: ${missing.join(', ')}.`;
		}
		return { ...row, differences: Array.from(facts) };
	});
	return { shared, rows };
}

export function runSnapshot(history: FitHistory, event: HistoryEvent) {
	return snapshot(
		event.configuration === undefined
			? []
			: (history.configurations?.[event.configuration] ?? []),
		event
	);
}

export function runReport(history: FitHistory) {
	const runs = representativeRuns(history.events);
	const current = Array.from(runs.values()).find((event) => event.status === 'current');
	return (event: HistoryEvent): RunReport => {
		const { options, facts: after, note } = runSnapshot(history, event);
		const result = {
			options: Array.from(options),
			note: event.configuration === undefined ? undefined : note,
		};
		if (event.configuration === undefined || runs.size < 2) {
			return result;
		}
		// Without a measured recipe, compare patches on the same hardware
		// before falling back to the newest alternative.
		const alternative = (other: HistoryEvent) =>
			other.configuration !== undefined && other.configuration !== event.configuration;
		const reference =
			current && alternative(current)
				? current
				: (history.events.find(
						(other) =>
							alternative(other) &&
							other.gpu === event.gpu &&
							other.bareMetal === event.bareMetal &&
							other.revision === event.revision &&
							other.workloadId === event.workloadId
					) ?? history.events.find(alternative));
		if (!reference) {
			return result;
		}
		const { facts: before, note: referenceNote } = runSnapshot(history, reference);
		const changes = compareRuns(before, after, reference, event);
		if (!(changes.length || result.note)) {
			const partial =
				referenceNote ||
				before.size !== after.size ||
				Array.from(before.keys()).some((key) => !after.has(key));
			result.note = partial
				? 'The settings we recorded for both runs match. Some options are missing from one of the records.'
				: `The recorded settings match Config ${reference.configuration}.`;
		}
		if (event.revision !== reference.revision) {
			result.note = [
				result.note,
				`This run used a different model revision than Config ${reference.configuration}.`,
			]
				.filter(Boolean)
				.join(' ');
		}
		return { ...result, reference, changes };
	};
}
