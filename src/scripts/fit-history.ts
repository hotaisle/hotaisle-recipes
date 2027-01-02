import {
	distinctChunks,
	PERCENTILES,
	percentileText,
	recipeComparison,
	samplingNote,
	streamingMetrics,
	trendInfo,
	trendRates,
} from '@/lib/fit-chart-data.ts';
import type { ModelChoice } from '@/lib/fit-directory.ts';
import type {
	FitHistory,
	HistoryEvent,
	HistoryPercentiles,
	ReplaySample,
	StreamingMeasurement,
	StreamingPoint,
} from '@/lib/fit-history.ts';
import {
	BATCH_HEADER,
	BATCH_METHOD,
	batchLabel,
	ENERGY_HEADER,
	ENERGY_METHOD,
	historyDate,
	measurementDate,
	POWER_HEADER,
	testedNightly,
	validationTitle,
	workloadDescription,
} from '@/lib/fit-history.ts';
import { groupBy, trendGroups, workloadKey } from '@/lib/fit-trends.ts';
import { formatMfu, MFU_HEADER, MFU_METHOD } from '@/lib/mfu.ts';
import { COST_HEADER, outputCost } from '@/lib/output-cost.ts';
import { patchText, pullRequestUrl } from '@/lib/recipe-patches.ts';
import { configurationReport } from '@/lib/run-settings.ts';
import type { TimelineDate } from '@/lib/timeline.ts';
import { timelineDates } from '@/lib/timeline.ts';
import { showComparison } from '@/scripts/fit-comparison.ts';
import { element, metricLink } from '@/scripts/fit-element.ts';
import { appendRevision } from '@/scripts/fit-revision.ts';
import { rememberDisclosure, replaceLink, setOption, sharedOption } from '@/scripts/fit-url.ts';
import { showValidation } from '@/scripts/fit-validation.ts';

const STATUS: Record<HistoryEvent['status'], string> = {
	current: 'Current recipe',
	previous: 'Earlier recipe',
	retired: 'Retired',
	passed: 'Passed',
	failed: 'Failed',
	skipped: 'Skipped',
	unavailable: 'Unavailable',
	untested: 'Untested',
};
const LOAD_TIMEOUT = 15_000;
const PAGE_SIZE = 8;
const FILTERS: [string, (event: HistoryEvent) => boolean][] = [
	[
		'Measurements',
		(event) => !!(event.throughput?.length || event.metrics?.length || event.validation),
	],
	[
		'Recipe changes',
		({ status }) => status === 'current' || status === 'previous' || status === 'retired',
	],
	['Experiments', (event) => event.kind === 'experiment'],
	[
		'Failures and skips',
		({ status }) => status === 'failed' || status === 'unavailable' || status === 'skipped',
	],
];
const CONTEXT = new Intl.NumberFormat('en-US');
const STREAM_HEADERS = ['Metric', 'n', ...PERCENTILES];

const columnHelp = new Map([
	[BATCH_HEADER, 'batch'],
	[COST_HEADER, 'cost'],
	[ENERGY_HEADER, 'energy'],
	[POWER_HEADER, 'power'],
	['Concurrent requests', 'concurrency'],
	['GPU busy', 'gpu-busy'],
	['Sampled GPU W', 'power'],
	['Est. J/token', 'energy'],
	['p95 first text', 'first-text'],
	['p95 completion', 'e2e'],
	['p95 time/token', 'tpot'],
	['p50', 'p50'],
	['p90', 'p90'],
	[MFU_HEADER, 'mfu'],
	['Output tokens/s', 'tps'],
	['Output tokens/s/GPU', 'tps'],
	['p95', 'p95'],
	['p99', 'p99'],
]);

function measurementTable(doc: Document, columns: string[], name: string) {
	const scroll = doc.createElement('div');
	scroll.className = 'benchmark-table';
	scroll.tabIndex = 0;
	scroll.setAttribute('role', 'region');
	scroll.setAttribute('aria-label', name);
	const table = doc.createElement('table');
	scroll.append(table);
	const headings = table.createTHead().insertRow();
	for (const label of columns) {
		const header = doc.createElement('th');
		header.scope = 'col';
		const term = columnHelp.get(label);
		header.append(term ? metricLink(doc, term, label) : label);
		headings.append(header);
	}
	return { scroll, table, body: table.createTBody() };
}

function sampleRow(body: HTMLTableSectionElement, concurrency: number) {
	const row = body.insertRow();
	const header = body.ownerDocument.createElement('th');
	header.scope = 'row';
	header.textContent = String(concurrency);
	row.append(header);
	return row;
}

function replaySample(
	doc: Document,
	sample: ReplaySample,
	gpu: string | undefined,
	signal: AbortSignal
) {
	const singleTurn = sample.task === 'agentic-coding';
	const label = singleTurn
		? 'Single-turn coding sample'
		: 'Random prompts · up to 8,192 input and 1,024 output tokens';
	const percentile = singleTurn ? 'p90' : 'Median';
	const columns = [
		'Requests',
		'Output tokens/s',
		COST_HEADER,
		'Output tokens/s/GPU',
		'Total tokens/s/GPU',
		`${percentile} first token (s)`,
		`${percentile} end to end (s)`,
		'Duration (s)',
	];
	const { scroll, table, body } = measurementTable(doc, columns, label);
	scroll.classList.add('mt-3');
	const caption = table.createCaption();
	caption.className = 'text-left pb-2 text-sm font-semibold';
	caption.textContent = label;
	for (const point of sample.points) {
		const row = sampleRow(body, point.concurrency);
		row.insertCell().textContent = CONTEXT.format(point.output);
		row.insertCell().textContent = outputCost(gpu, point.output) ?? '—';
		for (const value of [
			point.outputPerGpu,
			point.totalPerGpu,
			point.firstToken,
			point.endToEnd,
			point.duration,
		]) {
			row.insertCell().textContent = CONTEXT.format(value);
		}
	}
	const card = doc.createElement('div');
	const note = doc.createElement('p');
	note.className = 'text-muted-foreground my-3';
	note.textContent = singleTurn
		? 'One burst per request count after the chat checks. Each request replays one coding turn, not a full AgentX session. Timings can include first-use compilation. Total includes input and output tokens.'
		: 'One burst per concurrency level after warm-up. Total includes input and output tokens. These are local samples, not the published InferenceX results.';
	const counts = doc.createElement('details');
	counts.className = 'space-y-3';
	const summary = doc.createElement('summary');
	summary.textContent = 'Sample times and token counts';
	const tokens = measurementTable(
		doc,
		['Requests', 'Measured', 'Input tokens', 'Output tokens'],
		summary.textContent
	);
	for (const point of sample.points) {
		const row = sampleRow(tokens.body, point.concurrency);
		row.insertCell().append(timestamp(doc, point.at));
		row.insertCell().textContent = CONTEXT.format(point.inputTokens);
		row.insertCell().textContent = CONTEXT.format(point.outputTokens);
	}
	counts.append(summary, tokens.scroll);
	rememberDisclosure(counts, `samples-${Date.parse(sample.points[0].at).toString(36)}`, signal);
	card.append(scroll, note, counts);
	return card;
}

function throughputTable(
	doc: Document,
	rates: NonNullable<HistoryEvent['throughput']>,
	at: string,
	event: HistoryEvent
) {
	const { energy, gpu, mfu, sustained } = event;
	const measured = measurementDate(at);
	const columns = [sustained ? 'Concurrent requests' : BATCH_HEADER, 'Output tokens/s'];
	const hasMfu = mfu && rates.some(([batch]) => mfu[batch] !== undefined);
	if (hasMfu) {
		columns.push(MFU_HEADER);
	}
	columns.push(COST_HEADER);
	if (energy) {
		columns.push(POWER_HEADER, ENERGY_HEADER);
	}
	const { scroll, table, body } = measurementTable(
		doc,
		columns,
		`Throughput${energy ? ' and energy' : ''} measured ${measured}`
	);
	scroll.toggleAttribute('data-mfu', !!hasMfu);
	table.setAttribute('aria-describedby', 'fit-history-method');
	const caption = table.createCaption();
	caption.className = 'sr-only';
	caption.textContent = `Throughput measured ${measured}`;
	for (const [index, [concurrency, rate]] of rates.entries()) {
		const reading = energy?.[concurrency];
		const row = sampleRow(body, concurrency);
		row.insertCell().textContent = rate;
		if (hasMfu) {
			row.insertCell().textContent = formatMfu(mfu[concurrency]);
		}
		// Trend labels can include a percent change. Price the original measurement.
		row.insertCell().textContent = outputCost(gpu, event.throughput?.[index][1] ?? rate) ?? '—';
		if (energy) {
			row.insertCell().textContent = reading?.watts ?? '—';
			row.insertCell().textContent = reading?.joulesPerToken ?? '—';
		}
	}
	return scroll;
}

function timestamp(doc: Document, at: string) {
	const date = doc.createElement('time');
	date.className = 'text-muted-foreground text-sm font-normal whitespace-nowrap tabular-nums';
	date.dateTime = at;
	date.textContent = measurementDate(at);
	return date;
}

function percentileRow(body: HTMLTableSectionElement, label: string, values: HistoryPercentiles) {
	const row = body.insertRow();
	const name = body.ownerDocument.createElement('th');
	name.scope = 'row';
	name.textContent = label;
	row.append(name);
	const count = row.insertCell();
	count.dataset.label = 'n';
	count.textContent = CONTEXT.format(values.count);
	for (const key of PERCENTILES) {
		const cell = row.insertCell();
		cell.dataset.label = key;
		cell.textContent = percentileText(values[key]);
	}
}

const STREAM_NOTE_CLASS = 'text-muted-foreground text-pretty';

function streamingTable(doc: Document, point: StreamingPoint, measured: string) {
	const panel = doc.createElement('div');
	panel.className = 'min-w-0 space-y-3';
	const batch = batchLabel(point.concurrency);
	const { scroll, table, body } = measurementTable(
		doc,
		STREAM_HEADERS,
		`Streaming: ${batch}, ${measured}`
	);
	table.className = 'benchmark-streaming';
	const caption = table.createCaption();
	caption.className = 'pb-1 text-left font-semibold';
	caption.textContent = batch;
	for (const [label, values] of streamingMetrics(point)) {
		percentileRow(body, label, values);
	}
	const note = doc.createElement('p');
	note.className = STREAM_NOTE_CLASS;
	note.textContent = samplingNote(point);
	panel.append(scroll, note);
	return panel;
}

function streamingKey(doc: Document, { points, schedulerPollMs }: StreamingMeasurement) {
	const key = doc.createElement('p');
	key.className = STREAM_NOTE_CLASS;
	if (points.some(({ ttftMs }) => ttftMs)) {
		key.append(
			metricLink(doc, 'ttft', 'TTFT'),
			' is time to the first token. ',
			metricLink(doc, 'tpot', 'TPOT'),
			' averages time per output token after it. '
		);
	}
	if (points.some(({ firstTextMs }) => firstTextMs)) {
		key.append('First text measures the first visible output when token IDs are unavailable. ');
	}
	if (points.some(distinctChunks)) {
		key.append(
			'Chunk gaps can span multiple tokens. Token gaps require individually timed tokens. '
		);
	}
	if (points.some(({ scheduler }) => scheduler.running)) {
		key.append(
			`The sampler waits ${schedulerPollMs} ms between polls. Scheduler counts may cover only one replica. `
		);
		if (points.some(({ scheduler }) => scheduler.status === 'partial')) {
			key.append(
				'Partial means a poll failed or the sampler saw no running requests in at least one batch. '
			);
		}
		key.append('Active share = running / (running + queued). ');
		if (points.some(({ scheduler }) => scheduler.batchSlotUtilizationPct)) {
			key.append('Slot use = running / verified scheduler slots. ');
		}
		key.append('These are scheduler measurements, not GPU utilization.');
	}
	return key;
}

function streamingDetails(doc: Document, pass: StreamingMeasurement, signal: AbortSignal) {
	const { testedAt, points } = pass;
	const key = `stream-${Date.parse(testedAt).toString(36)}`;
	const details = doc.createElement('details');
	details.className = 'space-y-3';
	const summary = doc.createElement('summary');
	summary.textContent = 'Streaming latency and scheduler';
	details.append(summary);
	// Avoid constructing hundreds of hidden cells for every page of the timeline.
	details.addEventListener(
		'toggle',
		() => {
			const date = doc.createElement('p');
			date.className = 'text-muted-foreground';
			date.append('Measured ', timestamp(doc, testedAt));
			const method = doc.createElement('p');
			method.className = STREAM_NOTE_CLASS;
			method.textContent =
				'Separate streaming pass with different prompts of the same length. Nearest-rank percentiles: p95 is the maximum below 20 samples and p99 below 100. The count (n) covers requests, gaps or scheduler samples with running or queued work.';
			const tables = doc.createElement('div');
			tables.className =
				'grid grid-cols-[repeat(auto-fit,minmax(min(100%,32rem),1fr))] items-start gap-6';
			const measured = measurementDate(testedAt);
			for (const point of points) {
				tables.append(streamingTable(doc, point, measured));
			}
			details.append(date, tables, method, streamingKey(doc, pass));
		},
		{ once: true }
	);
	rememberDisclosure(details, key, signal);
	return details;
}

function sustainedDetails(doc: Document, pass: NonNullable<HistoryEvent['sustained']>) {
	const details = doc.createElement('details');
	details.className = 'space-y-3';
	const summary = doc.createElement('summary');
	const name = 'Latency and GPU samples';
	summary.textContent = name;
	details.append(summary);
	details.addEventListener(
		'toggle',
		() => {
			const streaming = pass.protocol === 'stream';
			const columns = ['Clients', 'Requests', 'p95 completion'];
			if (streaming) {
				columns.push('p95 first text', 'p95 time/token');
			}
			columns.push('GPU busy', 'Sampled GPU W', 'Est. J/token');
			const { scroll, body } = measurementTable(doc, columns, name);
			for (const [clients, point] of Object.entries(pass.points)) {
				const row = sampleRow(body, Number(clients));
				row.insertCell().textContent = CONTEXT.format(point.requests);
				row.insertCell().textContent = `${(point.p95Ms / 1000).toFixed(2)} s`;
				if (streaming) {
					row.insertCell().textContent =
						point.ttftP95Ms === null ? '—' : `${(point.ttftP95Ms / 1000).toFixed(2)} s`;
					row.insertCell().textContent =
						point.tpotP95Ms === null ? '—' : `${point.tpotP95Ms.toFixed(2)} ms`;
				}
				row.insertCell().textContent = `${point.meanGpuBusy.toFixed(1)}%`;
				row.insertCell().textContent = CONTEXT.format(Math.round(point.sampledGpuW));
				row.insertCell().textContent = point.approxGpuJPerOutput.toFixed(2);
			}
			const note = doc.createElement('p');
			note.className = STREAM_NOTE_CLASS;
			note.textContent =
				'Estimated joules per output token use sampled GPU power divided by the full output rate, not burst energy counters.';
			details.append(scroll, note);
		},
		{ once: true }
	);
	return details;
}

function appendMeasurements(row: HTMLElement, event: HistoryEvent, signal: AbortSignal) {
	if (event.streaming) {
		row.append(streamingDetails(row.ownerDocument, event.streaming, signal));
	}
	if (event.sustained) {
		row.append(sustainedDetails(row.ownerDocument, event.sustained));
	}
}

function trendMeasurements(
	doc: Document,
	rates: NonNullable<HistoryEvent['throughput']>,
	event: HistoryEvent
) {
	const metrics = doc.createElement('div');
	metrics.className = 'fit-run-metrics';
	const title = doc.createElement('span');
	title.textContent = 'Output tokens/s';
	metrics.append(title);
	for (const [index, [count, rate]] of rates.entries()) {
		const batch = doc.createElement('span');
		const value = doc.createElement('strong');
		value.textContent = rate;
		batch.append(`Batch ${count} `, value);
		const cost = outputCost(event.gpu, event.throughput?.[index][1] ?? rate);
		if (cost) {
			batch.append(` ${cost} / 1M tokens`);
		}
		metrics.append(batch);
	}
	return metrics;
}

function statusStyle(status: HistoryEvent['status'], tested: boolean) {
	if ((status === 'current' && tested) || status === 'passed') {
		return 'bg-accent text-accent-foreground';
	}
	if (status === 'failed' || status === 'unavailable') {
		return 'bg-hot-orange/10 text-hot-orange-contrast';
	}
	return 'bg-muted';
}

function runOrigin(event: HistoryEvent) {
	if (event.supplemental) {
		return 'Supplemental test';
	}
	if (event.kind === 'catalog') {
		return '';
	}
	return event.kind === 'experiment' ? 'Experiment' : 'Historical record';
}

// Match the server-rendered permalinks before filtering and sorting the measurements.
const runIds = new WeakMap<HistoryEvent, string>();

function configurationLink(doc: Document, event: HistoryEvent, prefix = 'Config') {
	const label = `${prefix} ${event.configuration}`;
	const id = runIds.get(event);
	if (!id) {
		return doc.createTextNode(label);
	}
	const link = doc.createElement('a');
	link.href = `#${id}`;
	link.dataset.event = 'history';
	link.className = 'text-hot-orange-contrast whitespace-nowrap underline';
	link.textContent = label;
	link.setAttribute(
		'aria-label',
		`${label}: view run from ${measurementDate(historyDate(event))}`
	);
	return link;
}

function labelStatus(title: HTMLElement, event: HistoryEvent, currentTested: boolean) {
	const tested = currentTested || !!event.measuredAt;
	title.className = `${statusStyle(event.status, tested)} px-2 py-1 font-semibold`;
	title.textContent = STATUS[event.status];
	if (event.status === 'current') {
		title.append(tested ? ' · Tested' : ' · Untested');
	}
}

function runHeader(
	doc: Document,
	event: HistoryEvent,
	currentTested: boolean,
	{ at, time }: TimelineDate,
	grouped: boolean
) {
	const header = doc.createElement('div');
	header.className = 'flex flex-wrap items-baseline gap-x-3 gap-y-1';
	const clock = timestamp(doc, at);
	clock.title = clock.textContent ?? '';
	clock.textContent = event.measuredAt || event.throughput ? `Measured ${time}` : time;
	const title = doc.createElement(grouped ? 'h6' : 'h4');
	labelStatus(title, event, currentTested);
	header.append(clock, title);
	const origin = doc.createElement('span');
	origin.className = 'font-medium';
	const label = runOrigin(event);
	if (label) {
		origin.append(label);
	}
	if (!grouped && event.configuration !== undefined) {
		if (label) {
			origin.append(' · ');
		}
		origin.append(configurationLink(doc, event, 'Configuration'));
	}
	if (!grouped && event.configurationLabel) {
		if (origin.hasChildNodes()) {
			origin.append(' · ');
		}
		appendConfiguration(origin, event.configurationLabel);
	}
	if (origin.hasChildNodes()) {
		header.append(origin);
	}
	const config = grouped
		? [`Build ${event.build}`]
		: [event.engine, event.build, event.gpu, event.precision];
	if (event.context && !grouped) {
		config.push(`Max context: ${CONTEXT.format(event.context)} tokens`);
	}
	const build = doc.createElement('span');
	build.className = 'text-muted-foreground';
	build.textContent = config.filter(Boolean).join(' · ');
	header.append(build);
	return header;
}

function runNotes(
	row: HTMLElement,
	event: HistoryEvent,
	{
		revisionShown,
		grouped,
		summarized,
	}: {
		revisionShown: boolean;
		grouped: boolean;
		summarized?: boolean;
	}
) {
	const doc = row.ownerDocument;
	const line = (text: string, style = 'text-muted-foreground') => {
		const p = doc.createElement('p');
		p.className = `mt-1 text-pretty ${style}`;
		p.textContent = text;
		row.append(p);
		return p;
	};
	if (event.detail && !summarized) {
		line(event.detail, 'text-base');
	}
	if (event.mfuUnavailable) {
		line('').append(metricLink(doc, 'mfu', 'MFU'), ` unavailable: ${event.mfuUnavailable}.`);
	}
	if (event.measuredAt && event.at !== event.measuredAt) {
		line('Published ').append(timestamp(doc, event.at));
	}
	const workload = workloadDescription(event);
	if (!(grouped || summarized) && workload) {
		line(workload);
	}
	if (event.validation) {
		const { task, facts } = event.validation;
		if (!event.throughput) {
			showValidation(row, event.validation);
		} else if (facts.length) {
			const checks = facts.map(([name, value]) => `${name}: ${value}`);
			line(
				`${validationTitle(event.validation)}: ${checks.join(' · ')}`,
				'text-muted-foreground tabular-nums'
			);
		} else if (task !== 'Chat') {
			line(`${task} check passed`);
		}
	}
	for (const metric of event.metrics ?? []) {
		line(metric, 'tabular-nums');
	}
	if (event.previousWeights) {
		const weights = line('Weights: ');
		appendRevision(weights, event.previousWeights, true);
		weights.append(' → ');
		appendRevision(weights, event, true);
	} else if (!revisionShown) {
		appendRevision(line(`${event.checkpoint} · `), event);
	}
}

interface TimelineOptions {
	currentTested: boolean;
	shared: boolean;
	signal: AbortSignal;
	summarized?: boolean;
}

function historyRow(
	doc: Document,
	event: HistoryEvent,
	options: TimelineOptions,
	date: TimelineDate,
	trend?: HistoryEvent['throughput']
) {
	const { currentTested, shared, signal, summarized } = options;
	const { at } = date;
	const item = doc.createElement('li');
	if (date.heading) {
		const heading = doc.createElement(trend ? 'h5' : 'h3');
		heading.className = 'timeline-day';
		heading.textContent = date.heading;
		item.append(heading);
	}
	const row = doc.createElement('div');
	row.className = 'timeline-entry';
	const header = runHeader(doc, event, currentTested, date, !!trend);
	if (trend && !event.previousWeights) {
		const revision = doc.createElement('span');
		revision.className = 'text-muted-foreground';
		revision.append(shared ? 'Revision ' : `${event.checkpoint} · `);
		appendRevision(revision, event, true);
		header.append(revision);
	}
	row.append(header);
	runNotes(row, event, { revisionShown: shared || !!trend, grouped: !!trend, summarized });
	const rates = trend ?? event.throughput;
	if (trend && !event.energy && !event.mfu && !event.sustained) {
		row.append(trendMeasurements(doc, trend, event));
	} else if (rates) {
		const table = throughputTable(doc, rates, at, event);
		table.classList.add('mt-3');
		row.append(table);
	}
	if (event.sample) {
		row.append(replaySample(doc, event.sample, event.gpu, signal));
	}
	appendMeasurements(row, event, signal);
	item.append(row);
	return item;
}

function pullRequestLink(doc: Document, label: string, href: string) {
	const link = doc.createElement('a');
	link.className = 'text-hot-orange-contrast whitespace-nowrap underline';
	link.dataset.event = 'source';
	link.href = href;
	link.target = '_blank';
	link.rel = 'noopener';
	link.textContent = label;
	return link;
}

function appendConfiguration(target: HTMLElement, text: string, field?: string) {
	const doc = target.ownerDocument;
	target.append(...patchText(text, (label, href) => pullRequestLink(doc, label, href), field));
}

type HistoryChoice = Pick<ModelChoice, 'id' | 'checkpoint' | 'testedVersion'> & {
	hasTestedLauncher: boolean;
};

function explainRecipe(
	target: HTMLElement,
	current: HistoryEvent | undefined,
	events: HistoryEvent[],
	choice?: HistoryChoice
) {
	target.replaceChildren();
	if (!current) {
		return;
	}
	const nightly = testedNightly(current, events);
	if (nightly) {
		target.textContent = nightly.description;
		return;
	}
	if (choice?.hasTestedLauncher && choice.testedVersion && current.build) {
		target.textContent = `We tested ${current.engine} ${choice.testedVersion}. To repeat the test, use the published settings and the ${choice.testedVersion} command in Details. The current recipe uses ${current.build} and hasn’t been tested.`;
		return;
	}
	const experiment = events.find(({ latestExperiment }) => latestExperiment);
	if (!experiment) {
		return;
	}
	const doc = target.ownerDocument;
	const intro = doc.createElement('p');
	const title = doc.createElement('strong');
	title.textContent = 'Current recipe';
	if (current.configuration) {
		title.append(' (', configurationLink(doc, current, 'Configuration'), ')');
	}
	intro.append(
		title,
		' is the published configuration. A newer experiment may have passed without replacing it.'
	);
	target.append(intro);
	const change = doc.createElement('p');
	const name = experiment.configuration
		? configurationLink(doc, experiment, 'Configuration')
		: 'The experiment';
	const patch = experiment.indexPatch;
	if (patch) {
		change.append(
			name,
			` replaced ${experiment.engine}’s ${patch.component} with the patch from `,
			pullRequestLink(
				doc,
				`${experiment.engine} PR #${patch.pr}`,
				pullRequestUrl(patch.project, patch.pr)
			),
			'. The published command uses the original.'
		);
	} else {
		change.append(name, ' passed, but its launch settings differ from the published command.');
	}
	target.append(change);
	const comparison = recipeComparison(experiment, current);
	if (comparison) {
		const result = doc.createElement('p');
		result.textContent = comparison;
		target.append(result);
	}
}

function configurationName(event?: HistoryEvent) {
	if (event?.configurationLabel) {
		return event.configurationLabel;
	}
	if (event?.status === 'current') {
		return 'Current recipe';
	}
	return (event && runOrigin(event)) || 'Earlier build';
}

function appendSettings(
	target: HTMLElement,
	settings: [string, string][],
	help: Map<string, HTMLAnchorElement>
) {
	if (!settings.length) {
		return;
	}
	const doc = target.ownerDocument;
	const facts = doc.createElement('dl');
	facts.className =
		'grid grid-cols-[min(42%,12rem)_minmax(0,1fr)] items-baseline gap-x-3 gap-y-1 tabular-nums';
	for (const [label, value] of settings) {
		const term = doc.createElement('dt');
		term.className = 'text-muted-foreground';
		term.append(help.get(label)?.cloneNode(true) ?? label);
		const definition = doc.createElement('dd');
		if (label === 'Flags') {
			for (const flag of value.split(' ')) {
				definition.append(
					definition.hasChildNodes() ? ' ' : '',
					help.get(flag)?.cloneNode(true) ?? flag
				);
			}
		} else {
			appendConfiguration(definition, value, label);
		}
		facts.append(term, definition);
	}
	target.append(facts);
}

function showConfigurations(
	details: HTMLDetailsElement,
	history: FitHistory | undefined,
	signal: AbortSignal
) {
	const list = details.querySelector('dl');
	if (!list) {
		return;
	}
	list.replaceChildren();
	const report = history && configurationReport(history);
	if (!report?.rows.length) {
		details.hidden = true;
		details.open = false;
		return;
	}
	details.hidden = false;
	const doc = details.ownerDocument;
	const help = new Map<string, HTMLAnchorElement>();
	for (const link of doc.querySelectorAll<HTMLAnchorElement>(
		'.timeline .run-facts a.docs-help'
	)) {
		help.set(link.textContent, link);
	}
	const add = (name: string | Node) => {
		const row = doc.createElement('div');
		const term = doc.createElement('dt');
		term.className = 'font-semibold';
		term.append(name);
		const description = doc.createElement('dd');
		description.className = 'space-y-1 [&_a]:whitespace-normal';
		row.append(term, description);
		list.append(row);
		return description;
	};
	for (const { number, event, differences, note } of report.rows) {
		const description = add(event ? configurationLink(doc, event) : `Config ${number}`);
		const title = doc.createElement('p');
		title.className = 'font-medium';
		appendConfiguration(title, configurationName(event));
		description.append(title);
		appendSettings(description, differences, help);
		if (note) {
			const message = doc.createElement('p');
			message.className = 'text-muted-foreground text-pretty';
			message.textContent = note;
			description.append(message);
		}
	}
	if (report.shared.length) {
		appendSettings(add('Shared settings'), report.shared, help);
	}
	rememberDisclosure(details, 'configurations', signal);
}

function trendHeader(doc: Document, event: HistoryEvent) {
	const timeline = trendInfo(event);
	const header = doc.createElement('header');
	const row = doc.createElement('div');
	row.className = 'flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1';
	const title = doc.createElement('h4');
	title.className = 'text-base font-semibold';
	if (event.configuration !== undefined) {
		title.append(configurationLink(doc, event, 'Configuration'), ' · ');
	}
	appendConfiguration(title, timeline.configuration);
	const hardware = doc.createElement('span');
	hardware.className = 'font-medium';
	hardware.textContent = timeline.title;
	row.append(title, hardware);
	header.append(row);
	if (timeline.workload) {
		const workload = doc.createElement('p');
		workload.className = 'text-muted-foreground mt-1 text-sm text-pretty';
		workload.textContent = timeline.workload;
		header.append(workload);
	}
	return { header, title };
}

function comparisonRun(
	doc: Document,
	event: HistoryEvent,
	options: TimelineOptions,
	settings: string
) {
	const item = doc.createElement('li');
	const point = doc.createElement('div');
	point.className = 'fit-plot-point';
	const name = doc.createElement('div');
	const title = doc.createElement('strong');
	if (event.status === 'current') {
		labelStatus(title, event, options.currentTested);
	} else {
		const origin = runOrigin(event);
		appendConfiguration(
			title,
			event.configurationLabel ?? [origin, STATUS[event.status]].filter(Boolean).join(' · ')
		);
	}
	if (event.configuration !== undefined) {
		name.append(configurationLink(doc, event));
	}
	name.append(title);
	if (settings) {
		const tag = doc.createElement('span');
		tag.textContent = settings;
		name.append(tag);
	}
	const measured = timestamp(doc, historyDate(event));
	measured.prepend('Measured ');
	name.append(measured);
	point.append(name);
	item.append(point);
	runNotes(item, event, { revisionShown: options.shared, grouped: true });
	appendMeasurements(item, event, options.signal);
	return { item, point };
}

function showTrends(
	target: HTMLElement,
	groups: HistoryEvent[][],
	remaining: Set<HistoryEvent>,
	options: TimelineOptions
) {
	target.replaceChildren();
	const visible = groups.filter((group) => group.some((event) => remaining.has(event)));
	const workloads = groupBy(visible, ([event]) =>
		JSON.stringify([event.checkpoint, workloadKey(event)])
	);
	for (const matches of workloads.values()) {
		if (
			matches.length > 1 &&
			showComparison(target, matches, remaining, options.signal, (event, settings) =>
				comparisonRun(target.ownerDocument, event, options, settings)
			)
		) {
			continue;
		}
		for (const group of matches) {
			if (group.length > 1) {
				showTrend(target, group, remaining, options);
			}
		}
	}
}

function showTrend(
	target: HTMLElement,
	group: HistoryEvent[],
	remaining: Set<HistoryEvent>,
	options: TimelineOptions
) {
	const doc = target.ownerDocument;
	const reference =
		group.find((event) => event.status === 'current' && remaining.has(event)) ??
		group.findLast((event) => remaining.has(event));
	if (!reference) {
		return;
	}
	const article = doc.createElement('article');
	article.className = 'fit-trend';
	const { header, title } = trendHeader(doc, reference);
	const note = doc.createElement('p');
	note.className = 'text-muted-foreground mt-1';
	note.textContent =
		'Throughput changes compare the same request count with the previous run of this configuration.';
	header.append(note);
	const list = doc.createElement('ol');
	list.setAttribute('aria-label', `${title.textContent} runs, newest first`);
	const stamp = timelineDates();
	for (let index = group.length - 1; index >= 0; index -= 1) {
		const event = group[index];
		if (remaining.delete(event)) {
			// The preceding measurement can be on another page.
			const rates = trendRates(event, group[index - 1]);
			list.append(historyRow(doc, event, options, stamp(historyDate(event)), rates));
		}
	}
	article.append(header, list);
	target.append(article);
}

// Explain shared failures once, but keep each attempt's timestamp, build and revision.
function showFailures(target: HTMLElement, page: HistoryEvent[], remaining: Set<HistoryEvent>) {
	target.replaceChildren();
	const [first] = remaining;
	if (first?.status !== 'failed' || !first.gpu) {
		return false;
	}
	const measured = page.find((event) => !remaining.has(event))?.gpu;
	if (!measured || measured === first.gpu) {
		return false;
	}
	const distinctHardware = page.every((event) =>
		remaining.has(event)
			? event.status === 'failed' && event.gpu === first.gpu
			: event.gpu === measured
	);
	if (!distinctHardware) {
		return false;
	}
	const doc = target.ownerDocument;
	const heading = doc.createElement('h3');
	const attempts = remaining.size === 1 ? 'attempt' : 'attempts';
	heading.className = 'text-lg font-semibold';
	heading.textContent = `${remaining.size} failed ${attempts} on ${first.gpu}`;
	const note = doc.createElement('p');
	note.className = 'mt-1 text-base';
	const sameReason =
		remaining.size > 1 &&
		!!first.detail &&
		page.every(
			(event) =>
				!remaining.has(event) ||
				(event.detail === first.detail && workloadKey(event) === workloadKey(first))
		);
	if (sameReason) {
		if (first.workload) {
			note.append(`${first.workload}: `);
		}
		note.append(`${first.detail} `);
	}
	note.append(`The measurements above came from separate runs on ${measured}.`);
	target.append(heading, note);
	return sameReason;
}

function setupTimeline(doc: Document, site: Window) {
	const rows = element(doc, 'history-rows');
	const recipe = element(doc, 'history-recipe');
	const configurations = element<HTMLDetailsElement>(doc, 'history-configurations');
	const revision = element(doc, 'history-revision');
	const controls = element(doc, 'history-controls');
	const filter = element<HTMLSelectElement>(doc, 'history-filter');
	const previous = element<HTMLButtonElement>(doc, 'history-newer');
	const next = element<HTMLButtonElement>(doc, 'history-older');
	const range = element(doc, 'history-range');
	const method = element(doc, 'history-method');
	const trends = element(doc, 'history-trends');
	const performance = element(doc, 'history-performance');
	const failed = element(doc, 'history-failures');
	const notes = element<HTMLDetailsElement>(doc, 'history-notes');
	let historyController = new AbortController();
	let pageCharts = new AbortController();
	let events: HistoryEvent[] = [];
	let visible = events;
	let shared = false;
	let currentTested = false;
	let groups: HistoryEvent[][] = [];
	let pageStart = 0;
	const render = (start: number) => {
		pageCharts.abort();
		pageCharts = new AbortController();
		const end = Math.min(start + PAGE_SIZE, visible.length);
		pageStart = start;
		const page = visible.slice(start, end);
		const remaining = new Set(page);
		const options: TimelineOptions = { currentTested, shared, signal: pageCharts.signal };
		showTrends(trends, groups, remaining, options);
		performance.hidden = !trends.childElementCount;
		options.summarized = showFailures(failed, page, remaining);
		const entries = doc.createDocumentFragment();
		const stamp = timelineDates();
		for (const event of remaining) {
			entries.append(historyRow(doc, event, options, stamp(historyDate(event))));
		}
		rows.replaceChildren(entries);
		const batches = page.some((event) => event.throughput?.length && !event.sustained);
		const energy = page.some((event) => event.energy);
		const hasMfu = page.some((event) => event.mfu);
		const updateMethod = () => {
			const mfu =
				hasMfu && (rows.querySelector('[data-mfu]') || trends.querySelector('[data-mfu]'));
			method.textContent = [
				batches && BATCH_METHOD,
				energy && ENERGY_METHOD,
				mfu && MFU_METHOD,
			]
				.filter(Boolean)
				.join(' ');
			notes.hidden = !method.textContent;
		};
		updateMethod();
		if (hasMfu && trends.childElementCount) {
			trends.addEventListener('change', updateMethod, { signal: pageCharts.signal });
		}
		range.textContent = controls.hidden ? '' : `${start + 1}–${end} of ${visible.length}`;
		const singlePage = visible.length <= PAGE_SIZE;
		previous.hidden = singlePage;
		next.hidden = singlePage;
		previous.disabled = start === 0;
		next.disabled = end === visible.length;
	};
	const applyFilter = () => {
		const option = FILTERS.find(([label]) => label === filter.value);
		visible = option ? events.filter(option[1]) : events;
	};
	const restorePage = () => {
		const query = new URLSearchParams(site.location.search);
		const saved = sharedOption(query, 'historyFilter');
		const index = saved
			? Array.from(filter.options).findIndex(({ value }) => value === saved)
			: 0;
		filter.selectedIndex = Math.max(0, index);
		applyFilter();
		const page = Number(sharedOption(query, 'historyPage'));
		const start = (page - 1) * PAGE_SIZE;
		render(Number.isInteger(page) && start > 0 && start < visible.length ? start : 0);
	};
	const navigate = (start: number) => {
		render(start);
		const url = new URL(site.location.href);
		setOption(url.searchParams, 'historyPage', start > 0 && start / PAGE_SIZE + 1);
		setOption(url.searchParams, 'historyFilter', filter.selectedIndex > 0 && filter.value);
		replaceLink(site, url);
	};
	const turn = (offset: number, button: HTMLButtonElement, other: HTMLButtonElement) => {
		navigate(pageStart + offset);
		if (button.disabled) {
			other.focus();
		}
	};
	previous.addEventListener('click', () => turn(-PAGE_SIZE, previous, next));
	next.addEventListener('click', () => turn(PAGE_SIZE, next, previous));
	filter.addEventListener('change', () => {
		applyFilter();
		navigate(0);
	});
	return (history?: FitHistory, choice?: HistoryChoice) => {
		events = history?.events ?? [];
		if (events.length) {
			doc.querySelectorAll<HTMLElement>('#history .timeline > li').forEach((row, index) => {
				const event = events[index];
				if (
					event?.configuration !== undefined &&
					row.dataset.configuration === String(event.configuration) &&
					row.querySelector('time')?.dateTime === historyDate(event)
				) {
					runIds.set(event, row.id);
				}
			});
		}
		const current = events.find(({ status }) => status === 'current');
		const testedVersion = choice?.testedVersion;
		currentTested = !!testedVersion && (!current?.build || current.build === testedVersion);
		visible = events;
		historyController.abort();
		historyController = new AbortController();
		groups = trendGroups(events, { includeSingles: true });
		explainRecipe(recipe, current, events, choice);
		showConfigurations(configurations, history, historyController.signal);
		if (history) {
			rememberDisclosure(notes, 'notes', historyController.signal);
		} else {
			notes.open = false;
		}
		const [first] = events;
		shared =
			!!first &&
			events.every(
				(event) =>
					event.checkpoint === history?.checkpoint &&
					event.revision === first.revision &&
					event.modelScope === first.modelScope
			);
		revision.textContent = shared ? 'Revision: ' : '';
		if (shared) {
			appendRevision(revision, first);
		}
		controls.hidden = events.length <= PAGE_SIZE;
		filter.replaceChildren();
		if (!controls.hidden) {
			const add = (label: string) => {
				const option = doc.createElement('option');
				option.textContent = label;
				filter.append(option);
			};
			add('All entries');
			for (const [label, matches] of FILTERS) {
				if (events.some(matches) && !events.every(matches)) {
					add(label);
				}
			}
			filter.hidden = filter.length === 1;
		}
		if (events.length) {
			restorePage();
			site.addEventListener(
				'popstate',
				() => {
					const params = new URLSearchParams(site.location.search);
					const page = Number(sharedOption(params, 'historyPage') ?? 1);
					const label = sharedOption(params, 'historyFilter') ?? '';
					if (
						page !== pageStart / PAGE_SIZE + 1 ||
						label !== (filter.selectedIndex > 0 ? filter.value : '')
					) {
						restorePage();
					}
				},
				{ signal: historyController.signal }
			);
		} else {
			pageCharts.abort();
			trends.replaceChildren();
			performance.hidden = true;
			failed.replaceChildren();
			rows.replaceChildren();
			notes.hidden = true;
			method.textContent = '';
			range.textContent = '';
		}
	};
}

function showComparisons(container: HTMLElement, comparisons: FitHistory['comparisons']) {
	const doc = container.ownerDocument;
	container.replaceChildren();
	let target = container;
	if (comparisons.length > 1) {
		const details = doc.createElement('details');
		const summary = doc.createElement('summary');
		summary.textContent = 'Compare configurations';
		details.append(summary);
		container.append(details);
		rememberDisclosure(details, 'compare');
		target = details;
	}
	for (const comparison of comparisons) {
		const p = doc.createElement('p');
		p.className = 'mb-2 last:mb-4';
		if (typeof comparison === 'string') {
			p.textContent = comparison;
		} else {
			const { label, source, gpu, workload } = comparison;
			p.append(`${label}. Matched weights: ${source.checkpoint} at `);
			appendRevision(p, source, true);
			p.append(` on ${gpu ?? 'the same GPUs'}.`);
			if (workload) {
				p.append(` ${workload}.`);
			}
		}
		target.append(p);
	}
}

export function setupHistoryMeasurements(doc: Document, site: Window, retryFocus: HTMLElement) {
	const comparisons = element(doc, 'history-comparisons');
	const status = element(doc, 'history-status');
	const retry = element(doc, 'history-retry');
	const timeline = setupTimeline(doc, site);
	let current: HistoryChoice | undefined;
	let request: AbortController | undefined;
	const load = async () => {
		if (!current || request) {
			return;
		}
		const { id, checkpoint } = current;
		const controller = new AbortController();
		request = controller;
		retry.hidden = true;
		status.textContent = 'Loading recipe history…';
		try {
			const response = await site.fetch(`/recipe-history/${encodeURIComponent(id)}.json`, {
				signal: AbortSignal.any([controller.signal, AbortSignal.timeout(LOAD_TIMEOUT)]),
			});
			if (!response.ok) {
				throw new Error('History unavailable');
			}
			const history: FitHistory = await response.json();
			if (request !== controller) {
				return;
			}
			if (history.selection !== id || history.checkpoint !== checkpoint) {
				throw new Error('Mismatched recipe history');
			}
			timeline(history, current);
			showComparisons(comparisons, history.comparisons);
			status.textContent = history.events.length ? '' : 'No changes or tests recorded yet.';
		} catch {
			if (request === controller) {
				request = undefined;
				status.textContent = 'Could not load this recipe’s history.';
				retry.hidden = false;
			}
		}
	};
	retry.addEventListener('click', () => {
		retryFocus.focus();
		void load();
	});
	const select = (choice?: HistoryChoice) => {
		request?.abort();
		request = undefined;
		current = choice;
		timeline();
		comparisons.replaceChildren();
		retry.hidden = true;
		status.textContent = '';
	};
	return { select, load };
}
