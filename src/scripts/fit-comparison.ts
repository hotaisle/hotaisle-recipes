import { comparisonBatches, comparisonPlot } from '@/lib/fit-chart-data.ts';
import type { HistoryEvent } from '@/lib/fit-history.ts';
import { historyDate } from '@/lib/fit-history.ts';
import { formatMfu, MFU_HEADER } from '@/lib/mfu.ts';
import { metricLink } from '@/scripts/fit-element.ts';

type Batches = ReturnType<typeof comparisonBatches>;
type CreateRun = (
	event: HistoryEvent,
	settings: string
) => { item: HTMLLIElement; point: HTMLElement };

const PATCH_SUFFIX = ' (patched)';
const TOKENS = new Intl.NumberFormat('en-US');
const OUTPUT = 'Throughput';
const POWER = 'GPU power';
const ENERGY = 'Energy/token';
const MEASURED = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });

function launchSettings(event: HistoryEvent) {
	const patched = event.build?.endsWith(PATCH_SUFFIX);
	const build = patched ? event.build?.slice(0, -PATCH_SUFFIX.length) : event.build;
	return [
		event.engine,
		event.gpu,
		event.precision,
		event.bareMetal ? 'Bare metal' : 'VM',
		event.context ? `Max context: ${TOKENS.format(event.context)} tokens` : undefined,
		`Build ${build}`,
		patched ? 'Patched build' : undefined,
	];
}

// Put shared launch settings above the plot; only show differences beside each run.
function comparisonContext(groups: HistoryEvent[][], remaining: Set<HistoryEvent>) {
	const runs: { event: HistoryEvent; parts: (string | undefined)[] }[] = [];
	for (const group of groups) {
		for (const event of group) {
			if (remaining.delete(event)) {
				runs.push({ event, parts: launchSettings(event) });
			}
		}
	}
	runs.sort((a, b) => Date.parse(historyDate(b.event)) - Date.parse(historyDate(a.event)));
	const first = runs[0].parts;
	const shared = first.map((part, i) => part && runs.every(({ parts }) => parts[i] === part));
	const common = first.filter((_, i) => shared[i]).join(' · ');
	const lines = [common, groups[0][0].workload ?? ''].filter(Boolean);
	return { runs, shared, lines };
}

function hasSharedBatch(batches: Batches) {
	for (const samples of batches.values()) {
		if (samples.length > 1) {
			return true;
		}
	}
	return false;
}

function batchControls(
	doc: Document,
	name: string,
	batches: Batches,
	sustained: boolean,
	restored?: HistoryEvent
) {
	const field = doc.createElement('fieldset');
	const legend = doc.createElement('legend');
	legend.textContent = sustained ? 'Concurrent requests' : 'Requests per batch';
	const choices = doc.createElement('div');
	field.append(legend, choices);
	const counts = [...batches.keys()].sort((a, b) => a - b);
	// Prefer the widest coverage, then the largest batch when coverage is equal.
	let selected = counts.reduce((a, b) =>
		(batches.get(a)?.length ?? 0) > (batches.get(b)?.length ?? 0) ? a : b
	);
	if (restored && !batches.get(selected)?.some(({ event }) => event === restored)) {
		selected = restored.throughput?.[0][0] ?? selected;
	}
	for (const count of counts) {
		const label = doc.createElement('label');
		const input = doc.createElement('input');
		input.type = 'radio';
		input.className = 'sr-only';
		input.name = name;
		input.value = String(count);
		input.checked = count === selected;
		label.append(input, String(count));
		choices.append(label);
	}
	field.hidden = counts.length === 1;
	return { field, selected };
}

function readingCell(point: HTMLElement, name: string, unit: string) {
	const doc = point.ownerDocument;
	const cell = doc.createElement('div');
	cell.className = 'fit-reading';
	const label = doc.createElement('span');
	label.textContent = name;
	const value = doc.createElement('strong');
	const difference = doc.createElement('span');
	difference.className = 'fit-difference';
	cell.append(label, value, difference);
	const price = name === OUTPUT ? doc.createElement('span') : null;
	const mfu = name === OUTPUT ? doc.createElement('span') : null;
	if (price && mfu) {
		price.className = 'fit-price';
		mfu.className = 'fit-mfu';
		cell.append(price, mfu);
	}
	point.append(cell);
	return (sample?: { text: string; delta: string; cost?: string; mfu?: string }) => {
		value.textContent = sample ? `${sample.text} ${unit}` : '—';
		difference.textContent = sample?.delta ?? '';
		if (price && mfu) {
			price.textContent = sample?.cost ? `${sample.cost} / 1M tokens` : '';
			if (sample?.mfu) {
				mfu.replaceChildren(metricLink(doc, 'mfu', MFU_HEADER), ` ${sample.mfu}`);
			} else {
				mfu.replaceChildren();
			}
		}
	};
}

function comparisonRow(doc: Document, { item, point }: ReturnType<CreateRun>) {
	const track = doc.createElement('span');
	track.className = 'fit-dot-track';
	track.setAttribute('aria-hidden', 'true');
	point.append(track);
	return {
		item,
		track,
		output: readingCell(point, OUTPUT, 'tokens/s'),
		watts: readingCell(point, POWER, 'W'),
		joules: readingCell(point, ENERGY, 'J/token'),
	};
}

function plotHeader(doc: Document) {
	const header = doc.createElement('div');
	header.className = 'fit-plot-head';
	header.setAttribute('aria-hidden', 'true');
	const label = doc.createElement('span');
	label.textContent = 'Run';
	const axis = doc.createElement('span');
	axis.className = 'fit-dot-axis';
	header.append(label, axis);
	for (const title of [OUTPUT, POWER, ENERGY]) {
		const name = doc.createElement('span');
		name.textContent = title;
		header.append(name);
	}
	return { header, axis };
}

function comparisonPanel(doc: Document, field: HTMLFieldSetElement, contextLines: string[]) {
	const article = doc.createElement('article');
	article.className = 'fit-comparison';
	const controls = doc.createElement('header');
	const context = doc.createElement('div');
	context.className = 'text-muted-foreground';
	for (const line of contextLines) {
		const p = doc.createElement('p');
		p.textContent = line;
		context.append(p);
	}
	controls.append(context, field);
	const toolbar = doc.createElement('div');
	toolbar.className = 'fit-plot-heading';
	const title = doc.createElement('h4');
	title.setAttribute('aria-live', 'polite');
	const coverage = doc.createElement('p');
	coverage.className = 'text-muted-foreground';
	const label = doc.createElement('label');
	const earlier = doc.createElement('input');
	earlier.type = 'checkbox';
	earlier.defaultChecked = true;
	const caption = doc.createTextNode('');
	label.append(earlier, caption);
	toolbar.append(title, label, coverage);
	const plot = plotHeader(doc);
	const changes = doc.createElement('div');
	changes.className = 'fit-cost-trends';
	const list = doc.createElement('ol');
	article.append(controls, toolbar, changes, plot.header, list);
	return { article, title, coverage, earlier, label, caption, changes, plot, list };
}

function showCostTrends(target: HTMLElement, trends: ReturnType<typeof comparisonPlot>['trends']) {
	target.replaceChildren();
	if (!trends.length) {
		return;
	}
	const doc = target.ownerDocument;
	const heading = doc.createElement('h5');
	heading.textContent = 'Cost per 1M output tokens, first to latest shown';
	target.append(heading);
	for (const { first, last, from, to, change } of trends) {
		const row = doc.createElement('div');
		const label = doc.createElement('span');
		const hardware = `${first.gpu}, ${first.bareMetal ? 'bare metal' : 'VM'}`;
		const configs =
			first.configuration && last.configuration && first.configuration !== last.configuration
				? ` · Config ${first.configuration} → ${last.configuration}`
				: '';
		label.textContent = hardware + configs;
		const dates = doc.createElement('span');
		dates.className = 'text-muted-foreground';
		dates.textContent = MEASURED.formatRange(
			Date.parse(historyDate(first)),
			Date.parse(historyDate(last))
		);
		label.append(dates);
		const prices = doc.createElement('span');
		prices.textContent = `${from} → ${to}`;
		const delta = doc.createElement('strong');
		delta.textContent = change;
		row.append(label, prices, delta);
		target.append(row);
	}
}

function draw(
	panel: ReturnType<typeof comparisonPanel>,
	rows: Map<HistoryEvent, ReturnType<typeof comparisonRow>>,
	batches: Batches,
	count: number
) {
	const samples = batches.get(count);
	if (!samples) {
		return;
	}
	const { article, title, coverage, label, caption, earlier, plot, list } = panel;
	const older = samples.reduce((total, point) => total + Number(point.earlier), 0);
	const showAll = samples.length - older === 1;
	label.hidden = !older || showAll;
	caption.data = `Include ${older} earlier ${older === 1 ? 'run' : 'runs'}`;
	const { reference, points, ticks, trends } = comparisonPlot(
		samples,
		showAll || earlier.checked
	);
	showCostTrends(panel.changes, trends);
	const { sustained } = points[0].event;
	const batch = `${count} ${sustained ? 'concurrent ' : ''}${count === 1 ? 'request' : 'requests'}`;
	title.textContent = `Output tokens per second at ${batch}`;
	coverage.hidden = samples.length === rows.size;
	if (!coverage.hidden) {
		const size = sustained ? 'concurrency' : 'batch size';
		coverage.textContent = `${samples.length} of ${rows.size} runs measured at this ${size}.`;
	}
	list.setAttribute('aria-label', `Runs at ${batch}, newest first`);
	article.toggleAttribute('data-single', points.length === 1);
	const hasMfu = points.some(({ event }) => event.mfu?.[count] !== undefined);
	article.toggleAttribute('data-mfu', hasMfu);
	article.toggleAttribute(
		'data-energy',
		points.some(({ watts, joules }) => watts || joules)
	);
	plot.axis.replaceChildren();
	for (const tick of ticks) {
		const mark = article.ownerDocument.createElement('span');
		mark.textContent = tick;
		plot.axis.append(mark);
	}
	for (const { item } of rows.values()) {
		item.hidden = true;
	}
	for (const { event, text, position, delta, watts, joules, cost } of points) {
		const row = rows.get(event);
		if (!row) {
			continue;
		}
		row.item.hidden = false;
		row.track.style.setProperty('--position', position);
		const baseline = event === reference;
		row.item.toggleAttribute('data-baseline', baseline);
		row.output({
			text,
			cost,
			mfu: hasMfu ? formatMfu(event.mfu?.[count]) : undefined,
			delta: baseline ? 'Reference' : delta,
		});
		row.watts(watts);
		row.joules(joules);
	}
}

export function showComparison(
	target: HTMLElement,
	groups: HistoryEvent[][],
	remaining: Set<HistoryEvent>,
	signal: AbortSignal,
	createRun: CreateRun
) {
	const batches = comparisonBatches(groups, remaining);
	if (!hasSharedBatch(batches)) {
		return false;
	}
	const doc = target.ownerDocument;
	const name = `fit-plot-${target.childElementCount}-batch`;
	const { runs, shared, lines } = comparisonContext(groups, remaining);
	const rows = new Map<HistoryEvent, ReturnType<typeof comparisonRow>>();
	let restored: HistoryEvent | undefined;
	for (const { event, parts } of runs) {
		const settings = parts.filter((part, index) => part && !shared[index]).join(' · ');
		const row = comparisonRow(doc, createRun(event, settings));
		rows.set(event, row);
		if (!restored && row.item.querySelector('details[open]')) {
			restored = event;
		}
	}
	const sustained = !!runs[0].event.sustained;
	const { field, selected } = batchControls(doc, name, batches, sustained, restored);
	const panel = comparisonPanel(doc, field, lines);
	const { article, earlier, list } = panel;
	for (const { item } of rows.values()) {
		list.append(item);
	}
	let count = selected;
	const update = () => draw(panel, rows, batches, count);
	const site = doc.defaultView;
	field.addEventListener(
		'change',
		({ target: input }) => {
			if (site && input instanceof site.HTMLInputElement) {
				count = Number(input.value);
				update();
			}
		},
		{ signal }
	);
	earlier.addEventListener('change', update, { signal });
	update();
	target.append(article);
	return true;
}
