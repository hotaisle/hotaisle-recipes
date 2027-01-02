import type { HistoryEvent } from '@/lib/fit-history.ts';
import { benchmarkPrecision, historyDate } from '@/lib/fit-history.ts';
import { workloadKey } from '@/lib/fit-trends.ts';
import { mi300xPrice } from '@/lib/model-fit.ts';

export const COST_HEADER = 'Cost / 1M output tokens';
export const COST_METHOD =
	'Estimates use today’s VM rate for 1, 2 or 4 GPUs and the bare metal rate per 8 GPUs. They assume sustained throughput and exclude startup, idle time and rental minimums.';
const HARDWARE = /^(?<count>\d+) × MI300X$/u;
const USD = new Intl.NumberFormat('en-US', {
	style: 'currency',
	currency: 'USD',
	minimumFractionDigits: 3,
	maximumFractionDigits: 3,
});
const PERCENT = new Intl.NumberFormat('en-US', { style: 'percent', maximumFractionDigits: 1 });

export function mi300xCount(gpu: string) {
	return Number(HARDWARE.exec(gpu)?.groups?.count);
}

// Historical runs can use a different GPU count than the page’s selected rental.
export function outputCost(gpu: string | number | null | undefined, rate: string | number) {
	const count = typeof gpu === 'string' ? mi300xCount(gpu) : gpu;
	const nodes = count === 16 ? 2 : 1;
	const price = mi300xPrice(count ? count / nodes : null);
	const tokens = typeof rate === 'string' ? Number(rate.replaceAll(',', '')) : rate;
	if (!(price && Number.isFinite(tokens) && tokens > 0)) {
		return;
	}
	const cost = (price.hourly * nodes * 10_000) / (3600 * tokens);
	return cost < 0.001 ? '<$0.001' : USD.format(cost);
}

interface Sample {
	event: HistoryEvent;
	value: number;
}

function costWindows(samples: Sample[]) {
	const groups = new Map<string, { first: Sample; last: Sample }>();
	for (const sample of samples) {
		const { event, value } = sample;
		const { checkpoint, revision, engine, gpu, bareMetal, context } = event;
		const workload = workloadKey(event);
		if (!gpu || bareMetal === undefined || !workload || revision === 'Unpinned' || value <= 0) {
			continue;
		}
		const key = JSON.stringify([
			checkpoint,
			revision,
			engine,
			gpu,
			bareMetal,
			benchmarkPrecision(event),
			context,
			workload,
		]);
		const group = groups.get(key);
		if (!group) {
			groups.set(key, { first: sample, last: sample });
			continue;
		}
		const time = Date.parse(historyDate(event));
		if (time < Date.parse(historyDate(group.first.event))) {
			group.first = sample;
		}
		if (time > Date.parse(historyDate(group.last.event))) {
			group.last = sample;
		}
	}
	return groups.values();
}

interface CostTrend {
	change: string;
	first: HistoryEvent;
	from: string;
	last: HistoryEvent;
	to: string;
}

// Input is one visible batch size. Versions and launch settings may change between runs.
export function costTrends(samples: Sample[]) {
	const trends: CostTrend[] = [];
	for (const { first, last } of costWindows(samples)) {
		if (first === last) {
			continue;
		}
		const from = outputCost(first.event.gpu, first.value);
		const to = outputCost(last.event.gpu, last.value);
		if (from && to) {
			// At a fixed hourly price, cost moves inversely to throughput. Don't divide rounded prices.
			const difference = first.value / last.value - 1;
			const magnitude = Math.abs(difference);
			const percent = magnitude < 0.0005 ? '<0.1%' : PERCENT.format(magnitude);
			const change = difference
				? `${percent} ${difference < 0 ? 'lower' : 'higher'}`
				: 'No change';
			trends.push({ first: first.event, last: last.event, from, to, change });
		}
	}
	return trends;
}
