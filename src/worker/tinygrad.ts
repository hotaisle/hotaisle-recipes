import type { Score, UpstreamResults } from '@/lib/tinygrad-results.ts';
import { snapshot } from '@/lib/tinygrad-results.ts';
import { isRecord, readBoundedJson } from './form-request.ts';

const endpoint = 'https://git.tinygrad.win/api/v1/repos/geohot/tinygrad/pulls/45';
const interval = 60 * 60 * 1000;
const key = 'results';
const revision = /^[a-f\d]{40}$/u;
const hardware = /^(?<model>8x AMD MI300X|6x AMD Radeon AI PRO R9700) \(--seed (?<seed>\d+)\)$/u;
const seconds = /^(?<seconds>\d+(?:\.\d+)?)s(?: \([\d.]+m\))?$/u;
const wall = /^(?:(?<minutes>\d+)m )?(?<seconds>\d+(?:\.\d+)?)s$/u;
const loss = /^(?<canonical>\d+\.\d+) \((?<raw>\d+\.\d+) raw\)$/u;

function score(cells: string[]): Score | undefined {
	const [device, architecture, settings, train, command, losses] = cells;
	const model = hardware.exec(device)?.groups;
	const trainTime = seconds.exec(train)?.groups;
	const elapsed = wall.exec(command)?.groups;
	const validation = loss.exec(losses)?.groups;
	if (!(model && trainTime && elapsed && validation)) {
		return;
	}
	const mi300 = model.model === '8x AMD MI300X';
	if (
		architecture !== (mi300 ? 'gfx942 (CDNA3)' : 'gfx1201 (RDNA4)') ||
		settings !== (mi300 ? 'DEV=AMD (unthrottled)' : 'DEV=AMD AM_POWER_LIMIT=210')
	) {
		return;
	}
	const row = {
		hardware: mi300 ? '8× MI300X' : '6× R9700 · 210 W',
		seed: Number(model.seed),
		training: Number(trainTime.seconds),
		command: Number(elapsed.minutes ?? 0) * 60 + Number(elapsed.seconds),
		canonical: Number(validation.canonical),
		raw: Number(validation.raw),
	};
	if (
		Number.isSafeInteger(row.seed) &&
		[row.training, row.command, row.canonical, row.raw].every(
			(value) => Number.isFinite(value) && value > 0
		) &&
		row.command >= row.training
	) {
		return row;
	}
}

function readTable(body: string) {
	const scores: Score[] = [];
	const seen = new Set<string>();
	for (const line of body.split('\n')) {
		if (
			!(
				line.trimStart().startsWith('|') &&
				(line.includes('MI300X') || line.includes('R9700'))
			)
		) {
			continue;
		}
		const cells = line
			.replaceAll('`', '')
			.replaceAll('**', '')
			.replaceAll('×', 'x')
			.split('|')
			.slice(1, -1)
			.map((cell) => cell.trim());
		const row = cells.length === 6 && score(cells);
		if (!row || seen.has(`${row.hardware}:${row.seed}`)) {
			return;
		}
		seen.add(`${row.hardware}:${row.seed}`);
		scores.push(row);
	}
	if (scores.some((row) => row.hardware === '8× MI300X')) {
		return scores;
	}
}

export function parsePullRequest(data: unknown, previous: UpstreamResults): UpstreamResults {
	if (
		!(
			isRecord(data) &&
			data.number === 45 &&
			(data.state === 'open' || data.state === 'closed') &&
			typeof data.merged === 'boolean' &&
			isRecord(data.head) &&
			typeof data.head.sha === 'string' &&
			revision.test(data.head.sha) &&
			typeof data.updated_at === 'string' &&
			Number.isFinite(Date.parse(data.updated_at))
		)
	) {
		throw new Error('Invalid tinygrad PR response');
	}
	const rows = typeof data.body === 'string' ? readTable(data.body) : undefined;
	const head = data.head.sha;
	const updatedAt = data.updated_at;
	// A new commit, reordered table or another device's result isn't a new run.
	const scores = rows?.map((row) => {
		const saved = previous.scores.find(
			(entry) => entry.hardware === row.hardware && entry.seed === row.seed
		);
		if (
			saved &&
			saved.training === row.training &&
			saved.command === row.command &&
			saved.raw === row.raw &&
			saved.canonical === row.canonical
		) {
			return saved;
		}
		return { ...row, scoreRevision: head, scoreDate: updatedAt };
	});
	return {
		head,
		state: data.merged ? 'merged' : data.state,
		updatedAt,
		checkedAt: new Date().toISOString(),
		scores: scores ?? previous.scores,
		stale: !scores,
	};
}

interface ResultStorage {
	getAlarm: () => Promise<number | null>;
	kv: {
		get: (key: string) => UpstreamResults | undefined;
		put: (key: string, value: UpstreamResults) => void;
	};
	setAlarm: (time: number) => Promise<void>;
}

// One alarm shared across regions. Requests read the stored result, never a user-supplied URL.
export class TinygradResults {
	private readonly storage: ResultStorage;

	constructor({ storage }: { storage: ResultStorage }) {
		this.storage = storage;
	}

	private current() {
		const saved = this.storage.kv.get(key);
		// A deployment can include a more recent verified scorecard than the last alarm.
		if (saved?.state !== 'open') {
			return saved ?? snapshot;
		}
		const age = Date.parse(snapshot.updatedAt) - Date.parse(saved.updatedAt);
		// An older parser could store the new head with the previous score table.
		return age > 0 || (age === 0 && saved.stale && saved.head === snapshot.head)
			? snapshot
			: saved;
	}

	async fetch() {
		const data = this.current();
		if (data.state === 'open') {
			const scheduled = await this.storage.getAlarm();
			if (scheduled === null || scheduled > Date.now() + interval) {
				await this.storage.setAlarm(Date.now());
			}
		}
		return Response.json(data, { headers: { 'Cache-Control': 'public, max-age=300' } });
	}

	async alarm() {
		let current = this.current();
		if (current.state !== 'open') {
			return;
		}
		try {
			const response = await fetch(endpoint, {
				redirect: 'manual',
				signal: AbortSignal.timeout(10_000),
			});
			if (!response.ok) {
				throw new Error(`tinygrad PR returned ${response.status}`);
			}
			const next = parsePullRequest(await readBoundedJson(response, 128 * 1024), current);
			this.storage.kv.put(key, next);
			current = next;
		} finally {
			if (current.state === 'open') {
				await this.storage.setAlarm(Date.now() + interval);
			}
		}
	}
}
