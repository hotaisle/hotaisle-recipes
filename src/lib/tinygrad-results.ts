export const upstreamFeed = '/api/tinygrad';
export const upstreamSource = 'https://git.tinygrad.win/geohot/tinygrad/pulls/45';

export interface Score {
	canonical: number;
	command: number;
	hardware: string;
	raw: number;
	seed: number;
	training: number;
}

export interface UpstreamResults {
	checkedAt: string;
	head: string;
	scores: (Score & { scoreDate: string; scoreRevision: string })[];
	stale: boolean;
	state: 'open' | 'closed' | 'merged';
	updatedAt: string;
}

const revision = 'bdcf5c1a6066c8f73d5b5596d521a6b250703f24';
const updated = '2027-01-02T19:36:30Z';
export const snapshot: UpstreamResults = {
	state: 'open',
	head: revision,
	updatedAt: updated,
	checkedAt: '2027-01-02T21:13:01Z',
	stale: false,
	scores: [
		{
			scoreRevision: revision,
			scoreDate: updated,
			hardware: '8× MI300X',
			seed: 1234,
			training: 29.1,
			command: 178,
			canonical: 3.2791,
			raw: 3.2808,
		},
		{
			scoreRevision: revision,
			scoreDate: updated,
			hardware: '8× MI300X',
			seed: 42,
			training: 29.2,
			command: 171,
			canonical: 3.2778,
			raw: 3.2795,
		},
		{
			scoreRevision: revision,
			scoreDate: updated,
			hardware: '6× R9700 · 210 W',
			seed: 1234,
			training: 296.02,
			command: 408,
			canonical: 3.2765,
			raw: 3.2782,
		},
	],
};

export const scoreLabels = ['Seed', 'Training', 'Python wall', 'Canonical loss', 'Raw loss'];

export function scoreCells(row: Score) {
	return [
		row.hardware,
		String(row.seed),
		`${row.training.toFixed(2)} s`,
		`${row.command} s`,
		row.canonical.toFixed(4),
		row.raw.toFixed(4),
	];
}

export function resultNote(result: UpstreamResults) {
	const sources = result.scores.map(
		(row) => `${row.scoreRevision.slice(0, 8)} (${row.scoreDate.slice(0, 10)})`
	);
	const attribution = sources.every((source) => source === sources[0])
		? sources[0]
		: result.scores
				.map((row, index) => `${row.hardware}, seed ${row.seed}: ${sources[index]}`)
				.join('; ');
	const label = `PR ${result.state} at ${result.head.slice(0, 8)} · checked ${result.checkedAt.slice(0, 16).replace('T', ' ')} UTC · results from ${attribution}.`;
	return result.stale
		? `${label} The latest table could not be read. Showing the last complete results.`
		: label;
}
