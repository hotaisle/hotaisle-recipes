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

const revision = '1cb29ec5a42afe9e356663d7e61f5efb81e6e401';
const updated = '2027-01-02T05:11:18Z';
export const snapshot: UpstreamResults = {
	state: 'open',
	head: revision,
	updatedAt: updated,
	checkedAt: '2027-01-02T08:45:34Z',
	stale: false,
	scores: [
		{
			scoreRevision: revision,
			scoreDate: updated,
			hardware: '8× MI300X',
			seed: 1234,
			training: 29.48,
			command: 173,
			canonical: 3.2774,
			raw: 3.2791,
		},
		{
			scoreRevision: revision,
			scoreDate: updated,
			hardware: '8× MI300X',
			seed: 42,
			training: 29.4,
			command: 171,
			canonical: 3.2795,
			raw: 3.2811,
		},
		{
			scoreRevision: revision,
			scoreDate: updated,
			hardware: '6× R9700 · 210 W',
			seed: 1234,
			training: 295.23,
			command: 407,
			canonical: 3.277,
			raw: 3.2787,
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
