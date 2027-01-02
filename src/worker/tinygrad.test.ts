import { expect, test } from 'bun:test';
import type { UpstreamResults } from '@/lib/tinygrad-results.ts';
import { resultNote, snapshot } from '@/lib/tinygrad-results.ts';
import { parsePullRequest, TinygradResults } from './tinygrad.ts';

const prior = {
	...snapshot,
	head: 'b'.repeat(40),
	updatedAt: '2027-01-01T00:00:00Z',
	scores: [
		{
			scoreRevision: 'b'.repeat(40),
			scoreDate: '2027-01-01T00:00:00Z',
			hardware: '6× R9700 · 210 W',
			seed: 1234,
			training: 295.23,
			command: 407,
			canonical: 3.277,
			raw: 3.2787,
		},
	],
};
const body = `Other measurements: 55.0s
| 8x AMD MI300X (\u0060--seed 42\u0060) | \u0060gfx942\u0060 (CDNA3) | \u0060DEV=AMD\u0060 (unthrottled) | **28.22s (0.47m)** | 2m 51s | **3.2795** (3.2811 raw) |
| 6x AMD Radeon AI PRO R9700 (\u0060--seed 1234\u0060) | \u0060gfx1201\u0060 (RDNA4) | \u0060DEV=AMD AM_POWER_LIMIT=210\u0060 | **295.23s (4.92m)** | 6m 47s | **3.2770** (3.2787 raw) |`;
const record = {
	number: 45,
	body,
	state: 'open',
	merged: false,
	head: { sha: 'c'.repeat(40) },
	updated_at: '2027-01-03T00:00:00Z',
};

test('reads the benchmark table, not the summary or the CLI wall time', () => {
	const result = parsePullRequest(record, prior);
	expect(result.scores).toEqual([
		{
			scoreRevision: record.head.sha,
			scoreDate: record.updated_at,
			hardware: '8× MI300X',
			seed: 42,
			training: 28.22,
			command: 171,
			canonical: 3.2795,
			raw: 3.2811,
		},
		...prior.scores,
	]);
});

test('a commit without new benchmark numbers does not claim the previous measurements', () => {
	const measured = parsePullRequest(record, snapshot);
	const next = parsePullRequest(
		{ ...record, head: { sha: 'a'.repeat(40) }, updated_at: '2027-01-04T00:00:00Z' },
		measured
	);
	expect(next.head).toBe('a'.repeat(40));
	expect(next.scores).toEqual(measured.scores);
});

test('reordered results preserve each seed when only a different GPU was retested', () => {
	const measured = parsePullRequest(record, snapshot);
	const reordered = body.split('\n').reverse().join('\n');
	const head = 'd'.repeat(40);
	const edited = { ...record, head: { sha: head }, body: reordered };
	const same = parsePullRequest(edited, measured);
	expect(same.scores).toEqual([...measured.scores].reverse());
	const changed = parsePullRequest(
		{ ...edited, body: reordered.replace('295.23s', '290.22s') },
		same
	);
	expect(changed.scores[0].scoreRevision).toBe(head);
	expect(changed.scores[1]).toEqual(measured.scores[0]);
	expect(resultNote(changed)).toContain('8× MI300X, seed 42: cccccccc');
	expect(resultNote(changed)).toContain('6× R9700 · 210 W, seed 1234: dddddddd');
});

test('tracks the bold Unicode GPU counts used by the revised MI300X and R9700 scorecard', () => {
	const result = parsePullRequest(
		{
			...record,
			body: body.replaceAll(
				/(?<count>\d)x AMD (?<gpu>.*?) \|/gu,
				'**$<count>× AMD $<gpu>** |'
			),
		},
		prior
	);
	expect(result.stale).toBe(false);
	expect(result.scores).toMatchObject([
		{ hardware: '8× MI300X', seed: 42, training: 28.22, scoreRevision: record.head.sha },
		{ hardware: '6× R9700 · 210 W', command: 407, scoreRevision: prior.head },
	]);
});

test('changed format at closure keeps last valid scores attributed to the correct revision', () => {
	for (const text of [
		body.replace('3.2811', 'missing'),
		body.replace('gfx942', 'gfx1201'),
		`${body}\n${body}`,
		'',
	]) {
		const result = parsePullRequest({ ...record, body: text, state: 'closed' }, snapshot);
		expect(result).toMatchObject({
			state: 'closed',
			stale: true,
			scores: snapshot.scores,
			head: record.head.sha,
		});
	}
});

test('reads bootstrap one shared alarm and never restart synchronization after a merge', async () => {
	let stored: UpstreamResults = prior;
	let alarm: number | null = null;
	const scheduled: number[] = [];
	const results = new TinygradResults({
		storage: {
			kv: {
				get: () => stored,
				put: (_key, value) => {
					stored = value;
				},
			},
			getAlarm: () => Promise.resolve(alarm),
			setAlarm: (at) => {
				scheduled.push(at);
				alarm = at;
				return Promise.resolve();
			},
		},
	});
	expect(await (await results.fetch()).json()).toEqual(snapshot);
	stored = { ...snapshot, stale: true, scores: prior.scores };
	expect(await (await results.fetch()).json()).toEqual(snapshot);
	stored = { ...stored, updatedAt: record.updated_at };
	expect(await (await results.fetch()).json()).toEqual(stored);
	expect(scheduled).toHaveLength(1);
	stored = parsePullRequest({ ...record, merged: true, state: 'closed' }, prior);
	alarm = null;
	await results.alarm();
	expect(await (await results.fetch()).json()).toMatchObject({
		state: 'merged',
		scores: [{ scoreRevision: record.head.sha }, { scoreRevision: prior.head }],
	});
	expect(alarm).toBeNull();
});
