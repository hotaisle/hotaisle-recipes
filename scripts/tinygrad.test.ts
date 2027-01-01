import { describe, expect, test } from 'bun:test';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { trainingSteps } from '../src/lifecycle/training.ts';
import { digest, info, rows, runner as runnerPath } from '../src/training.ts';

const runner = join(import.meta.dirname, '../public', runnerPath);
const rentalOrTrainingCommand = /--json (?:vm|bm) (?:delete|provision|reserve)|bash train\.sh \d/u;
const plan = `=== Modded-NanoGPT tinygrad on 8x AMD (gfx942) ===
Total steps=1200, total_tokens=330.6M, D=768
  s0_main   :  322 steps | gbs= 131072 (ga=1) | P=10240
  s1_main   :  360 steps | gbs= 262144 (ga=1) | P=10240
  s2_p14k   :  284 steps | gbs= 393216 (ga=1) | P=14336
  s2_p24k   :  146 steps | gbs= 393216 (ga=1) | P=24576
  s3_taper  :   68 steps | gbs= 327680 (ga=1) | P=    0
  s3_full   :   20 steps | gbs= 131072 (ga=1) | P=    0`;
const progress = [
	's0_main',
	's0_main',
	's0_main',
	's1_main',
	's1_main',
	's1_main',
	's2_p14k',
	's2_p14k',
	's2_p14k',
	's2_p24k',
	's2_p24k',
	's3_full',
].map(
	(stage, i) =>
		`step ${String((i + 1) * 100).padStart(4)}/1200 (${stage.padEnd(8)}) | loss=3.3010 | train_time=  57.4s ( 47.8ms/step)`
);
const schedule = [plan, ...progress].join('\n');
const validation = '=== FINAL EVALUATION (10,485,760 FineWeb val tokens) ===';
const final = (loss: string) =>
	`FINAL RESULT | raw_val_loss=3.2793 | canon_val_loss=${loss} | train_time=57.40s (0.96m) | total_wall=300.47s`;

describe('tinygrad benchmark validation', () => {
	test('keeps only distinct gfx942 render nodes, regardless of property order', () => {
		const topology = [
			'gfx_target_version 90402\ndrm_render_minor 128',
			'drm_render_minor 136\ngfx_target_version 90402',
			'gfx_target_version 90402\ndrm_render_minor 128',
			'drm_render_minor 144\ngfx_target_version 120001',
			'gfx_target_version 90402',
			'drm_render_minor 152',
		];
		const result = spawnSync(
			'bash',
			[
				'-c',
				'source "$1"; render_nodes <(echo "$2") <(echo "$3") <(echo "$4") <(echo "$5") <(echo "$6") <(echo "$7")',
				'bash',
				runner,
				...topology,
			],
			{ encoding: 'utf8' }
		);
		expect(result.status, result.stderr).toBe(0);
		expect(result.stdout.trim().split('\n')).toEqual([
			'/dev/dri/renderD128',
			'/dev/dri/renderD136',
		]);
	});

	test.each([
		[[], '8'],
		[['1'], '1'],
		[['2'], '2'],
		[['4'], '4'],
		[['8'], '8'],
		[['3'], null],
		[[''], null],
		[['0'], null],
		[['1', '2'], null],
		[['1+1'], null],
	] as const)('GPU count %j', (args, expected) => {
		const result = spawnSync(
			'bash',
			['-c', 'source "$1"; shift; gpu_count "$@"', 'bash', runner, ...args],
			{ encoding: 'utf8' }
		);
		expect(result.status).toBe(expected ? 0 : 1);
		expect(result.stdout.trim()).toBe(expected ?? '');
	});

	test.each([1, 2, 4, 8])('isolates %d GPUs or rejects insufficient devices', (width) => {
		const nodes = ['renderD128', 'renderD136', 'renderD144', 'renderD152'];
		const result = spawnSync(
			'bash',
			[
				'-c',
				'source "$1"; shift; select_nodes "$@"',
				'bash',
				runner,
				String(width),
				...nodes,
			],
			{ encoding: 'utf8' }
		);
		expect(result.status).toBe(width > nodes.length ? 1 : 0);
		expect(result.stdout.trim()).toBe(
			width > nodes.length ? '' : nodes.slice(0, width).join('\n')
		);
	});

	test.each([1, 2, 4])('requires all six global batches on %d GPUs', (width) => {
		const ga = 8 / width;
		const stages = schedule.replace('8x', `${width}x`).replaceAll('ga=1', `ga=${ga}`);
		const check = (log: string) =>
			spawnSync(
				'bash',
				['-c', 'source "$1"; check_result - "$2"', 'bash', runner, String(width)],
				{
					input: [log, validation, final('3.2776')].join('\n'),
					encoding: 'utf8',
				}
			);
		const complete = check(stages);
		expect(complete.status, complete.stderr).toBe(0);
		const shortFinal = stages.replace(`131072 (ga=${ga}) | P=    0`, '131072 (ga=1) | P=    0');
		expect(check(shortFinal).status).toBe(1);
		expect(check(stages.replace('393216', String(393_216 / ga))).status).toBe(1);
	});

	test.each([
		['target', [schedule, validation, final('3.2800')], true],
		['schedule without progress', [plan, validation, final('3.2776')], false],
		[
			'missing last report',
			[plan, ...progress.slice(0, -1), validation, final('3.2776')],
			false,
		],
		[
			'missing earlier report',
			[plan, ...progress.slice(1), validation, final('3.2776')],
			false,
		],
		[
			'wrong final stage',
			[schedule.replace('(s3_full )', '(s2_p24k )'), validation, final('3.2776')],
			false,
		],
		['out-of-order evaluation', [plan, validation, ...progress, final('3.2776')], false],
		['duplicate evaluation', [schedule, validation, validation, final('3.2776')], false],
		['wrong GPU count', [schedule.replace('8x', '4x'), validation, final('3.2776')], false],
		[
			'wrong last batch',
			[
				schedule.replace('131072 (ga=1) | P=    0', '65536 (ga=1) | P=    0'),
				validation,
				final('3.2776'),
			],
			false,
		],
		[
			'wrong accumulation',
			[schedule.replace('ga=1', 'ga=2'), validation, final('3.2776')],
			false,
		],
		[
			'wrong stage length',
			[schedule.replace('322 steps', '321 steps'), validation, final('3.2776')],
			false,
		],
		['below target', [schedule, validation, final('3.2776')], true],
		['malformed loss', [schedule, validation, final('3.27oops')], false],
		['nonfinite loss', [schedule, validation, final('NaN')], false],
		[
			'truncated result',
			[schedule, validation, final('3.2776').split(' | train_time')[0]],
			false,
		],
		['above target', [schedule, validation, final('3.2801')], false],
		['missing mask result', [schedule, validation, final('None')], false],
		['truncated evaluation', [schedule, validation], false],
		['short schedule', [validation, final('3.2776')], false],
		[
			'partial validation',
			[schedule, validation.replace('10,485,760', '1,024'), final('3.2776')],
			false,
		],
		['ambiguous results', [schedule, validation, final('3.2776'), final('3.2999')], false],
	] as const)('%s', (_, lines, success) => {
		const result = spawnSync('bash', ['-c', 'source "$1"; check_result -', 'bash', runner], {
			input: lines.join('\n'),
			encoding: 'utf8',
		});
		expect(result.status, result.stderr).toBe(success ? 0 : 1);
	});

	test('only verifies a complete successful receipt paired with its exact log', () => {
		const cwd = mkdtempSync(join(tmpdir(), 'tinygrad-'));
		const verify = () =>
			spawnSync('bash', [runner, '--verify', '8'], { cwd, encoding: 'utf8' });
		const log = [schedule, validation, final('3.2776'), ''].join('\n');
		const receipt = (body: string) =>
			[
				'Runner exit status: 0',
				'GPT-2 mask SHA-256: f3907ea6a993a1edfe5806ed0391b0af23865d9bd7e227398a251a355832c8a1 OK',
				`${createHash('sha256').update(body).digest('hex')}  run.log`,
				'Canonical validation target met.',
				'',
			].join('\n');
		try {
			writeFileSync(join(cwd, 'run.log'), log);
			expect(verify().status).toBe(1);
			const status = join(cwd, 'run.status');
			for (const bad of [
				receipt(log).replace('status: 0', 'status: 1'),
				receipt(log).replace(' OK', ' FAILED'),
				receipt(log).split('Canonical')[0],
			]) {
				writeFileSync(status, bad);
				expect(verify().status).toBe(1);
			}
			writeFileSync(status, receipt(log));
			const result = verify();
			expect(result.status, result.stderr).toBe(0);
			writeFileSync(join(cwd, 'run.log'), log.trimEnd());
			expect(verify().status).toBe(1);
			const partial = [plan, validation, final('3.2776')].join('\n');
			writeFileSync(join(cwd, 'run.log'), partial);
			writeFileSync(status, receipt(partial));
			expect(verify().status).toBe(1);
		} finally {
			rmSync(cwd, { recursive: true });
		}
	});

	test.each([0, 23])('keeps the failed log and records mask failure after exit %d', (exit) => {
		const cwd = mkdtempSync(join(tmpdir(), 'tinygrad-'));
		try {
			const log = join(cwd, 'run.log');
			writeFileSync(log, 'partial attempt\n');
			mkdirSync(join(cwd, 'data'));
			writeFileSync(join(cwd, 'data/.canon_mask_50304.npy'), 'bad mask');
			const result = spawnSync(
				'bash',
				['-c', 'source "$1"; finish "$2"', 'bash', runner, String(exit)],
				{ cwd }
			);
			expect(result.status).toBe(exit || 1);
			expect(readFileSync(log, 'utf8')).toBe('partial attempt\n');
			const status = readFileSync(join(cwd, 'run.status'), 'utf8');
			expect(status).toContain(`Runner exit status: ${exit || 1}`);
			expect(status).toContain('GPT-2 mask SHA-256: FAILED');
			expect(status).not.toContain('Canonical validation target met.');
		} finally {
			rmSync(cwd, { recursive: true });
		}
	});

	test('keeps cleanup with the renter until explicit handoff and limits existing-run verification', () => {
		for (const row of rows) {
			const prompts = Object.fromEntries(
				trainingSteps(row).map((step) => [step.id, step.prompt])
			);
			expect(prompts.provision).toContain('until I explicitly accept the handoff');
			for (const prompt of [prompts.provision, prompts.all]) {
				expect(prompt).toContain('release deadline');
				expect(prompt).toContain('error, cancellation');
				expect(prompt).toContain('timeout');
				expect(prompt).toContain('fresh, explicit deletion consent');
				expect(prompt).toContain('data loss');
				expect(prompt).toContain(`hotaisle --json ${row.bareMetal ? 'bm' : 'vm'} delete`);
			}
			expect(prompts.verify).toContain(`SHA-256: ${info.sha256}`);
			expect(prompts.verify).toContain(`runner SHA-256 ${digest}`);
			expect(prompts.verify).toContain(`--verify ${row.gpus}`);
			expect(prompts.verify).toContain('run.status');
			expect(prompts.verify).not.toMatch(rentalOrTrainingCommand);
		}
	});
});
