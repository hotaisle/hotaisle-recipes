import { describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import type { FitHistory, HistoryEvent } from '@/lib/fit-history.ts';
import { addLaunchSettings } from './export_recipe_history.ts';
import { launchSettings } from './recipe_launch_settings.ts';

function fingerprint(value: unknown) {
	return createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

const revision = {
	recipeId: 'wif:model',
	engine: { id: 'vLLM' },
	model: { checkpoint: 'team/model', revision: 'abcdef123' },
};
const run = {
	revisionId: 'measured',
	testedAt: '2026-12-27T01:57:29Z',
	workloadId: 'warm',
	status: 'passed',
	system: { bareMetal: false, accelerator: { count: 2, model: 'MI300X' } },
	metrics: [{ name: 'outputThroughput' }],
};

function promoted(): FitHistory {
	const current: HistoryEvent = {
		...revision.model,
		at: '2026-12-29T00:00:00Z',
		measuredAt: run.testedAt,
		status: 'current',
		kind: 'catalog',
		engine: 'vLLM',
		gpu: '2 × MI300X',
		bareMetal: false,
		workloadId: fingerprint(run.workloadId).slice(0, 16),
		configuration: 2,
		throughput: [[1, '41.13']],
	};
	return {
		selection: 'model',
		checkpoint: current.checkpoint,
		events: [current],
		comparisons: [],
	};
}

const catalog = { ...revision, launch: { argv: ['--tp', '8'] } };
const tested = { ...revision, launch: { argv: ['--tp', '2'] } };
const project = () => ({ build: undefined });

describe('measured launch evidence', () => {
	test('uses the measurement date, workload and revision, not the publication date or catalog launcher', () => {
		const history = promoted();
		const revisions = new Map([
			['catalog', catalog],
			['measured', tested],
			['older', { ...catalog, model: { ...catalog.model, revision: '987abcdef' } }],
		]);
		const other = { ...run, revisionId: 'catalog' };
		const runs = new Map([
			['published', { ...other, testedAt: history.events[0].at }],
			['earlier', { ...run, revisionId: 'older' }],
			['actual', run],
			['different workload', { ...other, workloadId: 'cold' }],
		]);
		addLaunchSettings([history], { revisions, runs }, fingerprint, project);
		expect(history.events[0].launchSettings).toEqual({ 'Tensor parallelism': '2' });
	});

	test('leaves gaps for missing or ambiguous evidence, even with a matching catalog', () => {
		const history = promoted();
		const runs = new Map([['actual', run]]);
		const revisions = new Map([
			['measured', revision],
			['catalog', catalog],
		]);
		addLaunchSettings([history], { revisions, runs }, fingerprint, project);
		expect(history.events[0].launchSettings).toBeUndefined();
		revisions.set('measured', tested);
		runs.set('collision', { ...run, revisionId: 'catalog' });
		addLaunchSettings([history], { revisions, runs }, fingerprint, project);
		expect(history.events[0].launchSettings).toBeUndefined();
	});

	test('distinguishes a saved launch with no publishable options from a missing launch', () => {
		const argv = ['vllm', 'serve', 'private/model', '--host', 'localhost'];
		expect(launchSettings({ argv }, undefined, fingerprint)).toEqual({});
		expect(launchSettings({}, undefined, fingerprint)).toBeUndefined();
	});

	test('checks sealed argv including an explicit metrics suffix', () => {
		const argv = ['python3', '-m', 'sglang.launch_server', '--tp-size=4'];
		const launch = {
			engineArgvSha256: fingerprint([...argv, '--enable-metrics']),
			metricsFlag: '--enable-metrics',
		};
		expect(launchSettings({ argv }, { launch }, fingerprint)).toEqual({
			'Tensor parallelism': '4',
		});
		expect(launchSettings({ argv: ['--tp-size=8'] }, { launch }, fingerprint)).toBeUndefined();
	});

	test('preserves actual negative flags, approved structured settings and patch arms', () => {
		const settings = launchSettings(
			{
				argv: [
					'--no-enable-prefix-caching',
					'--speculative-config',
					'{"method":"dspark","num_speculative_tokens":3,"model":"/private"}',
				],
				environment: { VLLM_ROCM_USE_AITER: '0' },
				settings: { pins: { indexOverlay: { profile: 'vllm-76830', arm: 'vllm-76830' } } },
			},
			undefined,
			fingerprint
		);
		expect(settings).toEqual({
			'Prefix caching': 'disabled',
			'Speculative decoding': 'dspark',
			'Speculative tokens': '3',
			'AITER kernels': 'disabled',
			Patch: 'Cache compression: vLLM PR #76830',
		});
	});

	test('does not tokenize strings inside argv or copy paths, arbitrary pins, overrides or unknown values', () => {
		const settings = launchSettings(
			{
				argv: [
					'--max-model-len',
					'8192\nsecret',
					'--tp=2;secret',
					'--attention-backend',
					'aiter /private',
					'--reasoning-parser',
					'qwen4<secret>',
					'--kv-cache-dtype',
					'fp8;secret',
					'--chat-template',
					'template --tp 8 --enforce-eager',
					'--compilation-config',
					'{"mode":"secret"}',
					'--max-num-seqs=4',
				],
				environment: { VLLM_ROCM_USE_AITER: '1\nsecret', HF_TOKEN: 'secret', '--tp': '42' },
				settings: {
					pins: {
						indexOverlay: { profile: '__proto__', arm: 'control' },
						aiterPair: { pr: '9383<secret>', arm: 'control' },
						tuning: { pr: '9534\nsecret', baseline: false },
					},
				},
			},
			undefined,
			fingerprint
		);
		expect(settings).toEqual({ 'Sequence limit': '4' });
	});

	test('an unpublishable override supersedes an earlier value under another flag name', () => {
		const argv = ['vllm', 'serve', 'model', '--tp', '2', '--tensor-parallel-size', 'unknown'];
		expect(launchSettings({ argv }, undefined, fingerprint)).toEqual({});
	});

	test('does not retain superseded values from repeated structured options', () => {
		const argv = [
			'--speculative-config',
			'{"num_speculative_tokens":3}',
			'--speculative-config',
			'{"num_speculative_tokens":null}',
		];
		expect(launchSettings({ argv }, undefined, fingerprint)).toBeUndefined();
	});

	test('does not attribute settings from one node to an ambiguous multi-node launch', () => {
		const commands = ['vllm serve model --tp 2', "sh -c 'vllm serve model --tp 8'"];
		expect(launchSettings({ commands }, undefined, fingerprint)).toBeUndefined();
	});

	test('parses literal launch arguments without treating quoted scripts or shell expressions as settings', () => {
		const measured =
			'docker run --rm --device=/dev/kfd -v "$CACHE/Q8_0:/models:ro" -e VLLM_ROCM_USE_AITER=1 --entrypoint vllm image serve model --tp 2 --engram-config \'{"cpu_offload":true}\'';
		expect(launchSettings({ commands: [measured] }, undefined, fingerprint)).toEqual({
			'Tensor parallelism': '2',
			'Engram CPU offload': 'enabled',
			'AITER kernels': 'enabled',
		});
		for (const command of [
			'echo vllm serve model --tp 4',
			"curl '&&' vllm serve model --tp 4",
			'curl "&&" vllm serve model --tp 4',
			'docker run image echo vllm serve model --tp 4',
			'docker run image echo --entrypoint vllm image serve model --tp 4',
			"docker run --entrypoint python3 image -I -B -S -c 'text --tp 7' vllm serve model --tp 2",
			'vllm serve model --tp 4; echo --tp 8',
			'vllm serve model --tp $(echo 4)',
			'vllm serve model --tp 2 --tensor-parallel-size "$TP"',
		]) {
			expect(launchSettings({ commands: [command] }, undefined, fingerprint)).toBeUndefined();
		}
	});
});
