/// <reference types="bun-types" />

import { describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import type { APIContext } from 'astro';
import { spawnSync, YAML } from 'bun';
import images from '@/data/recipes/images.json';
import { demoCloudInit } from '@/lib/demo-cloud-init.ts';
import { presetModel } from '@/lib/fit-models.ts';
import type { DemoRecipe } from '@/lib/inference-recipes.ts';
import { RECIPES, recipeCost } from '@/lib/inference-recipes.ts';
import { estimateFit } from '@/lib/model-fit.ts';
import { DEMO_CHECK, DEMO_INSPECT, demoGuide } from '@/lib/private-demo.ts';
import { GET as markdown } from '@/pages/private-inference/[slug].md.ts';
import { GET as cloudInit } from '@/pages/private-inference/[slug].yaml.ts';

function scripts(recipe: DemoRecipe) {
	const config = YAML.parse(demoCloudInit(recipe)) as {
		write_files: { path: string; content: string }[];
		runcmd: string[][];
	};
	const [check, start] = config.write_files;
	expect(config.runcmd).toEqual([[start.path]]);
	expect(check.path).toBe('/usr/local/bin/hotaisle-demo');
	return { check: check.content, start: start.content };
}

// The check only sees simulated GPU and container output. No Docker daemon,
// SSH connection, network or cloud resource is used in this test.
function runCheck(
	mode: string,
	extraInterface: string,
	model: string,
	options: { init?: number; stopped?: boolean } = {}
) {
	const [recipe] = RECIPES;
	const { check } = scripts(recipe);
	const stub = `
function amd-smi() { echo MI300X; }
function timeout() { shift; "$@"; }
function cloud-init() { return ${options.init ?? 0}; }
function simulate_container() {
  case "$*" in
    *NetworkMode*) echo "${mode}" ;;
    *Config.Image*) echo image ;;
    *State.Running*) echo ${options.stopped ? 'false' : 'true'} ;;
    *"/proc/net/dev"*) printf '  lo: 0\\n${extraInterface}\\n' ;;
    *'GET /v1/models'*)
      ${options.stopped ? 'return 1' : `echo '{"data":[{"id": "${model}", "parent": "${recipe.model}"}]}'`}
      ;;
    logs*) echo 'fixture failed to initialize' >&2 ;;
    *'vllm chat'*) echo SENT ;;
    *) exit 1 ;;
  esac
}`;
	const script = [
		stub,
		check.replace('runtime=$(cat /run/hotaisle-demo-runtime)', 'runtime=simulate_container'),
	].join('\n');
	return spawnSync(['bash', '-c', script], { timeout: 2000 });
}

describe('Private inference recipes', () => {
	test.each([
		{ init: 0, expected: true },
		{ init: 2, expected: true },
		{ init: 1, expected: false },
		{ init: 124, expected: false },
	])('handles cloud-init status $init before checking the model', ({ init, expected }) => {
		const result = runCheck('none', '', RECIPES[0].model, { init });
		expect(result.exitCode === 0).toBe(expected);
		expect(result.stdout.toString().includes('SENT')).toBe(expected);
		if (init === 2) {
			expect(result.stderr.toString()).toContain('warnings');
		}
	});

	test('shows initialization logs promptly when the model process exits', () => {
		const result = runCheck('none', '', RECIPES[0].model, { stopped: true });
		expect(result.exitCode).not.toBe(0);
		expect(result.stderr.toString()).toContain('fixture failed to initialize');
		expect(result.stdout.toString()).not.toContain('SENT');
	});

	test.each([0, 1234])('targets only a running model process for inspection (PID %i)', (pid) => {
		const script = `
function sudo() {
	case "$*" in
		"cat /run/hotaisle-demo-runtime") echo docker ;;
		"docker inspect "*hotaisle-private) echo ${pid} ;;
		"nsenter --target ${pid} --net -- "*) echo "$*" ;;
		*) return 1 ;;
	esac
}
${DEMO_INSPECT}`;
		const result = spawnSync(['bash', '-c', script], { timeout: 2000 });
		expect(result.exitCode === 0).toBe(pid > 0);
		const output = result.stdout.toString();
		expect(output.includes('ip -brief link')).toBe(pid > 0);
		expect(output.includes('ss -ltn sport = :8000')).toBe(pid > 0);
	});

	test.each(RECIPES)(
		'matches the prompt, launch file and one-GPU estimate for $slug',
		async (recipe) => {
			const context = { props: { recipe } } as APIContext<{ recipe: DemoRecipe }>;
			const page = await (await markdown(context)).text();
			const yaml = await (await cloudInit(context)).arrayBuffer();
			const digest = createHash('sha256').update(new Uint8Array(yaml)).digest('hex');
			const url = `https://recipes.hotaisle.app/private-inference/${recipe.slug}.yaml?sha256=${digest}`;
			const { prompt } = demoGuide(recipe).agent;
			const { check, start } = scripts(recipe);
			const model = presetModel(recipe.model);
			if (!model) {
				throw new Error('Missing demo model');
			}
			expect(
				estimateFit(model, {
					context: 8192,
					precision: 'bf16',
					sequences: 1,
					engine: 'vllm',
				}).gpus
			).toBe(1);
			expect(prompt.match(/https?:\/\/[^\s)]+/gu)).toEqual([
				'https://github.com/hotaisle/hotaisle-cli#installation',
				url,
			]);
			expect(prompt).toContain('brew install hotaisle/tap/hotaisle');
			expect(prompt).toContain(recipe.model);
			expect(prompt).toContain(`${recipe.minutes} minutes`);
			expect(prompt).toContain(recipeCost(recipe.minutes));
			expect(prompt).toContain('hotaisle skill');
			expect(prompt).toContain(DEMO_CHECK);
			expect(prompt).not.toContain(recipe.sample);
			expect(prompt).toContain('--user-data-url');
			expect(prompt).toContain('StrictHostKeyChecking=yes');
			expect(prompt).toContain('Before spending, get my explicit approval');
			expect(prompt).toContain('ask again for explicit approval to delete');
			expect(page).toContain(prompt);
			expect(page).toContain(recipe.sample);
			expect(page).toContain(`[Cloud-init YAML](${url})`);
			expect(page).toContain(
				`https://huggingface.co/${recipe.model}/tree/${recipe.revision}`
			);
			expect(page).toContain(DEMO_INSPECT);
			expect(page).toContain('sudo hotaisle-demo chat');
			expect(page).toContain('https://recipes.hotaisle.app/security#end-rental');
			expect(start).toContain(images.vllm);
			expect(start).toContain(`download ${recipe.model}`);
			expect(start).toContain(`--revision ${recipe.revision}`);
			expect(start).toContain('HF_HUB_OFFLINE=1');
			expect(start).toContain('--network none');
			expect(start).toContain('--host 127.0.0.1');
			expect(start).not.toContain('--trust-remote-code');
			const run = start.slice(start.indexOf('run -d'));
			expect(run).not.toContain(' -p ');
			expect(run).not.toContain('--publish');
			expect(check).toContain(recipe.sample);
			expect(check).toContain('--url http://127.0.0.1:8000/v1');
			for (const content of [check, start, DEMO_INSPECT]) {
				expect(spawnSync(['bash', '-n', '-c', content]).exitCode).toBe(0);
			}
		}
	);
	test.each([
		{ mode: 'none', other: '', model: RECIPES[0].model, expected: true },
		{ mode: 'bridge', other: '', model: RECIPES[0].model, expected: false },
		{ mode: 'none', other: ' eth0: 0', model: RECIPES[0].model, expected: false },
		{ mode: 'none', other: '', model: RECIPES[1].model, expected: false },
	])(
		'checks interfaces and served model before the prompt %#',
		({ mode, other, model, expected }) => {
			const result = runCheck(mode, other, model);
			expect(result.exitCode === 0).toBe(expected);
			expect(result.stdout.toString().includes('SENT')).toBe(expected);
		}
	);
});
