import { describe, expect, test } from 'bun:test';
import { spawnSync } from 'node:child_process';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import type { LifecycleInput } from './index.ts';
import { lifecycle } from './index.ts';

const selection = 'vllm-gpt-oss-120b';
const checkpoint = 'openai/gpt-oss-120b';
const launchCommand = /hotaisle --json|docker run|vm provision|bm reserve/u;
const untrustedContent = /leak|https:/u;
const deletionSequence = /deployment ID.*fresh, explicit deletion consent.*vm delete/su;
const activeRentalCommand = /^\s*hotaisle --json (?:vm|bm) (?:provision|reserve|delete)/mu;
const recipe: ServingRecipe = {
	checkpoint,
	engine: 'vLLM',
	runtime: 'Docker',
	port: 8000,
	commands: ['docker run --rm vllm/vllm-openai-rocm'],
	checkCommand: 'curl -fsS http://127.0.0.1:8000/v1/models',
	gpus: 1,
	trustRemoteCode: false,
	source: 'https://recipes.vllm.ai/openai/gpt-oss-120b',
};
const input: LifecycleInput = {
	checkpoint,
	selection,
	recipe,
	url: `https://recipes.hotaisle.app/models/gpt-oss-120b/1/vllm/${selection}`,
	manifestUrl: `https://recipes.hotaisle.app/manifest/${selection}.json`,
	sha256: 'a3'.repeat(32),
};

function steps(changes: Partial<ServingRecipe> = {}) {
	const selected = { ...recipe, ...changes };
	const result = lifecycle({ ...input, checkpoint: selected.checkpoint, recipe: selected });
	return Object.fromEntries(result.map((step) => [step.id, step] as const));
}

describe('rental boundaries', () => {
	test('a failed digest stops manifest parsing even in a shell conditional', () => {
		const script = `curl() { printf '{}\\n' > "$file"; }
jq() { echo parsed; }
${steps().all.manual} || echo rejected`;
		const result = spawnSync('bash', ['-c', script], { encoding: 'utf8' });
		expect(result.status, result.stderr).toBe(0);
		expect(result.stdout).not.toContain('parsed');
		expect(result.stdout.trim()).toEndWith('rejected');
	});

	test('no actionable steps for missing or unsafe launches, even if a blocked command exists', () => {
		for (const change of [
			{ recipe: undefined },
			{ blockedReason: 'blocked' },
			{ recipe: { ...recipe, checkpoint: 'other/model' } },
			{ recipe: { ...recipe, gpus: null } },
			{ recipe: { ...recipe, commands: [] } },
			{ recipe: { ...recipe, checkCommand: '' } },
			{ recipe: { ...recipe, engine: 'SGLang' as const, routerCommand: 'sgl-router' } },
		]) {
			const result = lifecycle({ ...input, ...change });
			expect(result.map((step) => step.id)).toEqual(['all']);
			expect(result[0].manual).toContain('shasum -a 256 -c');
			expect(JSON.stringify(result)).not.toMatch(launchCommand);
		}
	});

	test('a substituted origin, digest or shell fragment cannot enter a copied command', () => {
		for (const change of [
			{ url: input.url.replace('.app/', '.app.example.org/') },
			{ manifestUrl: input.manifestUrl.replace('https://', 'https://leak@') },
			{ sha256: `${input.sha256}' ; leak` },
			{ selection: 'other-selection' },
			{ checkpoint: 'model\nleak' },
		]) {
			const result = lifecycle({ ...input, ...change });
			expect(result.map((step) => step.manual)).toEqual(['']);
			expect(result[0].prompt).not.toMatch(untrustedContent);
		}
	});

	test('copied prompts use the pinned manifest, not free-form commands or notes', () => {
		const result = steps({ note: 'LEAK_ME', commands: ['LEAK_ME'], checkCommand: 'LEAK_ME' });
		expect(JSON.stringify(result)).not.toContain('LEAK_ME');
		for (const step of [result.all, result.provision, result.run, result.verify]) {
			expect(step.prompt).toContain(input.manifestUrl);
			expect(step.prompt).toContain(input.sha256);
			expect(step.prompt).toContain('StrictHostKeyChecking=yes');
		}
		expect(result.all.prompt).toContain('minimum reservation');
		expect(result.all.prompt).toContain('total USD cap');
		expect(result.all.prompt).toContain('release timer');
		expect(result.run.prompt).not.toContain('vm provision');
		expect(result.verify.prompt).not.toContain('vm delete');
		expect(result.release.prompt).toContain('Never rely on a name alone');
		for (const step of [result.all, result.provision, result.release]) {
			expect(step.prompt).toMatch(deletionSequence);
		}
		expect(result.release.prompt).toContain('vm list');
		for (const step of Object.values(result)) {
			expect(step.manual).not.toMatch(activeRentalCommand);
		}
	});

	test('eight GPUs need a verified bare-metal reservation, not a guessed VM or CPU match', () => {
		const { all, run, release } = steps({ gpus: 8, spx: true });
		expect(all.prompt).toContain('bare-metal');
		expect(all.prompt).not.toContain('vm provision');
		expect(run.prompt).toContain('--showcomputepartition');
		expect(run.manual).toContain('bm power status');
		expect(run.manual).toContain('--server');
		expect(release.manual).toContain('bm delete');
		expect(release.manual).not.toContain('vm delete');
	});

	test('cluster GPUs are divided across dedicated hosts with separate roles', () => {
		const { all, verify } = steps({ gpus: 8, commands: ['head', 'worker'] });
		expect(all.prompt).toContain('2 dedicated VMs with 4 × MI300X per host');
		expect(all.prompt).toContain('HEAD_IP');
		expect(all.prompt).not.toContain('--gpu-count 8');
		expect(verify.prompt).toContain('head host');
	});

	test('only the full workflow can request an approved cloud-init launch', () => {
		const setup = { example: 'vllm-ajax-9b', launcher: '/recipe-launch/vllm-ajax-9b.sh' };
		const { all, provision, run } = steps(setup);
		expect(all.prompt).toContain('--user-data-url "$PINNED_URL"');
		expect(all.prompt).toContain('explicit startup approval');
		expect(all.prompt).not.toContain('Manual launch only');
		expect(provision.prompt).not.toContain('--user-data-url');
		expect(run.prompt).toContain('Do not start the workload a second time');
		for (const change of [{ trustRemoteCode: true }, { manualOnly: true }, { gpus: 8 }]) {
			expect(steps({ ...setup, ...change }).all.prompt).not.toContain('--user-data-url');
		}
	});

	test('publisher code and manual recipes require human startup', () => {
		for (const change of [
			{ trustRemoteCode: true },
			{ manualOnly: true },
			{ launcher: '/review.sh' },
		]) {
			const { all, run } = steps(change);
			expect(all.prompt).toContain('Manual launch only');
			expect(run.prompt).toContain('do not run them for me');
			expect(run.prompt).not.toContain('--user-data-url');
		}
	});

	test('offline workflows do not get HTTP probes or generic VM boot instructions', () => {
		const video = steps({ checkpoint: 'TianxingWu/WorldFlow', engine: 'PyTorch', port: null });
		const river = steps({
			checkpoint: 'riverai-org/River-1-Base',
			engine: 'PyTorch',
			port: null,
			manualOnly: true,
			gpus: 8,
		});
		expect(video.provision.prompt).toContain('cloud-init');
		expect(video.provision.prompt).not.toContain('vm provision');
		expect(video.verify.prompt).toContain('scp');
		expect(river.provision.prompt).toContain('5.4 TB');
		expect(river.verify.prompt).toContain('offline');
		const router = steps({
			checkpoint: 'pewdsiepie/Ajax-Router',
			engine: 'PyTorch',
			port: null,
			manualOnly: true,
		});
		expect(router.verify.prompt).toContain('ajax-router.jsonl');
		for (const { verify } of [video, river, router]) {
			expect(verify.prompt).not.toContain('/v1/models');
		}
	});
});
