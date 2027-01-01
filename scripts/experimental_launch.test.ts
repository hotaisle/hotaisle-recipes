import { describe, expect, test } from 'bun:test';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import images from '@/data/recipes/images.json';
import { LLAMA_IMAGE } from '@/worker/llama-cpp.ts';
import { riverRecipe } from '@/worker/river.ts';
import { calculatorChoices, experimentalRecipes } from './recipe_history_site.ts';

const safe = resolve(import.meta.dirname, '../public/assets/recipes/experiments/safe');
const ajaxTestScript = (script: string) =>
	script.replace(
		'/sys/class/kfd/kfd/topology/nodes/*/properties',
		`<(printf 'gfx_target_version 120001\\ndrm_render_minor 128\\n') <(printf 'drm_render_minor 136\\ngfx_target_version 90402\\n')`
	);
const audit = `
import json, sys
from pathlib import Path
from monitor import audit
pins = json.loads(Path('dispatch.json').read_text())
startup = [*pins['required'], pins['kv'], 'Loading safetensors checkpoint shards: 100% Completed | 141/141',
           'OpenAI server is ready to accept requests']
# The reviewed 32- and 64-token launches share a kernel; 128 uses a different one.
line = next(line for line in startup if '304, 32, 6144' in line)
dispatch = line.replace('304, 32, 6144', f'304, {sys.argv[1]}, 6144')
if sys.argv[2] == 'plain':
    dispatch = dispatch.replace('xbf16 ', '')
for log in audit([*startup, dispatch], pins):
    print(log)
`;

describe('reviewed MI300X launcher safeguards', () => {
	test('River refuses modified bytes before Docker in both conditional commands', () => {
		const river = riverRecipe();
		const shell = `
		RIVER_DIR=$(mktemp -d) || exit 1
		trap 'rm -rf -- "$RIVER_DIR"' EXIT
		curl() { printf 'corrupt\\n' > "$dir/runner.py"; }
		docker() { echo unverified; }
		${river.commands[0]} || echo rejected
		${river.checkCommand} || echo rejected`;
		const result = spawnSync('bash', ['-c', shell], { encoding: 'utf8' });
		expect(result.status, result.stderr).toBe(0);
		expect(result.stdout.trim()).toBe('rejected\nrejected');
	});

	test('never executes a modified download even when used in a shell conditional', () => {
		const launch = experimentalRecipes.get('vllm-zai-org-glm-5.3-default');
		if (!launch) {
			throw new Error('Missing GLM-5.3 launcher');
		}
		const shell = `
		curl() { printf 'echo unverified\\n' > "$launcher"; }
		${launch.recipe.commands[0]} || echo rejected`;
		const result = spawnSync('bash', ['-c', shell], { encoding: 'utf8' });
		expect(result.status, result.stderr).toBe(0);
		expect(result.stdout.trim()).toBe('rejected');
	});

	test('the catalog exposes automatic startup and only advertises tools on Ajax servers with a parser', () => {
		const choices = calculatorChoices.filter(({ checkpoint }) =>
			checkpoint.startsWith('pewdsiepie/Ajax')
		);
		expect(choices.filter(({ manualOnly }) => manualOnly)).toEqual([]);
		expect(
			choices
				.filter(({ tools }) => tools === 'enabled')
				.map(({ id }) => id)
				.sort()
		).toEqual([
			'vllm-ajax-9b',
			'vllm-ajax-9b-gptq-int4',
			'vllm-ajax-9b-mlx-4bit',
			'vllm-ajax-9b-mlx-8bit',
		]);
	});

	test('forwards a shell-local cache path through the verified Ajax download', () => {
		const launch = experimentalRecipes.get('vllm-ajax-9b');
		if (!launch) {
			throw new Error('Missing Ajax BF16 recipe');
		}
		const result = spawnSync(
			'bash',
			[
				'-c',
				`
			unset HF_CACHE
			HF_CACHE='/mnt/local storage'
			curl() { cat >| "$launcher"; }
			if [[ "$OSTYPE" == darwin* ]]; then
				sha256sum() { shasum -a 256 -c >/dev/null; }
			fi
			bash() { command bash -c 'echo "$HF_CACHE"'; }
			${launch.recipe.commands[0]}`,
			],
			{ encoding: 'utf8', input: launch.script }
		);
		expect(result.status, result.stderr).toBe(0);
		expect(result.stdout.trim()).toBe('/mnt/local storage');
	});

	test.each([
		'vllm-ajax-9b',
		'vllm-ajax-9b-gptq-int4',
		'vllm-ajax-9b-mlx-4bit',
		'vllm-ajax-9b-mlx-8bit',
		'llama-cpp-ajax-9b-q4-k-m',
		'llama-cpp-ajax-9b-q8-0',
		'pytorch-ajax-router',
	])('uses the pinned image, GPU permissions and intended adapter for %s', (id) => {
		const launch = experimentalRecipes.get(id);
		if (!launch) {
			throw new Error(`Missing launcher: ${id}`);
		}
		const image = launch.recipe.engine === 'llama.cpp' ? LLAMA_IMAGE : images.vllm;
		// Exercise Podman's docker compatibility command as well as native Docker.
		const fallback = id.endsWith('mlx-4bit');
		const rootless = fallback || id.endsWith('mlx-8bit');
		const weights = id.includes('mlx') ? 'converted' : 'model';
		const result = spawnSync(
			'bash',
			[
				'-c',
				`
			timeout() { shift; "$@"; }
			curl() {
				while [[ $1 != -o ]]; do shift; done
				mkdir -p "$(dirname "$2")"
				: > "$2"
			}
			sha256sum() {
				local digest path
				read -r digest path && [[ -f "$path" ]]
			}
			stat() { if [[ $3 == /dev/kfd ]]; then echo 44; else echo 128; fi; }
			docker() {
				if ${fallback}; then
					[[ "$1" == info ]] || return 1
					echo '["name=rootless"]'
					return
				fi
				container "$@"
			}
			podman() { ${fallback} && container "$@"; }
			container() {
				if [[ "$*" == *OCIRuntime.Name* ]]; then echo crun; return; fi
				if [[ "$1" == info ]]; then echo ${rootless}; return; fi
				if [[ "$*" == *--device=/dev/kfd* ]]; then
					[[ " $* " == *" --device=/dev/dri/renderD136 "* ]] || return 1
					if ${rootless}; then
						[[ " $* " == *" --group-add keep-groups "* ]] || return 1
					else
						[[ " $* " == *" --group-add 44 "* && " $* " == *" --group-add 128 "* ]] || return 1
					fi
				elif ${rootless}; then
					[[ " $* " == *" --userns=keep-id "* ]] || return 1
				fi
				if [[ "$*" == *--ipc=private* ]]; then
					[[ " $* " == *"/${weights}:/models:ro "* ]] || return 1
				fi
				while [[ $1 != --entrypoint ]]; do shift || return 1; done
				shift 2
				if [[ "$1" == -i ]]; then shift; fi
				printf '%s\\n' "$*"
			}
			${ajaxTestScript(launch.script)}`,
			],
			{ encoding: 'utf8' }
		);
		expect(result.status, result.stderr).toBe(0);
		const commands = result.stdout.trim().split('\n');
		expect(commands.map((line) => line.split(' ', 1)[0])).toEqual(
			id.includes('mlx') ? [image, image] : [image]
		);
		const serve = commands.at(-1);
		if (launch.recipe.engine === 'vLLM') {
			expect(serve).toContain('--enable-lora ');
			expect(serve).toContain('--lora-modules Ajax=/models/ajax-adapter ');
			expect(serve).toContain('--tool-call-parser qwen3_coder ');
		} else if (launch.recipe.engine === 'llama.cpp') {
			expect(serve).toContain('--lora /models/ajax-adapter-f32.gguf ');
			expect(serve).toContain('--alias Ajax ');
		}
	});

	test('stops before downloading weights when Docker maps root to the invoking user', () => {
		const launch = experimentalRecipes.get('vllm-ajax-9b-mlx-4bit');
		if (!launch) {
			throw new Error('Missing Ajax MLX recipe');
		}
		const result = spawnSync(
			'bash',
			[
				'-c',
				`
			timeout() { shift; "$@"; }
			docker() {
				if [[ "$*" == *SecurityOptions* ]]; then echo '["name=rootless"]'; fi
			}
			podman() { return 1; }
			curl() { echo download; return 1; }
			${ajaxTestScript(launch.script)}`,
			],
			{ encoding: 'utf8' }
		);
		expect(result.status).toBe(1);
		expect(result.stderr).toContain('Rootless Docker');
		expect(result.stdout).not.toContain('download');
	});

	test('stops before downloading weights if rootless Podman cannot keep GPU groups', () => {
		const launch = experimentalRecipes.get('pytorch-ajax-router');
		if (!launch) {
			throw new Error('Missing Ajax Router');
		}
		const result = spawnSync(
			'bash',
			[
				'-c',
				`
			timeout() { shift; "$@"; }
			docker() { return 1; }
			podman() { if [[ "$*" == *OCIRuntime.Name* ]]; then echo runc; else echo true; fi; }
			curl() { echo download; return 1; }
			${ajaxTestScript(launch.script)}`,
			],
			{ encoding: 'utf8' }
		);
		expect(result.status).toBe(1);
		expect(result.stderr).toContain('crun');
		expect(result.stdout).not.toContain('download');
	});

	test('Router verification binds the four decisions to the sample requests and base weights', () => {
		const command = experimentalRecipes.get('pytorch-ajax-router')?.recipe.checkCommand;
		if (!command) {
			throw new Error('Missing Ajax Router verification');
		}
		const cwd = mkdtempSync(join(tmpdir(), 'ajax-verify-'));
		const meta = {
			base_sha256: 'd324dd6c9bb61b30af65564135b33f6892c30a9b2bd22667b2e09b9c8118cf77',
		};
		const rows = [
			{ message: 'Will it rain in Seattle tomorrow?', choice: 'get_weather', think: false },
			{
				message: 'Find the email with my train tickets from last week.',
				choice: 'search_email',
				think: false,
			},
			{
				message: 'Remind me to water the plants at 8 am tomorrow.',
				choice: 'set_reminder',
				think: false,
			},
			{
				message:
					'If 3 printers print 3 posters in 3 minutes, how many posters can 6 printers print in 9 minutes?',
				choice: 'answer_directly',
				think: true,
			},
		];
		const check = () => {
			writeFileSync(
				join(cwd, 'ajax-router.jsonl'),
				[meta, ...rows].map((row) => JSON.stringify(row)).join('\n')
			);
			return spawnSync('bash', ['-c', command], { cwd, encoding: 'utf8' });
		};
		try {
			expect(check().status).toBe(0);
			rows[0].message = 'Will it rain in Portland?';
			expect(check().stderr).toContain('Unexpected Ajax routing decisions');
			meta.base_sha256 = '0'.repeat(64);
			expect(check().stderr).toContain('Unexpected Jeff base weights');
		} finally {
			rmSync(cwd, { recursive: true, force: true });
		}
	});

	test('Ajax rejects a corrupt adapter before starting a server, even when curl succeeds', () => {
		const launch = experimentalRecipes.get('llama-cpp-ajax-9b-q4-k-m');
		if (!launch) {
			throw new Error('Missing Ajax GGUF recipe');
		}
		const result = spawnSync(
			'bash',
			[
				'-c',
				`
			if ! command -v sha256sum >/dev/null; then
				sha256sum() { shasum -a 256 "$@"; }
			fi
			curl() {
				while [[ $1 != -o ]]; do shift; done
				printf 'corrupt' > "$2"
			}
			stat() { echo 44; }
			timeout() { shift; "$@"; }
			docker() { if [[ $1 != info ]]; then echo unverified; fi; }
			${ajaxTestScript(launch.script)}`,
			],
			{ encoding: 'utf8' }
		);
		expect(result.status).toBe(1);
		expect(result.stderr).toContain(
			'SHA-256 mismatch: pewdsiepie/Ajax-9B-GGUF/ajax-adapter-f32.gguf'
		);
		expect(result.stdout).not.toContain('unverified');
	});

	test.each([
		[64, 'xbf16'],
		[64, 'plain'],
		[128, 'xbf16'],
		[65, 'xbf16'],
	] as const)('checks the kernel for a %d-token %s dispatch after startup', (count, mode) => {
		const result = spawnSync('python3', ['-B', '-c', audit, String(count), mode], {
			cwd: safe,
			encoding: 'utf8',
		});
		if (count === 64 && mode === 'xbf16') {
			expect(result.status, result.stderr).toBe(0);
			expect(result.stdout).toContain('304, 64, 6144');
		} else {
			expect(result.status).toBe(1);
			expect(result.stderr).toContain('Unexpected GLM-5.3 MoE routing or kernel');
		}
	});
});
