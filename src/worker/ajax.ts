import runs from '@/data/recipes/ajax.json';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { AJAX_ROUTER } from '@/lib/serving-recipes.ts';
import { origin } from '@/site.ts';
import { LINE, singleQuote } from '@/worker/recipe-commands.ts';

const chat = JSON.stringify({
	model: 'Ajax',
	messages: [{ role: 'user', content: 'What is 17 plus 25? Reply with just the number.' }],
	temperature: 0,
	max_tokens: 512,
	chat_template_kwargs: { enable_thinking: false },
});
const decisions = `python3 -I -S - <<'PY'
import json
with open("ajax-router.jsonl", encoding="utf-8") as results:
    next(results)  # Run metadata
    rows = [json.loads(line) for line in results]
expected = ["get_weather", "search_email", "set_reminder", "answer_directly"]
if [row["choice"] for row in rows] != expected or any(row["think"] is not (i == 3) for i, row in enumerate(rows)):
    raise SystemExit("Unexpected Ajax routing decisions")
print(json.dumps(rows, indent=2))
PY`;

function runLauncher(path: string, digest: string, router: boolean) {
	const run = `HF_CACHE="\${HF_CACHE:-$PWD}" bash "$launcher"`;
	// Atomically publish complete results without overwriting a prior run.
	const execute = router
		? `output=$(mktemp ./ajax-router.XXXXXXXX) || exit 1
trap 'rm -f -- "$launcher" "$output"' EXIT
${run} >| "$output" || exit 1
ln -T -- "$output" ajax-router.jsonl`
		: run;
	return `(
set -euC
umask 077
launcher=$(mktemp) || exit 1
trap 'rm -f -- "$launcher"' EXIT
curl -q -fsS --proto '=https' --max-time 30 -o "$launcher" '${origin}${path}' || exit 1
printf '%s  %s\\n' ${digest} "$launcher" | sha256sum --check --status || exit 1
${execute}
)`;
}

function note(checkpoint: string, precision: string) {
	if (checkpoint === AJAX_ROUTER) {
		return 'Two classifiers use Jeff v1.3 to choose a tool and decide whether a request needs more reasoning. The sample routes four requests without running any tools or generating text.';
	}
	const check = 'Send requests to `Ajax` to use the adapter. The chat check should return 42.';
	if (checkpoint.includes('-MLX-')) {
		return `The launcher converts the publisher’s ${precision.includes('4-bit') ? 'mixed 4-bit and 8-bit' : '8-bit'} MLX weights to BF16 on the CPU and converts the adapter to LoRA. Allow 20 GB of extra disk space and 16 GB of host RAM. We measured vLLM after conversion, not native MLX. ${check}`;
	}
	if (checkpoint.endsWith('-GGUF')) {
		return `The ${precision} file contains the base model. The launcher also loads the separate Ajax adapter. The 64 slots share 131,072 tokens of context. ${check}`;
	}
	return `Ajax is a Qwen3.5 fine-tune for search and tool use with Odysseus. We tested text generation, not web search. ${check} The other model ID, \`ajax-base\`, skips the adapter.`;
}

function ajaxRecipe(run: (typeof runs)[number]): ServingRecipe {
	const { checkpoint, revision, weightBytes, version, precision, id, sha256, rates } = run;
	const router = checkpoint === AJAX_ROUTER;
	const gguf = checkpoint.endsWith('-GGUF');
	const port = gguf ? 8080 : 8000;
	const engine = gguf ? 'llama.cpp' : 'vLLM';
	const source = `https://huggingface.co/${checkpoint}`;
	const launcher = `/recipe-launch/${id}.sh`;
	return {
		checkpoint,
		source: gguf
			? `${source}/blob/${revision}/ajax-base-${precision}.gguf`
			: `${source}/tree/${revision}`,
		engine: router ? 'PyTorch' : engine,
		variant: router ? 'Tool routing' : precision,
		precision,
		task: router ? 'Tool and reasoning classification' : undefined,
		launchVersion: version,
		testedVersion: version,
		testedAt: run.at,
		memory: { revision, weightBytes },
		benchmark: rates && {
			bareMetal: true,
			outputTokensPerSecond: rates,
			workload: 'random-512-in-128-out-v1',
		},
		gpus: 1,
		example: id,
		runtime: 'Docker',
		trustRemoteCode: false,
		port: router ? null : port,
		servedModelName: router ? undefined : 'Ajax',
		note: note(checkpoint, precision),
		launcher,
		launcherTools: router || gguf ? undefined : true,
		commands: [runLauncher(launcher, sha256, router)],
		checkCommand: router
			? decisions
			: `curl -q -fsS --noproxy '*' --connect-timeout 5 --max-time 180 http://127.0.0.1:${port}/v1/chat/completions${LINE}-H 'Content-Type: application/json' --data-binary ${singleQuote(chat)}`,
	};
}

export const ajaxRecipes = new Map(runs.map((run) => [run.id, ajaxRecipe(run)]));
