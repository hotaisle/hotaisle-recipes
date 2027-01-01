import type { ParameterModel } from '@/lib/fit-models.ts';
import { MODEL_LOOKUP_PATH } from '@/lib/fit-models.ts';
import type { FitSettings } from '@/lib/model-fit.ts';
import { origin } from '@/site.ts';

export const CLOUD_INIT_PATH = `${MODEL_LOOKUP_PATH}/cloud-init.yaml`;
export const FIT_ORIGIN = origin;
const SHA256 = /^[a-f0-9]{64}$/u;
export const REMOTE_CODE_START =
	'This model runs code from its publisher. Review the code at the pinned revision, then run `sudo hotaisle-fit` over SSH to start the server.';
const CLOUD_INIT_INTRO =
	'Cloud-init sets up a virtual machine the first time it starts, using instructions in a YAML file.';

export function supportsCloudInit(gpus: number | null) {
	return gpus === 1 || gpus === 2 || gpus === 4;
}

export function cloudInitUsage() {
	return `${CLOUD_INIT_INTRO} Review the file, then paste the full URL into Custom cloud-init in the Hot Aisle web console. Keep the SHA-256 in the URL so a changed file won’t run.`;
}

export function cloudInitStart(gated?: boolean) {
	return gated
		? 'After Hugging Face approves access, connect over SSH and run `sudo hotaisle-fit`. Enter a read-only token at the prompt, never in the URL or YAML.'
		: 'Docker or Podman downloads the model and starts the server on boot. Check progress over SSH with `sudo journalctl -fu hotaisle-fit`.';
}

export function modelCloudInitPath(model: ParameterModel, settings: FitSettings) {
	const { engine, precision, context, sequences } = settings;
	const params = new URLSearchParams({
		model: model.id,
		engine,
		precision,
		context: String(context),
		sequences: String(sequences),
	});
	return `${CLOUD_INIT_PATH}?${params}`;
}

export function recipeCloudInitPath(recipe: string, node: number) {
	return `${CLOUD_INIT_PATH}?${new URLSearchParams({ recipe, node: String(node) })}`;
}

export function cloudInitPin(params: URLSearchParams) {
	const pins = params.getAll('sha256');
	return pins.length === 1 && SHA256.test(pins[0]) ? pins[0] : undefined;
}

export function pinnedCloudInitPath(path: string, sha256: string | null) {
	if (
		!sha256 ||
		!SHA256.test(sha256) ||
		!path.startsWith(`${CLOUD_INIT_PATH}?`) ||
		path.includes('#') ||
		new URL(path, FIT_ORIGIN).searchParams.has('sha256')
	) {
		throw new Error('Expected an unpinned cloud-init path and a valid SHA-256.');
	}
	return `${path}&sha256=${sha256}`;
}
