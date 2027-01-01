import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { BUDGET, DELETE_APPROVAL, PUBLISHER_CODE, SAFETY, SSH } from '@/lifecycle/safety.ts';

export const INSPECT_ONLY = {
	title: 'Inspect only',
	prompt: `Inspect public metadata only. These settings don’t match a reviewed recipe. Explain what needs review. Do not access my account, spend money, rent hardware, generate launch commands or run code.\n\n${SAFETY}`,
};

export async function commandDigest(command: string) {
	const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(command));
	return Array.from(new Uint8Array(bytes), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

// Custom commands aren't covered by the published manifest. Pin the exact bytes
// displayed in Manual commands, never copy shell text or arbitrary URL parameters.
export async function customPrompt(recipe: ServingRecipe, guide: URL, settings: string) {
	const { commands, checkCommand, routerCommand, gpus, checkpoint } = recipe;
	const hardware =
		commands.length > 1
			? `${commands.length} hosts with ${Number(gpus) / commands.length} MI300X GPUs each`
			: `${gpus} × MI300X ${gpus === 8 ? 'bare metal' : 'VM'}`;
	const selection = `${checkpoint} on ${hardware}${routerCommand ? ' per worker' : ''}\n${settings}\n${guide.href}`;
	if (routerCommand || !globalThis.crypto?.subtle) {
		const reason = routerCommand
			? 'This is only one worker. Identify the matching prefill/decode worker, private RDMA network and router required for a complete deployment.'
			: 'Open the guide over HTTPS to verify command checksums before proceeding.';
		return `${selection}\n\n${reason}\n\n${INSPECT_ONLY.prompt}`;
	}
	const hashes = await Promise.all([...commands, checkCommand].map(commandDigest));
	const pins = hashes.map((digest, index) => {
		const launch = commands.length > 1 ? `Node ${index}` : 'Launch';
		return `${index === commands.length ? 'Check' : launch} SHA-256: ${digest}`;
	});
	return [
		`Help me review and run this untested custom SGLang configuration. This is not approval to spend or execute code.\n\n${selection}`,
		`Open the link with JavaScript enabled. In Manual commands, verify the exact UTF-8 bytes of each copied command without adding a newline. Stop if any setting or hash differs, or if you can't read the commands. Do not substitute the published recipe or cloud-init.\n${pins.join('\n')}`,
		SAFETY,
		'Show me the commands, image digests, model revision and any patches. Check memory, storage, network isolation, licenses, access and compatibility before renting. A matching hash does not establish safety. Stop on missing pins or unresolved requirements.',
		recipe.trustRemoteCode &&
			`${PUBLISHER_CODE} Require my explicit review and approval of that revision before renting or starting it.`,
		BUDGET,
		'Have me rent the approved hardware in Hot Aisle Console. Record the team, allocation name, deployment ID and deadline for each new machine. Never reuse or change another allocation.',
		SSH,
		'Over verified SSH, help me run the reviewed launch commands manually, one per host, only after my approval. Keep the API private. Check the model ID with the verified check command from a second SSH session. Report failures and remaining charges.',
		`On completion, failure or timeout, match the recorded allocation IDs and team in Console. ${DELETE_APPROVAL} Have me release each approved rental and confirm billing has ended. Stopping the server does not end billing.`,
	]
		.filter(Boolean)
		.join('\n\n');
}
