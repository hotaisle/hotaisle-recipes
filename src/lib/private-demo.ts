import images from '@/data/recipes/images.json';
import { demoCloudInit } from '@/lib/demo-cloud-init.ts';
import type { DemoRecipe } from '@/lib/inference-recipes.ts';
import { recipeCost, recipeURL } from '@/lib/inference-recipes.ts';
import { MI300X_VM_PRICE } from '@/lib/pricing.ts';
import { BUDGET, CLI, SAFETY, SSH } from '@/lifecycle/safety.ts';
import { sha256 } from '@/manifest.ts';
import { revisionUrl } from '@/scripts/fit-revision.ts';

export const DEMO_CHECK = 'sudo hotaisle-demo';
// Check the running network namespace from the guest, not with tools in the image.
export const DEMO_INSPECT = `runtime=$(sudo cat /run/hotaisle-demo-runtime) &&
pid=$(sudo "$runtime" inspect --format '{{.State.Pid}}' hotaisle-private) &&
test "$pid" -gt 0 &&
sudo nsenter --target "$pid" --net -- ip -brief link &&
sudo nsenter --target "$pid" --net -- ss -ltn 'sport = :8000'`;

export const overview = {
	intro: 'Try Qwen or DeepSeek on a dedicated virtual machine (VM) with one AMD MI300X GPU and 192 GB of GPU memory. Run a sample with an AI agent or connect yourself over SSH.',
	pricing: `Estimates include setup and downloads at ${MI300X_VM_PRICE}. Check your team’s live rate and minimum charge before renting.`,
	billing: 'The VM doesn’t expire. Billing continues until you delete it.',
	isolation:
		'The VM downloads the model online. Then it starts vLLM in a separate container with no external network and no published ports. The VM stays online for SSH.',
	scope: 'These checks cover the running container. They can’t verify the host, its physical location or data deletion.',
	before: 'You’ll need team credit and a registered SSH public key. Review who can access the VM. Set a spending limit and a reminder to end the rental, even if setup fails.',
	background: 'https://hotaisle.xyz/blog/case-for-small-distributed-on-demand-ai-compute',
};

export const demoReview =
	'Check the cloud-init file, model license and image before renting. Compare the file’s SHA-256 with a trusted copy. Stop on a mismatch. Never put secrets in the URL, YAML or agent chat.';
export const agentInstructions =
	'Give this prompt to an agent with terminal access. Approve the rental and launch only after review. The agent runs just the sample and must ask again before deleting the VM.';
export const release =
	'Deleting the VM will permanently erase all files on it. Copy any results you need off the VM first. In Console, match the team, VM name and deployment ID, then choose Delete VM. Check that it’s gone from the active list and review the receipt in history. Closing SSH or powering down doesn’t stop billing.';

function agentPrompt(recipe: DemoRecipe, yaml: string) {
	return `Run a private demo of ${recipe.model} on one new, dedicated single-GPU AMD MI300X VM. Limit: ${recipe.minutes} minutes including setup (about ${recipeCost(recipe.minutes)} before rental minimums). This prompt is not consent to spend, launch or delete.

${SAFETY}
${CLI} With my approval, Homebrew users can run \`brew install hotaisle/tap/hotaisle\`.

Fetch this public cloud-init file without credentials or redirects. Compare the exact bytes to the SHA-256 in the URL before reading it. Stop on any mismatch. Review the setup, pinned model revision, license, image digest and network settings with me. Use this exact URL for --user-data-url:
${yaml}

Use \`hotaisle --agent offers\` for my team. Confirm capacity, enough credit and my registered SSH public key or stop. ${BUDGET}

Get explicit approval to provision and launch with this cloud-init file. List existing VMs first. Provision once and record the team, VM name and deployment ID. On timeout, reconcile against the previous list. Never blindly retry.

${SSH} Over verified SSH, run \`${DEMO_CHECK}\` within the remaining time. Confirm the GPU, image, network mode none, only loopback, expected model ID and sample reply. Report the result, not raw logs. For other prompts, direct me to my own SSH session.

On completion, failure or timeout, warn me that deleting the VM will permanently erase all files on it. Confirm that I have copied any results I need off the VM. Match the recorded allocation and ask again for explicit approval to delete this VM and its data. Only then delete it and verify it is no longer active. If identity, approval or release is uncertain, alert me immediately that billing may continue.`;
}

export function demoGuide(recipe: DemoRecipe) {
	const digest = sha256(demoCloudInit(recipe));
	const yaml = recipeURL(recipe, digest);
	const revisionHref = revisionUrl({ checkpoint: recipe.model, revision: recipe.revision });
	if (!revisionHref) {
		throw new Error(`Invalid private demo revision: ${recipe.model}`);
	}
	const [repository] = images.vllm.split('@');
	return {
		digest,
		yaml,
		revisionHref,
		image: images.vllm,
		imageHref: `https://hub.docker.com/v2/repositories/${repository.replace('docker.io/', '')}/tags/v${images.vllmVersion}`,
		agent: { id: 'all', title: 'AI setup prompt', prompt: agentPrompt(recipe, yaml) },
		manual: [
			{
				title: 'Create a one-GPU VM',
				text: 'In the Console, choose a new VM with one MI300X. Check team credit, SSH key access, the rate and minimum charge. Select Custom cloud-init and paste the entire URL, including the checksum.',
				command: { id: 'user-data', title: 'Cloud-init URL', code: yaml },
				after: `Set a spending limit and a ${recipe.minutes}-minute timer before confirming the rental and launch. Save the team, VM name and deployment ID.`,
			},
			{
				title: 'Connect and run the sample',
				text: 'Use the Console’s SSH command. Match the host, port, key type and SHA-256 fingerprint to SSH host keys for this VM. Stop on missing or changed keys. Don’t forward your SSH agent.',
				command: { id: 'check', title: 'Run over SSH', code: DEMO_CHECK },
				after: `The check waits for cloud-init, shows the GPU and image, then verifies network mode none, only the loopback interface and model ID ${recipe.model} before sending the sample. Check the reply and the time left before retrying.`,
			},
			{
				title: 'Verify isolation from the VM',
				text: 'Inspect the running container’s network from the SSH session. Only the loopback interface (lo) should appear, with vLLM listening on 127.0.0.1:8000. Stop if anything differs.',
				command: { id: 'inspect', title: 'Inspection commands', code: DEMO_INSPECT },
				after: overview.scope,
			},
			{
				title: 'Chat over SSH (optional)',
				text: 'After the checks pass, enter your own prompts directly in the terminal, not in the agent chat. Keep credentials out of prompts. Press Ctrl+C to leave.',
				command: {
					id: 'chat',
					title: 'Start a fresh chat',
					code: 'sudo hotaisle-demo chat',
				},
			},
		],
	};
}
