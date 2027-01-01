import { CLOUD_INIT_PATH } from '@/lib/fit-cloud-init.ts';
import { presetModel } from '@/lib/fit-models.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { AJAX_ROUTER } from '@/lib/serving-recipes.ts';
import { BUDGET, CLI, DELETE_APPROVAL, PUBLISHER_CODE, SAFETY, SSH } from './safety.ts';

export interface LifecycleInput {
	blockedReason?: string;
	checkpoint: string;
	manifestUrl: string;
	recipe?: ServingRecipe;
	selection: string;
	sha256: string;
	url: string;
}

interface Step {
	id: string;
	manual: string;
	prompt: string;
	title: string;
}

const SITE = 'https://recipes.hotaisle.app';
const modelPath = /^\/models\/[-.\w/]+$/u;
const selectionId = /^[-.\w]+$/u;
const checkpointId = /^[-.\w/]+$/u;
const digest = /^[a-f0-9]{64}$/u;

// Only the catalog identity and digest belong in a copied prompt or shell snippet.
// In particular, never interpolate recipe notes, commands or upstream URLs.
function validIdentity({ checkpoint, selection, url, manifestUrl, sha256 }: LifecycleInput) {
	const page = URL.parse(url);
	return (
		page?.origin === SITE &&
		url === SITE + page.pathname &&
		modelPath.test(page.pathname) &&
		selectionId.test(selection) &&
		checkpointId.test(checkpoint) &&
		manifestUrl === `${SITE}/manifest/${selection}.json` &&
		digest.test(sha256)
	);
}

function inspect({ checkpoint, selection, url, manifestUrl, sha256 }: LifecycleInput) {
	return `# Local, read-only. Check the exact bytes before inspecting JSON.
(
  set -eu
  file=$(mktemp) || exit 1
  trap 'rm -f "$file"' EXIT
  curl -qfsS --proto '=https' --max-time 30 -o "$file" '${manifestUrl}' || exit 1
  printf '%s  %s\\n' '${sha256}' "$file" | shasum -a 256 -c - || exit 1
  jq -e 'select(.checkpoint == "${checkpoint}" and .selection == "${selection}" and .url == "${url}")' "$file"
)`;
}

function blocker({ recipe, blockedReason, checkpoint }: LifecycleInput): string | undefined {
	if (blockedReason) {
		return 'Launch is blocked. Explain the warning in the guide.';
	}
	if (!recipe) {
		return 'There is no reviewed launch for this selection. Published weight size is not a GPU memory requirement.';
	}
	if (
		recipe.checkpoint !== checkpoint ||
		!recipe.commands.length ||
		recipe.commands.some((command) => !command.trim()) ||
		!recipe.checkCommand.trim()
	) {
		return 'The checkpoint, launch and check do not form a complete matching recipe.';
	}
	if (recipe.engine === 'SGLang' && recipe.routerCommand) {
		return 'This worker needs a matching prefill/decode partner, a private RDMA network and a router. One worker is not a complete deployment.';
	}
	if (!(recipe.gpus && [1, 2, 4, 8].includes(recipe.gpus / recipe.commands.length))) {
		return 'The MI300X bundle per host is not established.';
	}
}

export function manualLaunch(recipe: ServingRecipe): boolean {
	return Boolean(
		recipe.manualOnly ||
			recipe.trustRemoteCode ||
			(recipe.launcher && !recipe.example) ||
			recipe.checkpoint === 'TianxingWu/WorldFlow'
	);
}

function automaticStartup(recipe: ServingRecipe) {
	return (
		!!recipe.example &&
		recipe.commands.length === 1 &&
		recipe.gpus !== 8 &&
		!manualLaunch(recipe) &&
		!presetModel(recipe.checkpoint)?.gated
	);
}

function launchApproval(recipe: ServingRecipe, boot: boolean) {
	if (manualLaunch(recipe)) {
		return 'Manual launch only: guide me through the exact reviewed recipe.commands over SSH. Wait for me to start them; do not run them for me or automate startup.';
	}
	const ssh =
		'After my explicit launch approval, run only the reviewed recipe.commands over SSH, preserving all pins and flags.';
	if (!boot) {
		return ssh;
	}
	return `If cloud-init was used, check \`cloud-init status --long\` and the job or service status. Do not start the workload a second time. If setup failed, report the failure and ask before retrying. Otherwise, for a manual launch: ${ssh}`;
}

function workloadPrompts(recipe: ServingRecipe, cluster: boolean, video: boolean, boot: boolean) {
	const river = recipe.checkpoint === 'riverai-org/River-1-Base';
	const review = [
		'Review recipe.commands, recipe.checkCommand, notes, license, model access, storage, privileges and network use with me before proceeding. Check the exact weights, revisions, adapters, image digests and any launcher SHA-256 separately. The manifest hash does not verify downloads. Stop on missing pins, unsafe commands or unresolved prerequisites. Never pipe downloads to a shell.',
		'For gated weights, confirm access first. Let me handle any read-only token privately over verified SSH, never in chat, URLs, commands or cloud-init.',
		recipe.trustRemoteCode &&
			`${PUBLISHER_CODE} Show me the Python files at the exact model revision in the verified manifest. Explain what they read, download or send. Do not spend money or start the model unless I review and explicitly approve that code.`,
		recipe.launcher && 'Review the launcher itself and preserve its checksum check.',
		recipe.engine === 'llama.cpp' &&
			'Confirm curl 7.82+ and disk space for all pinned GGUF files and the image.',
		river &&
			'Require at least 5.4 TB free on local NVMe. Use the same absolute RIVER_DIR for both commands.',
		video &&
			'Require 160 GB free. The render command needs prior WorldFlow cloud-init setup, which renders a sample on boot. Have me review and approve that separate artifact and its pins before renting.',
		cluster &&
			'Confirm isolated private networking and capacity for the whole cluster before renting any node.',
	]
		.filter(Boolean)
		.join(' ');
	const launch = [
		'Over verified SSH, wait for guest initialization with a deadline. Check ROCm, /dev/kfd, /dev/dri, GPU count, free disk and RAM and the required runtime. Use only a dedicated host. Downloads go online; this is not an isolation guarantee.',
		recipe.spx && 'Verify SPX with `rocm-smi --showcomputepartition`; stop on a mismatch.',
		cluster &&
			'Set HEAD_IP to the private head address and IFACE_NAME to each local private interface where required. Start the head first, then each worker on its own host in recipe.commands order.',
		video && 'Confirm worldflow-setup finished successfully before rendering another sample.',
		launchApproval(recipe, boot),
		recipe.routerCommand &&
			'Review and start recipe.routerCommand separately after the workers are ready.',
		recipe.port !== null &&
			`Keep the API on host loopback port ${recipe.port}. Never expose it publicly. Leave the process running during verification.`,
	]
		.filter(Boolean)
		.join(' ');
	let verify: string;
	if (video) {
		verify =
			'Have me inspect recipe.checkCommand and copy the rendered MP4 locally with scp only after confirming the allocation’s SSH_HOST, SSH_PORT, pinned known_hosts file PINS and an unused destination. Confirm the file is playable, not an API response.';
	} else if (recipe.checkpoint === AJAX_ROUTER) {
		verify =
			'For cloud-init, wait for `cloud-init status --long` to report done without errors, stopping at the approved deadline or spend limit. On failure or timeout, report it instead of running the check. Check ajax-router.jsonl with the reviewed recipe.checkCommand in /var/lib/hotaisle-fit for cloud-init or the launch directory for SSH. Confirm the weather, email search and reminder routes and that only the arithmetic request needs reasoning. The offline classifiers do not call tools, generate answers or start an HTTP server.';
	} else if (river) {
		verify =
			'Have me run the reviewed recipe.checkCommand in the same SSH shell to verify the runner digest and generate the sample completion offline. Check the actual output; there is no HTTP server.';
	} else {
		const worker = cluster ? 'head' : 'same';
		const host = recipe.routerCommand ? 'router' : worker;
		verify = `From a second verified SSH session on the ${host} host, confirm the API is private. An active service can still be loading weights. Wait for the server’s readiness message in the logs only until the approved deadline or spend limit, whichever comes first. Stop waiting on failure or timeout and report it. Once ready, run only the reviewed recipe.checkCommand within the remaining time. Check exit status, HTTP status and response content. Match the expected served model ID, which may differ from the checkpoint. A /v1/models listing proves discovery, not inference. Do not invent a chat request, run benchmarks or execute model output.`;
	}
	return { review, launch, verify };
}

export function lifecycle(input: LifecycleInput): Step[] {
	if (!validIdentity(input)) {
		return [
			{
				id: 'all',
				title: 'Inspect only',
				prompt: 'The guide or manifest identity is invalid. Stop without fetching files, running commands or renting compute.',
				manual: '',
			},
		];
	}
	const { checkpoint, selection, url, manifestUrl, sha256, recipe } = input;
	const identity = `Checkpoint: ${checkpoint}\nSelection: ${selection}\nGuide: ${url}\nManifest: ${manifestUrl}\nSHA-256: ${sha256}`;
	const artifact = `${identity}\nFetch the manifest without credentials or redirects. Verify SHA-256 on the exact response bytes before parsing JSON. Match checkpoint, selection and url above. Stop on any mismatch; never substitute another recipe.`;
	const reason = blocker(input);
	if (reason || !recipe?.gpus) {
		return [
			{
				id: 'all',
				title: 'Inspect only',
				manual: inspect(input),
				prompt: `Inspect public metadata only. ${reason} Summarize the evidence and missing prerequisites. Do not access my account, rent hardware, generate launch commands or run code.\n\n${artifact}\n\n${SAFETY}`,
			},
		];
	}

	const nodes = recipe.commands.length;
	const perNode = recipe.gpus / nodes;
	const metal = perNode === 8;
	const cluster = nodes > 1;
	const video = checkpoint === 'TianxingWu/WorldFlow';
	const boot = automaticStartup(recipe);
	const { review, launch, verify } = workloadPrompts(recipe, cluster, video, boot);
	const kind = metal ? 'bm' : 'vm';
	const team = `--team "\${TEAM:?Set TEAM to the approved handle}"`;
	const target = metal
		? `--server "\${SERVER:?Set SERVER to the returned name}"`
		: `--vm "\${VM:?Set VM to the returned name}"`;
	const resource = `${team} ${target}`;
	const list = `hotaisle --json ${kind} list ${team}`;
	const get = `hotaisle --json ${kind} get ${resource}`;
	const remove = `hotaisle --json ${kind} delete ${resource}`;
	const ready = metal
		? `hotaisle --json bm power status ${resource}`
		: `hotaisle --json vm wait ${resource} --timeout 5m`;
	const connection = `hotaisle --json ssh ${resource}`;
	const machine = metal ? 'bare-metal server' : 'VM';
	const hardware = `${nodes} dedicated ${machine}${cluster ? 's' : ''} with ${perNode} × MI300X${recipe.spx ? ' in SPX mode' : ''} per host`;
	const access = `Use only ${hardware}. Check \`hotaisle --json whoami\`, \`hotaisle --json doctor\` including warnings, \`hotaisle --json ssh-keys list\`, \`hotaisle --json team balance --handle TEAM\` and \`hotaisle --json offers --team TEAM --kind ${kind}\`. Confirm the team handle, effective operator and user roles, my registered public key and enough credit. Require exact available bundles, adequate CPU, RAM and disk, and a firm quote. Estimate each bundle in USD as hourly_price_cents × max(planned minutes, minimum_reservation_minutes) / 6000. Sum all hosts. Stop on missing access, capacity or pricing.`;
	const manualRental = metal || cluster || video;
	const provision = manualRental
		? `Have me allocate the exact approved hardware manually in https://console.hotaisle.app and confirm each new allocation before continuing.${metal ? ' The CLI’s bm reserve flags do not select a GPU model; do not guess from CPU, RAM or disk.' : ''}${video ? ' Use only the separately approved WorldFlow setup.' : ''}`
		: `Recheck the offer. Request one VM once: \`hotaisle --json vm provision --team TEAM --gpu-model MODEL --gpu-count ${perNode}\`. Use the exact GPU model string from the approved offer.`;
	const bootChoice = `Before renting, offer cloud-init or manual SSH. For cloud-init, use only the plain Cloud-init artifact in the verified manifest. Require ${SITE}${CLOUD_INIT_PATH} with the matching recipe, node 0 and sha256. Fetch without credentials or redirects, verify the exact bytes against the artifact SHA-256, review the YAML and any launcher with me and get explicit startup approval. Only then append \`--user-data-url "$PINNED_URL"\` to that one provision command with the full pinned HTTPS URL. Otherwise omit user data.`;
	const rent = (withBoot: boolean) =>
		`Record the existing allocations with \`hotaisle --json ${kind} list --team TEAM\`. ${withBoot ? `${bootChoice} ` : ''}${provision}${manualRental || withBoot ? '' : ' No custom user data.'} Save the returned .name, deployment ID if present, team, start time and release deadline for each new rental. On timeout or partial failure, reconcile against the previous list and inspect state. Never blindly retry a mutation.`;
	const connect = `For each approved allocation, run \`${get}\`, \`${ready}\` and \`${connection}\` with the recorded values. Power is not SSH or application readiness. ${SSH}`;
	const report =
		'Use only synthetic samples. Bound every wait and retry by the approved deadline. Report what passed, what failed and any remaining charges without sharing raw logs.';
	const release = `Release only this run’s authorized rentals, including partial allocations. Preserve agreed outputs first. Immediately before deletion, compare \`${get}\` against the recorded team, name and deployment ID or other independent allocation evidence. Never rely on a name alone. ${DELETE_APPROVAL} If identity or deletion consent is uncertain, stop and alert me immediately. Otherwise run \`${remove}\` once per confirmed rental and verify absence with \`${list}\`. Powering off or stopping the workload does not end billing. Minimum charges still apply. If release is unconfirmed, warn me immediately that billing may continue. Do not wait for SSH or the manifest to recover.`;
	const existing = `Use only ${hardware} already allocated for this run. Confirm my permission, recorded team, names, deployment identities, remaining USD cap, deadline and release plan. Do not rent, rebuild or delete anything. If blocked, alert me immediately about cleanup and continuing charges.`;
	const discovery = `# Local. Set TEAM to the confirmed team handle. Read warnings even on success.
hotaisle skill
hotaisle --json whoami
hotaisle --json doctor
hotaisle --json ssh-keys list
hotaisle --json team balance --handle "\${TEAM:?Set TEAM to the approved handle}"
hotaisle --json offers ${team} --kind ${kind}
${list}`;
	const pin = `# Local. Set ${metal ? 'SERVER' : 'VM'} to the returned name. Confirm the deployment ID.
${get} &&
${ready} &&
${connection}
# Match the host and port in Console → SSH host keys. Stop on any mismatch.
# Save Public keys for known_hosts to a fresh file named by PINS.
# Only after checking the JSON above, set SSH_HOST and SSH_PORT and uncomment to connect.
# ssh -a -o StrictHostKeyChecking=yes -o GlobalKnownHostsFile=/dev/null -o UpdateHostKeys=no -o "UserKnownHostsFile=\${PINS:?Set PINS}" -p "\${SSH_PORT:?Set SSH_PORT}" -- "hotaisle@\${SSH_HOST:?Set SSH_HOST}"`;
	return [
		{
			id: 'all',
			title: 'Full workflow',
			manual: inspect(input),
			prompt: [
				'Help me rent, launch, check and release this exact Hot Aisle setup. This request alone is not approval to spend.',
				artifact,
				SAFETY,
				CLI,
				review,
				access,
				BUDGET,
				rent(boot),
				connect,
				launch,
				verify,
				report,
				`On completion, failure, cancellation or timeout: ${release}`,
			].join('\n\n'),
		},
		{
			id: 'provision',
			title: 'Provision',
			prompt: [
				'Provision only. Hand off the verified connection details and active billing deadline to me without starting a workload yourself. Keep responsibility for the agreed release until I accept handoff.',
				artifact,
				SAFETY,
				CLI,
				review,
				access,
				BUDGET,
				rent(false),
				connect,
				`Only on failure, cancellation or reaching the release deadline before handoff: ${release}`,
			].join('\n\n'),
			manual: `${discovery}\n${
				manualRental
					? `# Confirm the exact configuration in Console before renting manually.${metal ? '\nhotaisle bm reserve --help' : ''}`
					: `# Billable. Confirm the rate, minimum, budget and deadline first. Set a timer.\n# Uncomment once with the approved offer’s GPU_MODEL. Save the returned name and deployment ID.\n# hotaisle --json vm provision ${team} --gpu-model "\${GPU_MODEL:?Set GPU_MODEL from offers}" --gpu-count ${perNode}`
			}`,
		},
		{
			id: 'run',
			title: 'Launch',
			manual: pin,
			prompt: [
				'Help me launch this selection only.',
				artifact,
				SAFETY,
				CLI,
				existing,
				review,
				connect,
				launch,
				report,
			].join('\n\n'),
		},
		{
			id: 'verify',
			title: 'Verify',
			manual: '',
			prompt: [
				'Verify this selection without starting or changing the deployment.',
				artifact,
				SAFETY,
				CLI,
				existing,
				connect,
				'Review recipe.checkCommand with me first. Stop if it contacts an unapproved destination, exposes secrets, or runs unverified code.',
				verify,
				report,
			].join('\n\n'),
		},
		{
			id: 'release',
			title: 'Release',
			prompt: [
				'Help me end billing now. This recipe identifies the workload, not the rental. Do not fetch or execute it. Ask me for the allocation record.',
				identity,
				SAFETY,
				CLI,
				release,
			].join('\n\n'),
			manual: `# Local. Match team, name and deployment ID to the saved allocation first.\n${get}\n# Ending the rental will permanently erase all files on the machine.\n# Copy your results elsewhere first. Uncomment only with explicit deletion approval.\n# ${remove}\n# Confirm the rental is gone. If not, billing may continue.\n${list}`,
		},
	];
}
