import { origin } from '@/site.ts';
import type { rows } from '@/training.ts';
import { digest, info, parameters, runner } from '@/training.ts';
import { BUDGET, CLI, DELETE_APPROVAL, SAFETY, SSH } from './safety.ts';

export function trainingSteps(row: (typeof rows)[number]) {
	const kind = row.bareMetal ? 'bm' : 'vm';
	const argument = row.bareMetal ? '--server SERVER' : '--vm VM';
	const hardware = `one ${row.allocated} × MI300X ${row.bareMetal ? 'bare-metal server' : 'VM'}, using ${row.gpus} GPUs for training`;
	const pins = `Configuration: ${origin}${row.path}\nManifest: ${origin}${info.path}\nSHA-256: ${info.sha256}`;
	const identity = `Train modded-NanoGPT (ANVIL2) from scratch with tinygrad on ${hardware}. This prompt does not authorize spending.\n${pins}`;
	const review = `Fetch the manifest and ${origin}${runner} without redirects or credentials. Before parsing, match their exact bytes to the manifest hash above and runner SHA-256 ${digest}. Match the configuration URL, active GPUs, billed GPUs and command. Stop on any mismatch. Review the source changes, Docker privileges, image digest, dependencies and dataset terms with me before spending or executing.`;
	const record = `hotaisle --json ${kind} get --team TEAM ${argument}`;
	const list = `hotaisle --json ${kind} list --team TEAM`;
	const provision = `Check whoami, doctor, my registered SSH key, team balance and “hotaisle --json offers --team TEAM --kind ${kind}”. Require exact hardware and an available quote. ${BUDGET} Agree on an absolute release deadline and cleanup backup before reserving. Save the output of “${list}” locally. ${row.bareMetal ? 'Have me select the approved 8-GPU MI300X server in Console. Do not guess the hardware from CPU or RAM.' : `After approval, recheck the offer and run “hotaisle --json vm provision --team TEAM --gpu-model MODEL --gpu-count ${row.allocated}” once with the approved offer’s GPU model.`} Save the team, new allocation name, deployment ID, price and deadline. Reconcile errors, timeouts and partial reservations against the previous list; never retry a mutation blindly.`;
	const existing = `Use only ${hardware} already approved for this run. Match the recorded team, allocation and deployment ID with “${record}”. Confirm the remaining budget, release deadline and who has explicitly accepted cleanup responsibility. If uncertain, stop and alert me. No new rentals or deletions. On completion, error, cancellation or timeout, immediately notify me and the cleanup owner about release and continuing charges.`;
	const launch = `${SSH} On the idle, approved host check available disk, Docker, /dev/kfd and render devices. Use a non-root Docker user and a private empty directory. Download train.sh over HTTPS as above and recheck its SHA-256 on the host immediately before launch. Never pipe to a shell. After my explicit launch approval, run “bash train.sh ${row.gpus}” once. Record its exit code and printed directory, even on failure. Bound setup, training and verification by the approved deadline with time for cleanup. Do not weaken checks or overwrite earlier attempts.`;
	const verify = `Preserve run.log and run.status from that attempt together, including on failure. In an empty private local directory with the reviewed train.sh, put only those two files in an evidence subdirectory. With my approval, from that subdirectory run only “bash ../train.sh --verify ${row.gpus}”. Require exit code 0 from the verifier and a matching run.status with runner exit status 0, GPT-2 mask SHA-256 OK and “Canonical validation target met.” Require all progress reports through step ${parameters.steps}/${parameters.steps} before final evaluation and exactly one FINAL RESULT with canonical loss ≤ ${parameters.canonicalLossTarget.toFixed(4)}. A schedule header, partial output or missing evidence is not success. Report loss, training time, full command time if measured and evidence locations.`;
	const release = `Preserve agreed outputs first, including failed attempts’ run.log and run.status if available. Release only this run’s rentals, including partial allocations. Immediately before deletion, match “${record}” to the recorded team, name and deployment ID. ${DELETE_APPROVAL} If identity or consent is uncertain, alert me and the backup immediately and do not delete. Otherwise run “hotaisle --json ${kind} delete --team TEAM ${argument}” once. Confirm absence with “${list}”. Warn immediately if release is not confirmed. Stopping training does not stop billing. The minimum charge still applies.`;
	const handoff = `Stop before launch. Give me the allocation record, active charges, timer and release deadline. Keep cleanup responsibility until I explicitly accept the handoff and release plan. Silence is not acceptance. On error, cancellation, timeout or reaching the cleanup cutoff without acceptance: ${release}`;
	const actions = [
		[
			'all',
			'Full workflow',
			identity,
			review,
			provision,
			launch,
			verify,
			`You are responsible for cleanup by the release deadline. On completion, error, cancellation or timeout: ${release}`,
		],
		['provision', 'Provision', identity, review, provision, handoff],
		['run', 'Train', identity, existing, review, launch, verify],
		[
			'verify',
			'Verify',
			`Check the existing ${row.label} ANVIL2 run only. Do not start a workload or execute anything from the host.\n${pins}`,
			existing,
			review,
			SSH,
			verify,
		],
		[
			'release',
			'Release',
			`Release the authorized ANVIL2 rental only: ${hardware}. Ask me for the saved allocation record. Do not rent anything.`,
			release,
		],
	];
	return actions.map(([id, title, opening, ...instructions]) => ({
		id,
		title,
		prompt: [opening, CLI, SAFETY, ...instructions].join('\n\n'),
	}));
}
