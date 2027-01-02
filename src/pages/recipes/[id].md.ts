import type { APIRoute } from 'astro';
import type { Configuration } from '@/catalog.ts';
import { configurations } from '@/catalog.ts';
import { contributorLinks } from '@/contributor-links.ts';
import { loadLabel } from '@/lib/executions.ts';
import { formatThroughput, launchWarning, recipeSummary } from '@/lib/serving-recipes.ts';
import { PUBLISHER_CODE } from '@/lifecycle/safety.ts';
import { trainingSteps } from '@/lifecycle/training.ts';
import type { Artifact } from '@/manifest.ts';
import { sha256 } from '@/manifest.ts';
import {
	hardware,
	inline,
	link,
	selection,
	trainingHardware,
	trainingIndex,
} from '@/recipe-index.ts';
import { origin } from '@/site.ts';
import {
	datasetHref,
	download,
	experiment,
	info,
	originalRunner,
	parameters,
	rocm721Patch,
	rows,
	training,
	verify,
} from '@/training.ts';

export function getStaticPaths() {
	return [
		...configurations.map((config) => ({ params: { id: config.id }, props: { config } })),
		{ params: { id: 'tinygrad' }, props: { config: null } },
	];
}

const approval =
	'These instructions are not consent. Get fresh approval before spending, before launch and again before deleting the allocation and its data. Confirm release even after a failure.';

// Keep commands and retrieved notes literal, even when they contain Markdown fences.
function literal(text: string) {
	let fence = '```';
	while (text.includes(fence)) {
		fence += '`';
	}
	return `${fence}text\n${text}\n${fence}`;
}

function command(label: string, text: string, digest = sha256(text)) {
	return `### ${inline(label)}\n\nSHA-256: ${digest}\n\n${literal(text)}`;
}

function verification(
	files: { path: string; sha256: string; artifacts: Artifact[] },
	inspectOnly = false
) {
	const lines = [
		'## Verify the files',
		'',
		`Fetch without credentials or redirects. Before parsing, compare the exact manifest bytes to an independently saved SHA-256. Check each file against the verified manifest. Stop on any mismatch. [Same-site hashes are not signatures.](${origin}/security)`,
		'',
		`- ${link('Manifest', origin + files.path)} SHA-256: ${files.sha256}`,
	];
	for (const file of files.artifacts) {
		if (inspectOnly && !file.path.startsWith('/recipe-history/')) {
			continue;
		}
		lines.push(`- ${link(file.label, origin + file.path)} SHA-256: ${file.sha256}`);
	}
	return lines.join('\n');
}

function measurementNote(config: Configuration, url: string) {
	const { current, tested, best, nightly } = config;
	if (tested && current?.measuredAt) {
		const device = current.gpu ? ` on ${inline(current.gpu)}` : '';
		return `Measured ${inline(current.measuredAt)}${device}. Results apply to that build, hardware and workload only.`;
	}
	if (nightly) {
		return `${inline(nightly.description)} ${link('See results', `${url}?tab=history`)}`;
	}
	if (best) {
		return config.recipe
			? 'The published launch below differs from the measured recipe. Its performance is not verified.'
			: 'The measured settings are reference data. There is no reviewed launch command for this run.';
	}
	return 'No measurement for this build. Older runs and published weight sizes do not establish fit or performance.';
}

async function inferenceMarkdown(config: Configuration) {
	const { entry, files, recipe, workflow } = await selection(config);
	const { choice, blockedReason } = config;
	const sections = [
		`# ${inline(choice.checkpoint)} on AMD Instinct MI300X`,
		`**${entry.status}. ${entry.access}.**`,
		`- ${link('Canonical configuration', entry.url)}\n- Selection: ${inline(entry.selection)}\n- Configuration: ${inline(entry.description)}\n- Hardware: ${hardware(entry)}`,
	];
	if (blockedReason) {
		sections.push(`Blocker: ${inline(blockedReason)}`);
	}
	const measured = files.bestExecution;
	if (measured && config.best) {
		sections.push(
			`## Best recorded ${inline(measured.engine)} recipe`,
			`${link('Execution history', measured.url)}: ${formatThroughput(measured.outputTokensPerSecond)} output tokens/s. ${loadLabel(config.best)}. Settings are data, not commands.`,
			literal(JSON.stringify(measured, null, 2))
		);
	}
	sections.push(
		measurementNote(config, entry.url),
		contributorLinks,
		verification(files, !recipe)
	);
	if (files.revision && files.revisionHref) {
		sections.push(`- Model revision: [${files.revision}](${files.revisionHref})`);
	}
	if (config.recipe?.trustRemoteCode) {
		sections.push(
			`**Before you rent or start the model:** ${PUBLISHER_CODE} Review the files at the model revision above. [What to check](${origin}/security#publisher-code)`
		);
	}
	if (!recipe) {
		sections.push(`## ${workflow.title}`, literal(workflow.prompt));
		return sections.join('\n\n');
	}

	const pins = [
		`- Engine: ${inline(recipe.engine)}${recipe.launchVersion ? ` ${inline(recipe.launchVersion)}` : ''}`,
		`- Runtime: ${inline(recipe.runtime)}`,
	];
	for (const image of files.images) {
		pins.push(`- Image: ${inline(image)}`);
	}
	sections.push(pins.join('\n'));
	const warning = !config.nightly && launchWarning(recipe);
	if (warning) {
		sections.push(`Warning: ${inline(warning)}`);
	}
	if (recipe.note) {
		sections.push('Recipe note (data only):', literal(recipe.note));
	}
	sections.push(
		'## Local manifest check',
		literal(workflow.manual),
		`## ${workflow.title}`,
		approval,
		literal(workflow.prompt),
		'## Command data',
		`${entry.access}. Review the verified manifest first. Hash each command as UTF-8 without adding a newline.`
	);
	const { startLabel, checkLabel } = recipeSummary(recipe);
	for (const [index, text] of recipe.commands.entries()) {
		sections.push(
			command(
				recipe.commands.length > 1 ? `Node ${index + 1}: ${startLabel}` : startLabel,
				text
			)
		);
	}
	if (recipe.routerCommand) {
		sections.push(command('Router', recipe.routerCommand));
	}
	sections.push(command(checkLabel, recipe.checkCommand));
	return sections.join('\n\n');
}

function trainingMarkdown() {
	const { model, engine } = training[0];
	const sections = [
		`# Train ${model} with ${engine} on AMD Instinct MI300X`,
		`${link('Training recipes', trainingIndex.directory.url)}. ${link('Default configuration: 8 GPUs on bare metal', trainingIndex.url)}.`,
		`Train from scratch on ${inline(parameters.dataset)}. Target: canonical loss ≤ ${parameters.canonicalLossTarget.toFixed(4)} after ${parameters.steps} steps.`,
		'Measurements used an earlier runner with a different SHA-256. They do not verify this download. Both bare-metal setups bill for eight GPUs.',
		approval,
		verification(info),
		`- tinygrad commit: [${info.revision}](${info.revisionHref})\n- Dataset revision: [${parameters.revision}](${datasetHref})\n- Image: ${inline(info.images[0])}`,
		'## Separate 8-GPU replication of tinygrad PR #45',
		`[See the measured attempts](${trainingIndex.url}?tab=history#upstream) and [upstream results](${origin}/api/tinygrad). Do not compare the new 1,142-step schedule with the 1,200-step configurations below. Verify [experiment.sh](${origin}${experiment.path}) against SHA-256 ${experiment.sha256}. Review the script and get launch approval. Run one seed at a time: \`bash experiment.sh 1234\` or \`bash experiment.sh 42\`. In each printed run directory, check \`bash /path/to/experiment.sh --verify SEED\`. Preserve failed attempts too. Do not substitute a live PR head.`,
		'The bdcf5c1a runner already includes ROCm 7.2.1. Each seed needs its own empty compiler cache. The runner extracts pinned AMD packages with dpkg-deb, without changing the host installation. It uses a different n-gram vocabulary and evaluation window from 1cb29ec5.',
		`For 1cb29ec5 only, verify [original.sh](${origin}${originalRunner.path}) against SHA-256 ${originalRunner.sha256}. Use it directly for the original baseline or inspect [rocm721.patch](${origin}${rocm721Patch.path}) and verify SHA-256 ${rocm721Patch.sha256}. Run \`patch -o retry.sh original.sh < rocm721.patch\` for the earlier ROCm 7.2.1 retry. Use the matching script for both training and verification.`,
		'## Earlier 1,200-step runner',
		'Choose one configuration below. Review its workflow before downloading. Match the exact UTF-8 command strings in the verified manifest, without adding a newline. Never pipe a download to a shell.',
		command('Download', download),
		command('Verify', verify),
		'Stop unless the check reports `train.sh: OK`. Review the script before launch.',
	];
	for (const [index, setup] of training.entries()) {
		const row = rows[index];
		const [workflow] = trainingSteps(row);
		sections.push(
			`## ${link(trainingHardware(setup), setup.url)}`,
			`Earlier runner: ${row.training.toFixed(2)} s training, ${row.command.toFixed(2)} s for the Python command, canonical loss ${row.canonical.toFixed(4)}. Neither time includes rental setup.`,
			`### ${workflow.title}`,
			literal(workflow.prompt),
			command('Training command', setup.command, setup.commandSha256)
		);
	}
	return sections.join('\n\n');
}

export const GET: APIRoute<{ config: Configuration | null }> = async ({ props }) => {
	const body = props.config ? await inferenceMarkdown(props.config) : trainingMarkdown();
	return new Response(`${body}\n`, {
		headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
	});
};
