import type { APIRoute } from 'astro';
import { link, trainingHardware, trainingIndex } from '@/recipe-index.ts';
import { rows, trainingPage } from '@/training.ts';

export const GET: APIRoute = () => {
	const { directory, url, markdown, manifest, sha256, configurations } = trainingIndex;
	const setups = configurations.map((setup, i) => {
		const row = rows[i];
		return `- ${link(trainingHardware(setup), setup.url)}: ${row.training.toFixed(2)} s training, canonical loss ${row.canonical.toFixed(4)}.`;
	});
	const text = `# ${trainingPage.title}

[Training directory](${directory.url})

${trainingPage.description}

## [tinygrad](${url})

Train modded-NanoGPT (ANVIL2) from scratch on FineWeb10B. The default uses all eight GPUs on a bare-metal server. Using only four GPUs on that server still bills for eight.

These measurements used an earlier runner, not the current download. Training time excludes setup, warmup and validation.

${setups.join('\n')}

The [PR #45 replication](${url}?tab=history#upstream) uses a different 1,142-step workload. Compare both seeds and [geohot’s latest reported results](${new URL('/api/tinygrad', url).href}) separately from the earlier runs.

[Choose the commands and agent prompt for your setup](${markdown}). Verify the [manifest](${manifest}) against an independently saved SHA-256 before parsing. Published SHA-256: ${sha256}

Get explicit approval before spending, launching or deleting an allocation. Confirm release to stop billing.
`;
	return new Response(text, { headers: { 'Content-Type': 'text/markdown; charset=utf-8' } });
};
