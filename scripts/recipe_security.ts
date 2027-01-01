import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import { origin } from '@/site.ts';

const BAILING_ASSET = 'public/assets/recipes/experiments/model/bailing_mrope.py';
const MEASURED_ASSET = 'b76ee70f00452347da7a845be99506e4ed972aebf8af915acf1f4bb315f2101a';
const GUARDED_ASSET = '34eeb87f863b52c8bb41fda7537e6b7f02acb9d60981257f7f337b1d342b431e';
const MEASURED_LAUNCH = '0973c1f2e7d930cf5f119649ff564838316e414b498617c1c652790d37259439';
const sha256 = (text: string | Buffer) => createHash('sha256').update(text).digest('hex');

// Preserve the imported measurement and apply this local fix on every export.
// Updating any of these pins requires reviewing the new source and launcher.
export function withRecipeSecurity(
	id: string,
	launch: { recipe: ServingRecipe; script: string }
): { recipe: ServingRecipe; script: string } {
	if (id !== 'vllm-inclusionai-ling-3.2-air-default') {
		return launch;
	}
	if (
		sha256(launch.script) !== MEASURED_LAUNCH ||
		sha256(readFileSync(BAILING_ASSET)) !== GUARDED_ASSET ||
		launch.script.split(MEASURED_ASSET).length !== 3 ||
		!launch.recipe.commands.every((command) => command.includes(MEASURED_LAUNCH))
	) {
		throw new Error('Review the Bailing cache guard and its launcher pins');
	}
	const script = launch.script
		.replaceAll('https://hotaisle.xyz/assets/will-it-fit/', `${origin}/assets/recipes/`)
		.replaceAll(MEASURED_ASSET, GUARDED_ASSET)
		.replace(
			'set -euo pipefail',
			'# Cache-row bounds guard added after the measured run; GPU retest pending.\nset -euo pipefail'
		);
	const pin = sha256(script);
	return {
		script,
		recipe: {
			...launch.recipe,
			benchmark: undefined,
			testedAt: undefined,
			testedVersion: undefined,
			commands: launch.recipe.commands.map((command) =>
				command.replaceAll(MEASURED_LAUNCH, pin)
			),
			note: `${launch.recipe.note ?? ''} The launcher now includes a rotary cache-row bounds guard added after the reported measurement. This guarded build has not been retested on MI300X.`,
		},
	};
}
