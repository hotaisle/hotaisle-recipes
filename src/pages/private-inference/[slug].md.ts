import type { APIRoute } from 'astro';
import type { DemoRecipe } from '@/lib/inference-recipes.ts';
import {
	MACHINE_SETUP,
	PRIVATE_INFERENCE,
	RECIPES,
	recipeCost,
	recipePage,
} from '@/lib/inference-recipes.ts';
import { agentInstructions, demoGuide, demoReview, overview, release } from '@/lib/private-demo.ts';
import { consoleUrl, origin } from '@/site.ts';

export function getStaticPaths() {
	return RECIPES.map((recipe) => ({ params: { slug: recipe.slug }, props: { recipe } }));
}

export const GET: APIRoute<{ recipe: DemoRecipe }> = ({ props: { recipe } }) => {
	const { title, url } = recipePage(recipe);
	const guide = demoGuide(recipe);
	const text = [
		`# ${title}`,
		`[Demo page](${origin}${url}) · [All private demos](${origin}${PRIVATE_INFERENCE.href}.md)`,
		`Ask ${recipe.name} to ${recipe.goal}.`,
		`One AMD MI300X VM with 192 GB of GPU memory, BF16 and an 8,192-token context. Estimated ${recipeCost(recipe.minutes)} for ${recipe.minutes} minutes. ${overview.pricing} **${overview.billing}**`,
		overview.isolation,
		`## ${recipe.task}`,
		'The demo sends this sample after checking the model and network:',
		`\`\`\`text\n${recipe.sample}\n\`\`\``,
		'## Review the setup',
		`${demoReview} [How to check a file](${origin}/security#downloads)`,
		`- Model: ${recipe.model}\n- Revision: [${recipe.revision}](${guide.revisionHref})\n- vLLM image: [${guide.image}](${guide.imageHref})\n- [Cloud-init YAML](${guide.yaml}) SHA-256: ${guide.digest}`,
		'## Run with an AI agent',
		agentInstructions,
		`\`\`\`text\n${guide.agent.prompt}\n\`\`\``,
		`## Run it yourself in the [Console](${consoleUrl})`,
		`Skip these steps if an agent is running the demo. ${MACHINE_SETUP}`,
		...guide.manual.map(({ title: step, text: instructions, command, after }, index) =>
			[
				`### ${index + 1}. ${step}`,
				instructions,
				command.title,
				`\`\`\`${command.id === 'user-data' ? 'text' : 'bash'}\n${command.code}\n\`\`\``,
				after,
			]
				.filter(Boolean)
				.join('\n\n')
		),
		`## [Release the VM](${origin}/security#end-rental)`,
		release,
	].join('\n\n');
	return new Response(`${text}\n`, {
		headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
	});
};
