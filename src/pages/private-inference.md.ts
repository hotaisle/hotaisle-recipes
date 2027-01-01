import type { APIRoute } from 'astro';
import { RECIPES, recipeCost, recipePage, recipePath } from '@/lib/inference-recipes.ts';
import { overview, release } from '@/lib/private-demo.ts';
import { consoleUrl, origin } from '@/site.ts';

export const GET: APIRoute = () => {
  const { title, url } = recipePage();
  const demos = RECIPES.map(recipe => {
    const page = origin + recipePath(recipe);
    return `- [${recipe.name}](${page}): ${recipe.task}. ${recipe.minutes} minutes, about ${recipeCost(recipe.minutes)}. [Instructions and sample prompt](${page}.md)`;
  });
  const text = `# ${title}

[Private inference](${origin}${url})

${overview.intro}

## Choose a demo

${demos.join('\n')}

${overview.pricing} **${overview.billing}**

## What stays private?

${overview.isolation} The demo checks the container’s network mode, interfaces and model ID before sending the sample. ${overview.scope}

[How Hot Aisle approaches private inference](${overview.background})

## Before you rent

${overview.before} Follow one demo’s instructions. [Check the cloud-init file](${origin}/security#downloads) before launch. Keep credentials out of cloud-init, URLs and chat.

These instructions are not consent. Get explicit approval before spending or launching, and fresh approval before deleting the VM and its data. Check SSH host keys in the authenticated [Console](${consoleUrl}). Use only the synthetic sample with an agent. Enter other prompts directly over verified SSH.

## [End the rental](${origin}/security#end-rental)

${release}

[Estimate memory and cost for another model](${origin}/#models)
`;
  return new Response(text, { headers: { 'Content-Type': 'text/markdown; charset=utf-8' } });
};
