import { origin, repository } from '@/site.ts';

export const contributorLinks = `## Add or update a recipe

- [Agent instructions](${origin}/AGENTS.md): Start here to edit a recipe and run the local checks.
- [Inference benchmark checklist](${origin}/docs/inference-benchmarks.md): Reproduce a test and record throughput, latency, GPU power and energy per output token.
- [Public repository](${repository}): Check out the source and use the instructions at the same revision.`;
