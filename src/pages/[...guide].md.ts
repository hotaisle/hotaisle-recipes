import { readFileSync } from 'node:fs';
import type { APIRoute } from 'astro';

export function getStaticPaths() {
	return ['AGENTS', 'docs/inference-benchmarks'].map((guide) => ({
		params: { guide },
		props: { file: `${guide}.md` },
	}));
}

export const GET: APIRoute<{ file: string }> = ({ props }) =>
	new Response(readFileSync(props.file), {
		headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
	});
