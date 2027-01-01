import type { APIRoute } from 'astro';
import type { Configuration } from '@/catalog.ts';
import { configurations } from '@/catalog.ts';
import { manifest } from '@/manifest.ts';

export function getStaticPaths() {
	return configurations.map((config) => ({
		params: { selection: config.id },
		props: { config },
	}));
}
export const GET: APIRoute<{ config: Configuration }> = async ({ props }) =>
	new Response((await manifest(props.config)).body, {
		headers: { 'Content-Type': 'application/json' },
	});
