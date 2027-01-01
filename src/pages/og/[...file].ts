import type { APIRoute } from 'astro';
import type { ShareCard } from '@/lib/seo.ts';
import { imageFile, shareCards } from '@/lib/seo.ts';
import { renderImage } from '@/lib/social-image.ts';

export function getStaticPaths() {
	return Array.from(shareCards, ([path, card]) => ({
		params: { file: imageFile(path) },
		props: { card },
	}));
}

export const GET: APIRoute<{ card: ShareCard }> = async ({ props }) =>
	new Response(await renderImage(props.card), { headers: { 'Content-Type': 'image/jpeg' } });
