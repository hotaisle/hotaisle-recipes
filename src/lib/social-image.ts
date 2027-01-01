import { readFileSync } from 'node:fs';
import type { Font, GlyphRun } from 'fontkit';
import { create } from 'fontkit';
import sharp from 'sharp';
import type { ShareCard } from '@/lib/seo.ts';

const display = (
	create(readFileSync('public/fonts/space-grotesk-latin.woff2')) as Font
).getVariation({ wght: 650 });
const body = (create(readFileSync('public/fonts/inter-latin.woff2')) as Font).getVariation({
	wght: 520,
});
const margin = 64;
const column = 636;
const ink = '#f7f7f8';
const muted = '#bdc1cb';
const orange = '#ff834b';

// Outline the actual site fonts so neither font discovery nor shaping depends on the build host.
function draw(run: GlyphRun, scale: number, x: number, baseline: number, color: string) {
	let paths = '';
	let pen = 0;
	for (const [i, glyph] of run.glyphs.entries()) {
		const { xOffset, yOffset, xAdvance } = run.positions[i];
		if (!glyph.id) {
			throw new Error(`Missing share image glyph: ${glyph.codePoints}`);
		}
		const path = glyph.path.toSVG();
		if (path) {
			paths += `<path transform="translate(${pen + xOffset} ${yOffset})" d="${path}"/>`;
		}
		pen += xAdvance;
	}
	return `<g transform="translate(${x} ${baseline}) scale(${scale} ${-scale})" fill="${color}">${paths}</g>`;
}

function line(text: string, font: Font, size: number, baseline: number, color: string, x = margin) {
	const run = font.layout(text);
	return draw(
		run,
		Math.min(size / font.unitsPerEm, column / run.advanceWidth),
		x,
		baseline,
		color
	);
}

// Keep short names intact. Balance longer ones on a space or an existing checkpoint hyphen.
function heading(text: string) {
	let lines = [display.layout(text)];
	let width = lines[0].advanceWidth;
	if (width * 60 > column * display.unitsPerEm) {
		for (const match of text.matchAll(/[- ]/gu)) {
			const cut = match.index + 1;
			const first = display.layout(text.slice(0, cut).trimEnd());
			const second = display.layout(text.slice(cut));
			const candidate = Math.max(first.advanceWidth, second.advanceWidth);
			if (candidate < width) {
				lines = [first, second];
				width = candidate;
			}
		}
	}
	const scale = Math.min(78 / display.unitsPerEm, column / width);
	const leading = scale * display.unitsPerEm * 1.06;
	const height = scale * display.capHeight + leading * (lines.length - 1);
	return { lines, scale, leading, height };
}

function svg(content: string) {
	return Buffer.from(
		`<svg xmlns="http://www.w3.org/2000/svg" width="720" height="630">${content}</svg>`
	);
}

const brand = svg(`
  <g transform="translate(63 52) scale(1.34)">
    <path fill="#ff782d" d="M1 2h6v13h18V2h6v32h-6V21H7v13H1z"/>
    <circle cx="16" cy="8" r="5" fill="#ffc739"/><circle cx="16" cy="8" r="2.5" fill="#ff8719"/>
  </g>
  ${line('Hot Aisle', display, 36, 89, ink, 122)}
  <path stroke="#484a50" stroke-width="2" d="M292 59v36"/>
  ${line('Recipes', body, 33, 89, '#dbdce0', 314)}
`);

// Flatten the transparent GPU and extend the text area with the same color before JPEG encoding.
const background = '#0e0f11';
const plate = sharp('public/mi300x-1536.avif')
	.flatten({ background })
	.resize(580, 630, { position: 'left' })
	.extend({ left: 620, background })
	.composite([{ input: brand, left: 0, top: 0 }])
	.raw()
	.toBuffer({ resolveWithObject: true });

export async function renderImage({ publisher, headline, accent, detail, evidence }: ShareCard) {
	const { lines, scale, leading, height } = heading(headline);
	const bottom = (publisher ? 291 : 266) + height / 2;
	const text = svg(`
    ${publisher ? line(publisher, body, 28, bottom - height - 27, muted) : ''}
    ${lines.map((run, i) => draw(run, scale, margin, bottom - (lines.length - 1 - i) * leading, ink)).join('')}
    ${line(accent, display, 43, bottom + 66, orange)}
    ${line(detail, display, 36, evidence ? 522 : 561, ink)}
    ${evidence ? line(evidence, body, 27, 568, muted) : ''}
  `);
	const { data, info } = await plate;
	return sharp(data, { raw: info })
		.composite([{ input: text, left: 0, top: 0 }])
		.jpeg({ quality: 90, chromaSubsampling: '4:4:4' })
		.toBuffer();
}
