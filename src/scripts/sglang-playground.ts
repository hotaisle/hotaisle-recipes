import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import type { PlaygroundBase, PlaygroundSettings } from '@/lib/sglang-playground.ts';
import { playgroundBase, playgroundRecipe } from '@/lib/sglang-playground.ts';
import { customPrompt, INSPECT_ONLY } from '@/lib/workbench-prompt.ts';
import { element } from '@/scripts/fit-element.ts';
import { LAUNCH_FIELDS, replaceLink } from '@/scripts/fit-url.ts';

const WIDTHS = ['4', '8'] as const;
const WIDTHS_WITH_TWO = ['2', ...WIDTHS] as const;
const WIDE = ['1', ...WIDTHS_WITH_TWO] as const;
const PARALLELISM = {
	glm: { dp: WIDTHS_WITH_TWO, ep: WIDTHS },
	v4: { dp: WIDE, ep: WIDE },
	r1: { dp: ['8'], ep: ['8'] },
	minimax: { dp: WIDE, ep: WIDTHS_WITH_TWO },
	pipeline: { dp: WIDE, ep: WIDE },
} as const;
const TRANSFERS = ['mooncake', 'nixl'] as const;
const WRITE_POLICIES = ['auto', 'write_through', 'write_back'] as const;
type Field = (typeof LAUNCH_FIELDS)[number];
const LABELS: Record<string, string> = {
	auto: 'Auto',
	off: 'Off',
	mori: 'MoRI',
	triton: 'Triton',
	aiter: 'AITER',
	v1: 'V1 (standard)',
	v2: 'V2 (extra buffer)',
	'mtp-314': 'EAGLE / MTP 3-1-4',
	'mtp-112': 'EAGLE / MTP 1-1-2',
	prefill: 'Prefill role',
	decode: 'Decode role',
	mooncake: 'Mooncake',
	nixl: 'NIXL',
	file: 'File',
	write_through: 'Write-through',
	write_back: 'Write-back',
	write_through_selective: 'Selective write-through',
};

export function clearSglangParams(params: URLSearchParams) {
	params.delete('strategy');
	for (const key of LAUNCH_FIELDS) {
		params.delete(key);
	}
}

function showControl(field: HTMLSelectElement | HTMLInputElement, visible: boolean) {
	field.disabled = !visible;
	const wrapper = field.closest<HTMLElement>('[data-playground-field]') ?? field.closest('label');
	if (wrapper) {
		wrapper.hidden = !visible;
	}
}

function populate(field: HTMLSelectElement, choices: readonly string[]) {
	if (
		field.options.length === choices.length &&
		choices.every((value, index) => field.options[index].value === value)
	) {
		return;
	}
	field.replaceChildren(
		...choices.map((value) => {
			const option = field.ownerDocument.createElement('option');
			option.value = value;
			option.textContent = LABELS[value] ?? value;
			return option;
		})
	);
}

// The URL and the form use exactly the same per-model allowlists. Only persist
// overrides; a hidden control cannot affect a command or survive in the link.
function controls(doc: Document, input?: URLSearchParams) {
	const edits = new URLSearchParams();
	const selectedFields: string[] = [];
	function pick<const T extends string>(id: Field, choices: readonly T[], initial: T): T {
		const field = element<HTMLSelectElement>(doc, id);
		const current = input ? input.get(id) : field.value;
		populate(field, choices);
		showControl(field, choices.length > 1);
		const fallback = choices.includes(initial) ? initial : (choices[0] ?? initial);
		const selected = choices.find((value) => value === current) ?? fallback;
		if (field.value !== selected) {
			field.value = selected;
		}
		if (choices.length > 1) {
			selectedFields.push(`${id}=${selected}`);
		}
		if (selected !== fallback) {
			edits.set(id, selected);
		}
		return selected;
	}
	function toggle(id: Field, available: boolean, initial: boolean) {
		const field = element<HTMLInputElement>(doc, id === 'cache' ? 'cache-enabled' : id);
		showControl(field, available);
		if (input || !available) {
			const value = input?.get(id);
			field.checked = available && (value === 'on' || (value !== 'off' && initial));
		}
		if (available) {
			selectedFields.push(`${id}=${field.checked ? 'on' : 'off'}`);
		}
		if (available && field.checked !== initial) {
			edits.set(id, field.checked ? 'on' : 'off');
		}
		return field.checked;
	}
	return { edits, selectedFields, pick, toggle };
}

type Controls = ReturnType<typeof controls>;

function parallelSizes({ kind, recipe }: PlaygroundBase) {
	if (kind === 'glm' && !('parsers' in recipe)) {
		return { dp: WIDTHS, ep: WIDTHS };
	}
	if (
		kind === 'glm' ||
		kind === 'v4' ||
		kind === 'minimax' ||
		kind === 'pipeline' ||
		kind === 'r1'
	) {
		return PARALLELISM[kind];
	}
}

function parallelism(
	doc: Document,
	{ pick }: Controls,
	base: PlaygroundBase,
	role: PlaygroundSettings['role']
) {
	const { kind, profile } = base;
	const sizes = parallelSizes(base);
	const v4 = kind === 'v4';
	element(doc, 'attention').hidden = !sizes;
	element(doc, 'experts').hidden = !sizes;
	const widths = v4 ? WIDE : WIDTHS;
	const defaultTP = v4 ? String(profile.gpus) : '8';
	const tp = Number(pick('tp', v4 || kind === 'glm' ? widths : [], defaultTP));
	const cpWidths =
		v4 && role !== 'decode' ? WIDTHS_WITH_TWO.filter((value) => Number(value) === tp) : [];
	const cp = Number(pick('cp', ['auto', ...cpWidths], 'auto')) || 0;
	element(doc, 'cp-note').hidden = !cpWidths.length;
	const dpOptions = sizes && !cp ? sizes.dp.filter((value) => Number(value) <= tp) : [];
	const defaultDP = profile.flags.includes(`--attn-dp-size ${defaultTP}`) ? defaultTP : 'off';
	const dp = Number(pick('dp', ['off', ...dpOptions], defaultDP)) || 0;
	const backend =
		kind === 'minimax'
			? pick('moe', ['triton', 'aiter'], 'triton')
			: pick('moe', v4 ? ['auto', 'mori'] : [], 'auto');
	const epOptions = sizes ? sizes.ep.filter((value) => Number(value) <= tp) : [];
	const ep =
		Number(
			pick(
				'ep',
				backend === 'mori' ? [] : ['auto', ...epOptions],
				profile.flags.includes('--ep 8') ? '8' : 'auto'
			)
		) || 0;
	return { tp, cp, dp, ep: backend === 'mori' ? tp : ep, backend };
}

function servingOptions(doc: Document, { pick, toggle }: Controls, kind: PlaygroundBase['kind']) {
	const v4 = kind === 'v4';
	const available = v4 || kind === 'glm' || kind === 'minimax';
	element(doc, 'disaggregation').hidden = !available;
	const role = pick('role', available ? ['off', 'prefill', 'decode'] : [], 'off');
	const transfers = v4 ? (['mori', ...TRANSFERS] as const) : TRANSFERS;
	const transfer = pick('transfer', role === 'off' ? [] : transfers, transfers[0]);
	const canCache = available && !(v4 && role === 'decode');
	element(doc, 'hicache').hidden = !canCache;
	const cache = toggle('cache', canCache, false);
	const tiers = v4 ? (['auto', 'file'] as const) : (['auto', 'file', 'mooncake'] as const);
	const storage = pick('storage', cache ? tiers : [], 'auto');
	const policies =
		kind === 'glm' ? WRITE_POLICIES : ([...WRITE_POLICIES, 'write_through_selective'] as const);
	const write = pick('write', cache ? policies : [], 'auto');
	return { role, transfer, cache, storage, write };
}

function settings(doc: Document, base: PlaygroundBase, input?: URLSearchParams) {
	const { kind, profile } = base;
	const fields = controls(doc, input);
	const { edits, pick, toggle } = fields;
	const serving = servingOptions(doc, fields, kind);
	const parallel = parallelism(doc, fields, base, serving.role);
	const parsers = kind !== 'flash';
	element(doc, 'parsers').hidden = !parsers;
	const reasoning = toggle(
		'reasoning',
		parsers && kind !== 'coder' && kind !== 'tools',
		profile.flags.some((flag) => flag.startsWith('--reasoning-parser '))
	);
	const toolCall = toggle(
		'tool-call',
		parsers,
		profile.flags.some((flag) => flag.startsWith('--tool-call-parser '))
	);
	const speculativeModes =
		kind === 'v4' ? (['off', 'mtp-314', 'mtp-112'] as const) : (['off', 'mtp-314'] as const);
	const speculation = kind === 'v4' || kind === 'r1';
	element(doc, 'speculation').hidden = !speculation;
	const speculative = pick(
		'speculative',
		speculation ? speculativeModes : [],
		speculation && profile.flags.includes('--speculative-algorithm EAGLE') ? 'mtp-314' : 'off'
	);
	element(doc, 'flash-options').hidden = kind !== 'flash';
	const concurrency = Number(
		pick(
			'concurrency',
			kind === 'flash' ? ['1', '2', '4', '8', '16', '24', '32', '40'] : [],
			'8'
		)
	);
	element(doc, 'mamba-options').hidden = kind !== 'coder';
	const mamba = pick(
		'mamba',
		kind === 'coder' ? ['v1', 'v2'] : [],
		profile.options.mambaCache === 'v2' ? 'v2' : 'v1'
	);
	const overrides: PlaygroundSettings = {
		...parallel,
		...serving,
		reasoning,
		toolCall,
		speculative,
		concurrency,
		mamba,
	};
	return { edits, overrides, selectedFields: fields.selectedFields };
}

function shareSettings(site: Window, strategy: string | undefined, edits: URLSearchParams) {
	const url = new URL(site.location.href);
	clearSglangParams(url.searchParams);
	if (strategy) {
		url.searchParams.set('strategy', strategy);
	}
	for (const [key, value] of edits) {
		url.searchParams.set(key, value);
	}
	replaceLink(site, url);
}

export function setupSglangPlayground(
	doc: Document,
	site: Window,
	repo: HTMLInputElement | null,
	select: (recipe: ServingRecipe) => void
) {
	const panel = element(doc, 'sglang-options');
	const details = element<HTMLDetailsElement>(doc, 'playground');
	const group = element(doc, 'strategy');
	const radios = group.querySelectorAll<HTMLInputElement>('input[name="strategy"]');
	let base: PlaygroundBase | undefined;
	let share = false;
	let strategy: string | undefined;
	function showBase({ strategies, strategy: selected, profile, kind, original }: PlaygroundBase) {
		const note = element(doc, 'cookbook-note');
		note.hidden = !original.launcher;
		note.textContent = original.launcher
			? `Editing these settings switches from the tested ${original.gpus}-GPU launcher to the upstream ${profile.gpus}-GPU recipe.`
			: '';
		group.hidden = !strategies.length;
		element(doc, 'strategy-note').hidden = group.hidden;
		details.hidden = kind === 'advanced';
		const { variant, quant, quantization, nodes } = profile.options;
		let strategyLabel: string | undefined;
		for (const radio of radios) {
			showControl(radio, strategies.includes(radio.value));
			radio.checked = radio.value === selected;
			if (radio.value === (selected ?? profile.options.strategy)) {
				strategyLabel = radio.labels?.[0]?.textContent?.trim();
			}
		}
		element(doc, 'base').textContent = [
			'MI300X',
			variant === 'flash' && 'Flash',
			(quant || quantization).toUpperCase(),
			strategyLabel,
			nodes && (nodes === 'single' ? 'Single node' : 'Two nodes'),
		]
			.filter(Boolean)
			.join(' · ');
	}
	const custom = doc.querySelector<HTMLElement>('#custom-launch');
	const prompt = doc.querySelector<HTMLElement>('#text-custom');
	const copy = doc.querySelector<HTMLButtonElement>('[data-copy="text-custom"]');
	let revision = 0;
	async function updatePrompt(recipe: ServingRecipe, edits: URLSearchParams, fields: string[]) {
		revision += 1;
		const current = revision;
		const summary = [element(doc, 'base').textContent, fields.join(', ')]
			.filter(Boolean)
			.join('\n');
		if (custom && prompt && copy) {
			copy.disabled = true;
			prompt.textContent = '';
			if (recipe === base?.original || !custom.dataset.guide) {
				return;
			}
			const guide = new URL(custom.dataset.guide);
			guide.searchParams.set('tab', 'details');
			if (strategy) {
				guide.searchParams.set('strategy', strategy);
			}
			for (const [key, value] of edits) {
				guide.searchParams.set(key, value);
			}
			const text = await customPrompt(recipe, guide, summary);
			if (current !== revision) {
				return;
			}
			prompt.textContent = text;
			prompt.scrollTop = 0;
			copy.disabled = false;
		} else if (repo) {
			const text = `${INSPECT_ONLY.prompt}\n\nSGLang settings: ${summary}`;
			element(doc, 'prompt').textContent = text;
			element(doc, 'prompt-copy').dataset.copyCommandText = text;
		}
	}
	function apply(next: PlaygroundBase, input?: URLSearchParams) {
		if (input) {
			base = next;
			showBase(next);
			if (strategy && repo) {
				repo.value = next.source;
			}
		}
		const { edits, overrides, selectedFields } = details.hidden
			? { edits: new URLSearchParams(), overrides: undefined, selectedFields: [] }
			: settings(doc, next, input);
		if (input && edits.size) {
			details.open = true;
		}
		if (share) {
			shareSettings(site, strategy, edits);
		}
		const recipe = playgroundRecipe(next, edits.size ? overrides : undefined);
		void updatePrompt(recipe, edits, selectedFields);
		return recipe;
	}
	group.addEventListener('change', () => {
		const radio = group.querySelector<HTMLInputElement>('input:checked');
		const next = base && radio && playgroundBase(base.original, radio.value);
		if (next) {
			({ strategy } = next);
			select(apply(next, new URLSearchParams()));
		}
	});
	details.addEventListener('change', () => {
		if (base) {
			select(apply(base));
		}
	});
	return (recipe: ServingRecipe | undefined, known: boolean) => {
		share = known;
		const input = new URLSearchParams(known ? site.location.search : '');
		for (const key of ['strategy', ...LAUNCH_FIELDS]) {
			if (input.getAll(key).length > 1) {
				input.delete(key);
			}
		}
		const requested = input.get('strategy');
		base = recipe && playgroundBase(recipe, requested);
		panel.hidden = !base;
		panel.removeAttribute('inert');
		details.open = false;
		if (!base) {
			if (repo) {
				element(doc, 'prompt').textContent = INSPECT_ONLY.prompt;
				element(doc, 'prompt-copy').dataset.copyCommandText = INSPECT_ONLY.prompt;
			}
			if (recipe && known) {
				shareSettings(site, undefined, new URLSearchParams());
			}
			return recipe;
		}
		strategy = base.strategy === requested ? base.strategy : undefined;
		return apply(base, input);
	};
}
