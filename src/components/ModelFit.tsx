import {
	ArrowRight,
	ArrowUpRight,
	Calculator,
	ChartNoAxesCombined,
	CircleQuestionMark,
	CloudCog,
	MemoryStick,
	MessageSquareText,
	Terminal,
} from 'lucide-react';
import type { ComponentProps, ReactNode } from 'react';
import { Fragment } from 'react';
import type { Configuration } from '@/catalog.ts';
import { configurations } from '@/catalog.ts';
import { InlineCopyTemplate } from '@/components/CopyCommand.tsx';
import { batchSummary } from '@/lib/fit-chart-data.ts';
import { supportsCloudInit } from '@/lib/fit-cloud-init.ts';
import type { BenchmarkUpdates, ThroughputUpdate } from '@/lib/fit-history.ts';
import {
	BATCH_HEADER,
	BATCH_METHOD,
	benchmarkContext,
	benchmarkRates,
	ENERGY_HEADER,
	ENERGY_METHOD,
	POWER_HEADER,
} from '@/lib/fit-history.ts';
import { FIT_MODELS, MODEL_LOOKUP_PATH, presetModel } from '@/lib/fit-models.ts';
import { presetTools, recipeTools, TOOL_LABELS } from '@/lib/fit-tools.ts';
import { demoPath, PRIVATE_INFERENCE } from '@/lib/inference-recipes.ts';
import { inlineCode } from '@/lib/inline-code.ts';
import { metricHelp } from '@/lib/metric-help.ts';
import { formatMfu, MFU_HEADER, MFU_METHOD } from '@/lib/mfu.ts';
import type { MemoryEstimate } from '@/lib/model-fit.ts';
import {
	contextOptions,
	DEFAULT_CONTEXT,
	DEFAULT_FIT_SETTINGS,
	DEFAULT_SEQUENCES,
	estimateFit,
	formatGB,
	MAX_SEQUENCES,
} from '@/lib/model-fit.ts';
import { OPEN_UNCENSORED } from '@/lib/open-uncensored.ts';
import { COST_HEADER, COST_METHOD, outputCost } from '@/lib/output-cost.ts';
import { PENANCE_BASE, PENANCE_LAUNCHER, PENANCE_MODEL } from '@/lib/penance.ts';
import {
	checkpointUrl,
	memoryExplanation,
	memorySummary,
	recipeAssumptions,
	recipeMemory,
	weightFiles,
} from '@/lib/recipe-memory.ts';
import type { ServingRecipe } from '@/lib/serving-recipes.ts';
import {
	benchmarkHost,
	benchmarkMethod,
	measuredMemory,
	nodeLabel,
	RECIPE_URL_LIMIT,
	recipeRuntime,
	recipeSummary,
	SGLANG_BROWSE,
	testedBuild,
	VLLM_BROWSE,
	WORLDFLOW_MODEL,
	WORLDFLOW_POSTER,
	WORLDFLOW_REPO,
} from '@/lib/serving-recipes.ts';
import { controls, settingHelp } from '@/lib/setting-help.ts';
import type { PlaygroundBase } from '@/lib/sglang-playground.ts';
import { INSPECT_ONLY } from '@/lib/workbench-prompt.ts';
import { PUBLISHER_CODE } from '@/lifecycle/safety.ts';
import { sha256 } from '@/manifest.ts';
import { pinnedRevision } from '@/worker/recipe-commands.ts';

const CONTROL_GRID = 'grid grid-cols-[repeat(auto-fit,minmax(min(100%,20rem),1fr))] gap-x-6';
const FIELD =
	'border-muted-foreground bg-background focus-visible:outline-hot-orange-contrast min-h-12 w-full min-w-0 border px-3 text-base font-normal focus-visible:outline-2 focus-visible:outline-offset-2';
const BUTTON =
	'bg-foreground text-background focus-visible:outline-hot-orange-contrast inline-flex min-h-12 shrink-0 items-center justify-center gap-2 px-5 font-semibold hover:opacity-85 focus-visible:outline-2 focus-visible:outline-offset-2 disabled:opacity-60';
const LINK =
	'text-hot-orange-contrast hover:text-foreground inline-flex min-h-12 items-center gap-2 font-medium underline';
const MI300X_MODELS_URL =
	'https://huggingface.co/models?other=mi300x&pipeline_tag=text-generation&library=safetensors';
const MINIMAX_LICENSES = [
	{ model: 'MiniMax-H3', href: 'https://platform.minimax.io/h3-license' },
	{ model: 'MiniMax-H3-Image', href: 'https://platform.minimax.io/console/license' },
];
const PENANCE_HUB = checkpointUrl(PENANCE_BASE);
const PENANCE_PIN = pinnedRevision(PENANCE_BASE);
const OPEN_LICENSES = OPEN_UNCENSORED.map(({ checkpoint, license, terms, adapterBase }) => {
	const owner = terms?.adapterUsesBaseLicense && adapterBase ? adapterBase : checkpoint;
	const revision = pinnedRevision(owner);
	const href = terms
		? `${checkpointUrl(owner)}/blob/${revision}/${terms.file}`
		: `${checkpointUrl(owner)}/tree/${revision}`;
	return { checkpoint, license, notice: terms?.notice, href };
});
const [DEFAULT_MODEL] = FIT_MODELS;
// Only /import needs to resolve pasted public links. Never send the catalog with a model.
const imports = JSON.stringify(
	configurations.flatMap(({ choice, path }) => {
		const { id, value, checkpoint, lookup, experimental, live } = choice;
		return choice.resultsOnly
			? []
			: { id, value, checkpoint, lookup, experimental, live, path };
	})
);
function Metric({ id, children }: { id: string; children: ReactNode }) {
	const { class: className, ...link } = metricHelp(id);
	return (
		<a className={className} {...link}>
			{children}
		</a>
	);
}

const SEGMENTS = [
	[
		'weights',
		'Model weights',
		'bg-hot-orange-contrast',
		'Stores the model’s learned parameters.',
	],
	[
		'cache',
		'KV cache',
		'bg-accent-foreground',
		'Saves context for each active request so earlier tokens don’t need to be processed again.',
	],
	[
		'reserve',
		'Reserved',
		'bg-muted-foreground',
		'Set aside for the inference engine and memory spikes.',
	],
	[
		'remaining',
		'Headroom',
		'bg-muted border-border border',
		'Memory left after the model, cache and reserve.',
	],
] as const;

function SelectField({
	className = '',
	...props
}: Omit<ComponentProps<'select'>, 'multiple' | 'size'>) {
	return (
		<select
			{...props}
			className={`${FIELD} appearance-auto text-ellipsis disabled:cursor-not-allowed disabled:opacity-60 ${className}`}
		/>
	);
}

function SettingHeading({
	name,
	className = 'text-lg font-semibold',
	group = false,
}: {
	name: keyof typeof controls;
	className?: string;
	group?: boolean;
}) {
	const { name: label, description } = controls[name];
	const link = settingHelp('Recipe controls', label);
	const helpId = `fit-help-${name}`;
	const labelId = `fit-label-${name}`;
	return (
		<span className={`fit-setting-heading flex items-center gap-1 ${className}`}>
			{group ? (
				<span id={labelId}>{label}</span>
			) : (
				<label htmlFor={`fit-${name}`} id={labelId}>
					{label}
				</label>
			)}
			<button
				aria-describedby={`${helpId}-text`}
				aria-details={helpId}
				aria-expanded="false"
				aria-label={`Help with ${label}`}
				className="text-muted-foreground hover:text-hot-orange-contrast aria-expanded:text-hot-orange-contrast focus-visible:outline-hot-orange-contrast inline-flex size-6 shrink-0 cursor-help items-center justify-center [interest-delay:var(--interest-delay)] focus-visible:outline-2 pointer-coarse:size-11"
				{...{ interestfor: helpId }}
				popoverTarget={helpId}
				popoverTargetAction="show"
				type="button"
			>
				<CircleQuestionMark aria-hidden="true" size={16} />
			</button>
			<span className="font-normal" id={helpId} popover="hint">
				<span id={`${helpId}-text`}>{description}</span>
				{link && <a href={link.href}>Setting details</a>}
			</span>
		</span>
	);
}

type Choice = [value: string, text: string, id?: string];
type ChoiceName = 'engine' | 'precision' | 'strategy';

function ChoiceOption({
	name,
	option,
	checked,
	hidden,
}: {
	name: ChoiceName;
	option: Choice;
	checked?: boolean;
	hidden?: boolean;
}) {
	const [value, text, id = value] = option;
	const inputId = `fit-${id}`;
	return (
		<label className="min-w-0 cursor-pointer" hidden={hidden} htmlFor={inputId}>
			<input
				className="peer sr-only"
				defaultChecked={checked}
				disabled={hidden}
				id={inputId}
				name={name}
				type="radio"
				value={value}
			/>
			<span className="border-muted-foreground peer-checked:border-hot-orange-contrast peer-checked:bg-hot-orange/10 peer-checked:text-hot-orange-contrast peer-focus-visible:outline-hot-orange-contrast flex h-full min-h-12 flex-wrap items-center justify-center gap-x-2 gap-y-1 border px-2 py-1 text-center font-medium wrap-anywhere peer-checked:font-bold peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2">
				{text}
			</span>
		</label>
	);
}

function ChoiceGroup({
	name,
	options,
	selection = options[0]?.[0],
	available,
}: {
	name: ChoiceName;
	options: readonly Choice[];
	selection?: string;
	available?: readonly string[];
}) {
	return (
		<fieldset
			aria-labelledby={`fit-label-${name}`}
			className="mt-4 min-w-0"
			hidden={!(available ?? options).length}
			id={`fit-${name}`}
		>
			<legend>
				<SettingHeading group name={name} />
			</legend>
			<p className="text-muted-foreground mt-2" hidden id={`fit-${name}-fixed`} />
			<div
				className={`mt-2 grid gap-2 ${name === 'strategy' ? 'grid-cols-[repeat(auto-fit,minmax(min(100%,6.5rem),1fr))] text-sm' : 'grid-cols-2'}`}
				id={`fit-${name}-options`}
			>
				{options.map((option) => (
					<ChoiceOption
						checked={option[0] === selection}
						hidden={available && !available.includes(option[0])}
						key={option[0]}
						name={name}
						option={option}
					/>
				))}
			</div>
		</fieldset>
	);
}

const playgroundOptions = {
	concurrency: controls.sequences.name,
	mamba: '--mamba-radix-cache-strategy',
	tp: '--tensor-parallel-size',
	dp: '--attention-data-parallel-size',
	cp: '--attention-context-parallel-size',
	moe: '--moe-runner-backend',
	ep: '--expert-parallel-size',
	reasoning: '--reasoning-parser',
	'tool-call': '--tool-call-parser',
	speculative: '--speculative-algorithm',
	role: '--disaggregation-mode',
	transfer: '--disaggregation-transfer-backend',
	'cache-enabled': '--enable-hierarchical-cache',
	storage: '--hicache-storage-backend',
	write: '--hicache-write-policy',
};

interface PlaygroundField {
	id: keyof typeof playgroundOptions;
	label: string;
}

function PlaygroundHelp({ id, label }: PlaygroundField) {
	const help = settingHelp(
		id === 'concurrency' ? 'Recipe controls' : 'SGLang',
		playgroundOptions[id]
	);
	if (!help) {
		return null;
	}
	return (
		<a
			aria-label={`Help with ${label}`}
			className={`${help.class} text-muted-foreground inline-flex size-6 shrink-0 items-center justify-center pointer-coarse:size-11`}
			href={help.href}
			title={help.title}
		>
			<CircleQuestionMark aria-hidden="true" size={16} />
		</a>
	);
}

function PlaygroundSelect({ id, label }: PlaygroundField) {
	return (
		<div className="min-w-0 text-sm" data-playground-field>
			<div className="flex items-center gap-1">
				<label htmlFor={`fit-${id}`}>{label}</label>
				<PlaygroundHelp id={id} label={label} />
			</div>
			<SelectField className="mt-1" id={`fit-${id}`} />
		</div>
	);
}

function PlaygroundToggle({ id, label }: PlaygroundField) {
	return (
		<div className="flex items-center gap-1" data-playground-field>
			<label
				className="flex min-h-11 cursor-pointer items-center gap-2"
				htmlFor={`fit-${id}`}
			>
				<input
					className="accent-hot-orange-contrast size-5"
					id={`fit-${id}`}
					type="checkbox"
				/>
				{label}
			</label>
			<PlaygroundHelp id={id} label={label} />
		</div>
	);
}

export function StrategyControls({ base }: { base?: PlaygroundBase }) {
	return (
		<div className="@container" hidden={!base} id="fit-sglang-options" inert={!!base}>
			<ChoiceGroup
				available={base?.strategies}
				name="strategy"
				options={[
					['low-latency', 'Low-Latency'],
					['balanced', 'Balanced'],
					['tp', 'Standard', 'standard'],
					['high-throughput', 'High-Throughput'],
				]}
				selection={base?.strategy}
			/>
			<details
				className="border-border mt-5 border-y"
				hidden={base?.kind === 'advanced'}
				id="fit-playground"
			>
				<summary className="cursor-pointer py-3 text-lg font-semibold">
					SGLang launch settings
				</summary>
				<header className="grid gap-2 py-1">
					<h3 className="font-semibold" id="fit-base">
						MI300X
					</h3>
					<p className="text-sm" hidden id="fit-cookbook-note" />
					<p className="text-muted-foreground text-sm">
						Copy the page URL to share your settings.
						<span className="block" id="fit-strategy-note">
							Changing strategy resets these settings.
						</span>
					</p>
				</header>
				<div className="my-4" id="fit-flash-options">
					<PlaygroundSelect id="concurrency" label="Concurrent requests" />
					<p className="text-muted-foreground mt-2 text-sm">
						Batch limits are twice the request count. At 24 or more requests, the MI300X
						recipe uses HiCache to store more of the{' '}
						<Metric id="kv-cache">KV cache</Metric> in host memory.
					</p>
				</div>
				<div className="my-4" id="fit-mamba-options">
					<PlaygroundSelect id="mamba" label="Mamba cache" />
				</div>
				<fieldset className="mt-4 min-w-0" id="fit-attention">
					<legend className="font-semibold">Attention</legend>
					<div className="mt-2 grid grid-cols-2 gap-3">
						<PlaygroundSelect id="tp" label="Tensor parallelism (TP)" />
						<PlaygroundSelect id="dp" label="DP attention" />
						<PlaygroundSelect id="cp" label="CP (DSA prefill)" />
					</div>
					<p className="text-muted-foreground mt-2 text-sm" id="fit-cp-note">
						Interleaved prefill splits the prompt across all TP ranks and turns off DP
						attention.
					</p>
				</fieldset>
				<fieldset className="border-border mt-4 min-w-0 border-t" id="fit-experts">
					<legend className="pe-3 font-semibold">Mixture of experts</legend>
					<div className="mt-2 grid grid-cols-2 gap-3">
						<PlaygroundSelect id="moe" label="MoE backend" />
						<PlaygroundSelect id="ep" label="Expert parallelism (EP)" />
					</div>
				</fieldset>
				<fieldset className="border-border my-4 min-w-0 border-t" id="fit-parsers">
					<legend className="pe-3 font-semibold">Parsers</legend>
					<div className="flex flex-wrap gap-x-5 text-sm">
						<PlaygroundToggle id="reasoning" label="Reasoning parser" />
						<PlaygroundToggle id="tool-call" label="Tool call parser" />
					</div>
				</fieldset>
				<div className="my-4" id="fit-speculation">
					<PlaygroundSelect id="speculative" label="Speculative decoding" />
					<p className="text-muted-foreground mt-2 text-sm">
						EAGLE uses the model’s prediction head to draft tokens ahead of
						verification.
					</p>
				</div>
				<fieldset className="border-border mt-4 min-w-0 border-t" id="fit-disaggregation">
					<legend className="pe-3 font-semibold">Prefill/decode disaggregation</legend>
					<div className="mt-2 grid grid-cols-2 gap-3">
						<PlaygroundSelect id="role" label="Mode" />
						<PlaygroundSelect id="transfer" label="Transfer backend" />
					</div>
				</fieldset>
				<fieldset className="border-border my-4 min-w-0 border-t" id="fit-hicache">
					<legend className="pe-3 font-semibold">HiCache</legend>
					<PlaygroundToggle id="cache-enabled" label="Enable hierarchical caching" />
					<div className="grid grid-cols-2 gap-3">
						<PlaygroundSelect id="storage" label="Storage" />
						<PlaygroundSelect id="write" label="Write policy" />
					</div>
				</fieldset>
			</details>
		</div>
	);
}

function initialSelection(config: Configuration | undefined) {
	const recipe = config?.recipe;
	const model =
		config && !recipe && !config.choice.live ? presetModel(config.choice.value) : undefined;
	const fit = model && estimateFit(model, DEFAULT_FIT_SETTINGS);
	const tools = model && fit ? presetTools(model.id, fit) : undefined;
	return {
		recipe,
		model,
		fit,
		memory: recipe ? recipeMemory(recipe) : fit,
		tools: recipe ? recipeTools(recipe) : tools,
	};
}

function ImportForm() {
	return (
		<form
			action={MODEL_LOOKUP_PATH}
			aria-labelledby="fit-label-repo"
			data-choices={imports}
			id="fit-lookup"
			method="post"
		>
			<SettingHeading className="font-semibold" name="repo" />
			<div className="mt-2 flex flex-wrap gap-3">
				<input
					aria-invalid="false"
					autoCapitalize="none"
					autoComplete="off"
					autoCorrect="off"
					className={`${FIELD} flex-[1_1_15rem]`}
					id="fit-repo"
					maxLength={RECIPE_URL_LIMIT}
					name="repository"
					placeholder="Qwen/Qwen3-4B"
					required
					spellCheck={false}
					type="text"
				/>
				<button className="button hot" type="submit">
					Load model <ArrowRight aria-hidden="true" size={17} />
				</button>
			</div>
		</form>
	);
}

function ModelOptions({ initial }: { initial: ReturnType<typeof initialSelection> }) {
	return (
		<div hidden={!initial.model} id="fit-options">
			<StrategyControls />
			<div className={CONTROL_GRID} id="fit-settings">
				<ChoiceGroup
					name="engine"
					options={[
						['vllm', 'vLLM'],
						['sglang', 'SGLang'],
					]}
				/>
				<ChoiceGroup
					name="precision"
					options={[
						['bf16', 'BF16 · 16 bit'],
						['fp8', 'FP8 · 8 bit'],
					]}
				/>
			</div>
			<Workload initial={initial} />
		</div>
	);
}

function Workload({ initial }: { initial: ReturnType<typeof initialSelection> }) {
	const layout = initial.recipe?.memory?.layout ?? initial.model ?? DEFAULT_MODEL;
	return (
		<div className={CONTROL_GRID} hidden={!initial.memory} id="fit-workload">
			<div className="mt-4 min-w-0">
				<SettingHeading name="context" />
				<SelectField
					className="mt-2"
					defaultValue={Math.min(DEFAULT_CONTEXT, layout.maxContext)}
					id="fit-context"
					name="context"
				>
					{contextOptions(layout).map((size) => (
						<option key={size} value={size}>
							{size.toLocaleString('en-US')} tokens
						</option>
					))}
				</SelectField>
			</div>
			<div className="mt-4 min-w-0">
				<div className="flex items-center justify-between gap-3">
					<SettingHeading name="sequences" />
					<span className="text-hot-orange-contrast font-mono text-xl" id="fit-count">
						{DEFAULT_SEQUENCES}
					</span>
				</div>
				<input
					className="accent-hot-orange-contrast focus-visible:outline-hot-orange-contrast mt-2 block h-12 w-full cursor-pointer focus-visible:outline-2"
					defaultValue={DEFAULT_SEQUENCES}
					id="fit-sequences"
					max={MAX_SEQUENCES}
					min={1}
					name="sequences"
					type="range"
				/>
				<div
					aria-hidden="true"
					className="text-muted-foreground flex justify-between font-mono text-sm"
				>
					<span>1</span>
					<span>{MAX_SEQUENCES}</span>
				</div>
			</div>
		</div>
	);
}

function Licenses({ checkpoint: selected }: { checkpoint?: string }) {
	return (
		<>
			{MINIMAX_LICENSES.map(({ model: name, href }) => {
				const checkpoint = `MiniMaxAI/${name}`;
				if (selected && selected !== checkpoint) {
					return null;
				}
				return (
					<p
						className="border-hot-orange-contrast mt-6 border-l-2 ps-3"
						data-fit-license={checkpoint.toLowerCase()}
						hidden={checkpoint !== selected}
						key={checkpoint}
					>
						To run this model in the US, EU, UK or South Korea, fill out the{' '}
						<a
							className="text-hot-orange-contrast font-medium underline"
							href={href}
							rel="noopener"
							target="_blank"
						>
							{name} license request form
							<span className="sr-only"> (opens in a new tab)</span>
						</a>{' '}
						and wait for approval before renting.
					</p>
				);
			})}
			{OPEN_LICENSES.filter((entry) => !selected || entry.checkpoint === selected).map(
				({ checkpoint, license, notice, href }) => (
					<p
						className="border-hot-orange-contrast mb-4 border-l-2 ps-3 text-sm"
						data-fit-license={checkpoint.toLowerCase()}
						hidden={!selected}
						key={checkpoint}
					>
						<a className="underline" href={href}>
							OpenUncensored · {license}
						</a>
						{notice ? `: ${notice}` : null}
					</p>
				)
			)}
			{(!selected || selected === PENANCE_MODEL) && (
				<p
					className="border-hot-orange-contrast mb-4 border-l-2 ps-3 text-sm"
					data-fit-license={PENANCE_MODEL.toLowerCase()}
					hidden={!selected}
				>
					<a
						className="underline"
						href={`${checkpointUrl(PENANCE_MODEL)}/tree/${pinnedRevision(PENANCE_MODEL)}`}
					>
						Penance adapter
					</a>{' '}
					(
					<a className="underline" href="https://www.apache.org/licenses/LICENSE-2.0">
						Apache-2.0
					</a>
					) on{' '}
					<a className="underline" href={`${PENANCE_HUB}/tree/${PENANCE_PIN}`}>
						Blackfrost DERISKED FP8
					</a>{' '}
					(
					<a className="underline" href={`${PENANCE_HUB}/blob/${PENANCE_PIN}/LICENSE`}>
						MIT
					</a>
					).{' '}
					<a className="underline" href={`/assets/recipes/${PENANCE_LAUNCHER}`}>
						Review the launcher
					</a>
				</p>
			)}
			{(!selected || selected === WORLDFLOW_MODEL) && (
				<p
					className="mt-3 text-sm"
					data-fit-license={WORLDFLOW_MODEL.toLowerCase()}
					hidden={!selected}
				>
					<a className="underline" href={WORLDFLOW_REPO}>
						WorldFlow
					</a>{' '}
					generates a five-second video from a prompt on one MI300X. Review the{' '}
					<a
						className="underline"
						href={`https://huggingface.co/${WORLDFLOW_MODEL}/blob/main/LICENSE`}
					>
						LTX-2 license
					</a>{' '}
					and{' '}
					<a className="underline" href="https://ai.google.dev/gemma/terms">
						Gemma terms
					</a>{' '}
					before renting. Organizations with at least $10 million in annual revenue,
					including affiliates, need a paid license.
				</p>
			)}
		</>
	);
}

function RecipeNotices({ recipe }: { recipe?: ServingRecipe }) {
	const worldflow = recipe?.checkpoint === WORLDFLOW_MODEL;
	return (
		<div className="mb-4 text-sm" hidden={!recipe} id="fit-recipe-instructions">
			{(!recipe || worldflow) && (
				<figure className="mt-3" hidden={!worldflow} id="fit-sample">
					<video
						aria-labelledby="fit-sample-caption"
						className="h-auto w-full"
						controls
						height={448}
						{...{ loading: 'lazy' }}
						muted
						playsInline
						poster={worldflow ? WORLDFLOW_POSTER : undefined}
						preload="none"
						src="/assets/recipes/worldflow.mp4?v=60e34ec92a62"
						width={768}
					/>
					<figcaption
						className="text-muted-foreground mt-2 text-sm"
						id="fit-sample-caption"
					>
						An orange kayak glides across a mountain lake. Silent video, 768 × 448 at 24
						fps, seed 42.
					</figcaption>
				</figure>
			)}
			<p aria-live="polite" className="mt-3" hidden={!recipe?.note} id="fit-recipe-note">
				{!!recipe?.note &&
					inlineCode(recipe.note, (command, index) => (
						<code data-inline-command key={`${command}-${index}`}>
							{command}
						</code>
					))}
			</p>
			<p className="mt-3" hidden id="fit-trust">
				{PUBLISHER_CODE} Review the code{' '}
				<a
					className="inline-link"
					data-event="source"
					hidden={!recipe?.memory}
					href={weightFiles(recipe)}
					id="fit-publisher-files"
				>
					in this version
				</a>{' '}
				before you rent or start the model.{' '}
				<a className="inline-link" data-event="inspect" href="/security#publisher-code">
					What to check
				</a>
			</p>
			<details
				className="mt-3"
				hidden={!(recipe && presetModel(recipe.checkpoint)?.gated)}
				id="fit-recipe-gated"
			>
				<summary>Using a gated model?</summary>
				<p>
					Request access on Hugging Face before renting. On the machine, export a
					read-only <code>HF_TOKEN</code> scoped to this model. For Docker, add{' '}
					<code>-e HF_TOKEN</code> after <code>docker run</code>. Only share a token with
					code you trust.
				</p>
			</details>
		</div>
	);
}

function RecipeGuidance({ recipe }: { recipe?: ServingRecipe }) {
	return (
		<div className="space-y-3 text-sm">
			<p>
				Review the{' '}
				<a
					className="underline"
					href={recipe?.source}
					id="fit-source"
					rel="noopener"
					target="_blank"
				>
					original recipe
					<span className="sr-only"> (opens in a new tab)</span>
				</a>{' '}
				and the model license.{' '}
				<a
					className="underline"
					hidden={!recipe?.launcher}
					href={recipe?.launcher}
					id="fit-launcher"
					rel="noopener"
					target="_blank"
				>
					Review the experimental launcher
					<span className="sr-only"> (opens in a new tab)</span>
				</a>
			</p>
			<p className="wrap-anywhere" id="fit-runtime">
				{recipe ? recipeRuntime(recipe) : null}
			</p>
			<p hidden={!recipe || recipe.commands.length < 2} id="fit-cluster">
				Use a private network. Set <code>HEAD_IP</code> to the head node’s private IP and{' '}
				<code>IFACE_NAME</code> to the local network interface on each node. Start the head
				first, then run each worker’s command on its own machine.
			</p>
		</div>
	);
}

function RecipeMemory({ recipe, fit }: { recipe?: ServingRecipe; fit?: MemoryEstimate }) {
	const measured = measuredMemory(recipe);
	const files = weightFiles(recipe);
	return (
		<section
			aria-labelledby="fit-memory-summary"
			className="border-border text-muted-foreground py-4 text-sm [summary[hidden]+&]:border-t"
			hidden={!recipe || (recipe.port === null && !recipe.memory)}
			id="fit-recipe-memory"
		>
			<div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
				<p
					aria-live="polite"
					className="text-foreground text-base font-semibold"
					id="fit-memory-summary"
				>
					{recipe ? memorySummary(recipe, fit) : null}
				</p>
				<a
					className="text-hot-orange-contrast hover:text-foreground inline-flex min-h-6 items-center gap-1 font-medium underline"
					data-event="source"
					hidden={!files}
					href={files}
					id="fit-weight-files"
					rel="noopener"
					target="_blank"
				>
					View weight files
					<ArrowUpRight aria-hidden="true" className="shrink-0" size={16} />
					<span className="sr-only"> (opens in a new tab)</span>
				</a>
			</div>
			<p className="text-foreground mt-2" hidden={!measured} id="fit-measured-memory">
				{measured}
			</p>
			<p className="mt-2 leading-relaxed text-pretty" id="fit-memory-explanation">
				{recipe ? memoryExplanation(recipe) : null}
			</p>
		</section>
	);
}

function MemoryChart({ fit, recipe }: { fit?: MemoryEstimate; recipe?: ServingRecipe }) {
	const used = fit ? fit.weights + fit.cache + fit.reserve : 0;
	const scale = fit ? Math.max(used, fit.capacity) : 0;
	const layout = recipe?.memory?.layout;
	const segmentLabel = (key: string, label: string) => {
		if (key === 'cache' && (layout?.linear || layout?.hybrid)) {
			return 'Cache and state';
		}
		return key === 'remaining' && (fit?.remaining ?? 0) < 0 ? 'Short by' : label;
	};
	return (
		<div className="mt-6">
			<div className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
				<span>Memory including reserve</span>
				<span className="font-mono" id="fit-total">
					{fit ? `${formatGB(used)} of ${fit.capacity} GB` : ''}
				</span>
			</div>
			<div className="fit-memory-bar bg-muted mt-3 flex h-8">
				{SEGMENTS.map(([key, label, color, description]) => (
					<Fragment key={key}>
						<button
							aria-expanded="false"
							aria-labelledby={`fit-label-${key} fit-value-${key}`}
							className={`${color} focus-visible:outline-foreground min-w-0 cursor-help [interest-delay:var(--interest-delay)] hover:brightness-110 focus-visible:z-10 focus-visible:outline-2 focus-visible:outline-offset-2 motion-safe:transition-[width]`}
							hidden={!fit || fit[key] <= 0}
							id={`fit-bar-${key}`}
							{...{ interestfor: `fit-hint-${key}` }}
							popoverTarget={`fit-hint-${key}`}
							popoverTargetAction="show"
							style={fit ? { width: `${(fit[key] / scale) * 100}%` } : undefined}
							type="button"
						/>
						<div
							className="bg-foreground text-background w-68 max-w-[calc(100vw-2rem)] px-4 py-3 text-sm shadow-lg"
							id={`fit-hint-${key}`}
							popover="hint"
							role="tooltip"
						>
							<p className="font-semibold" id={`fit-hint-label-${key}`}>
								{segmentLabel(key, label)}
							</p>
							<p className="mt-1 font-mono" id={`fit-detail-${key}`} />
							<p className="mt-2 opacity-85">{description}</p>
						</div>
					</Fragment>
				))}
			</div>
			<dl className="mt-4 grid grid-cols-2 gap-x-3 gap-y-4 @2xl:grid-cols-4">
				{SEGMENTS.map(([key, label, color]) => (
					<div key={key}>
						<dt className="text-muted-foreground flex items-center gap-2 text-sm">
							<span aria-hidden="true" className={`${color} size-2.5 shrink-0`} />
							{key === 'cache' ? (
								<Metric id="kv-cache">
									<span id="fit-label-cache">{segmentLabel(key, label)}</span>
								</Metric>
							) : (
								<span id={`fit-label-${key}`}>{segmentLabel(key, label)}</span>
							)}
						</dt>
						<dd className="mt-1 font-mono" id={`fit-value-${key}`}>
							{fit ? formatGB(Math.abs(fit[key])) : ''}
						</dd>
					</div>
				))}
			</dl>
		</div>
	);
}

function CopyBlock({
	children,
	id,
	label,
	text,
}: {
	children: ReactNode;
	id: string;
	label: string;
	text?: string;
}) {
	return (
		<div className="fit-command bg-background border-border mt-3 min-w-0 border px-3">
			<div className="flex items-center justify-between gap-2">
				<p className="font-medium" id={`${id}-label`}>
					{label}
				</p>
				<button
					aria-describedby={`${id}-label`}
					aria-live="polite"
					className={`${LINK} data-[copy-status=success]:text-success data-[copy-status=success]:no-underline`}
					data-copy-command-button
					data-copy-command-text={text}
					data-copy-default-label="Copy"
					id={`${id}-copy`}
					type="button"
				>
					Copy
				</button>
			</div>
			{children}
		</div>
	);
}

const COMMAND_ANCHORS: Partial<Record<string, string>> = {
	'fit-serve': 'start-0',
	'fit-verify': 'check',
	'fit-router': 'router',
};

function CommandBlock({ command, id, label }: { command: string; id: string; label: string }) {
	return (
		<CopyBlock id={id} label={label} text={command}>
			<pre
				className="font-mono text-sm wrap-anywhere whitespace-pre-wrap"
				id={command ? COMMAND_ANCHORS[id] : undefined}
			>
				<code id={id}>{command}</code>
			</pre>
			<div id={`${id}-hints`} />
			<details className="border-border text-muted-foreground mt-2 border-t text-sm">
				<summary className="py-2.5 leading-5 pointer-coarse:py-3.5">
					Command SHA-256
				</summary>
				<code className="block pb-3 break-all" id={`${id}-hash`}>
					{command ? sha256(command) : ''}
				</code>
			</details>
		</CopyBlock>
	);
}

function RouterSetup({ command }: { command?: string }) {
	return (
		<div className="mt-3 space-y-3" hidden={!command} id="fit-router-setup">
			<p hidden id="fit-sglang-router">
				After both workers start, install SGLang Router with{' '}
				<code data-inline-command>uv pip install sgl-router==0.1.0</code> in your Python
				environment. Start it where you’ll run the local check.
			</p>
			<p id="fit-vllm-router">
				In a second SSH session, install vLLM Router with{' '}
				<code data-inline-command>uv pip install vllm-router</code> in your Python
				environment. Start it to route requests across the model replicas.
			</p>
			<CommandBlock command={command ?? ''} id="fit-router" label="Start vLLM Router" />
		</div>
	);
}

function ThroughputTable({
	rates,
	energy,
	mfu,
	context,
	build,
	gpu,
}: {
	gpu: number | string | null | undefined;
	rates?: ThroughputUpdate['throughput'];
	energy?: ThroughputUpdate['energy'];
	mfu?: ThroughputUpdate['mfu'];
	context: string;
	build?: string;
}) {
	return (
		<section aria-label="Measured performance" className="min-w-0">
			<h3 className="text-base font-semibold">
				{build ? `Measured throughput · ${build}` : 'Measured throughput'}
			</h3>
			<p className="text-muted-foreground mb-2 text-sm" id="fit-benchmark-context">
				{context}
			</p>
			<div>
				<p className="mb-3 text-sm text-pretty empty:hidden" id="fit-benchmark-summary">
					{rates ? batchSummary(rates, energy) : null}
				</p>
				<section
					aria-label="Exact performance values"
					className="benchmark-table benchmark-batches"
				>
					<table aria-describedby="fit-benchmark-method">
						<caption className="sr-only">
							Measured throughput by submitted batch size
						</caption>
						<thead>
							<tr>
								<th scope="col">{BATCH_HEADER}</th>
								<th scope="col">
									<Metric id="tps">Total output tokens/s</Metric>
								</th>
								<th hidden={!mfu} id="fit-mfu-heading" scope="col">
									<Metric id="mfu">{MFU_HEADER}</Metric>
								</th>
								<th scope="col">{COST_HEADER}</th>
								<th hidden={!energy} id="fit-power-heading" scope="col">
									{POWER_HEADER}
								</th>
								<th hidden={!energy} id="fit-energy-heading" scope="col">
									{ENERGY_HEADER}
								</th>
							</tr>
						</thead>
						<tbody id="fit-benchmark-rates">
							{rates?.map(([count, rate]) => (
								<tr key={count}>
									<th scope="row">{count}</th>
									<td id={`fit-throughput-${count}`}>{rate}</td>
									{mfu ? <td>{formatMfu(mfu[count])}</td> : null}
									<td>{outputCost(gpu, rate) ?? '—'}</td>
									{energy ? (
										<>
											<td>{energy[count]?.watts ?? '—'}</td>
											<td>{energy[count]?.joulesPerToken ?? '—'}</td>
										</>
									) : null}
								</tr>
							))}
						</tbody>
					</table>
				</section>
				<p className="text-muted-foreground mt-3 text-sm">{COST_METHOD}</p>
			</div>
		</section>
	);
}

function RecipeBenchmark({
	recipe,
	updates,
	nightly,
}: {
	recipe?: ServingRecipe;
	updates?: BenchmarkUpdates;
	nightly?: Configuration['nightly'];
}) {
	const benchmark = recipe?.benchmark;
	const run = nightly?.run;
	const energy = run ? run.energy : updates?.retest.energy;
	const mfu = run ? run.mfu : updates?.retest.mfu;
	const missing = run ? run.mfuUnavailable : updates?.retest.mfuUnavailable;
	const host = run?.gpu ?? (benchmark && benchmarkHost(benchmark, updates?.retest.bareMetal));
	return (
		<div
			className="border-border @container border-t pt-4"
			hidden={!benchmark}
			id="fit-benchmark"
		>
			<ThroughputTable
				build={nightly?.label}
				context={run ? (run.workload ?? '') : benchmarkContext(benchmark?.workload)}
				energy={energy}
				gpu={run ? run.gpu : recipe?.gpus}
				mfu={mfu}
				rates={run ? run.throughput : benchmark && benchmarkRates(benchmark, updates)}
			/>
			{missing ? (
				<p className="mt-2 text-sm">
					<Metric id="mfu">MFU</Metric> unavailable: {missing}.
				</p>
			) : null}
			<details className="tool-row" id="fit-throughput-method">
				<summary>
					<ChartNoAxesCombined aria-hidden="true" size={19} />
					How we measured throughput
				</summary>
				<dl
					className="text-muted-foreground [&_dt]:text-foreground grid gap-3 text-sm leading-relaxed text-pretty wrap-anywhere *:grid *:gap-x-4 *:gap-y-1 @sm:*:grid-cols-[5rem_1fr] [&_dt]:font-medium"
					id="fit-benchmark-method"
				>
					<div>
						<dt>Setup</dt>
						<dd>
							We ran the full model with{' '}
							<span id="fit-benchmark-build">
								{run ? `${run.engine} ${run.build}` : testedBuild(recipe)}
							</span>{' '}
							on{' '}
							<span id="fit-benchmark-host">
								{host}
								{run?.bareMetal !== undefined &&
									(run.bareMetal ? ' (bare metal)' : ' (VM)')}
							</span>
							.
						</dd>
					</div>
					{!run && (
						<div>
							<dt>Workload</dt>
							<dd>
								<span id="fit-benchmark-details">
									{benchmark ? benchmarkMethod(benchmark) : null}
								</span>{' '}
								Input counts exclude any start token added by the tokenizer.
							</dd>
						</div>
					)}
					<div>
						<dt>Batching</dt>
						<dd>{BATCH_METHOD}</dd>
					</div>
					<div>
						<dt>Cost</dt>
						<dd>
							Divide the hourly rate by the total output tokens per second and by
							3,600, then multiply by one million. Input processing takes time, but
							only output tokens count toward the million.
						</dd>
					</div>
					<div className="has-[dd:empty]:hidden">
						<dt>Energy</dt>
						<dd id="fit-energy-method">{energy ? ENERGY_METHOD : null}</dd>
					</div>
					<div className="has-[dd:empty]:hidden">
						<dt>
							<Metric id="mfu">Est. MFU</Metric>
						</dt>
						<dd id="fit-mfu-method">{mfu ? MFU_METHOD : null}</dd>
					</div>
				</dl>
			</details>
		</div>
	);
}

function RecipePrompt() {
	const step = INSPECT_ONLY;
	return (
		<details className="tool-row" id="fit-ai-prompt">
			<summary>
				<MessageSquareText aria-hidden="true" size={19} />
				AI prompt
			</summary>
			<CopyBlock id="fit-prompt" label={step.title} text={step.prompt}>
				<p
					className="pb-4 font-mono text-sm wrap-anywhere whitespace-pre-wrap"
					id="fit-prompt"
				>
					{step.prompt}
				</p>
			</CopyBlock>
		</details>
	);
}

export function LaunchCommands({
	recipe,
	updates,
}: {
	recipe?: ServingRecipe;
	updates?: BenchmarkUpdates;
}) {
	const tested = updates?.testedLauncher;
	const cluster = !!recipe && recipe.commands.length > 1;
	const summary = recipe && recipeSummary(recipe);
	const Container = recipe ? 'div' : 'details';
	return (
		<Container className={recipe ? undefined : 'tool-row'} hidden={!recipe} id="fit-recipe">
			{!recipe && (
				<summary>
					<Terminal aria-hidden="true" size={19} />
					<span id="fit-recipe-heading">Launch commands</span>
				</summary>
			)}
			<RecipeGuidance recipe={recipe} />
			{tested ? (
				<div className="mt-3" id="fit-tested-launch">
					<p className="text-sm">
						To repeat the {testedBuild(recipe)} benchmark, use the{' '}
						<a
							className="underline"
							href={tested.path}
							id="fit-tested-script"
							rel="noopener"
							target="_blank"
						>
							tested launcher
							<span className="sr-only"> (opens in a new tab)</span>
						</a>
						. Set <code>HF_CACHE</code> to a disk with room for a fresh copy of the
						weights. Stopping the launcher removes that copy.
					</p>
					<CommandBlock
						command={tested.command}
						id="fit-tested-serve"
						label={`Start ${testedBuild(recipe)} · Tested`}
					/>
				</div>
			) : null}
			<NodePicker recipe={recipe} />
			<CommandBlock
				command={recipe?.commands[0] ?? ''}
				id="fit-serve"
				label={summary ? `${cluster ? `${nodeLabel(0)} · ` : ''}${summary.startLabel}` : ''}
			/>
			{cluster ? (
				<noscript>
					{recipe.commands.slice(1).map((command, index) => (
						<div className="mt-3" key={command}>
							<p className="font-medium" id={`start-${index + 1}`}>
								{nodeLabel(index + 1)}
							</p>
							<pre className="font-mono text-sm wrap-anywhere whitespace-pre-wrap">
								<code>{command}</code>
							</pre>
							<p className="text-sm break-all">
								Command SHA-256: <code>{sha256(command)}</code>
							</p>
						</div>
					))}
				</noscript>
			) : null}
			<RouterSetup command={recipe?.routerCommand} />
			<CommandBlock
				command={recipe?.checkCommand ?? ''}
				id="fit-verify"
				label={summary?.checkLabel ?? ''}
			/>
			<details className="mt-3" hidden id="fit-replay">
				<summary>Run the InferenceX benchmark</summary>
				<p className="text-sm" id="fit-replay-instructions" />
				<p className="mt-2 text-sm">
					Restart the server before each point. Results stay in a new directory on the
					host.
				</p>
				<label className="mt-3 block text-sm font-medium" htmlFor="fit-replay-point">
					Concurrent <span id="fit-replay-label">requests</span>
				</label>
				<SelectField className="mt-2" id="fit-replay-point" />
				<p className="text-muted-foreground mt-3 text-sm">
					<a
						className="underline"
						href={recipe?.replay?.points[0].url}
						id="fit-replay-source"
					>
						SemiAnalysis reference
					</a>
					<span id="fit-replay-rate" />. Not a Hot Aisle measurement.
				</p>
				<CommandBlock
					command=""
					id="fit-client"
					label="Run separately over SSH after the server is ready"
				/>
			</details>
		</Container>
	);
}

function CloudInit({ initial }: { initial: ReturnType<typeof initialSelection> }) {
	const { recipe, fit } = initial;
	const available = recipe
		? recipe.example && supportsCloudInit(recipe.gpus)
		: fit?.command && supportsCloudInit(fit.gpus);
	return (
		<details className="tool-row" hidden={!available} id="fit-cloud-init" inert>
			<summary>
				<CloudCog aria-hidden="true" size={19} />
				Set up with cloud-init
			</summary>
			<div className="text-muted-foreground space-y-2 text-sm">
				<p id="fit-cloud-use" />
				<p id="fit-cloud-start" />
				<p className="break-all" id="fit-cloud-status" role="status" />
			</div>
			<div hidden={recipe?.port === null || recipe?.manualOnly} id="fit-cloud-omp-option">
				<label
					className="flex min-h-12 w-fit cursor-pointer items-center gap-2 text-sm font-medium"
					htmlFor="fit-cloud-omp"
				>
					<input
						aria-describedby="fit-cloud-omp-help"
						className="size-4"
						id="fit-cloud-omp"
						type="checkbox"
					/>
					Install Oh My Pi (omp)
				</label>
				<p className="text-muted-foreground text-sm" id="fit-cloud-omp-help">
					Cloud-init installs the latest stable release at first boot. Once the server is
					ready, run <code>omp</code> over SSH to chat with this model on the VM.{' '}
					<span id="fit-cloud-tools" />
				</p>
			</div>
			<div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1">
				<button
					aria-live="polite"
					className={`${BUTTON} group data-[copy-status=success]:bg-success data-[copy-status=success]:text-success-foreground relative`}
					data-copy-command-button
					data-copy-default-label="Copy cloud-init URL"
					disabled
					id="fit-cloud-copy"
					type="button"
				>
					<span className="group-data-copy-status:invisible">Copy cloud-init URL</span>
					<span className="absolute" data-copy-feedback />
				</button>
				<span className={LINK} hidden id="fit-cloud-view">
					View YAML<span className="sr-only"> (opens in a new tab)</span>
				</span>
				<span className={LINK} hidden id="fit-cloud-download">
					Download YAML
				</span>
			</div>
		</details>
	);
}

function NodePicker({ recipe }: { recipe?: ServingRecipe }) {
	return (
		<div
			className="mt-4 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm"
			hidden={!recipe || recipe.commands.length <= 1}
			id="fit-node-picker"
		>
			<SettingHeading className="font-medium" group name="node" />
			<div
				aria-labelledby="fit-label-node"
				className="flex flex-wrap gap-2"
				id="fit-node"
				role="radiogroup"
			/>
		</div>
	);
}

function RecipeValidation({ validation }: { validation: Configuration['choice']['validation'] }) {
	if (!validation) {
		return null;
	}
	return (
		<div id="fit-validation">
			<div className="bg-muted @container mt-3 px-4 py-3 text-sm">
				<div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
					<strong>{validation.task} check passed</strong>
					{validation.endpoint ? (
						<code className="text-muted-foreground wrap-anywhere">
							{validation.endpoint}
						</code>
					) : null}
				</div>
				{validation.facts.length > 0 && (
					<dl className="mt-2 grid grid-cols-[repeat(auto-fit,minmax(min(100%,9rem),1fr))] gap-x-5 gap-y-3 text-sm">
						{validation.facts.map(([name, value]) => (
							<div key={name}>
								<dt className="text-muted-foreground">{name}</dt>
								<dd className="mt-0.5 font-medium tabular-nums">{value}</dd>
							</div>
						))}
					</dl>
				)}
				{validation.settings ? (
					<small className="border-border text-muted-foreground mt-3 block border-t pt-2 text-sm">
						{validation.settings
							.map(([name, value]) => `${name}: ${value}`)
							.join(' · ')}
					</small>
				) : null}
			</div>
		</div>
	);
}

function PublishedRecipe({ config, recipe }: { config: Configuration; recipe: ServingRecipe }) {
	const initial = initialSelection(config);
	const { memory } = initial;
	const { choice } = config;
	const { checkpoint } = choice;
	const validation =
		recipe.testedAt && recipe.testedAt === choice.testedAt ? choice.validation : undefined;
	return (
		<div
			data-fit-calculator
			data-fit-placement="model"
			data-recipe={JSON.stringify({ ...recipe, benchmark: undefined })}
			data-selection={config.id}
			id="model-tools"
		>
			<InlineCopyTemplate />
			<Licenses checkpoint={checkpoint} />
			<div id="fit-result">
				<RecipeNotices recipe={recipe} />
				{memory ? (
					<details className="tool-row" id="fit-sizing">
						<summary>
							<MemoryStick aria-hidden="true" size={19} />
							Estimate memory for your workload
						</summary>
						<Workload initial={initial} />
						<RecipeMemory fit={memory} recipe={recipe} />
						<MemoryChart fit={memory} recipe={recipe} />
						<details className="tool-row mt-4" id="fit-memory-method">
							<summary>
								<Calculator aria-hidden="true" size={19} />
								How we estimate memory
							</summary>
							<p className="text-muted-foreground text-sm">
								{recipeAssumptions(recipe)}
							</p>
						</details>
					</details>
				) : (
					<RecipeMemory recipe={recipe} />
				)}
				{recipe.benchmark ? (
					<RecipeBenchmark
						nightly={config.nightly}
						recipe={recipe}
						updates={choice.benchmarks}
					/>
				) : null}
				<RecipeValidation validation={validation} />
				<CloudInit initial={initial} />
			</div>
		</div>
	);
}

export function ModelFit({ config }: { config?: Configuration }) {
	if (config?.blockedReason) {
		return null;
	}
	if (config?.recipe) {
		return <PublishedRecipe config={config} recipe={config.recipe} />;
	}
	const initial = initialSelection(config);
	const { fit, memory, model, tools } = initial;
	const checkpoint = config?.choice.checkpoint;
	return (
		<section
			data-choice={config && JSON.stringify(config.choice)}
			data-fit-calculator
			data-fit-placement={config ? 'model' : 'standalone'}
			id="model-tools"
			inert={!model}
		>
			<InlineCopyTemplate />
			{!config && <ImportForm />}
			<p
				className="text-hot-orange-contrast mt-2 text-sm empty:mt-0"
				id="fit-lookup-status"
				role="status"
			/>
			<ModelOptions initial={initial} />
			<div className="@container relative mt-4" id="fit-output">
				<div
					aria-hidden="true"
					className="absolute inset-5 overflow-hidden sm:inset-7"
					id="fit-loading"
				>
					<p
						className="text-muted-foreground font-mono text-sm wrap-anywhere"
						id="fit-loading-name"
					>
						Loading model…
					</p>
					<div className="bg-muted mt-3 h-8 w-3/5" />
					<div className="bg-muted mt-2 h-5 w-4/5" />
				</div>
				{!config && (
					<p
						className="text-muted-foreground flex flex-wrap items-center gap-x-5 gap-y-2 text-sm"
						id="fit-wait"
					>
						Browse:{' '}
						<a className="quiet" data-event="source" href={MI300X_MODELS_URL}>
							Hugging Face <ArrowUpRight aria-hidden="true" size={14} />
						</a>{' '}
						<a className="quiet" data-event="source" href={VLLM_BROWSE}>
							vLLM Recipes <ArrowUpRight aria-hidden="true" size={14} />
						</a>{' '}
						<a className="quiet" data-event="source" href={SGLANG_BROWSE}>
							SGLang Cookbook <ArrowUpRight aria-hidden="true" size={14} />
						</a>
					</p>
				)}
				<Licenses checkpoint={checkpoint} />
				<div hidden={!fit} id="fit-result">
					{!config && (
						<span
							className="text-muted-foreground mb-3 block w-fit font-mono text-sm wrap-anywhere"
							hidden
							id="fit-name"
						/>
					)}
					<div aria-atomic="true" aria-live="polite">
						<div className="flex flex-wrap items-baseline justify-between gap-3">
							<p
								className="flex min-w-0 flex-wrap items-baseline gap-x-2 text-2xl font-semibold wrap-anywhere sm:text-3xl"
								id="fit-title"
							>
								<span id="fit-title-label">{fit?.title.label}</span>
								<span className="whitespace-nowrap" id="fit-hardware">
									{typeof fit?.title.gpus === 'number' && (
										<>
											{' '}
											<strong>{fit.title.gpus}</strong> × MI300X
										</>
									)}
								</span>
							</p>
							<p
								className="text-hot-orange-contrast font-mono text-2xl font-semibold"
								id="fit-rate"
							>
								{fit?.rate}
							</p>
						</div>
						<p className="text-muted-foreground mt-2 text-sm" id="fit-terms">
							{fit?.terms}
						</p>
						<div className="flex flex-wrap items-center gap-x-2">
							<strong className="fit-tested mt-2" hidden id="fit-tested" />
							<time
								className="text-muted-foreground mt-2 text-sm tabular-nums empty:hidden"
								id="fit-tested-date"
							/>
							<strong className="fit-tools mt-2" hidden={!tools} id="fit-tools">
								{tools ? TOOL_LABELS[tools] : ''}
							</strong>
						</div>
						<p className="mt-2 text-sm wrap-anywhere" hidden id="fit-launch-change" />
					</div>
					<div className="mt-4" hidden id="fit-rent">
						<a
							aria-describedby="fit-title fit-rate fit-terms"
							className={`${BUTTON} w-full py-3 sm:w-auto`}
							href="https://console.hotaisle.app"
							id="fit-rent-link"
							rel="noopener noreferrer"
							target="_blank"
						>
							Rent in Console
							<ArrowUpRight aria-hidden="true" size={18} />
							<span className="sr-only"> (opens in a new tab)</span>
						</a>
					</div>
					<RecipeNotices recipe={initial.recipe} />
					<div className="mt-4 space-y-3 pb-3" hidden id="fit-weights-only">
						<p>
							That’s the size of the weight files on Hugging Face. If you keep all the
							weights on the GPUs at their published precision, you’ll need about that
							much memory just to load them. Some engines can keep part of the model
							in system RAM instead.
						</p>
						<p>
							We can’t yet estimate the extra memory this model needs to process your
							requests, so we can’t recommend a GPU count or quote an hourly price.
						</p>
						<p>
							We haven’t verified a way to run this model on MI300X, so we’re not
							showing launch commands.
						</p>
					</div>
					<details
						className="tool-row"
						id="fit-sizing"
						open={!initial.recipe?.memory?.layout}
					>
						<summary hidden={!initial.recipe?.memory?.layout} id="fit-sizing-toggle">
							<MemoryStick aria-hidden="true" size={19} />
							Estimate memory for your workload
						</summary>
						<RecipeMemory fit={memory} recipe={initial.recipe} />
						<div hidden={!memory} id="fit-memory">
							<p
								className="text-muted-foreground mt-3 text-sm"
								hidden
								id="fit-estimate-only"
							>
								We haven’t tested this checkpoint on MI300X. Check the{' '}
								<a
									className="underline"
									href={checkpoint ? checkpointUrl(checkpoint) : undefined}
									id="fit-model-card"
									rel="noopener"
									target="_blank"
								>
									Hugging Face model card
									<span className="sr-only"> (opens in a new tab)</span>
								</a>{' '}
								for setup instructions.
							</p>
							<MemoryChart fit={memory} recipe={initial.recipe} />
							<details className="tool-row mt-4" id="fit-memory-method">
								<summary>
									<Calculator aria-hidden="true" size={19} />
									How we estimate memory
								</summary>
								<p className="text-muted-foreground text-sm">
									<span id="fit-estimate-note">
										{fit?.estimateNote ??
											'We add the weights, memory for active requests and an allowance for the inference engine. Actual memory use depends on the engine and workload.'}
									</span>{' '}
									<span hidden={!!initial.recipe} id="fit-model-notes">
										<span id="fit-weight-note">
											FP8 keeps embeddings and the output head in BF16.
										</span>{' '}
										<span id="fit-cache-note">
											The KV cache stores keys and values in BF16. Models with
											sliding windows may use less memory.
										</span>
									</span>
								</p>
							</details>
						</div>
					</details>
					<RecipeBenchmark />
					<div hidden={!fit} id="fit-estimate">
						<div hidden={!fit?.command} id="fit-launch">
							<details className="tool-row" id="fit-launch-commands">
								<summary>
									<Terminal aria-hidden="true" size={19} />
									<span id="fit-launch-summary">
										View {fit?.engineName} launch commands
									</span>
								</summary>
								<p className="text-muted-foreground text-sm" id="fit-instructions">
									{fit?.instructions}
								</p>
								<p className="mt-2 text-sm" hidden={!model?.gated} id="fit-gated">
									Request access on Hugging Face, then run{' '}
									<code data-inline-command>hf auth login</code> on the machine.
								</p>
								<p className="mt-2 text-sm empty:mt-0" id="fit-launch-note" />
								<CommandBlock
									command={fit?.command ?? ''}
									id="fit-command"
									label={fit ? `Start ${fit.engineName}` : ''}
								/>
								<CommandBlock
									command={fit?.checkCommand ?? ''}
									id="fit-check"
									label="Check from another SSH session"
								/>
							</details>
						</div>
						<a
							className={LINK}
							hidden={!fit || fit.remaining >= 0}
							href="https://hotaisle.xyz/contact"
							id="fit-contact"
						>
							Ask about larger deployments
						</a>
					</div>
					{!config && <RecipePrompt />}
					<LaunchCommands />
					<CloudInit initial={initial} />
					<div className="border-border border-t" hidden={!fit?.command} id="fit-actions">
						<a
							className={LINK}
							href="https://hotaisle.xyz/quick-start"
							id="fit-quick-start"
						>
							Open Quick Start to provision compute{' '}
							<ArrowRight aria-hidden="true" size={17} />
						</a>
					</div>
				</div>
			</div>
			<a className={LINK} hidden={!model} href={demoPath(model?.id)} id="fit-demo">
				{PRIVATE_INFERENCE.label}
			</a>
		</section>
	);
}
