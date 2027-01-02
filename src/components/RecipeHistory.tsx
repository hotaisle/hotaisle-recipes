import { metricHelp } from '@/lib/metric-help.ts';

const terms = [
	'mfu',
	'tps',
	'ttft',
	'tpot',
	'p50',
	'p90',
	'p95',
	'p99',
	'batch',
	'concurrency',
	'power',
	'energy',
	'cost',
	'gpu-busy',
	'first-text',
	'e2e',
];

const PAGE_BUTTON =
	'border-border hover:bg-muted min-h-11 cursor-pointer rounded-lg border px-3 text-sm font-medium disabled:cursor-default disabled:opacity-40';

export function HistoryMeasurements() {
	return (
		<>
			<template id="fit-terms">
				{terms.map((id) => {
					const { href, title, class: className } = metricHelp(id);
					return (
						<a className={className} data-term={id} href={href} key={id} title={title}>
							{id}
						</a>
					);
				})}
			</template>
			<small
				className="text-muted-foreground mt-1 block text-sm empty:hidden"
				id="fit-history-revision"
			/>
			<p className="mt-4 empty:hidden" id="fit-history-status" role="status" />
			<button className={`${PAGE_BUTTON} mt-3`} hidden id="fit-history-retry" type="button">
				Retry loading history
			</button>
			<div className="mt-4">
				<div
					className="mb-4 space-y-2 leading-relaxed text-pretty empty:hidden"
					id="fit-history-recipe"
				/>
				<div className="text-pretty empty:hidden" id="fit-history-comparisons" />
				<details hidden id="fit-history-configurations">
					<summary>Launch settings by configuration</summary>
					<dl className="divide-border divide-y pb-3 *:grid *:gap-x-4 *:gap-y-1 *:py-3 @sm:*:grid-cols-[9rem_minmax(0,1fr)]" />
				</details>
				<div
					className="my-4 flex flex-wrap items-center justify-between gap-3"
					hidden
					id="fit-history-controls"
				>
					<select
						aria-label="Filter recipe history"
						className="bg-background border-border min-h-11 max-w-full border px-2"
						id="fit-history-filter"
					/>
					<div className="flex flex-wrap items-center gap-2">
						<output className="me-1 tabular-nums" id="fit-history-range" />
						<button className={PAGE_BUTTON} id="fit-history-newer" type="button">
							Newer
						</button>
						<button className={PAGE_BUTTON} id="fit-history-older" type="button">
							Older
						</button>
					</div>
				</div>
				<section hidden id="fit-history-performance">
					<h3 className="border-border border-t pt-4 text-lg font-semibold">
						Performance by run
					</h3>
					<div className="mt-3 space-y-6 pb-4" id="fit-history-trends" />
				</section>
				<div
					className="peer border-border border-t pt-4 empty:hidden"
					id="fit-history-failures"
				/>
				<ol
					aria-label="Recipe changes and tests, newest first"
					className="border-border pb-2 peer-empty:border-t empty:hidden"
					id="fit-history-rows"
				/>
			</div>
			<details className="-mb-3" hidden id="fit-history-notes">
				<summary>How to read the measurements</summary>
				<p className="text-muted-foreground pb-3 leading-relaxed" id="fit-history-method" />
			</details>
		</>
	);
}
