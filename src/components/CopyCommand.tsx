import { Check, Clipboard, X } from 'lucide-react';

export function InlineCopyTemplate() {
	return (
		<template id="inline-command-copy">
			<span className="relative -my-1 -me-1 inline-flex align-middle select-none">
				<button
					aria-label="Copy command"
					className="group peer text-muted-foreground hover:text-foreground focus-visible:outline-hot-orange-contrast data-[copy-status=success]:text-success data-[copy-status=error]:text-destructive inline-flex size-6 items-center justify-center rounded focus-visible:outline-2"
					data-copy-command-button
					type="button"
				>
					<Clipboard
						aria-hidden="true"
						className="size-3.5 group-data-copy-status:hidden"
					/>
					<Check
						aria-hidden="true"
						className="hidden size-4 group-data-[copy-status=success]:block"
					/>
					<X
						aria-hidden="true"
						className="hidden size-4 group-data-[copy-status=error]:block"
					/>
				</button>
				<span
					className="bg-foreground text-background pointer-events-none absolute right-0 bottom-full rounded px-2 py-1 font-sans text-xs whitespace-nowrap opacity-0 peer-data-copy-status:opacity-100"
					data-copy-feedback
					role="status"
				/>
			</span>
		</template>
	);
}
