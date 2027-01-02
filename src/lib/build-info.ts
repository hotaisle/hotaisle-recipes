import { repository } from '@/site.ts';

interface PullRequest {
	merged_at: string | null;
	number: number;
	title: string;
	updated_at: string;
}

interface Change {
	merged: number;
	number: number;
	title: string;
}

const limit = 10;
const pageSize = 50;
const build = new Date();

// GitHub sorts by update, not merge. An old PR can jump to the front after a comment.
function mergedPullRequests() {
	const url = new URL(`/repos${new URL(repository).pathname}/pulls`, 'https://api.github.com');
	url.search = `base=main&state=closed&sort=updated&direction=desc&per_page=${pageSize}`;
	const signal = AbortSignal.timeout(8000);
	const recent = new Map<number, Change>();
	async function readPage(page: number): Promise<Change[]> {
		url.searchParams.set('page', String(page));
		const response = await fetch(url, { redirect: 'error', signal });
		if (!response.ok) {
			throw new Error(`GitHub returned ${response.status}`);
		}
		const pulls: PullRequest[] = await response.json();
		for (const { number, title, merged_at } of pulls) {
			const merged = merged_at && Date.parse(merged_at);
			if (merged && merged <= build.getTime() && Number.isSafeInteger(number)) {
				recent.set(number, { number, title, merged });
			}
		}
		const latest = [...recent.values()].sort((a, b) => b.merged - a.merged).slice(0, limit);
		// A merge cannot be newer than its last update, even on the next page.
		if (
			pulls.length < pageSize ||
			latest[limit - 1]?.merged >= Date.parse(pulls[pageSize - 1].updated_at)
		) {
			return latest;
		}
		return readPage(page + 1);
	}
	return readPage(1);
}

// Astro imports this module once for the static build, never in the visitor's browser.
export const builtAt = build.toISOString();
export const changes = await mergedPullRequests().catch((error: unknown) => {
	console.warn('Could not include recent pull requests in this build:', error);
	return [];
});
