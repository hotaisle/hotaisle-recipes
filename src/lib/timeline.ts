import { requiredElement } from '@/interface/dom.ts';

export interface TimelineDate {
	at: string;
	heading?: string;
	time: string;
}

function formats(timeZone?: 'UTC') {
	const locale = timeZone ? 'en-US' : undefined;
	return {
		day: new Intl.DateTimeFormat(locale, { dateStyle: 'medium', timeZone }),
		clock: new Intl.DateTimeFormat(locale, { timeStyle: 'medium', timeZone }),
	};
}

const local = formats();
const utc = formats('UTC');

// Start a fresh group for each list, including filtered and paginated comparisons.
export function timelineDates(zone?: 'UTC') {
	const { day, clock } = zone ? utc : local;
	let previous: string | undefined;
	return (at: string): TimelineDate => {
		const instant = Date.parse(at);
		const date = day.format(instant);
		const heading = date === previous ? undefined : date;
		previous = date;
		const time = clock.format(instant);
		return { at, heading, time: zone ? `${time} UTC` : time };
	};
}

export function localizeTimelines(doc: Document) {
	for (const list of doc.querySelectorAll('[data-timeline]')) {
		const stamp = timelineDates();
		for (const item of list.children) {
			const time = requiredElement<HTMLTimeElement>(item, 'time');
			const label = stamp(time.dateTime);
			time.textContent = label.time;
			const heading = item.querySelector(':scope > .timeline-day');
			if (label.heading) {
				const title = heading ?? doc.createElement('h3');
				title.textContent = label.heading;
				if (!heading) {
					title.className = 'timeline-day';
					item.prepend(title);
				}
			} else {
				heading?.remove();
			}
		}
	}
}
