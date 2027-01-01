const utc = new Intl.DateTimeFormat('en-US', {
	timeZone: 'UTC',
	month: 'short',
	day: 'numeric',
	year: 'numeric',
	hour: '2-digit',
	minute: '2-digit',
	hour12: false,
});

export function runDate(when: string) {
	return `${utc.format(new Date(when))} UTC`;
}
