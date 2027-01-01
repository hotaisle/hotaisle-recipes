// This browser polyfill only installs DOM behavior and exports no API.
declare module 'interestfor' {}

interface FetcherLike {
	fetch: (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;
}
