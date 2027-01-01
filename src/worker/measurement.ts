import { createHash } from 'node:crypto';
import { framePath } from '@/metrics/google.ts';
import { origin } from '@/site.ts';

// Only this opaque, sandboxed frame may load the Google tag. It has no access
// to the recipe DOM, cookies, storage, history, or authenticated Console links.
const stream = 'G-WK50QJ22FB';
const bootstrap = `
window.dataLayer = [];
function gtag() { dataLayer.push(arguments); }
addEventListener('message', event => {
  if (event.source !== parent || event.origin !== '${origin}' || !event.ports[0]) return;
  const denied = 'denied';
  gtag('consent', 'default', { ad_storage: denied, analytics_storage: denied, ad_user_data: denied, ad_personalization: denied });
  gtag('js', new Date());
  let configured = false;
  event.ports[0].onmessage = ({data: {name, parameters}}) => {
    if (!configured) {
      configured = true;
      gtag('config', '${stream}', {
        send_page_view: false, allow_google_signals: false, allow_ad_personalization_signals: false,
        page_location: parameters.page_location, page_title: parameters.page_title, page_referrer: ''
      });
      const tag = document.createElement('script');
      tag.async = true;
      tag.src = 'https://www.googletagmanager.com/gtag/js?id=${stream}';
      document.head.append(tag);
    }
    gtag('event', name, { ...parameters, send_to: '${stream}' });
  };
}, {once: true});`;
const digest = createHash('sha256').update(bootstrap).digest('base64');
const collectors =
	'https://www.google-analytics.com https://*.google-analytics.com https://analytics.google.com https://*.analytics.google.com';
const policy = `default-src 'none'; sandbox allow-scripts; frame-ancestors 'self'; base-uri 'none'; form-action 'none'; script-src 'sha256-${digest}' https://www.googletagmanager.com/gtag/; connect-src ${collectors}; img-src ${collectors}`;

export function measurementFrame(request: Request) {
	const { headers } = request;
	if (
		request.url !== origin + framePath ||
		request.method !== 'GET' ||
		headers.get('Sec-Fetch-Dest') !== 'iframe' ||
		headers.get('Sec-Fetch-Site') !== 'same-origin' ||
		headers.get('DNT') === '1' ||
		headers.get('Sec-GPC') === '1'
	) {
		return new Response(null, { status: 404, headers: { 'Cache-Control': 'no-store' } });
	}
	return new Response(
		`<!doctype html><meta charset="utf-8"><title>Analytics</title><script>${bootstrap}</script>`,
		{
			headers: {
				'Cache-Control': 'no-store',
				'Content-Type': 'text/html; charset=utf-8',
				'Content-Security-Policy': policy,
				'Referrer-Policy': 'no-referrer',
				'X-Robots-Tag': 'noindex',
				'X-Content-Type-Options': 'nosniff',
				'X-Frame-Options': 'SAMEORIGIN',
				'Cross-Origin-Resource-Policy': 'same-origin',
			},
		}
	);
}
