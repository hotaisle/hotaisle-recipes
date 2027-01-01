import { origin } from '@/site.ts';
import type { Metric } from './protocol.ts';
import { changesRecipe, measuredGpu, pageType, trainingRoute } from './protocol.ts';

export const framePath = '/api/measurement';

function eventName({ type, target }: Metric) {
	if (type === 'view') {
		return 'page_view';
	}
	return type === 'click' && target === 'console' ? 'recipes_console_click' : `recipes_${type}`;
}

// This is a separate projection, not a copy of the hotOS event. No attribution
// identifiers, form values, URL parameters, fragments or external link URLs.
export function googleEvent(metric: Metric, title: string) {
	const { page, id, target, selection, model, option, engine, modified } = metric;
	const destination = target ? pageType(target) : null;
	const route = target && changesRecipe(destination) ? target : page;
	const training = trainingRoute(route);
	const routeOnly = route !== page || route === '/training' || !!training;
	const [, , slug, width, runtime, variant] = route.split('/');
	let routeGpu: string | undefined = width;
	let routeSelection = variant;
	let routeEngine: string | undefined = runtime;
	if (training) {
		routeGpu = String(training.gpu);
		routeSelection = training.selection;
		routeEngine = training.engine;
	} else if (pageType(route) === 'demo' && slug) {
		routeGpu = '1';
		routeSelection = `demo-${slug}`;
		routeEngine = 'vllm';
	} else if (width === 'inspect') {
		routeGpu = undefined;
		routeSelection = runtime;
		routeEngine = undefined;
	}
	return {
		name: eventName(metric),
		parameters: {
			page_location: origin + page,
			page_title: title,
			page_referrer: '',
			page_kind: pageType(page),
			control: id,
			destination: destination || target,
			gpu_count: routeOnly ? routeGpu : measuredGpu(metric, routeGpu),
			recipe_model: routeOnly ? (training?.model ?? slug) : (model ?? slug),
			recipe_selection: routeOnly ? routeSelection : (selection ?? routeSelection),
			inference_engine: routeOnly ? routeEngine : (engine ?? routeEngine),
			control_option: option,
			modified,
		},
	};
}

type Site = Window & typeof globalThis;
const channels = new WeakMap<Site, { frame: HTMLIFrameElement; port: MessagePort }>();

export function stopGoogle(site: Site) {
	const channel = channels.get(site);
	if (!channel) {
		return;
	}
	channel.port.close();
	channel.frame.remove();
	channels.delete(site);
}

export function measureGoogle(site: Site, metric: Metric) {
	if (!import.meta.env?.PROD || site.location.origin !== origin) {
		return;
	}
	try {
		const doc = site.document;
		let channel = channels.get(site);
		if (!channel) {
			const frame = doc.createElement('iframe');
			frame.hidden = true;
			frame.title = 'Analytics';
			frame.referrerPolicy = 'no-referrer';
			frame.sandbox.add('allow-scripts');
			frame.src = framePath;
			const { port1, port2 } = new site.MessageChannel();
			// Sandboxed documents have an opaque origin. Transfer a one-way pipe
			// to this frame only; never listen for commands from the tag.
			frame.addEventListener(
				'load',
				() => frame.contentWindow?.postMessage(null, '*', [port2]),
				{ once: true }
			);
			doc.body.append(frame);
			channel = { frame, port: port1 };
			channels.set(site, channel);
		}
		const title =
			doc.querySelector<HTMLMetaElement>('meta[property="og:title"]')?.content ??
			'Hot Aisle Recipes';
		channel.port.postMessage(googleEvent(metric, title));
	} catch {
		// Tag blockers must not break first-party metrics or Console handoffs.
		stopGoogle(site);
	}
}
