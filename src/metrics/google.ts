import { origin } from '@/site.ts';
import { pageType, type Metric } from './protocol.ts';

export const framePath = '/api/measurement';

// This is a separate projection, not a copy of the hotOS event. No attribution
// identifiers, form values, URL parameters, fragments or external link URLs.
export function googleEvent(metric: Metric, title: string) {
  const { type, page, id, target, gpu, selection, model, option, engine, modified } = metric;
  const name = type === 'view' ? 'page_view'
    : type === 'click' && target === 'console' ? 'recipes_console_click' : `recipes_${type}`;
  const destination = target && pageType(target);
  const changesRecipe = destination === 'configuration' || destination === 'training' || destination === 'demo' ||
    destination === 'model' || destination === 'inspect';
  const route = changesRecipe && target ? target : page;
  const [, , slug, width, runtime, variant] = route.split('/');
  const training = pageType(route) === 'training';
  const demo = pageType(route) === 'demo' && slug;
  const inspect = width === 'inspect';
  const routeGpu = demo ? '1' : training ? (slug === '4-of-8' ? '8' : slug ?? '8') : inspect ? undefined : width;
  const routeSelection = demo ? `demo-${slug}` : inspect ? runtime : variant;
  return {
    name,
    parameters: {
      page_location: origin + page, page_title: title, page_referrer: '',
      page_kind: pageType(page), control: id, destination: destination || target,
      gpu_count: changesRecipe ? routeGpu : gpu ?? routeGpu,
      recipe_model: training ? 'anvil2' : changesRecipe ? slug : model ?? slug,
      recipe_selection: training ? `tinygrad-${slug ?? '8'}` : changesRecipe ? routeSelection : selection ?? routeSelection,
      inference_engine: demo ? 'vllm' : training ? 'tinygrad' : inspect ? undefined : changesRecipe ? runtime : engine ?? runtime,
      control_option: option, modified,
    },
  };
}

type Site = Window & typeof globalThis;
const channels = new WeakMap<Site, { frame: HTMLIFrameElement; port: MessagePort }>();

export function stopGoogle(site: Site) {
  const channel = channels.get(site);
  if (!channel) return;
  channel.port.close();
  channel.frame.remove();
  channels.delete(site);
}

export function measureGoogle(site: Site, metric: Metric) {
  if (!import.meta.env?.PROD || site.location.origin !== origin) return;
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
      frame.addEventListener('load', () => frame.contentWindow?.postMessage(null, '*', [port2]), { once: true });
      doc.body.append(frame);
      channel = { frame, port: port1 };
      channels.set(site, channel);
    }
    const title = doc.querySelector<HTMLMetaElement>('meta[property="og:title"]')?.content ?? 'Hot Aisle Recipes';
    channel.port.postMessage(googleEvent(metric, title));
  } catch {
    // Tag blockers must not break first-party metrics or Console handoffs.
    stopGoogle(site);
  }
}
