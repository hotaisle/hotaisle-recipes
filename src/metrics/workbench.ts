import type { FitEstimate, FitSettings } from '@/lib/model-fit.ts';
import { consoleUrl } from '@/site.ts';
import { workbenchRecorder } from './client.ts';
import { gpus, publicId } from './protocol.ts';

export type FitSelection = 'preset' | 'hugging_face' | 'recipe';
export const RENTAL_OPTIONS = gpus.map(count => ({ count, href: `${consoleUrl}?gpus=${count}` }));

// Only the calculator knows if a lookup worked, or an estimate actually fit.
// Controls and copy events are handled once by the document listener instead.
export function initializeFitAnalytics(calculator: HTMLElement, site: Window) {
  const record = workbenchRecorder(site.document);
  const seen = new Set<string>();
  const catalog = (id: string, selection?: string) => {
    if (!selection || !publicId.test(selection)) return;
    const key = `${id}:${selection}`;
    if (seen.has(key)) return;
    seen.add(key);
    record?.({ type: 'fit', id, selection });
  };
  return {
    search(selection?: string) {
      catalog('search', selection);
    },
    recipe(selection?: string, failed = false) {
      if (!failed && selection && publicId.test(selection)) calculator.dataset.selection = selection;
      else delete calculator.dataset.selection;
      catalog(failed ? 'failed' : 'loaded', selection);
    },
    select(id: FitSelection) {
      if (id !== 'hugging_face') record?.({ type: 'fit', id });
    },
    lookup(source: 'hugging_face' | 'recipe' | 'unknown', status: 'started' | 'invalid' | 'success' | 'error' | 'rate_limited') {
      const id = source === 'unknown' || status === 'invalid'
        ? 'invalid' : `${source === 'recipe' ? 'recipe' : 'model'}_${status}`;
      record?.({ type: 'fit', id });
    },
    result(fit: FitEstimate, engine: FitSettings['engine'], selectedEngine = false) {
      const count = gpus.find(value => Number(value) === fit.title.gpus);
      record?.({ type: 'fit', id: count ? `fit_${count}` : 'no_fit', engine,
        ...(selectedEngine && { chosen: '1' }),
      });
    },
  };
}
