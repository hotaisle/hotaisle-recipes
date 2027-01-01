import { expect, test } from 'bun:test';
import { origin } from '@/site.ts';
import { measurementFrame } from '@/worker/measurement.ts';
import { framePath, googleEvent } from './google.ts';

const page = '/models/deepseek-r1-0528/4/sglang/sglang-deepseek-r1-0528';
const visit = 'a3'.repeat(16);

test('GA4 distinguishes intent and copies without exporting Console join keys or private input', () => {
  const metric = { page, id: 'console', type: 'click', visit, target: 'console', search: 'private', start: '1' } as const;
  const event = googleEvent(metric, 'DeepSeek');
  expect(event.name).toBe('recipes_console_click');
  expect(event.parameters).toMatchObject({ page_location: origin + page, page_referrer: '', gpu_count: '4',
    recipe_model: 'deepseek-r1-0528', recipe_selection: 'sglang-deepseek-r1-0528', inference_engine: 'sglang' });
  expect(JSON.stringify(event)).not.toContain(visit);
  expect(JSON.stringify(event)).not.toMatch(/private|rental_created|console_loaded/u);
  expect(googleEvent({ page, id: 'copy-prompt', type: 'copy', option: 'text-release' }, 'DeepSeek')).toMatchObject({
    name: 'recipes_copy', parameters: { control: 'copy-prompt', control_option: 'text-release' },
  });
  const training = googleEvent({ page: '/tinygrad/4-of-8', id: 'training', type: 'view', visit }, 'Training');
  expect(training).toMatchObject({ name: 'page_view', parameters: { recipe_selection: 'tinygrad-4-of-8', gpu_count: '8' } });
});

test('a GPU or engine switch is attributed to the destination, not the previous configuration', () => {
  const click = { type: 'click', page, id: 'gpu', model: 'deepseek-r1-0528', gpu: '4', engine: 'sglang', selection: 'sglang-deepseek-r1-0528' } as const;
  const next = googleEvent({ ...click, target: '/models/gpt-oss-120b/1/vllm/vllm-gpt-oss-120b' }, 'DeepSeek');
  expect(next.parameters).toMatchObject({ recipe_model: 'gpt-oss-120b', gpu_count: '1', inference_engine: 'vllm', recipe_selection: 'vllm-gpt-oss-120b' });
  const estimate = googleEvent({ ...click, target: '/models/qwen3-8b/inspect/qwen3-8b' }, 'DeepSeek');
  expect(estimate.parameters.recipe_selection).toBe('qwen3-8b');
  expect(estimate.parameters.inference_engine).toBeUndefined();
  expect(estimate.parameters.gpu_count).toBeUndefined();
});

test('a private inference selection keeps the demo distinct from the standard model recipe', () => {
  const click = { page, id: 'demo', type: 'click', target: '/private-inference/qwen3', visit } as const;
  expect(googleEvent(click, 'DeepSeek').parameters).toMatchObject({
    destination: 'demo', recipe_selection: 'demo-qwen3', gpu_count: '1', inference_engine: 'vllm',
  });
});

test('only the dedicated, same-site, opaque frame can load the Google tag', async () => {
  const url = origin + framePath;
  const frame = (extra: Record<string, string> = {}, target = url) => measurementFrame(new Request(target, {
    headers: { 'Sec-Fetch-Dest': 'iframe', 'Sec-Fetch-Site': 'same-origin', ...extra },
  }));
  for (const blocked of [frame({ DNT: '1' }), frame({ 'Sec-GPC': '1' }), frame({ 'Sec-Fetch-Site': 'cross-site' }),
    frame({ 'Sec-Fetch-Dest': 'document' }), frame({}, url + '?private'), frame({}, 'http://localhost' + framePath)]) {
    expect(blocked.status).toBe(404);
  }
  const response = frame();
  const script = (await response.text()).match(/<script>([^<]+)<\/script>/u)?.[1];
  if (!script) throw new Error('Missing analytics frame bootstrap');
  const policy = response.headers.get('Content-Security-Policy');
  expect(policy).toContain(`'sha256-${Bun.SHA256.hash(script, 'base64')}'`);
  expect(policy).toContain("sandbox allow-scripts; frame-ancestors 'self'");
  expect(policy).not.toMatch(/allow-same-origin|unsafe-inline|unsafe-eval/u);
});
