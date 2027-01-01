import { expect, test } from 'bun:test';
import { configurations, defaultConfig, models } from './catalog.ts';
import shortcuts from './generated/redirects.json';
import selections from './generated/selections.json';
import { resolveLink } from './routing.ts';
import { origin } from './site.ts';

function resolve(path: string) { return resolveLink(new URL(path, origin), selections, shortcuts); }

test('every saved selection and original guide setting restores the same model', () => {
  for (const model of models) {
    expect(resolve(`${model.path}/?context=4096&tab=history`)).toBe(`/workbench?model=${defaultConfig(model).id}&context=4096&tab=history`);
    expect(resolve(`${model.path}?utm_source=docs`)).toBeUndefined();
    for (const { id, path } of model.configs) {
      expect(resolve(`/?model=${id}&utm_source=docs`)).toBe(`${path}?utm_source=docs`);
      expect(resolve(`${model.path}?model=${id}`)).toBe(path);
      expect(resolve(path)).toBeUndefined();
    }
  }
});
test.each(['', '/1', '/2', '/4', '/4-of-8'])('old /tinygrad%s links retain filters and fragments in one hop', suffix => {
  const state = '?model=custom&utm_source=a%2Bb&view=history#performance';
  const target = `/training/tinygrad${suffix}${state}`;
  expect(resolve(`/tinygrad${suffix}${state}`)).toBe(target);
  expect(resolve(`/tinygrad${suffix}/${state}`)).toBe(target);
  expect(resolve(target)).toBeUndefined();
});
test('custom imports and ambiguous legacy parameters reach the workbench unchanged', () => {
  for (const query of ['model=custom&recipe=https%3A%2F%2Fexample.org%2Fa%2Bb%3D%3D', 'model=custom&model=other', 'model=__proto__', 'model=one&precision=fp8&engine=sglang']) {
    expect(resolve(`/?${query}`)).toBe(`/workbench?${query}`);
  }
  expect(resolve('/?gpus=2&engine=vLLM&tested=1')).toBeUndefined();
  expect(resolve('/?sort=family&engine=vllm')).toBeUndefined();
  expect(resolve('/?engine=sglang')).toBe('/workbench?engine=sglang');
  expect(resolve('/?engine=sglang&tested=1')).toBe('/workbench?engine=sglang&tested=1');
  expect(resolve('/?engine=SGLang&tested=1')).toBeUndefined();
  expect(resolve('/?sort=family&engine=vllm&context=4096')).toBe('/workbench?sort=family&engine=vllm&context=4096');
  expect(resolve('/?sequences=4&engine=sglang')).toBe('/workbench?sequences=4&engine=sglang');
  expect(resolve('/?context=4096&precision=fp8')).toBe('/workbench?context=4096&precision=fp8');
});
test.each([1, 2, 4, 8])('%d GPUs per machine and engine shortcuts stay within the requested bundle', size => {
  const matches = configurations.filter(c => c.gpus === size);
  expect(matches.length).toBeGreaterThan(0);
  for (const config of matches) {
    expect(resolve(`${config.nodePath}/`)).toStartWith(`${config.nodePath}/`);
    expect(resolve(config.enginePath)).toStartWith(`${config.enginePath}/`);
    expect(config.recipe!.gpus).toBe(size * config.recipe!.commands.length);
  }
});
test('historical and blocked results do not endorse a replacement or refused launch', () => {
  for (const config of configurations) {
    if (config.blockedReason) expect(config.recipe).toBeUndefined();
    if (config.tested) {
      expect(config.current?.measuredAt).toBeTruthy();
      if (config.recipe?.launchVersion) expect(config.current?.build).toBe(config.recipe.launchVersion);
    }
  }
});
