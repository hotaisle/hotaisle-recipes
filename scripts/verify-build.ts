import { strict as assert } from 'node:assert';
import sharp from 'sharp';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { configurations, defaultConfig, models } from '../src/catalog.ts';
import { MODEL_PAGES } from '../src/lib/fit-catalog.ts';
import { RECIPES, recipePath } from '../src/lib/inference-recipes.ts';
import { handleFitCloudInit } from '../src/worker/fit-cloud-init.ts';
import { origin } from '../src/site.ts';
import { guideMarkdown } from './guide-markdown.ts';

const root = 'dist-static/';
const sums = new Map<string, string>();
function sha(bytes: string | Buffer) { return createHash('sha256').update(bytes).digest('hex'); }
function read(path: string) { return readFileSync(root + path, 'utf8'); }
const aliases = new Map(models.map(model => [model.path, defaultConfig(model).path]));
const demos = ['/private-inference', ...RECIPES.map(recipePath)];
const tinygrad = '/training/tinygrad';
const trainingPaths = ['', '/1', '/2', '/4', '/4-of-8'].map(suffix => tinygrad + suffix);
const guides = ['security', 'import'] as const;
const urls = new Set(['/', ...guides.map(guide => `/${guide}`), '/training', ...trainingPaths, ...demos, ...configurations.map(c => c.path)].map(path => origin + path));
const pending = new Set(urls);
const mapUrls = Array.from(read('sitemap-0.xml').matchAll(/<loc>([^<]+)<\/loc>/gu), match => match[1]);
assert.equal(mapUrls.length, urls.size, 'Incorrect sitemap size or duplicate URL');
assert.deepEqual(new Set(mapUrls), urls, 'Sitemap differs from public configuration paths');
const allRecipes = read('llms-full.txt');
const summary = read('llms.txt');
for (const asset of ['/catalog.json', '/llms-full.txt', '/security']) assert(summary.includes(origin + asset), asset);
for (const doc of [summary, allRecipes]) assert(doc.includes(origin + '/import.md'), 'Missing model import guide');
for (const guide of guides) {
  const page = read(`${guide}/index.html`);
  assert(page.includes(`href="${origin}/${guide}.md"`), `Missing Markdown alternate: ${guide}`);
  const markdown = guideMarkdown(guide, page);
  writeFileSync(`${root}${guide}.md`, markdown);
}
const files = readdirSync(root, { recursive: true, withFileTypes: true });
for (const file of files) {
  if (!file.isFile() || ['SHA256SUMS', '_headers', '_redirects'].includes(file.name)) continue;
  const path = `${file.parentPath}/${file.name}`.slice(root.length);
  assert(!/\.(?:map|env)$|(?:^|\/)(?:\.git|__pycache__|private)(?:\/|$)/u.test(path), `Not public: ${path}`);
  const bytes = readFileSync(root + path);
  sums.set(path, sha(bytes));
  if (!path.endsWith('.html')) continue;
  const html = bytes.toString();
  if (path === '404.html') {
    assert(html.includes('content="noindex"'));
  } else {
    const route = ('/' + path).replace(/\/index\.html$/u, '') || '/';
    const canonical = origin + (aliases.get(route) ?? route);
    if (!aliases.has(route)) assert(pending.delete(canonical), 'Unexpected page: ' + path);
    assert.equal(html.match(/<link rel="canonical" href="([^"]+)"/u)?.[1], canonical, path);
    assert.equal(html.match(/<meta property="og:url" content="([^"]+)"/u)?.[1], canonical, path);
    const image = origin + '/og' + (canonical === origin + '/' ? '/index' : canonical.slice(origin.length)) + '.jpg';
    assert.equal(html.match(/<meta property="og:image" content="([^"]+)"/u)?.[1], image, path);
    assert.equal(html.match(/<meta name="twitter:image" content="([^"]+)"/u)?.[1], image, path);
    const description = html.match(/<meta name="description" content="([^"]+)"/u)?.[1];
    assert(description && html.includes('<meta property="og:description" content="' + description + '"'), path);
    if (!aliases.has(route)) {
      const meta = await sharp(root + image.slice(origin.length + 1)).metadata();
      assert(meta.format === 'jpeg' && meta.width === 1200 && meta.height === 630, image);
    }
    const schema = html.match(/<script type="application\/ld\+json">([^<]+)<\/script>/u)?.[1];
    assert(schema, 'Missing structured data: ' + path);
    const graph = JSON.parse(schema)['@graph'];
    assert(graph.some((item: Record<string, string>) => item['@type'] === 'WebPage' && item.url === canonical), path);
  }
  for (const [tag] of html.matchAll(/<script\b[^>]*>/giu)) {
    assert(/ src="\/(?!\/)/u.test(tag) || / type="application\/(?:ld\+)?json"/u.test(tag), `CSP violation in ${path}: ${tag}`);
  }
}
for (const { slug } of MODEL_PAGES) assert(sums.has(`models/${slug}/index.html`), `Missing legacy model ${slug}`);
assert.equal(pending.size, 0, 'Missing canonical pages: ' + Array.from(pending).join(', '));
const index = JSON.parse(read('catalog.json'));
assert.equal(index.models.length, models.length);
const entries = new Map<string, string>();
for (const model of index.models) {
  for (const config of model.configurations) {
    assert.equal(config.manifest, `${origin}/manifest/${config.selection}.json`);
    entries.set(config.url, config.sha256);
    const markdown = 'recipes/' + config.selection + '.md';
    assert.equal(config.markdown, origin + '/' + markdown);
    const document = read(markdown);
    for (const value of [config.url, config.manifest, config.sha256, config.access]) {
      assert(document.includes(value) && allRecipes.includes(value), 'Missing recipe evidence: ' + markdown);
    }
    assert(allRecipes.includes(config.markdown), markdown);
    if (config.access === 'Inspect only') assert(!document.includes('## Command data'), markdown);
  }
}
assert.equal(entries.size, configurations.length);
for (const { choice, id, path, recipe, blockedReason, history } of configurations) {
  const file = `manifest/${id}.json`;
  const record = JSON.parse(read(file));
  const page = read(`${path.slice(1)}/index.html`);
  const digest = sums.get(file);
  assert(digest && digest === entries.get(origin + path) && page.includes(`SHA-256: ${digest}`), `Manifest not pinned by catalog and prompt: ${id}`);
  assert.equal(record.checkpoint, choice.checkpoint);
  assert.equal(record.url, origin + path);
  assert.equal(record.selection, id);
  if (blockedReason || !recipe) {
    assert(!record.recipe && !page.includes('id="start-0"') && !page.includes('id="text-provision"'), `Unsafe launch: ${id}`);
  } else {
    const commands = [...recipe.commands, ...(recipe.routerCommand ? [recipe.routerCommand] : []), recipe.checkCommand];
    assert.deepEqual(record.recipe.commands, recipe.commands);
    if (recipe.trustRemoteCode) assert.match(record.revision, /^[a-f0-9]{40}$/u, `Publisher code lacks a revision: ${id}`);
    if (recipe.runtime === 'Docker') assert(record.images.length, `Docker recipe lacks an image digest: ${id}`);
    assert.deepEqual(record.commandSha256, commands.map(sha));
    for (const hash of record.commandSha256) assert(page.includes(hash), `Unpublished command digest: ${id}`);
  }
  if (history) assert.equal(sums.get(`recipe-history/${id}.json`), sha(JSON.stringify(history)), id);
  for (const artifact of record.artifacts) {
    if (!artifact.path.startsWith('/api/')) assert.equal(sums.get(artifact.path.slice(1)), artifact.sha256, artifact.path);
  }
}
assert(summary.includes(origin + '/private-inference.md'));
for (const demo of RECIPES) {
  const path = recipePath(demo);
  const yaml = path + '.yaml';
  const digest = sums.get(yaml.slice(1));
  assert(digest, `No boot file for ${demo.slug}`);
  const url = new URL(`${yaml}?sha256=${digest}`, origin);
  const reply = handleFitCloudInit(new Request(url), url.searchParams, yaml);
  assert.equal(reply.status, 200, yaml);
  assert.equal(sha(await reply.text()), digest, yaml);
  assert(read(path.slice(1) + '/index.html').includes(digest), path);
  assert(read(path.slice(1) + '.md').includes(digest) && allRecipes.includes(origin + path + '.md'), path);
}
const directory = read('training/index.html');
const directoryDoc = read('training.md');
const training = JSON.parse(read('manifest/tinygrad.json'));
const trainingDoc = read('recipes/tinygrad.md');
assert.equal(index.training.directory.url, origin + '/training');
assert.equal(index.training.directory.markdown, origin + '/training.md');
assert.equal(index.training.url, origin + tinygrad);
assert.equal(index.training.markdown, origin + '/recipes/tinygrad.md');
assert.equal(index.training.manifest, origin + '/manifest/tinygrad.json');
assert(directory.includes(`href="${tinygrad}"`) && directory.includes(`href="${index.training.directory.markdown}"`));
for (const doc of [summary, allRecipes]) assert(doc.includes(index.training.directory.markdown));
assert(directoryDoc.includes(index.training.markdown) && directoryDoc.includes(index.training.manifest));
assert(allRecipes.includes(index.training.markdown) && trainingDoc.includes(index.training.sha256));
assert.equal(index.training.sha256, sums.get('manifest/tinygrad.json'));
assert.deepEqual(index.training.configurations, training.configurations);
assert.deepEqual(new Set(training.configurations.map(({ url }: { url: string }) => url)), new Set(trainingPaths.map(path => origin + path)));
assert.equal(sha(training.download), training.downloadSha256);
assert.equal(sha(training.verify), training.verifySha256);
const runner = read(training.artifacts[0].path.slice(1));
for (const pin of [training.commit, training.image, training.parameters.revision]) assert(runner.includes(pin), pin);
for (const file of training.artifacts) assert.equal(sums.get(file.path.slice(1)), file.sha256, file.path);
const history = JSON.parse(read('recipe-history/tinygrad.json'));
for (const setup of training.configurations) {
  const path = new URL(setup.url).pathname.slice(1);
  for (const doc of [directoryDoc, trainingDoc, allRecipes]) assert(doc.includes(`](${setup.url})`), setup.url);
  const page = read(`${path}/index.html`);
  assert(page.includes(`Configuration: ${setup.url}\n`) && page.includes(`SHA-256: ${index.training.sha256}`), `Wrong prompt: ${path}`);
  assert(page.includes(`href="${index.training.markdown}"`) && page.includes(`href="${index.training.manifest}"`), path);
  assert.equal(setup.billedGPUs, setup.bareMetal ? 8 : setup.gpus);
  assert.equal(setup.command, `bash train.sh ${setup.gpus}`);
  assert.equal(sha(setup.command), setup.commandSha256);
  for (const digest of [index.training.sha256, setup.commandSha256, ...training.artifacts.map((file: { sha256: string }) => file.sha256)]) {
    assert(page.includes(digest), `Missing digest on ${path}: ${digest}`);
  }
  assert(page.includes(`?gpus=${setup.billedGPUs}`), `Wrong training offer: ${path}`);
  for (const run of history.runs) assert(page.includes(run.evidence.trainingLogSha256), `Missing attempt: ${run.id}`);
}
const hashes = Array.from(sums.keys()).sort().map(path => `${sums.get(path)}  ${path}\n`).join('');
writeFileSync(root + 'SHA256SUMS', hashes);
console.log(`Verified ${models.length} models, ${entries.size} inference configurations, ${training.configurations.length} training setups, ${history.runs.length} training attempts and ${sums.size} public files`);
console.log(`Verified ${urls.size} canonical pages, ${entries.size + 1} Markdown recipes, ${demos.length} private inference pages and ${guides.length} Markdown guides`);
