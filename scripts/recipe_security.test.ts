import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { configurations } from '@/catalog.ts';
import { manifest } from '@/manifest.ts';
import { withRecipeSecurity } from './recipe_security.ts';

const publication = JSON.parse(
	readFileSync(new URL('../src/data/recipes/public-history.json', import.meta.url), 'utf8')
);
const id = 'vllm-inclusionai-ling-3.2-air-default';
const [, measured] = publication.experimentalRecipes.find(([key]: [string]) => key === id);
const sha256 = (text: string) => createHash('sha256').update(text).digest('hex');

test('publishes the bounded rotary asset and pins the resulting launcher', () => {
	const guarded = withRecipeSecurity(id, measured);
	const asset = readFileSync(
		new URL('../public/assets/recipes/experiments/model/bailing_mrope.py', import.meta.url),
		'utf8'
	);
	assert.equal(guarded.script.split(sha256(asset)).length, 3);
	assert.ok(
		guarded.script.includes(
			'https://recipes.hotaisle.app/assets/recipes/experiments/model/bailing_mrope.py'
		)
	);
	assert.ok(!guarded.script.includes('hotaisle.xyz/assets/will-it-fit/'));
	const pin = sha256(guarded.script);
	assert.ok(guarded.recipe.commands.every((command) => command.includes(pin)));
	assert.ok(guarded.script.includes('GPU retest pending'));
	assert.ok(guarded.recipe.note?.includes('has not been retested on MI300X'));
	assert.equal(
		sha256(measured.script),
		'0973c1f2e7d930cf5f119649ff564838316e414b498617c1c652790d37259439'
	);
});

test('the guarded launcher does not inherit the earlier GPU measurement', async () => {
	const config = configurations.find((entry) => entry.id === id);
	assert.ok(config);
	assert.equal(config.status, 'Untested');
	assert.equal(config.choice.testedAt, undefined);
	const record = JSON.parse((await manifest(config)).body);
	assert.equal(record.status, 'Untested');
	assert.equal(record.recipe.testedAt, undefined);
	assert.equal(record.recipe.testedVersion, undefined);
	assert.equal(record.recipe.benchmark, undefined);
	const run = config.history?.events.find(
		(event) => event.measuredAt === measured.recipe.testedAt
	);
	assert.equal(run?.status, 'previous');
	assert.ok(run?.throughput?.length);
});

test('requires another review when the imported launcher changes', () => {
	assert.throws(() => withRecipeSecurity(id, { ...measured, script: `${measured.script}\n` }));
	assert.throws(() =>
		withRecipeSecurity(id, {
			...measured,
			recipe: { ...measured.recipe, commands: ['bash launch.sh'] },
		})
	);
});

test('leaves unrelated launchers intact', () => {
	assert.equal(withRecipeSecurity('another-model', measured), measured);
});
