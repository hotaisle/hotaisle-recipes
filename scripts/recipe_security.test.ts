import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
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
	const pin = sha256(guarded.script);
	assert.ok(guarded.recipe.commands.every((command) => command.includes(pin)));
	assert.ok(guarded.script.includes('GPU retest pending'));
	assert.ok(guarded.recipe.note?.includes('has not been retested on MI300X'));
	assert.equal(guarded.recipe.testedAt, measured.recipe.testedAt);
	assert.deepEqual(guarded.recipe.benchmark, measured.recipe.benchmark);
	assert.equal(
		sha256(measured.script),
		'0973c1f2e7d930cf5f119649ff564838316e414b498617c1c652790d37259439'
	);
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
