import { describe, expect, test } from 'bun:test';
import { configurations } from '@/catalog.ts';
import { runSnapshot } from '@/lib/run-settings.ts';
import { settingGroups, settingHelp } from '@/lib/setting-help.ts';
import { settingId } from '@/scripts/command-parameters.ts';

describe('recipe setting links', () => {
	test('the same label explains the actual limit for each engine', () => {
		for (const [engine, flag] of [
			['vLLM', '--max-model-len'],
			['SGLang', '--context-length'],
			['llama.cpp', '--ctx-size'],
		]) {
			const help = settingHelp(engine, 'Context limit');
			expect(help?.title).toContain(flag);
			expect(help?.href).toBe(settingHelp(engine, flag)?.href);
		}
		expect(settingHelp('llama.cpp', '--context-length')).toBeUndefined();
	});

	test('measured labels and switches resolve to a single guide entry, including older runs', () => {
		const targets = new Set<string>();
		for (const { name, settings } of settingGroups) {
			for (const setting of settings) {
				const href = `/docs/settings#${settingId(name, setting.name)}`;
				expect(targets.has(href), `Ambiguous ${href}`).toBe(false);
				targets.add(href);
			}
		}
		const missing = new Set<string>();
		for (const { history } of configurations) {
			if (!history) {
				continue;
			}
			for (const event of history.events) {
				const { options } = runSnapshot(history, event);
				for (const [label, value] of options) {
					const labels = label === 'Flags' ? [label, ...value.split(' ')] : [label];
					for (const key of labels) {
						const help = settingHelp(event.engine, key);
						if (!(help && targets.has(help.href))) {
							missing.add(`${event.engine}: ${key}`);
						}
					}
				}
			}
		}
		expect(Array.from(missing)).toEqual([]);
	});
});
