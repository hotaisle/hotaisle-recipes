"""Offline timing, scheduler and archive-contract fixtures. No server or inference required."""

import io
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import recipe_benchmark as client

MODEL = 'served-model'
USAGE = {'choices': [], 'usage': {'prompt_tokens': 513, 'completion_tokens': 128}}


def chunk(ids, text=''):
    return {'model': MODEL, 'choices': [{'token_ids': ids, 'text': text}]}


def native(total, *ids, content=''):
    return {'stop': False, 'tokens_predicted': total, 'tokens': list(ids), 'content': content}


NATIVE_STOP = {**native(128), 'model': MODEL, 'stop': True, 'tokens_evaluated': 512,
               'stop_type': 'limit', 'truncated': False, 'timings': {'predicted_n': 128}}


def timed(events):
    return client.stream_timing(events, MODEL, 'vllm')


def row(index, requests, samples=()):
    return {'concurrency': len(requests), 'burst': index, 'requests': requests,
            'scheduler': {'samples': samples}}


class Streaming(unittest.TestCase):
    def test_sse_clock_boundaries(self):
        frames = [chunk([]), chunk([0]), chunk([7] * 127, 'private output'), USAGE, '[DONE]']
        raw = b': heartbeat\r\n\r\n' + b''.join(
            b'data: ' + (f.encode() if isinstance(f, str) else json.dumps(f).encode()) + b'\r\n\r\n'
            for f in frames
        )
        ticks = [(100 + ms) * 1_000_000 for ms in (1, 9, 263, 280, 300)]
        with patch.object(client.time, 'monotonic_ns', side_effect=ticks):
            result = timed(client.events(io.BytesIO(raw), 100_000_000))
        self.assertEqual(result['ttftMs'], 9)
        self.assertEqual(result['tpotMs'], 2)
        self.assertEqual(result['endToEndMs'], 300)
        self.assertEqual(result['interChunkMs'], [254])
        self.assertEqual(result['chunkTokens'], [1, 127])
        self.assertNotIn('private output', json.dumps(result))

    def test_native_llama_stops_on_usage(self):
        stream = [(i, native(i, i, content='x')) for i in range(1, 129)]
        stream.append((135, NATIVE_STOP))
        result = client.stream_timing(stream, MODEL, 'llama.cpp')
        self.assertEqual((result['ttftMs'], result['tpotMs'], result['endToEndMs']), (1, 1, 135))
        self.assertEqual(result['interChunkMs'], [1] * 127)
        stream[1:3] = [(3, native(3, 3, content='é'))]  # Only the final ID of the two-token character.
        grouped = client.stream_timing(stream, MODEL, 'llama.cpp')
        self.assertEqual(grouped['resolution'], 'grouped')
        self.assertEqual(grouped['chunkTokens'][:2], [1, 2])
        self.assertEqual(grouped['tpotMs'], 1)
        self.assertIsNone(client.summarize([row(1, [grouped])], None)['interTokenMs'])

    def test_native_limit_can_leave_an_incomplete_utf8_tail(self):
        for missing in (1, 2, 3):
            with self.subTest(missing=missing):
                stream = [(i, native(i, i)) for i in range(1, 129 - missing)]
                stream.append((900, NATIVE_STOP))
                result = client.stream_timing(stream, MODEL, 'llama.cpp')
                self.assertEqual((result['resolution'], result['undeliveredTokens']), ('partial', missing))
                self.assertEqual((result['outputTokens'], result['ttftMs'], result['endToEndMs']), (128, 1, 900))
                self.assertEqual(result['chunkTokens'], [1] * (128 - missing))
                self.assertEqual(result['interChunkMs'], [1] * (127 - missing))
                self.assertIsNone(result['tpotMs'])
                point = client.summarize([row(1, [result])], None)
                self.assertEqual(point['tokenResolvedRequests'], 0)
                self.assertIsNone(point['interTokenMs'])
                self.assertIsNone(point['tpotMs'])
                self.assertEqual(point['interChunkMs']['count'], 127 - missing)

    def test_native_stop_with_real_ids_is_an_arrival(self):
        stream = [(i, native(i, i)) for i in range(1, 128)]
        stream.append((255, {**NATIVE_STOP, 'tokens': [0]}))
        result = client.stream_timing(stream, MODEL, 'llama.cpp')
        self.assertEqual((result['resolution'], result['tpotMs']), ('token', 2))
        self.assertEqual(result['interChunkMs'][-1], 128)

    def test_invalid_native_streams_are_not_samples(self):
        prefix = native(127, *range(127))
        for name, stream in {
            'missing stop': [prefix],
            'wrong terminator': [prefix, None],
            'missing model': [{**prefix, 'model': MODEL}, {k: v for k, v in NATIVE_STOP.items() if k != 'model'}],
            'wrong model': [prefix, {**NATIVE_STOP, 'model': 'other'}],
            'wrong prompt': [prefix, {**NATIVE_STOP, 'tokens_evaluated': 511}],
            'short generation': [prefix, {**NATIVE_STOP, 'tokens_predicted': 127}],
            'long generation': [prefix, {**NATIVE_STOP, 'tokens_predicted': 129}],
            'decreasing': [prefix, native(126, 1), NATIVE_STOP],
            'missing frames': [native(1, 1), native(128, 2, content='x'), NATIVE_STOP],
            'too many missing bytes': [native(123, *range(123)), native(128, 1, content='𐍈'), NATIVE_STOP],
            'no UTF-8 buffering': [native(126, *range(126)), native(128, 1, content='ab'), NATIVE_STOP],
            'duplicate ID frame': [prefix, native(127, 1), NATIVE_STOP],
            'empty advancing frame': [prefix, native(128), NATIVE_STOP],
            'invalid token ID': [prefix, native(128, -1), NATIVE_STOP],
            'invalid tokens': [prefix, {**NATIVE_STOP, 'tokens': '1'}],
            'inconsistent IDs': [prefix, {**NATIVE_STOP, 'tokens': [1, 2]}],
            'no tail evidence': [prefix, {'stop': True, 'model': MODEL, 'tokens_predicted': 128, 'tokens_evaluated': 512}],
            'wrong stop type': [prefix, {**NATIVE_STOP, 'stop_type': 'eos'}],
            'context truncated': [prefix, {**NATIVE_STOP, 'truncated': True}],
            'truncated after full delivery': [native(128, *range(128)), {**NATIVE_STOP, 'truncated': True}],
            'truncated stop carrying ID': [prefix, {**NATIVE_STOP, 'tokens': [1], 'truncated': True}],
            'conflicting generation count': [prefix, {**NATIVE_STOP, 'timings': {'predicted_n': 127}}],
            'conflict after full delivery': [native(128, *range(128)), {**NATIVE_STOP, 'timings': {'predicted_n': 127}}],
            'conflict with final ID': [prefix, {**NATIVE_STOP, 'tokens': [1], 'timings': {'predicted_n': 127}}],
            'early stop after full delivery': [native(128, *range(128)), {**NATIVE_STOP, 'stop_type': 'eos'}],
            'missing generation evidence': [prefix, {**NATIVE_STOP, 'timings': None}],
            'text without IDs': [prefix, {**NATIVE_STOP, 'content': 'x'}],
            'missing four tokens': [native(124, *range(124)), NATIVE_STOP],
            'no output': [NATIVE_STOP],
        }.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                client.stream_timing(enumerate(stream), MODEL, 'llama.cpp')

    def test_bad_streams_are_not_samples(self):
        output = chunk([1] * 128)
        for name, events in {
            'no terminator': [output, USAGE],
            'no output': [chunk([]), USAGE, None],
            'no usage': [output, None],
            'wrong model': [{**output, 'model': 'other'}, USAGE, None],
            'error after output': [output, USAGE, {'error': 'failed'}, None],
            'failed choice': [output, {'choices': [{'finish_reason': 'error'}]}, USAGE, None],
            'missing token': [chunk([1] * 127), USAGE, None],
            'mixed accounting': [chunk([1]), chunk(None, 'x'), USAGE, None],
            'invalid token IDs': [chunk('x' * 128), USAGE, None],
            'short output': [output, {'usage': {'prompt_tokens': 512, 'completion_tokens': 127}}, None],
            'short prompt': [output, {'usage': {'prompt_tokens': 511, 'completion_tokens': 128}}, None],
        }.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                timed(enumerate(events))
        for payload in (b'null', b'{broken'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                list(client.events(io.BytesIO(b'data: ' + payload + b'\n\n'), 0))

    def test_invalid_ids_cannot_supply_token_timings(self):
        for engine in ('vllm', 'sglang'):
            for token in (None, -1, True, 1.5, '1'):
                stream = [chunk([token])] * 128 + [USAGE, None]
                with self.subTest(engine=engine, token=token), self.assertRaises(ValueError):
                    client.stream_timing(enumerate(stream), MODEL, engine)

    def test_grouped_and_text_events_do_not_create_token_intervals(self):
        grouped = timed([(10, chunk([1] * 128)), (11, USAGE), (12, None)])
        text = timed([(2, chunk(None, 'a')), (8, chunk(None, 'b')), (9, USAGE), (10, None)])
        point = client.summarize([row(1, [grouped, text])], None)
        self.assertIsNone(point['interTokenMs'])
        self.assertIsNone(point['tpotMs'])
        self.assertEqual(point['interChunkMs']['p50'], 6)
        self.assertEqual(point['firstTextMs']['p50'], 2)
        self.assertEqual(point['ttftMs']['p50'], 10)
        self.assertEqual(point['endToEndMs']['count'], 2)

    def test_nearest_rank_uses_pooled_requests_and_intervals_without_warmup(self):
        req = timed([(10 + i * 2, chunk([i])) for i in range(128)] + [(300, USAGE), (310, None)])
        rows = [row(0, [dict(req, endToEndMs=999)] * 64, [{'running': 64, 'queued': 0}])]
        for i in range(3):
            rows.append(row(i + 1, [dict(req, endToEndMs=n + i * 64) for n in range(1, 65)]))
        point = client.summarize(rows, None)
        self.assertEqual(point['endToEndMs'], {'count': 192, 'p50': 96, 'p95': 183, 'p99': 191})
        self.assertEqual(point['interTokenMs'], {'count': 192 * 127, 'p50': 2, 'p95': 2, 'p99': 2})
        self.assertEqual(point['scheduler']['status'], 'unavailable')
        self.assertIsNone(point['scheduler']['peakRunning'])


class Scheduler(unittest.TestCase):
    def test_only_one_matching_scheduler_is_counted(self):
        for engine, labels, running, queued in [
            ('vllm', '{model_name="served-model",engine="0"}', 64, 0),
            ('sglang', '{tp_rank="0",priority="",model_name="served-model"}', 8, 56),
            ('llama.cpp', '', 4, 12),
        ]:
            with self.subTest(engine=engine):
                active, waiting = client.GAUGES[engine]
                lines = [f'{active}{labels} {running}.0', f'{waiting}{labels} {queued} 123',
                         f'{active}_by_reason 3', f'{active}{{model_name="other"}} 99',
                         f'{waiting}{{tp_rank="1"}} 11', f'{waiting}{{priority="2"}} 3']
                self.assertEqual(client.scheduler_counts(lines, engine, MODEL), {'running': running, 'queued': queued})

    def test_verified_snapshot_gauges_do_not_change_the_requested_adapter(self):
        snapshot = '/models/hub/models--org--base/snapshots/' + 'a' * 40
        running, queued = client.GAUGES['vllm']
        lines = [f'{running}{{model_name="{snapshot}",engine="0"}} 3',
                 f'{queued}{{model_name="{snapshot}",engine="0"}} 5']
        with self.assertRaises(ValueError):
            client.scheduler_counts(lines, 'vllm', MODEL)
        for wrong in ([f'{running} 1', f'{queued} 0'],
                      [line.replace(snapshot, MODEL) for line in lines],
                      [line.replace(snapshot, snapshot[:-1] + 'b') for line in lines],
                      [lines[0], lines[1].replace(snapshot, MODEL)], lines * 2):
            with self.subTest(lines=wrong), self.assertRaises(ValueError):
                client.scheduler_counts(wrong, 'vllm', MODEL, scheduler_model=snapshot)

        def complete(endpoint, model, engine, streaming, prompt):
            self.assertEqual(model, MODEL)
            return timed([(1, chunk([1] * 128)), (20, USAGE), (21, None)]) if streaming else 512

        def scrape(endpoint, engine, model, start, stop, *, scheduler_model):
            gauges = lines + [line.replace(snapshot, MODEL) for line in lines]
            counts = client.scheduler_counts(gauges, engine, model, scheduler_model=scheduler_model)
            return {'samples': [counts], 'failedScrapes': 0}

        with TemporaryDirectory() as root, patch.object(client, 'complete', complete), \
                patch.object(client, 'sample_scheduler', scrape), patch.object(client, 'LOADS', (8,)), \
                patch.object(client, 'datetime') as clock:
            clock.now.side_effect = [datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc) for minute in (1, 2)]
            folder = Path(root) / 'trial'
            with self.assertRaises(ValueError):
                client.benchmark(8000, MODEL, folder, engine='vllm', bare_metal=True,
                                 scheduler_model=' ', no_energy_reason='Unsupported counter')
            client.benchmark(8000, MODEL, folder, engine='vllm', bare_metal=True,
                             scheduler_model=snapshot, no_energy_reason='Unsupported counter')
            latency = json.loads((folder / 'latency.json').read_text())
            rates = json.loads((folder / 'measure.json').read_text())
        self.assertEqual(rates['testedAt'], '2026-01-01T00:01:00Z')
        self.assertEqual(rates['noEnergyReason'], 'Unsupported counter')
        self.assertNotIn('energy', rates)
        self.assertEqual(latency['testedAt'], '2026-01-01T00:02:00Z')
        self.assertEqual((rates['model'], latency['model'], latency['schedulerModel']), (MODEL, MODEL, snapshot))
        stats = latency['points'][0]['scheduler']
        self.assertEqual((stats['peakRunning'], stats['peakQueued'], stats['scrapes']), (3, 5, 3))

    def test_invalid_or_ambiguous_metrics_are_not_zeros(self):
        running, queued = client.GAUGES['vllm']
        for lines in ([], [f'{running} 1'], [f'{running} NaN', f'{queued} 0'],
                      [f'{running} 8', f'{running} 8', f'{queued} 4'],
                      [f'{running}{{engine="1"}} 8', f'{queued}{{engine="2"}} 4']):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                client.scheduler_counts(lines, 'vllm', MODEL)

    def test_offered_load_demand_and_capacity_are_distinct(self):
        rows = [row(1, [None] * 64, [{'running': 8, 'queued': 56}]), row(2, [None] * 64)]
        stats = client.scheduler_summary(rows, 8)
        self.assertEqual(stats['status'], 'partial')
        self.assertEqual((stats['peakRunning'], stats['peakQueued']), (8, 56))
        self.assertEqual(stats['activeSharePct']['p50'], 12.5)
        self.assertEqual(stats['batchSlotUtilizationPct']['p50'], 100)
        for slots in (None, 4):
            self.assertIsNone(client.scheduler_summary(rows, slots)['batchSlotUtilizationPct'])

    def test_failed_request_stops_the_sampler(self):
        def fail(_):
            raise ValueError('incomplete')

        def sample(start, stop):
            stopped.append(stop.wait(1))

        stopped = []
        with ThreadPoolExecutor(2) as pool, self.assertRaisesRegex(ValueError, 'incomplete'):
            client.burst(pool, fail, [[1]], 1, sample)
        self.assertEqual(stopped, [True])


class Throughput(unittest.TestCase):
    def test_only_completed_responses_count_toward_throughput(self):
        choice = {'text': 'answer', 'finish_reason': 'length'}
        valid = {**USAGE, 'model': MODEL, 'choices': [choice]}
        invalid = [{'error': {'message': 'failed'}}, {'choices': []}, {'choices': None},
                   {'choices': [{**choice, 'finish_reason': 'error'}]}, {'choices': [{}]},
                   {'model': 'other'}, {'usage': None}]
        with patch.object(client, 'HTTPConnection') as connection:
            response = connection.return_value.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps(valid).encode()
            self.assertEqual(client.complete(8000, MODEL, 'vllm', False, [1] * 512), 513)
            for change in invalid:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    response.read.return_value = json.dumps({**valid, **change}).encode()
                    client.complete(8000, MODEL, 'vllm', False, [1] * 512)

    def test_original_accounting_and_medians(self):
        # Feed recorded durations to the offline accounting path, never send a request.
        ticks = [t * 1_000_000_000 for t in (0, 99, 100, 101, 102, 106, 107, 109)] * 3
        log = io.StringIO()
        with patch.object(client, 'complete', return_value=512), patch.object(client.time, 'monotonic_ns', side_effect=ticks):
            result = client.measure_pass(8000, MODEL, 'vllm', log, False)
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([(r['concurrency'], r['burst']) for r in records],
                         [(n, i) for n in (1, 16, 64) for i in range(4)])
        for r in records:
            self.assertEqual(r['output'], 128 * r['concurrency'])
            self.assertEqual(r['rate'], r['output'] / r['seconds'])
        for point in result['points']:
            n = point['concurrency']
            self.assertEqual(point['samples'], [128 * n, 32 * n, 64 * n])
            self.assertEqual(point['value'], 64 * n)
            self.assertEqual(point['medianBurst'], 3)


GPU = '0000:ab:00.0'
OTHER_GPU = '0000:cd:00.0'
MS = 1_000_000


def reading(ms, count, resolution=10):
    return {'atNs': ms * MS, 'readNs': 100, 'deviceNs': ms * MS,
            'count': 2**60 + count, 'microjoulesPerCount': resolution}


def trace():
    return [reading(ms, ms * 10000) for ms in (0, 25, 50, 75, 100)]


class Energy(unittest.TestCase):
    def test_preflight_requires_exact_devices_or_explanation(self):
        with TemporaryDirectory() as root, patch.object(client.ct, 'CDLL', side_effect=AssertionError), \
                patch.object(client, 'HTTPConnection', side_effect=AssertionError):
            invalid = ({}, {'no_energy_reason': '  '}, {'gpu_bdfs': [GPU], 'no_energy_reason': 'disabled'},
                       {'gpu_bdfs': []}, {'gpu_bdfs': [GPU, GPU.upper()]}, {'gpu_bdfs': ['0']},
                       {'gpu_bdfs': ['0000:ab:21.0']}, {'gpu_bdfs': ['0000:ab:01.8']},
                       {'gpu_bdfs': [f'0000:0{i}:00.0' for i in range(9)]})
            for index, args in enumerate(invalid):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    client.benchmark(8000, MODEL, Path(root) / str(index), engine='vllm', bare_metal=True, **args)
            for port in (0, 65536):
                with self.assertRaises(ValueError):
                    client.benchmark(port, MODEL, Path(root) / 'trial', engine='vllm', bare_metal=True,
                                     no_energy_reason='Unsupported counter')

    def test_missing_library_stops_before_issuing_requests(self):
        with TemporaryDirectory() as root, patch.object(client.ct, 'CDLL', side_effect=OSError('missing library')), \
                patch.object(client, 'HTTPConnection', side_effect=AssertionError):
            with self.assertRaisesRegex(OSError, 'missing library'):
                client.benchmark(8000, MODEL, Path(root) / 'trial', engine='vllm', bare_metal=True, gpu_bdfs=[GPU])

    def test_amd_smi_reads_only_selected_device_and_uses_returned_scale(self):
        def lookup(address, handle):
            self.assertEqual(address.value, 0x12abfb)
            handle._obj.value = 17
            return 0

        def verify(handle, address):
            self.assertEqual(handle.value, 17)
            address._obj.value = 0x12abfb
            return 0

        def energy(handle, counter, scale, timestamp):
            self.assertEqual(handle.value, 17)
            counter._obj.value = 2**60 + 7
            scale._obj.value = 15.25
            timestamp._obj.value = 901
            return 0

        with patch.object(client.ct, 'CDLL') as load, \
                patch.object(client.time, 'monotonic_ns', side_effect=[10, 20]):
            api = load.return_value
            api.amdsmi_init.return_value = api.amdsmi_shut_down.return_value = 0
            api.amdsmi_get_processor_handle_from_bdf.side_effect = lookup
            api.amdsmi_get_gpu_device_bdf.side_effect = verify
            api.amdsmi_get_energy_count.side_effect = energy
            with client.gpu_counters(['0012:AB:1f.3']) as counters:
                self.assertEqual(counters['0012:ab:1f.3'](),
                                 {'atNs': 15, 'readNs': 10, 'deviceNs': 901, 'count': 2**60 + 7,
                                  'microjoulesPerCount': 15.25})
            api.amdsmi_get_energy_count.assert_called_once()
            api.amdsmi_shut_down.assert_called_once()

    def test_interpolates_each_device_before_summing_and_uses_unrounded_rate(self):
        samples = {GPU: trace(), OTHER_GPU: [reading(ms, ms * 10000, 20) for ms in (0, 35, 65, 100)]}
        energy = client.burst_energy(samples, [GPU, OTHER_GPU], MS, 99 * MS)
        self.assertEqual(energy, {'joules': {GPU: 9.8, OTHER_GPU: 19.6}, 'maxGapNs': 35 * MS, 'maxOffsetNs': MS})
        rows = [{'burst': 0}]
        for i, (seconds, joules) in enumerate([(0.1, 20), (0.098, 29.4), (0.09, 21)], 1):
            rows.append({'concurrency': 1, 'burst': i, 'seconds': seconds, 'output': 128, 'rate': 128 / seconds,
                         'energy': energy if i == 2 else {'joules': {GPU: joules}}})
        point = client.throughput_point(rows)
        self.assertEqual(point['medianBurst'], 2)
        self.assertEqual(point['value'], 1306.12)
        self.assertAlmostEqual(point['energy']['watts'], 300)
        self.assertAlmostEqual(point['energy']['joulesPerToken'], 29.4 / 128)
        # Exact ties keep the second measured burst, not the first matching rate.
        for row in rows[1:]:
            row.update(rate=1280, seconds=0.1)
        self.assertEqual(client.throughput_point(rows)['medianBurst'], 2)

    def test_rejects_missing_reset_stalled_or_unbounded_evidence(self):
        for label, series in {
            'missing device': None,
            'empty': [],
            'no start': trace()[1:],
            'no end': trace()[:-1],
            'gap': [trace()[0], *trace()[2:]],
            'no delta': [reading(t, 7) for t in range(0, 101, 25)],
            'reset and recover': [*trace()[:2], reading(50, 1), *trace()[3:]],
            'reset timestamp': [*trace()[:2], dict(trace()[2], deviceNs=5), *trace()[3:]],
            'stalled timestamp': [dict(row, deviceNs=0) for row in trace()],
            'duplicate time': [*trace()[:2], *trace()[1:]],
            'resolution changed': [*trace()[:-1], reading(100, 1000000, 9)],
            'missing resolution': [dict(row, microjoulesPerCount=0) for row in trace()],
            'nan resolution': [dict(row, microjoulesPerCount=float('nan')) for row in trace()],
            'impossible watts': [dict(row, microjoulesPerCount=150) for row in trace()],
            'slow read': [dict(row, readNs=41 * MS) for row in trace()],
        }.items():
            samples = {GPU: trace()}
            if series is not None:
                samples[OTHER_GPU] = series
            with self.subTest(label=label), self.assertRaises(ValueError):
                client.burst_energy(samples, [GPU, OTHER_GPU], MS, 99 * MS)
        with self.assertRaisesRegex(ValueError, 'boundary'):
            client.burst_energy({GPU: trace()}, [GPU], 3 * MS, 99 * MS)

    def test_partial_run_keeps_valid_throughput_and_matching_energy_if_streaming_fails(self):
        ticks = []
        samples = []
        count = 0
        for i, (duration, watts) in enumerate([(20, 120), (30, 100), (10, 200), (20, 300)]):
            start = 100 * i
            ticks.extend([start * MS, (start + duration) * MS])
            samples.append(reading(start, count))
            count += duration * watts * 100
            samples.append(reading(start + duration, count))

        def respond(port, model, engine, streaming, prompt):
            if streaming:
                raise ValueError('streaming unsupported')
            return 512

        counters = {GPU: iter(samples).__next__}
        with TemporaryDirectory() as root, patch.object(client, 'LOADS', (1,)), \
                patch.object(client, 'gpu_counters', return_value=client.nullcontext(counters)), \
                patch.object(client, 'ENERGY_POLL_SECONDS', 60), patch.object(client, 'complete', respond), \
                patch.object(client, 'sample_scheduler', return_value={'samples': []}), \
                patch.object(client.time, 'monotonic_ns', side_effect=[*ticks, 400 * MS]):
            folder = Path(root) / 'trial'
            with self.assertRaisesRegex(ValueError, 'streaming unsupported'):
                client.benchmark(8000, MODEL, folder, engine='vllm', bare_metal=True, gpu_bdfs=[GPU])
            summary = json.loads((folder / 'measure.json').read_text())
            self.assertFalse((folder / 'latency.json').exists())
        self.assertEqual(summary['benchmark']['outputTokensPerSecond'], {'1': 6400})
        self.assertEqual(summary['points'][0]['medianBurst'], 3)
        self.assertEqual(summary['energy'], {'1': {'watts': 300, 'joulesPerToken': 6 / 128}})
        self.assertEqual(summary['points'][0]['energyBursts'][2]['joules'], {GPU: 6})

    def test_raw_windows_and_samples_survive_invalid_energy(self):
        samples = iter([reading(0, 1000), reading(10, 5)])
        log = io.StringIO()
        with patch.object(client, 'complete', return_value=513), \
                patch.object(client.time, 'monotonic_ns', side_effect=[0, 10 * MS]), \
                patch.object(client, 'ENERGY_POLL_SECONDS', 60):
            with self.assertRaisesRegex(ValueError, 'reset'):
                client.measure_pass(8000, MODEL, 'vllm', log, False, counters={GPU: lambda: next(samples)})
        raw = json.loads(log.getvalue())
        self.assertEqual((raw['startNs'], raw['endNs'], raw['input'], raw['output']), (0, 10 * MS, 513, 128))
        self.assertEqual(raw['energySamples'][GPU], [reading(0, 1000), reading(10, 5)])


if __name__ == '__main__':
    unittest.main()
