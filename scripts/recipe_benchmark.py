"""Single-server recipe sweep client. Copy this file alone to the benchmark host (Python 3.10+)."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPConnection, HTTPException
from itertools import pairwise
from pathlib import Path
from threading import Event

LOADS = (1, 16, 64)
INPUT = 512
OUTPUT = 128
MEASURED = 3
POLL_SECONDS = 0.1
ENERGY_POLL_SECONDS = 0.005
MAX_GAP_NS = 40_000_000
MAX_GPU_WATTS = 1500
BDF = re.compile(r'([0-9a-f]{4}):([0-9a-f]{2}):([01][0-9a-f])\.([0-7])')
GAUGES = {
    'vllm': ('vllm:num_requests_running', 'vllm:num_requests_waiting'),
    'sglang': ('sglang:num_running_reqs', 'sglang:num_queue_reqs'),
    'llama.cpp': ('llamacpp:requests_processing', 'llamacpp:requests_deferred'),
}
SAMPLE = re.compile(r'([^\s{]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\d+)?')
LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def validate_usage(usage):
    if not usage or usage.get('prompt_tokens') not in (INPUT, INPUT + 1) or usage.get('completion_tokens') != OUTPUT:
        raise ValueError('Missing or incorrect completion token counts')
    return usage['prompt_tokens']


def events(response, start):
    # HTTPResponse reads lines as they arrive, not in fixed-size blocks that can delay TTFT.
    data = []
    for line in response:
        if line.startswith(b'data:'):
            data.append(line[5:].strip())
        elif line in (b'\n', b'\r\n') and data:
            elapsed = (time.monotonic_ns() - start) / 1_000_000
            payload = b'\n'.join(data)
            data.clear()
            if payload == b'[DONE]':
                yield elapsed, None
                return
            event = json.loads(payload)
            if not isinstance(event, dict):
                raise ValueError('Expected a completion event')
            yield elapsed, event


def validate_token_ids(ids):
    if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError('Invalid token IDs')


def _llama_chunk(event, previous):
    total = event.get('tokens_predicted')
    stop = event.get('stop')
    if type(stop) is not bool or type(total) is not int or not previous <= total <= OUTPUT:
        raise ValueError('Invalid llama.cpp stream counter or stop flag')
    if stop:
        if event.get('truncated') is not False or event.get('stop_type') != 'limit':
            raise ValueError('Truncated or incomplete llama.cpp generation')
        timings = event.get('timings')
        predicted = timings.get('predicted_n') if isinstance(timings, dict) else None
        if type(predicted) is not int or predicted != total:
            raise ValueError('Missing or inconsistent llama.cpp generation count')
    delta = total - previous
    ids = event.get('tokens', ())
    if 'tokens' in event:
        validate_token_ids(ids)
    if ids:
        if len(ids) == delta:
            return delta
        # llama.cpp process_token withholds incomplete UTF-8. The next partial
        # contains the joined text but only its last ID, not one ID per token.
        content = event.get('content')
        if (not stop and len(ids) == 1 and 2 <= delta <= 4 and isinstance(content, str)
                and any(len(char.encode('utf-8')) >= delta for char in content)):
            return delta
        raise ValueError('Streamed llama.cpp IDs do not match token count')

    if not delta and not event.get('content'):
        return 0
    # At the prediction limit a final UTF-8 prefix (at most three bytes)
    # can remain unsent. send_final_response clears both payloads in stream
    # mode. Its generation count is evidence of work, NOT a token arrival.
    if stop and 1 <= delta <= 3 and 'tokens' in event and event.get('content') == '':
        return 0
    raise ValueError(f'Unaccounted llama.cpp output: {previous} delivered, {total} predicted')


def stream_timing(stream, model, engine):
    arrivals = []
    sizes = []
    usage = None
    seen_model = False
    delivered = 0
    undelivered = 0
    for ms, event in stream:
        if event is None:
            if engine == 'llama.cpp':
                raise ValueError('Missing llama.cpp stop event')
            break
        if 'error' in event or event.get('model', model) != model:
            raise ValueError('Completion failed or returned a different model')
        if engine == 'llama.cpp':
            size = _llama_chunk(event, delivered)
            if size:
                arrivals.append(ms)
                sizes.append(size)
                delivered += size
            if event['stop']:
                seen_model = 'model' in event
                usage = {'prompt_tokens': event.get('tokens_evaluated'), 'completion_tokens': event['tokens_predicted']}
                undelivered = event['tokens_predicted'] - delivered
                break
            continue

        seen_model |= 'model' in event
        usage = event.get('usage') or usage
        if not event.get('choices'):
            continue
        (choice,) = event['choices']
        if choice.get('finish_reason') not in (None, 'length'):
            raise ValueError('Incomplete streamed generation')
        ids = choice.get('token_ids')
        if ids is not None:
            validate_token_ids(ids)
        if not ids and (ids is not None or not choice.get('text')):
            continue
        arrivals.append(ms)
        sizes.append(len(ids) if ids else None)
    else:
        raise ValueError('Truncated completion stream')

    prompt = validate_usage(usage)
    if not seen_model or not arrivals:
        raise ValueError('Missing model or streamed output')
    result = {
        'promptTokens': prompt, 'outputTokens': OUTPUT, 'endToEndMs': ms,
        'chunkTokens': sizes, 'interChunkMs': [b - a for a, b in pairwise(arrivals)],
    }
    if not any(sizes):
        return {**result, 'resolution': 'text', 'firstTextMs': arrivals[0]}
    if None in sizes or sum(sizes) + undelivered != OUTPUT:
        raise ValueError('Streamed output does not match final usage')
    if undelivered:
        # The first delivery and real chunk gaps are observable, but not the
        # last output time or a complete series of token intervals.
        return {**result, 'resolution': 'partial', 'undeliveredTokens': undelivered,
                'ttftMs': arrivals[0], 'tpotMs': None}
    # Stop the decode clock at the last output, not at the usage frame or [DONE].
    return {
        **result, 'resolution': 'token' if len(sizes) == OUTPUT else 'grouped',
        'ttftMs': arrivals[0],
        'tpotMs': (arrivals[-1] - arrivals[0]) / (OUTPUT - 1) if len(arrivals) > 1 else None,
    }


def complete(port, model, engine, streaming, prompt):
    body = dict(model=model, prompt=prompt, temperature=0, max_tokens=OUTPUT, ignore_eos=True)
    path = '/v1/completions'
    if streaming:
        body['stream'] = True
        if engine == 'llama.cpp':
            path = '/completion'
            body['n_predict'] = body.pop('max_tokens')
            body['return_tokens'] = True
        else:
            body.update(return_token_ids=True, stream_options={'include_usage': True})
    payload = json.dumps(body)
    with closing(HTTPConnection('127.0.0.1', port, timeout=900)) as client:
        start = time.monotonic_ns()
        client.request('POST', path, payload, {'Content-Type': 'application/json'})
        with client.getresponse() as response:
            if response.status != 200:
                raise ValueError(f'{path} returned HTTP {response.status}')
            if streaming:
                return stream_timing(events(response, start), model, engine)
            result = json.load(response)
            if not isinstance(result, dict) or 'error' in result or result.get('model') != model:
                raise ValueError('Completion failed or returned a different model')
            choices = result.get('choices')
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError('Expected one completion')
            choice = choices[0]
            if (not isinstance(choice, dict) or not isinstance(choice.get('text'), str)
                    or choice.get('finish_reason') != 'length'):
                raise ValueError('Incomplete generation')
            return validate_usage(result.get('usage'))


def scheduler_counts(lines, engine, model, *, scheduler_model=None):
    # A TP replica or a priority breakdown is not an additional batch. Only accept
    # an unambiguous pair of aggregate gauges for the same scheduler.
    running, queued = GAUGES[engine]
    values = {}
    for line in lines:
        if not line.startswith((running, queued)):
            continue
        match = SAMPLE.fullmatch(line.strip())
        if not match:
            continue
        name, series, raw = match.groups()
        if name not in (running, queued):
            continue
        labels = dict(LABEL.findall(series or ''))
        # An offline vLLM engine can label its gauges with the base snapshot
        # path, even when requests use a LoRA alias. Never guess from a suffix.
        if scheduler_model is not None:
            if labels.get('model_name') != scheduler_model:
                continue
        elif labels.get('model_name', model) != model:
            continue
        if labels.get('priority'):
            continue
        if any(labels.get(rank, '0') != '0' for rank in ('tp_rank', 'pp_rank', 'moe_ep_rank')):
            continue
        value = float(raw)
        if name in values or not value.is_integer() or value < 0:
            raise ValueError('Ambiguous scheduler gauges')
        values[name] = (labels, int(value))
    if len(values) != 2 or values[running][0] != values[queued][0]:
        raise ValueError('Missing or mismatched scheduler gauges')
    return {'running': values[running][1], 'queued': values[queued][1]}


def sample_scheduler(port, engine, model, start, stop, *, scheduler_model=None):
    samples = []
    failures = 0
    while not stop.wait(POLL_SECONDS):
        try:
            with closing(HTTPConnection('127.0.0.1', port, timeout=2)) as client:
                client.request('GET', '/metrics')
                with client.getresponse() as response:
                    if response.status != 200:
                        return {'samples': samples, 'unavailable': f'HTTP {response.status}'}
                    counts = scheduler_counts((line.decode() for line in response), engine, model,
                                              scheduler_model=scheduler_model)
            at = time.monotonic_ns()
            if not stop.is_set():
                samples.append({'atMs': (at - start) / 1_000_000, **counts})
        except (HTTPException, OSError, ValueError):
            failures += 1
    return {'samples': samples, 'failedScrapes': failures}


def distribution(values):
    ordered = sorted(values)
    count = len(ordered)
    if not count:
        return None
    # Nearest rank: never extrapolate beyond observations, even with three requests.
    return {'count': count, **{f'p{p}': ordered[math.ceil(count * p / 100) - 1] for p in (50, 95, 99)}}


def scheduler_summary(measured, slots):
    monitors = [row['scheduler'] for row in measured]
    samples = [s for monitor in monitors for s in monitor['samples']]
    busy = [s for s in samples if s['running'] or s['queued']]
    active = [s['running'] for s in busy]
    status = 'sampled'
    if not samples:
        status = 'unavailable'
    elif not any(active):
        status = 'no active requests observed'
    elif any(m.get('failedScrapes') or m.get('unavailable') or
             not any(s['running'] for s in m['samples']) for m in monitors):
        status = 'partial'

    # Only a verified runtime slot count is a capacity denominator. The offered
    # load and the scheduler's observed demand are not capacity estimates.
    utilization = None
    if slots and active and max(active) <= slots:
        utilization = distribution(100 * n / slots for n in active)
    return {
        'status': status, 'scrapes': len(samples), 'schedulerSlots': slots,
        'running': distribution(active), 'peakRunning': max(active, default=None),
        'queued': distribution(s['queued'] for s in busy),
        'peakQueued': max((s['queued'] for s in busy), default=None),
        'activeSharePct': distribution(100 * s['running'] / (s['running'] + s['queued']) for s in busy),
        'batchSlotUtilizationPct': utilization,
    }


def summarize(rows, slots):
    measured = [row for row in rows if row['burst'] > 0]
    requests = [request for row in measured for request in row['requests']]
    # Speculative decoding can deliver multiple tokens at once. Do not invent
    # zero-length token intervals or call a gap between chunks a token gap.
    resolved = [r for r in requests if r['resolution'] == 'token']
    timed = [r for r in requests if r['resolution'] != 'text']
    return {
        'concurrency': rows[0]['concurrency'],
        'ttftMs': distribution(r['ttftMs'] for r in timed),
        'firstTextMs': distribution(r['firstTextMs'] for r in requests if r['resolution'] == 'text'),
        'endToEndMs': distribution(r['endToEndMs'] for r in requests),
        'tpotMs': distribution(r['tpotMs'] for r in timed if r['tpotMs'] is not None),
        'interTokenMs': distribution(gap for r in resolved for gap in r['interChunkMs']),
        'interChunkMs': distribution(gap for r in requests for gap in r['interChunkMs']),
        'tokenResolvedRequests': len(resolved),
        'scheduler': scheduler_summary(measured, slots),
    }


def _smi_call(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f'{function.__name__} returned AMD SMI status {status}')


def _read_counter(get_count, handle):
    count, resolution, device_ns = ct.c_uint64(), ct.c_float(), ct.c_uint64()
    before = time.monotonic_ns()
    _smi_call(get_count, handle, ct.byref(count), ct.byref(resolution), ct.byref(device_ns))
    after = time.monotonic_ns()
    if not math.isfinite(resolution.value) or resolution.value <= 0:
        raise ValueError('AMD SMI did not report a positive resolution in microjoules/count')
    return {'atNs': (before + after) // 2, 'readNs': after - before, 'deviceNs': device_ns.value,
            'count': count.value, 'microjoulesPerCount': resolution.value}


@contextmanager
def gpu_counters(bdfs):
    # Use the public libamd_smi C ABI directly. Device ordinals can change under
    # HIP_VISIBLE_DEVICES; select only the PCI addresses verified by the operator.
    addresses = {bdf.lower(): BDF.fullmatch(bdf.lower()) for bdf in bdfs}
    if not 1 <= len(bdfs) <= 8 or len(addresses) != len(bdfs) or not all(addresses.values()):
        raise ValueError('Specify 1–8 distinct assigned GPU PCI addresses (dddd:bb:dd.f)')
    smi = ct.CDLL('libamd_smi.so')
    _smi_call(smi.amdsmi_init, ct.c_uint64(1 << 1))  # AMDSMI_INIT_AMD_GPUS
    try:
        counters = {}
        for bdf, match in addresses.items():
            domain, bus, device, function = (int(field, 16) for field in match.groups())
            # amdsmi_bdf_t.as_uint on the Linux MI300X host.
            address = ct.c_uint64(domain << 16 | bus << 8 | device << 3 | function)
            handle = ct.c_void_p()
            _smi_call(smi.amdsmi_get_processor_handle_from_bdf, address, ct.byref(handle))
            if not handle.value:
                raise ValueError(f'AMD SMI did not find GPU {bdf}')
            actual = ct.c_uint64()
            _smi_call(smi.amdsmi_get_gpu_device_bdf, handle, ct.byref(actual))
            if actual.value != address.value:
                raise ValueError(f'AMD SMI did not resolve GPU {bdf} unambiguously')
            counters[bdf] = partial(_read_counter, smi.amdsmi_get_energy_count, handle)
        yield counters
    finally:
        _smi_call(smi.amdsmi_shut_down)


def sample_energy(counters, samples, stop):
    # Take a final complete sweep *after* observing stop, even if the previous
    # sweep straddled the end of the requests.
    while True:
        finished = stop.wait(ENERGY_POLL_SECONDS)
        for gpu, read in counters.items():
            samples[gpu].append(read())
        if finished:
            return


def _count_at(samples, boundary):
    # Difference before converting to float: cumulative counters can exceed 2**53.
    baseline = samples[0]['count']
    for left, right in pairwise(samples):
        if left['atNs'] <= boundary <= right['atNs']:
            before, after = boundary - left['atNs'], right['atNs'] - boundary
            delta = (right['count'] - left['count']) * before / (before + after)
            return left['count'] - baseline + delta, min(before, after)
    raise ValueError('Energy samples do not bracket the burst')


def burst_energy(samples, gpus, start, end):
    if not gpus or len(samples) != len(gpus) or end <= start:
        raise ValueError('Missing assigned GPU or invalid burst window')
    joules = {}
    max_gap = max_offset = 0
    seconds = (end - start) / 1_000_000_000
    for gpu in gpus:
        series = samples.get(gpu)
        if not series or len(series) < 2:
            raise ValueError(f'Missing energy samples for {gpu}')
        resolution = series[0]['microjoulesPerCount']
        if not math.isfinite(resolution) or resolution <= 0 or series[-1]['deviceNs'] <= series[0]['deviceNs']:
            raise ValueError(f'Invalid energy resolution or stalled device time for {gpu}')
        previous = None
        last_change = series[0]['atNs']
        for sample in series:
            if (sample['microjoulesPerCount'] != resolution or sample['readNs'] > MAX_GAP_NS
                    or sample['count'] == 2**64 - 1 or sample['deviceNs'] == 2**64 - 1):
                raise ValueError(f'Invalid energy reading or resolution for {gpu}')
            if previous is not None:
                gap = sample['atNs'] - previous['atNs']
                max_gap = max(max_gap, gap)
                if (not 0 < gap <= MAX_GAP_NS or sample['atNs'] - last_change > MAX_GAP_NS
                        or sample['count'] < previous['count'] or sample['deviceNs'] < previous['deviceNs']):
                    raise ValueError(f'Energy counter reset, stalled or sampled too slowly for {gpu}')
                if sample['count'] > previous['count']:
                    last_change = sample['atNs']
            previous = sample
        first, first_offset = _count_at(series, start)
        last, last_offset = _count_at(series, end)
        max_offset = max(max_offset, first_offset, last_offset)
        if max_offset * 50 > end - start:
            raise ValueError(f'Energy samples too far from a burst boundary for {gpu}')
        joules[gpu] = (last - first) * resolution / 1_000_000
        if not 0 < joules[gpu] < MAX_GPU_WATTS * seconds:
            raise ValueError(f'Implausible energy for {gpu}')
    if sum(joules.values()) < 0.5 * seconds:
        raise ValueError('Implausible aggregate GPU power')
    return {'joules': joules, 'maxGapNs': max_gap, 'maxOffsetNs': max_offset}


def burst(pool, call, prompts, index, sampler, counters=None):
    row = {'concurrency': len(prompts), 'burst': index}
    stop = Event()
    if counters:
        samples = {gpu: [read()] for gpu, read in counters.items()}
        row['energySamples'] = samples
        monitor = pool.submit(sample_energy, counters, samples, stop)
    start = time.monotonic_ns()
    if sampler:
        monitor = pool.submit(sampler, start, stop)
    try:
        requests = list(pool.map(call, prompts))
        end = time.monotonic_ns()
    finally:
        stop.set()
    seconds = (end - start) / 1_000_000_000
    row.update(startNs=start, endNs=end, seconds=seconds)
    if sampler:
        return {**row, 'requests': requests, 'scheduler': monitor.result()}
    if counters:
        monitor.result()
    # validate_usage has checked every completion before it contributes to output.
    total = len(requests) * OUTPUT
    return {**row, 'input': sum(requests), 'promptLengths': sorted(set(requests)),
            'output': total, 'rate': total / seconds}


def throughput_point(rows):
    measured = rows[1:]
    # Stable ordering keeps the burst identity even on exact ties.
    middle = sorted(measured, key=lambda row: row['rate'])[len(measured) // 2]
    point = {'name': 'outputThroughput', 'unit': 'tokens/s', 'concurrency': middle['concurrency'],
             'statistic': 'median', 'samples': [row['rate'] for row in measured],
             'medianBurst': middle['burst'], 'value': round(middle['rate'], 2)}
    if 'energy' in middle:
        point['energyBursts'] = [{'burst': row['burst'], **row['energy']} for row in measured]
        total = sum(middle['energy']['joules'].values())
        point['energy'] = {'watts': total / middle['seconds'], 'joulesPerToken': total / middle['output']}
    return point


def measure_pass(port, model, engine, log, streaming, slots=None, *, scheduler_model=None, counters=None):
    # Keep the archived random-512-in-128-out-v1 prompt sequence intact. The
    # second pass must not replay prompts already in the server's prefix cache.
    seed = 48 if streaming else 47
    rng = random.Random(seed)
    digest = hashlib.sha256()
    points = []

    def call(prompt):
        return complete(port, model, engine, streaming, prompt)

    def sample(start, stop):
        return sample_scheduler(port, engine, model, start, stop, scheduler_model=scheduler_model)

    for n in LOADS:
        rows = []
        with ThreadPoolExecutor(n + int(streaming or bool(counters))) as pool:
            for i in range(MEASURED + 1):
                prompts = [[rng.randrange(1000, 30000) for _ in range(INPUT)] for _ in range(n)]
                digest.update(json.dumps(prompts, separators=(',', ':')).encode() + b'\n')
                row = burst(pool, call, prompts, i, sample if streaming else None, counters)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if counters:
                    row['energy'] = burst_energy(row.pop('energySamples'), counters, row['startNs'], row['endNs'])
                rows.append(row)
        if streaming:
            point = summarize(rows, slots)
            status = point['scheduler']['status']
            if status != 'sampled':
                print(f'Scheduler at concurrency {n}: {status}; check /metrics', file=sys.stderr)
        else:
            point = throughput_point(rows)
        points.append(point)
    return {'seed': seed, 'inputSha256': digest.hexdigest(), 'points': points}


def benchmark(port: int, model: str, folder: Path, *, engine: str, bare_metal: bool,
              gpu_bdfs: list[str] | None = None, no_energy_reason: str | None = None,
              scheduler_slots: int | None = None, scheduler_model: str | None = None):
    """Run against one already-verified loopback server. Never launch, stop or reconfigure it."""
    if not 1 <= port <= 65535:
        raise ValueError('Expected a loopback port between 1 and 65535')
    if engine not in GAUGES or not model.strip() or (scheduler_slots is not None and scheduler_slots < 1):
        raise ValueError('Expected a supported engine, served model and positive scheduler capacity')
    if scheduler_model is not None and not scheduler_model.strip():
        raise ValueError('Expected a nonempty scheduler model label')
    if (gpu_bdfs is None) == (no_energy_reason is None) or (no_energy_reason is not None and not no_energy_reason.strip()):
        raise ValueError('Specify the assigned GPUs or an explicit reason for missing energy evidence')
    folder.mkdir(mode=0o700, parents=True)
    with gpu_counters(gpu_bdfs) if gpu_bdfs is not None else nullcontext() as counters:
        with (folder / 'rates.jsonl').open('x') as log:
            throughput = measure_pass(port, model, engine, log, False, counters=counters)
    rates = {str(p['concurrency']): p['value'] for p in throughput['points']}
    result = {'bareMetal': bare_metal, 'outputTokensPerSecond': rates}
    if no_energy_reason is not None:
        throughput['noEnergyReason'] = no_energy_reason
    else:
        throughput['energyPollMs'] = ENERGY_POLL_SECONDS * 1000
        throughput['energy'] = {str(p['concurrency']): p.pop('energy') for p in throughput['points']}
    # Persist completed throughput independently, even if streaming later fails.
    with (folder / 'measure.json').open('x') as out:
        json.dump({'testedAt': datetime.now(timezone.utc).strftime('%FT%TZ'), 'benchmark': result,
                   'workload': 'random-512-in-128-out-v1', 'model': model, 'engine': engine,
                   'inputTokens': INPUT, 'outputTokens': OUTPUT, 'warmupBatches': 1,
                   'measuredBatches': MEASURED, 'includesPrefill': True, **throughput},
                  out, indent=2, allow_nan=False)
    with (folder / 'latency.jsonl').open('x') as log:
        latency = measure_pass(port, model, engine, log, True, scheduler_slots, scheduler_model=scheduler_model)
    if scheduler_model is not None:
        latency['schedulerModel'] = scheduler_model
    with (folder / 'latency.json').open('x') as out:
        json.dump({'testedAt': datetime.now(timezone.utc).strftime('%FT%TZ'),
                   'workload': 'streaming-512-in-128-out-v1', 'model': model, 'engine': engine,
                   'inputTokens': INPUT, 'outputTokens': OUTPUT, 'warmupBatches': 1,
                   'measuredBatches': MEASURED, 'percentiles': 'nearest-rank',
                   'schedulerPollMs': POLL_SECONDS * 1000, **latency}, out, indent=2, allow_nan=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True, help='Port of an idle, ready loopback server')
    parser.add_argument('--model', required=True, help='Exact served model ID')
    parser.add_argument('--engine', required=True, choices=GAUGES)
    parser.add_argument('--out', required=True, type=Path, help='Fresh run directory')
    parser.add_argument('--bare-metal', action='store_true')
    energy = parser.add_mutually_exclusive_group(required=True)
    energy.add_argument('--gpu-bdf', action='append', dest='gpu_bdfs', metavar='dddd:bb:dd.f',
                        help='Assigned GPU PCI address from AMD SMI; repeat once per GPU')
    energy.add_argument('--no-energy-reason', help='Explicitly omit energy evidence and record why')
    parser.add_argument('--scheduler-slots', type=int, help='Verified effective maximum running requests')
    parser.add_argument('--scheduler-model', help='Exact verified model_name on scheduler gauges, if different from --model')
    args = parser.parse_args()
    benchmark(args.port, args.model, args.out, engine=args.engine, bare_metal=args.bare_metal,
              gpu_bdfs=args.gpu_bdfs, no_energy_reason=args.no_energy_reason,
              scheduler_slots=args.scheduler_slots, scheduler_model=args.scheduler_model)
