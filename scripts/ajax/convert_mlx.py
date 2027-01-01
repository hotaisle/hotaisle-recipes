"""Convert pinned Ajax-9B MLX 4/8-bit checkpoints to HF BF16 + separate PEFT LoRA.

Mount just one MLX snapshot at /source (read-only) and an empty dir at /converted.
No original BF16 model, MLX runtime, model code, GPU or network access required.
"""
import json
import shutil
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import safe_open, save_file

SOURCE = Path('/source')
OUTPUT = Path('/converted')


def write_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, indent=2) + '\n')


def hf_key(key):
    for old, new in [('language_model.model.', 'model.language_model.'),
                     ('language_model.lm_head.', 'lm_head.'), ('vision_tower.', 'model.visual.')]:
        if key.startswith(old):
            return new + key[len(old):]
    raise ValueError(f'Unknown MLX prefix: {key}')


def unpack(weight, scales, biases, bits, group_size):
    # MLX affine packs low bits first into little-endian uint32 words.
    rows, words = weight.shape
    cols = words * (32 // bits)
    if (bits not in (4, 8) or weight.dtype != torch.uint32 or cols % group_size or
            scales.shape != biases.shape or scales.shape != (rows, cols // group_size)):
        raise ValueError(f'Invalid affine layout: {weight.shape}, {scales.shape}, {bits}, {group_size}')
    out = torch.empty((rows, cols), dtype=torch.bfloat16)
    # Bound the float32 workspace even for the embedding and output matrices.
    for start in range(0, rows, 1024):
        block = slice(start, start + 1024)
        codes = weight[block].view(torch.uint8)
        if bits == 4:
            codes = torch.stack((codes & 15, codes >> 4), dim=-1)
        groups = codes.reshape(*scales[block].shape, group_size).float()
        groups.mul_(scales[block, :, None]).add_(biases[block, :, None])
        out[block].copy_(groups.flatten(1))
    return out


def convert_weights(files, quant):
    def tensor(name):
        return files[name].get_tensor(name)

    counts = Counter()
    for key in sorted(files):
        if key.endswith(('.scales', '.biases')):
            continue
        value = tensor(key)
        if value.dtype == torch.uint32:
            # The 4-bit release is mixed precision; overrides differ even in group size.
            module = key.removesuffix('.weight')
            cfg = quant.get(module, quant)
            bits, group = cfg['bits'], cfg['group_size']
            value = unpack(value, tensor(module + '.scales'), tensor(module + '.biases'), bits, group)
            counts[f'{bits}bit/group{group}'] += 1
        elif key.endswith('.conv1d.weight'):
            value = value.transpose(1, 2)
        elif key == 'vision_tower.patch_embed.proj.weight':
            value = value.movedim(-1, 1).contiguous()
        elif key == 'language_model.model.norm.weight' or key.endswith((
                '.input_layernorm.weight', '.post_attention_layernorm.weight',
                '.self_attn.q_norm.weight', '.self_attn.k_norm.weight')):
            # HF adds 1 to these RMSNorm parameters. Linear-attention norms are direct.
            value = value - 1
        yield hf_key(key), value
    print('Dequantized matrices:', dict(counts), flush=True)


def save_shards(weights):
    index, shard = {}, {}
    size = total = 0
    number = 1
    for key, value in weights:
        name = f'model-{number:05d}.safetensors'
        index[key] = name
        shard[key] = value
        size += value.nbytes
        total += value.nbytes
        if size >= 1 << 30:
            save_file(shard, OUTPUT / name, metadata={'format': 'pt'})
            shard.clear()
            size = 0
            number += 1
    if shard:
        save_file(shard, OUTPUT / name, metadata={'format': 'pt'})
    write_json('model.safetensors.index.json', {'metadata': {'total_size': total}, 'weight_map': index})
    print(f'{len(index)} HF tensors, {total} bytes', flush=True)


def convert_adapter():
    src = SOURCE / 'ajax-adapter'
    params = json.loads((src / 'adapter_config.json').read_text())['lora_parameters']
    rank = params['rank']
    weights = {}
    with safe_open(src / 'adapters.safetensors', framework='pt') as tensors:
        for module in params['keys']:
            for side in ('A', 'B'):
                key = f'base_model.model.{hf_key(module)}.lora_{side}.weight'
                weights[key] = tensors.get_tensor(f'{module}.lora_{side.lower()}').T.contiguous()
        if len(weights) != len(tensors.keys()):
            raise ValueError('Adapter keys do not match MLX LoRA config')
    (OUTPUT / 'ajax-adapter').mkdir()
    save_file(weights, OUTPUT / 'ajax-adapter/adapter_model.safetensors', metadata={'format': 'pt'})
    # MLX stores the effective multiplier. PEFT applies lora_alpha / r.
    write_json('ajax-adapter/adapter_config.json', {
        'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'inference_mode': True,
        'bias': 'none', 'r': rank, 'lora_alpha': int(params['scale'] * rank),
        'lora_dropout': params['dropout'],
        'target_modules': sorted({key.rsplit('.', 1)[1] for key in params['keys']}),
    })
    print(f'{len(weights)} PEFT tensors, rank {rank}, scale {params["scale"]}', flush=True)


def main():
    if any(OUTPUT.iterdir()):
        raise ValueError('Use an empty output directory')
    config = json.loads((SOURCE / 'config.json').read_text())
    quant = config.pop('quantization')
    if (config['model_type'] != 'qwen3_5' or quant['mode'] != 'affine' or
            quant != config.pop('quantization_config')):
        raise ValueError('Expected an Ajax-9B MLX affine checkpoint')
    with ExitStack() as stack:
        files = {}
        for path in sorted(SOURCE.glob('model*.safetensors')):
            shard = stack.enter_context(safe_open(path, framework='pt'))
            files.update(dict.fromkeys(shard.keys(), shard))
        save_shards(convert_weights(files, quant))
    convert_adapter()
    for name in ('tokenizer.json', 'chat_template.jinja', 'generation_config.json',
                 'preprocessor_config.json', 'video_preprocessor_config.json'):
        shutil.copyfile(SOURCE / name, OUTPUT / name)
    # Restore the original HF tokenizer class and defaults, retaining the MLX vocabulary.
    tokenizer = json.loads((SOURCE / 'tokenizer_config.json').read_text())
    tokenizer['tokenizer_class'] = 'Qwen2Tokenizer'
    for key in ('pad_to_multiple_of', 'padding_side', 'merges_file', 'max_length',
                'processor_class', 'pad_token_type_id'):
        tokenizer.pop(key)
    write_json('tokenizer_config.json', tokenizer)
    del config['eos_token_id'], config['generation_config']
    write_json('config.json', config)


if __name__ == '__main__':
    main()
