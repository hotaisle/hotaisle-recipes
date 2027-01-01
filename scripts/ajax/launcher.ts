import { readFileSync } from 'node:fs';
import images from '@/data/recipes/images.json';
import { CONTAINER_RUNTIME_SETUP } from '@/lib/container-runtime.ts';
import { LLAMA_IMAGE } from '@/worker/llama-cpp.ts';
import weights from './weights.json';

const preamble = `#!/usr/bin/env bash
set -euo pipefail
umask 077
${CONTAINER_RUNTIME_SETUP}
render=$(awk '
  FNR == 1 { arch = minor_id = -1 }
  $1 == "gfx_target_version" { arch = $2 }
  $1 == "drm_render_minor" { minor_id = $2 }
  arch == 90402 && minor_id >= 128 { print "/dev/dri/renderD" minor_id; exit }
' /sys/class/kfd/kfd/topology/nodes/*/properties)
if [[ -z "$render" ]]; then
  echo 'No gfx942 GPU found in the KFD topology.' >&2
  exit 1
fi
if [[ "$runtime" == docker && $(timeout 15s docker info --format '{{json .SecurityOptions}}' 2>/dev/null) == *name=rootless* ]]; then
  if ! timeout 15s podman info >/dev/null 2>&1; then
    echo 'Rootless Docker cannot map the GPU and file permissions this launcher needs. Use rootful Docker or Podman.' >&2
    exit 1
  fi
  runtime=podman
fi
identity=(--user "$(id -u):$(id -g)")
# podman-docker can expose rootless Podman under the docker command.
if [[ $(timeout 15s "$runtime" info --format '{{.Host.Security.Rootless}}' 2>/dev/null) == true ]]; then
  if [[ $(timeout 15s "$runtime" info --format '{{.Host.OCIRuntime.Name}}' 2>/dev/null) != crun ]]; then
    echo 'Rootless Podman needs crun to keep GPU group permissions. Configure crun as the default runtime or use rootful Docker.' >&2
    exit 1
  fi
  identity=(--userns=keep-id)
  groups=(--group-add keep-groups)
else
  kfd_gid=$(stat -c %g /dev/kfd)
  render_gid=$(stat -c %g "$render")
  groups=(--group-add "$kfd_gid")
  if [[ "$render_gid" != "$kfd_gid" ]]; then
    groups+=(--group-add "$render_gid")
  fi
fi
CDPATH= cd -P -- "\${HF_CACHE:-$PWD}"
work=$(mktemp -d "$PWD/ajax.XXXXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
# The parent stays private. Files inside read-only mounts must be readable
# by the container user, which has no DAC override capability.
mkdir model
fetch() {
  local repo=$1 revision=$2 target=$3 name digest
  while read -r digest name; do
    curl -qfsSL --proto '=https' --proto-redir '=https' --max-redirs 5 \\
      --connect-timeout 15 --max-time 3600 --create-dirs -o "$target/$name" \\
      "https://huggingface.co/$repo/resolve/$revision/$name"
    printf '%s  %s\\n' "$digest" "$target/$name" | sha256sum --check --status || {
      echo "SHA-256 mismatch: $repo/$name" >&2
      exit 1
    }
  done
  chmod -R a+rX "$target"
}`;

const FILE = /^[\w.-]+(?:\/[\w.-]+)*$/u;
const SHA = /^[a-f0-9]{64}$/u;
const REVISION = /^[a-f0-9]{40}$/u;

function download(checkpoint: keyof typeof weights, target: string, gguf?: string) {
	const { revision, files } = weights[checkpoint];
	if (!(FILE.test(checkpoint) && REVISION.test(revision))) {
		throw new Error(`Invalid snapshot: ${checkpoint}`);
	}
	const rows: string[] = [];
	for (const [file, digest] of Object.entries(files)) {
		if (gguf && file !== gguf && file !== 'ajax-adapter-f32.gguf') {
			continue;
		}
		if (!FILE.test(file) || file.includes('..') || !SHA.test(digest)) {
			throw new Error(`Invalid file pin: ${checkpoint}/${file}`);
		}
		rows.push(`${digest}  ${file}`);
	}
	return `fetch ${checkpoint} ${revision} ${target} <<'FILES'\n${rows.join('\n')}\nFILES`;
}

const run = '"$runtime" run --rm --cap-drop=ALL --security-opt=no-new-privileges';
const device = `--device=/dev/kfd --device="$render" "\${groups[@]}"`;
const user = `"\${identity[@]}"`;

function convert() {
	const python = readFileSync('scripts/ajax/convert_mlx.py', 'utf8');
	return `mkdir converted
${run} --network none ${user} --read-only \\
  --tmpfs /tmp:rw,nosuid,nodev,noexec,size=64m --cpus=4 --memory=16g --pids-limit=128 \\
  -e HF_HUB_OFFLINE=1 -e HF_TRANSFORMERS_OFFLINE=1 \\
  -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \\
  -v "$work/model:/source:ro" -v "$work/converted:/converted:rw" \\
  --entrypoint python3 -i ${images.vllm} -B - <<'PY'
${python}PY
chmod -R a+rX converted`;
}

function router() {
	const python = readFileSync('scripts/ajax/ajax_router.py', 'utf8');
	return `${download('mstrasser/jeff-base', 'base')}
cat > ajax_router.py <<'PY'
${python}PY
${run} --network none ${device} ${user} \\
  --shm-size=8g \\
  -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e HF_TRANSFORMERS_OFFLINE=1 \\
  -v "$work/base:/base:ro" -v "$work/model:/router:ro" \\
  -v "$work/ajax_router.py:/ajax_router.py:ro" --entrypoint python3 \\
  ${images.vllm} /ajax_router.py "$@"`;
}

function server(model: string, port: number) {
	return `${run} ${device} --ipc=private --shm-size=16g \\
  -p 127.0.0.1:${port}:${port} -v "$work/${model}:/models:ro"`;
}

function llama(file: string) {
	return `${server('model', 8080)} \\
  --entrypoint /app/llama-server ${LLAMA_IMAGE} \\
  --model /models/${file} --lora /models/ajax-adapter-f32.gguf --alias Ajax \\
  --host 0.0.0.0 --port 8080 --cors-origins localhost --gpu-layers all \\
  --fit off --split-mode layer --ctx-size 131072 --parallel 64 --kv-unified --jinja --metrics`;
}

function vllm(mlx: boolean) {
	return `${server(mlx ? 'converted' : 'model', 8000)} \\
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \\
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 --entrypoint vllm ${images.vllm} \\
  serve /models --served-model-name ajax-base --enable-lora --max-lora-rank 32 \\
  --max-loras 1 --lora-modules Ajax=/models/ajax-adapter --host 0.0.0.0 --port 8000 \\
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.80 --max-num-seqs 64 \\
  --gdn-prefill-backend triton --attention-backend TRITON_ATTN --enable-prefix-caching \\
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --language-model-only --enforce-eager`;
}

export function ajaxLauncher(checkpoint: string, precision: string, revision: string) {
	if (
		!(Object.hasOwn(weights, checkpoint) && checkpoint.startsWith('pewdsiepie/')) ||
		weights[checkpoint as keyof typeof weights].revision !== revision
	) {
		throw new Error(`Unknown Ajax checkpoint: ${checkpoint}`);
	}
	const gguf = checkpoint === 'pewdsiepie/Ajax-9B-GGUF';
	const file = gguf ? `ajax-base-${precision}.gguf` : undefined;
	if (file && !Object.hasOwn(weights['pewdsiepie/Ajax-9B-GGUF'].files, file)) {
		throw new Error(`Unknown Ajax quantization: ${precision}`);
	}
	const steps = [preamble, download(checkpoint as keyof typeof weights, 'model', file)];
	if (file) {
		steps.push(llama(file));
	} else if (checkpoint === 'pewdsiepie/Ajax-Router') {
		steps.push(router());
	} else {
		const mlx = checkpoint.includes('-MLX-');
		if (mlx) {
			steps.push(convert());
		}
		steps.push(vllm(mlx));
	}
	return `${steps.join('\n\n')}\n`;
}
