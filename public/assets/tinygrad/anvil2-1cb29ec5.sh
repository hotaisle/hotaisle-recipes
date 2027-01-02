#!/usr/bin/env bash
# Run as a non-root Docker user on an idle MI300X Linux host.
set -euo pipefail

source_commit=1cb29ec5a42afe9e356663d7e61f5efb81e6e401
image=python:3.12-slim-trixie@sha256:c0f2c86bffc717a7b42cb53ff6022ff5f51f25f355ef496fca4b06b316e78fcd
dataset=https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/889765ea1f903759787add96995d81171b632d0c
mask_sha256=f3907ea6a993a1edfe5806ed0391b0af23865d9bd7e227398a251a355832c8a1

fetch() {
  # Reuse only regular local inputs that match the pinned digests.
  if [[ -n ${TINYGRAD_INPUTS:-} && -f $TINYGRAD_INPUTS/$2 ]]; then
    cp -- "$TINYGRAD_INPUTS/$2" "$2"
  else
    curl -q --proto '=https' --proto-redir '=https' -fsSL --retry 3 -o "$2" "$1"
  fi
  printf '%s  %s\n' "$3" "$2" | sha256sum -c -
}

prepare() {
  mkdir data cache
  fetch "https://git.tinygrad.win/geohot/tinygrad/archive/$source_commit.tar.gz" tinygrad.tar.gz \
    7ee80e3e6eca0142988edd090e069ee9f6477f6450af1eb95a3e2f4262770ba0
  tar -xzf tinygrad.tar.gz --no-same-owner
  while read -r hash shard; do
    fetch "$dataset/$shard" "data/$shard" "$hash"
  done <<'SHARDS'
771fa4a99b9fe0946ffb6e848b4ba5c6a9b0fe87860ebf03bc2c1c7e45f8178e  fineweb_train_000001.bin
d4ba8d2d740905a836a4222d2aff01750560e7d49a51a745a1b3235520aec2cd  fineweb_train_000002.bin
f70fa272369730fd9e39f1848bfe4daa3289b6e490c1e7762777f00ea8b66246  fineweb_train_000003.bin
d8d88850f89fe2030e866380e90d544167467d407080403b830b903543925835  fineweb_train_000004.bin
36cef3fc41863eb6731b41e986edde38e368853ee6deb87b928990bf445a119c  fineweb_train_000005.bin
d80e5b209983e636655fc738fdf281f0132f0298bf4c0848f7e7a6bea6ca06f0  fineweb_train_000006.bin
fa9f94dce61686b5467bc6cd3078424203db23ac254d804a6d8d5d440afc1e11  fineweb_train_000007.bin
308e6937af5d78b7489a8aac3a3951dced5b46103e613f8bc4eb543f5092526c  fineweb_train_000008.bin
1635300891634346ecff3a78d6e489a69c647885f0dcd249fe3eb76fac683458  fineweb_train_000009.bin
5b95c8e0966f0861685b307b23dc5ae42b228ef74b28cb499784ae021f201640  fineweb_val_000000.bin
SHARDS
}

render_nodes() {
  awk '
    FNR == 1 { arch = minor_id = -1 }
    $1 == "gfx_target_version" { arch = $2 }
    $1 == "drm_render_minor" { minor_id = $2 }
    arch == 90402 && minor_id >= 0 { print "/dev/dri/renderD" minor_id; arch = -1 }
  ' "$@" | sort -u
}

run_seed() {
  if (( $# > 1 )) || [[ ! ${1-1234} =~ ^(1234|42)$ ]]; then
    echo 'Usage: bash train.sh [--verify] [1234|42]' >&2
    return 1
  fi
  echo "${1-1234}"
}

select_nodes() {
  local count=$1
  shift
  if (( $# < count )); then
    echo "Expected at least $count gfx942 render nodes in the KFD topology." >&2
    return 1
  fi
  printf '%s\n' "${@:1:count}"
}
check_result() {
  LC_ALL=C awk -F ' [|] ' -v seed="$2" '
    BEGIN {
      split("s0_main s1_main s2_p8k s2_p12k s3_taper s3_full", names, " ")
      split("308 388 306 104 12 24", steps, " ")
      split("147456 294912 589824 589824 294912 147456", batches, " ")
      for (i = 1; i <= 6; i++) last[i] = last[i-1] + steps[i]
      current = 1
    }
    /^Training: / {
      if (++launches != 1 || $0 != "Training: python3 examples/modded_nanogpt/train.py --data_dir /data --seed " seed) exit 1
    }
    /^=== Modded-NanoGPT tinygrad on / {
      if (launches != 1 || ++headers != 1 || $0 != "=== Modded-NanoGPT tinygrad on 8x AMD (gfx942) ===") exit 1
    }
    /^Total steps=/ {
      if (headers != 1 || ++plans != 1 || $0 !~ /^Total steps=1142, total_tokens=408\.7M,/) exit 1
    }
    /^  s[0-3]_/ && /gbs=/ {
      stage++
      gsub(/ +/, " ", $1)
      gsub(/ /, "", $2)
      if (plans != 1 || $1 != " " names[stage] " : " steps[stage] " steps" ||
          $2 != "gbs=" batches[stage] "(ga=1)") exit 1
    }
    # The pinned gfx942 trainer reports at 400, 800 and completion.
    /^step / {
      progress = (progress == 800 ? 1142 : progress + 400)
      if (stage != 6 || progress > 1142 || NF != 3) exit 1
      while (progress > last[current]) current++
      gsub(/ +/, " ", $1)
      sub(/ \)$/, ")", $1)
      if ($1 != "step " progress "/1142 (" names[current] ")" ||
          $2 !~ /^loss=[0-9]+\.[0-9]+$/ ||
          $3 !~ /^train_time= *[0-9]+\.[0-9]+s \( *[0-9]+\.[0-9]+ms\/step\)$/) exit 1
    }
    /^=== FINAL EVALUATION/ {
      if (progress != 1142 || ++evaluations != 1 ||
          $0 != "=== FINAL EVALUATION (10,485,760 FineWeb val tokens) ===") exit 1
    }
    /^FINAL RESULT/ {
      count++
      if (evaluations == 1 && NF == 5 && $1 == "FINAL RESULT" && $2 ~ /^raw_val_loss=[0-9]+\.[0-9]+$/ &&
          $3 ~ /^canon_val_loss=[0-9]+\.[0-9]+$/ &&
          $4 ~ /^train_time=[0-9]+\.[0-9]+s \([0-9]+\.[0-9]+m\)$/ &&
          $5 ~ /^total_wall=[0-9]+\.[0-9]+s$/) {
        split($3, parts, "=")
        ok = parts[2] + 0 > 0 && parts[2] + 0 <= 3.28
      }
    }
    END { if (count != 1 || !ok || stage != 6 || headers != 1) exit 1 }
  ' "$1" || { echo 'Expected a full run with canonical validation loss ≤ 3.2800.' >&2; return 1; }
}

# Only the host writes the receipt. Bind it to the exact log, including any setup output.
receipt() {
  printf 'Runner exit status: %s\nGPT-2 mask SHA-256: %s\n%s\n' "$1" "$2" "$3"
  if (( $1 == 0 )); then echo 'Canonical validation target met.'; fi
}

finish() {
  local status=$1 mask=MISSING sum
  if [[ -f data/.canon_mask_50304.npy && ! -L data/.canon_mask_50304.npy ]]; then
    if printf '%s  data/.canon_mask_50304.npy\n' "$mask_sha256" | sha256sum -c -; then
      mask="$mask_sha256 OK"
    else
      mask=FAILED
    fi
  fi
  if (( status == 0 )) && [[ $mask != "$mask_sha256 OK" ]]; then status=1; fi
  sum=$(sha256sum run.log)
  receipt "$status" "$mask" "$sum" | tee run.status
  exit "$status"
}

verify_run() {
  local sum
  sum=$(sha256sum run.log) || return 1
  if ! cmp -s run.status <(receipt 0 "$mask_sha256 OK" "$sum"); then
    echo 'Expected a successful run.status matching this exact run.log.' >&2
    return 1
  fi
  check_result run.log "$1" || return 1
  echo 'Canonical validation target met.'
}

train() {
  local work=$PWD selected
  local -a nodes devices groups base args=(--data_dir /data --seed "$1")
  local node group tokenizer
  mapfile -t nodes < <(render_nodes /sys/class/kfd/kfd/topology/nodes/*/properties)
  selected=$(select_nodes 8 "${nodes[@]}")
  mapfile -t nodes <<< "$selected"
  echo "GPU devices: ${nodes[*]}"
  for node in /dev/kfd "${nodes[@]}"; do
    [[ -c "$node" ]] || { echo "Missing GPU device: $node" >&2; exit 1; }
    devices+=(--device "$node")
  done
  mapfile -t groups < <(stat -c %g /dev/kfd "${nodes[@]}" | sort -u)
  for group in "${groups[@]}"; do devices+=(--group-add "$group"); done

  prepare
  base=(docker run --rm --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges
        --shm-size=16g --ulimit memlock=-1 -e HOME=/cache -e TIKTOKEN_CACHE_DIR=/cache/tiktoken
        -v "$work/cache:/cache" --entrypoint /bin/bash)
  # Install only binary wheels and cache the tokenizer before exposing source or GPUs.
  tokenizer='import tiktoken; assert tiktoken.get_encoding("gpt2").n_vocab == 50257'
  "${base[@]}" -i "$image" -ec '
    python3 -m pip --disable-pip-version-check install --no-cache-dir --only-binary=:all: \
      --target=/cache/packages --require-hashes -r /dev/stdin
    PYTHONPATH=/cache/packages python3 -c "$1"
  ' bash "$tokenizer" <<'WHEELS'
https://stable.repo.amd.com/rocm/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-linux_x86_64.whl --hash=sha256:3bf4a72d11aa2a4ee1e90572c73630f937d38c1b7af4dda45b483b54655138a7
numpy==2.2.6 --hash=sha256:fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249
tiktoken==0.12.0 --hash=sha256:edde1ec917dfd21c1f2f8046b86348b0f54a2c0547f68149d8600859598769ad
regex==2026.12.31 --hash=sha256:70cfa94325327d32cc77c21002004895ca8ed224819300c344897cff86b3dd92
requests==2.34.2 --hash=sha256:2a0d60c172f83ac6ab31e4554906c0f3b3588d37b5cb939b1c061f4907e278e0
certifi==2026.11.20 --hash=sha256:7422df25243767b9877031a2248cb14d09ddac9beee846f4cef3d5c9191d488f
charset-normalizer==3.5.3 --hash=sha256:e5e4785d8a0adeadfbdf75f4efc357911842674651cbafd7e97f69b11ec3cbc6
idna==3.22 --hash=sha256:31a31af1332d71003834bba75d6ace36b5c68932a27e803d745d3fb0e78988e4
urllib3==2.8.1 --hash=sha256:12e17a1ecf5a4b92c85b50e43c624b039033bf0ffadb98f77cd8e53fa57b0435
WHEELS
  "${base[@]}" --network none "${devices[@]}" -v "$work/tinygrad:/tinygrad:ro" -v "$work/data:/data" \
    -w /tinygrad -e DEV=AMD -e PYTHONPATH=.:/cache/packages -e PYTHONDONTWRITEBYTECODE=1 "$image" -euc '
      sdk=/cache/packages/_rocm_sdk_core/lib
      # The trainer also compiles CPU kernels, even with DEV=AMD.
      export CC="$sdk/llvm/bin/clang"
      export COMGR_PATH="$sdk/libamd_comgr.so.3" LLVM_PATH="$sdk/llvm/lib/libLLVM.so.23.0git"
      # tinygrad probes the ABI first, then loads its COMGR 3 bindings separately.
      export COMGR_3_PATH="$COMGR_PATH"
      for lib in "$COMGR_PATH" "$LLVM_PATH"; do
        if [[ ! -r $lib ]]; then echo "Missing ROCm library: $lib" >&2; exit 1; fi
      done
      "$CC" --version
      python3 -c "$1"
      python3 -m unittest -v \
        test.null.test_allreduce.TestP2PCollectives \
        test.null.test_gen_float4.TestAMDVectorize \
        test.runtime.test_jit.TestJitCases.test_capture_first \
        test.runtime.test_tensor_cores.TestTC_2_16x16x32_fp8e4m3fnuz_fp8e5m2fnuz_f32 \
        test.runtime.test_tensor_cores.TestTC_3_16x16x32_fp8e5m2fnuz_fp8e4m3fnuz_f32
      shift
      echo "Training: python3 examples/modded_nanogpt/train.py $*"
      time -p python3 examples/modded_nanogpt/train.py "$@"
    ' bash "$tokenizer" "${args[@]}"
}

main() {
  local seed work
  if [[ ${1-} == --verify ]]; then
    shift
    seed=$(run_seed "$@")
    verify_run "$seed"
    return
  fi
  seed=$(run_seed "$@")
  if (( EUID == 0 )); then
    echo 'Use a non-root account with Docker access.' >&2
    exit 1
  fi
  if [[ -n ${TINYGRAD_INPUTS:-} ]]; then TINYGRAD_INPUTS=$(realpath -- "$TINYGRAD_INPUTS"); fi
  work=$(mktemp -d "$PWD/tinygrad.XXXXXXXX")
  echo "Keeping data, caches, run.log and run.status in $work"
  cd "$work"
  trap 'finish "$?"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  train "$seed" 2>&1 | tee run.log
  check_result run.log "$seed"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
