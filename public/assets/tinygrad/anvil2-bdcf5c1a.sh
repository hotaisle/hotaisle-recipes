#!/usr/bin/env bash
# Run as a non-root Docker user on an idle MI300X Linux host.
set -euo pipefail

source_commit=bdcf5c1a6066c8f73d5b5596d521a6b250703f24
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
    241378859ca5b54e9089a2c1cac05f7726786c83217a5d757a03125c0e9a3c20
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
      if (headers != 1 || ++plans != 1 || $0 != "Total steps=1142, total_tokens=408.7M, D=512, mlp_hdim=1536, ngram_vocab=676,823,040") exit 1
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
  # Extract without executing package scripts or changing the host installation.
  mkdir deb sdk
  while read -r hash base_url path; do
    package="deb/${path##*/}"
    fetch "$base_url/$path" "$package" "$hash"
    dpkg-deb --extract "$package" sdk
  done <<'DEBS'
7aec222a4cfdaeafd8689ad9739688f74d1d7a1227d7f6db3237736f3fa2fec2 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/c/comgr/comgr_3.0.0.70201-81~24.04_amd64.deb
5fb031d567f08f11a489a9c7dfbad401928d71828f41e2768fa24d3afe41892d https://repo.radeon.com/rocm/apt/7.2.1 pool/main/h/hip-dev/hip-dev_7.2.53211.70201-81~24.04_amd64.deb
1a1be2e7d8e5658922084533216c6a079138f5ca5af3247181db617bff2a5e0d https://repo.radeon.com/rocm/apt/7.2.1 pool/main/h/hip-runtime-amd/hip-runtime-amd_7.2.53211.70201-81~24.04_amd64.deb
2ec5ab1dcefa6b9a441015634e1272e05897b30b8ca489f0aaab16138cc1538a https://repo.radeon.com/rocm/apt/7.2.1 pool/main/h/hipcc/hipcc_1.1.1.70201-81~24.04_amd64.deb
680cf1dec896732a7a3324eb5650ec9ffdca95f152bbb891dea7799206a9adc5 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/h/hsa-rocr/hsa-rocr_1.18.0.70201-81~24.04_amd64.deb
03a9277d715bd0c97a73d2dc7455ab2edfe1bf5b9ee63a6a0356c2fa14d9d395 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/h/hsa-rocr-dev/hsa-rocr-dev_1.18.0.70201-81~24.04_amd64.deb
a298fc25c8256d7efe0f6ed91e3eb31898c19562304b129ed80f4dac3b1844f6 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/r/rocm-core/rocm-core_7.2.1.70201-81~24.04_amd64.deb
5cdbb764a564c9749c026314aa376ead100bec3419c96bc676577896bbf52827 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/r/rocm-device-libs/rocm-device-libs_1.0.0.70201-81~24.04_amd64.deb
1cbad039d161a03f9c4df81193fdb81d55d9a79e400ce8ce26ee55488512e0bd https://repo.radeon.com/rocm/apt/7.2.1 pool/main/r/rocm-llvm/rocm-llvm_22.0.0.26084.70201-81~24.04_amd64.deb
416c4cd6e96c7b99007c9f0f5dd20a2c6ab4afe2ee1a7266c09d958b90266418 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/r/rocminfo/rocminfo_1.0.0.70201-81~24.04_amd64.deb
027f3ba3fff5f226cb9e4ec8b9fe4d5c2bc5b55db6ad292efc2d77cbcaad8d81 https://repo.radeon.com/rocm/apt/7.2.1 pool/main/r/rocprofiler-register/rocprofiler-register_0.6.0.70201-81~24.04_amd64.deb
94497b7e17b6f574a0605b380d454e20d3f01a9c63b70c2a2263f679d30053e1 https://deb.debian.org/debian pool/main/e/elfutils/libelf1t64_0.192-4_amd64.deb
c1d97a5e32e2bc68e833b8abeae026b6306198e87ee4396a7ffecd4779caefbf https://deb.debian.org/debian pool/main/libd/libdrm/libdrm-amdgpu1_2.4.124-2_amd64.deb
fe2276901c7cd7b8079de63072d37fe1cbeb4eb001a3bc1f1d662ad89aa0890e https://deb.debian.org/debian pool/main/libd/libdrm/libdrm2_2.4.124-2_amd64.deb
e578583f73f8208564e5035b18aa729c441fc7ecb389c666923552e123f4d655 https://deb.debian.org/debian pool/main/n/numactl/libnuma1_2.0.19-1_amd64.deb
DEBS
  ln -s rocm-7.2.1 sdk/opt/rocm
  devices+=(-v "$work/sdk/opt:/opt:ro" -v "$work/sdk/usr/lib/x86_64-linux-gnu:/support:ro")
  # docker load can retain a digest-only image without its registry name.
  if docker image inspect "${image#*@}" >/dev/null 2>&1; then image=${image#*@}; fi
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
      export ROCM_PATH=/opt/rocm
      export LD_LIBRARY_PATH="$ROCM_PATH/lib:/support" CC="$ROCM_PATH/llvm/bin/clang"
      export COMGR_PATH="$ROCM_PATH/lib/libamd_comgr.so.3" COMGR_3_PATH="$ROCM_PATH/lib/libamd_comgr.so.3"
      [[ $(readlink -f "$ROCM_PATH") == /opt/rocm-7.2.1 && $(cat "$ROCM_PATH/.info/version") == 7.2.1 ]]
      hip=$("$ROCM_PATH/bin/hipconfig" --version)
      echo "HIP: $hip"
      [[ $hip == 7.2.53211-e1a6bc5663 ]]
      "$CC" --version | tee /cache/clang.txt
      grep -Fq "AMD clang version 22.0.0git " /cache/clang.txt
      grep -Fq "roc-7.2.1 " /cache/clang.txt
      sha256sum "$CC" "$COMGR_PATH" "$ROCM_PATH/lib/libamdhip64.so.7"
      python3 -c "
import ctypes, os, pathlib
from tinygrad.runtime.support.compiler_amd import HIPCompiler
version = ctypes.c_int()
assert ctypes.CDLL(\"libamdhip64.so.7\").hipRuntimeGetVersion(ctypes.byref(version)) == 0
assert version.value == 70253211
assert os.environ[\"DEV\"] == \"AMD\"
assert not pathlib.Path(\"/cache/.cache/tinygrad/cache.db\").exists()
compiler = HIPCompiler(\"gfx942\")
comgr = pathlib.Path(os.environ[\"COMGR_PATH\"]).resolve()
assert str(comgr) in pathlib.Path(\"/proc/self/maps\").read_text()
print(\"DEV=AMD\", type(compiler).__name__, comgr, \"HIP runtime\", version.value, \"cold compiler cache\")
"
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
