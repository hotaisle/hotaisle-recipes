#!/usr/bin/env bash
set -euo pipefail

if [[ ${WORKERS_CI:-} != 1 || ${WORKERS_CI_BRANCH:-} != main || ! ${WORKERS_CI_COMMIT_SHA:-} =~ ^[a-f0-9]{40}$ ]]; then
  echo 'Only Cloudflare production builds from main are allowed.' >&2
  exit 1
fi

case ${1:-} in
  build)
    bun install --frozen-lockfile --ignore-scripts
    bun run ci
    ;;
  deploy)
    # Earlier builds can finish after newer commits have landed.
    head=$(GIT_TERMINAL_PROMPT=0 git -c credential.helper= -c http.extraHeader= -c http.followRedirects=false \
      ls-remote --exit-code https://github.com/hotaisle/hotaisle-recipes.git refs/heads/main)
    if [[ $head != "$WORKERS_CI_COMMIT_SHA"$'\trefs/heads/main' ]]; then
      echo 'Refusing to deploy a commit that is no longer main.' >&2
      exit 1
    fi
    exec node_modules/.bin/cf deploy --prebuilt --tag "$WORKERS_CI_COMMIT_SHA"
    ;;
  *) exit 2 ;;
esac
