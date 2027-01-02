# Hot Aisle Recipes

[Find a model on recipes.hotaisle.app](https://recipes.hotaisle.app/), then choose the number of AMD Instinct MI300X GPUs, inference engine and configuration. **Details** gives you an agent prompt and the commands to run yourself. **History** shows what we ran on our hardware, how fast it was and what failed. Open **Compare runs** to see which launch settings changed and which stayed the same.

[![Hot Aisle Recipes model catalog showing GPU counts, inference engines, test results and hourly rates for Qwen, DeepSeek and GLM](docs/catalog.webp)](https://recipes.hotaisle.app/)

- [Import a model](https://recipes.hotaisle.app/import): try a Hugging Face model outside the catalog and see how context length and concurrent requests affect memory use.
- [Private inference](https://recipes.hotaisle.app/private-inference): run a model on a rented VM and reach it over SSH without opening a public API port.
- [Training](https://recipes.hotaisle.app/training): compare tinygrad runs by time, validation loss and rental cost.

Before renting, check the minimum charge in Console, [verify the files](https://recipes.hotaisle.app/security#downloads) and review any [Python code supplied by the model publisher](https://recipes.hotaisle.app/security#publisher-code).

Stopping the model does not end billing. **Ending the rental will permanently erase all files on the machine.** Copy your results elsewhere before you [delete the VM or release the server](https://recipes.hotaisle.app/security#end-rental).

## Use a recipe from an agent

Start with the [agent index](https://recipes.hotaisle.app/llms.txt) or [JSON catalog](https://recipes.hotaisle.app/catalog.json). Request Markdown at the same URL you would open in a browser:

```sh
curl -fsS -H 'Accept: text/markdown' https://recipes.hotaisle.app/training/tinygrad
```

## Run locally

Use Node.js 24 and Bun 1.5.0. From the repository root:

```sh
bun install --frozen-lockfile --ignore-scripts
bun run dev
```

Open [localhost:4188](http://localhost:4188). Astro serves the pages and forwards `/api/` requests to the local Cloudflare Worker on port 4191.

## Improve a recipe

Start with [AGENTS.md](AGENTS.md) for a working example, the files to edit and the checks to run. For an AI-assisted change, open this checkout and ask: “Follow AGENTS.md to add or update `owner/model` for vLLM on one MI300X. Show me the generated command and checksums. Don’t rent a server or publish anything.”

Start in [inference data](src/data/recipes/) or [training data](src/data/training/). For each measurement, record the model revision, GPU count, VM or bare metal, software versions and the exact launch arguments used for that run. If an older run is missing a setting, leave it unknown rather than copying the current recipe. Remove credentials and private logs before sharing.

Follow the [inference benchmark checklist](docs/inference-benchmarks.md) for every run, including retests and experiments. Record average GPU power and joules per output token for each batch size. Check for missing measurements before releasing the machine.

Use `bun run lint` to check formatting and lint rules with Ultracite and Biome. Run `bun run fix` to apply automatic fixes.

Run `bun run ci` before opening a pull request. It audits dependencies, checks formatting, lint rules and types, runs the tests, builds the site and verifies the published files. GitHub also runs the [native code checks](docs/native-code-validation.md) on Ubuntu with `bun run test:native`. Cloudflare deploys merged changes from `main`.

[Report a problem](https://github.com/hotaisle/hotaisle-recipes/issues/new) · [Report a vulnerability privately](https://github.com/hotaisle/hotaisle-recipes/security/advisories/new) · [MIT license](LICENSE)
