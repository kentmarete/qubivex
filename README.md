<p align="center">
  <img src="docs/assets/qubivex-logo.png" alt="QUBIVEX logo" width="480">
</p>

# QUBIVEX

### A Hardware-Aware AI Inference Platform Built in Rust

**Qubivex is an independent, hardware-aware AI inference platform designed to download, manage, load, execute and serve large language models locally.**

**Install** (Linux and macOS; builds from source, no sudo):

```sh
curl -fsSL https://raw.githubusercontent.com/kentmarete/qubivex/main/install.sh | bash
```

Then run `qubivex system` to see your hardware. To read the script before running it, and
for other options and uninstalling, see [Installation](#installation). To update later:
`qubivex update` (see [Updating](#installation)).

Built in Rust, Qubivex combines a high-performance tensor computation engine, a native inference runtime and an intelligent Mixture of Experts (MoE) execution architecture to make running AI models more efficient, accessible and adaptable to available hardware.

Unlike solutions that rely on external inference runtimes, Qubivex aims to own the entire model inference lifecycle. From discovering and downloading models to managing model weights, allocating memory, routing experts, executing tensor operations and exposing inference APIs, everything is handled within the Qubivex ecosystem.

At its core, Qubivex is built around the idea that **AI inference should adapt to the hardware available, rather than requiring hardware to adapt to the model.**

## What makes Qubivex different?

### Hardware-Aware Tensor Computation

Qubivex provides its own tensor computation engine, designed to execute the mathematical operations underlying modern neural networks.

It focuses on efficient matrix multiplication, tensor operations, attention computation, quantised execution and memory management.

Its hardware-aware architecture is designed to detect available compute resources and select appropriate execution strategies across CPUs, GPUs and hybrid environments.

### Native Mixture of Experts (MoE) Inference

Qubivex places particular emphasis on Mixture of Experts architectures.

MoE models contain multiple specialised neural network experts, while activating only a subset of those experts for a given token.

Qubivex is designed to make this execution more efficient through intelligent expert routing, dynamic expert loading, expert caching and hardware-aware memory allocation.

Rather than requiring every expert to remain resident in memory, Qubivex supports an expert streaming architecture that can load experts as needed, subject to available memory and execution requirements.

This creates opportunities to run larger models on machines with constrained RAM and GPU memory.

### Independent Model Management

Qubivex includes its own model management capabilities, eliminating the need for external applications such as Ollama.

It is designed to support:

- Discovering and downloading models from repositories such as Hugging Face.
- Managing GGUF and SafeTensors model formats.
- Model manifests and metadata.
- Model validation and registration.
- Quantised model management.
- Model loading, unloading and lifecycle management.
- Hardware compatibility and memory requirement analysis.

The objective is to make model acquisition and execution part of one integrated platform.

### Local Inference and Model Serving

Qubivex is designed to run models directly on the host machine, without depending on a third-party inference runtime.

It also provides an HTTP serving architecture that allows applications to communicate with locally or remotely hosted models.

The planned OpenAI-compatible API will support:

- Chat completions.
- Text generation.
- Streaming responses through Server-Sent Events (SSE).
- Multiple concurrent inference requests.
- Request scheduling and resource management.
- Shared model instances.
- Per-request context and KV cache management.

This makes Qubivex suitable both as an embedded inference engine and as a standalone AI inference server.

## Architecture

Qubivex is organised around three independently usable products:

| Component | Responsibility |
|---|---|
| **Qubivex Runtime** | Tensor computation, transformer execution, MoE routing, expert streaming, memory planning and inference. |
| **Qubivex Model Manager** | Model discovery, downloads, manifests, validation, registration and lifecycle management. |
| **Qubivex Server** | HTTP inference APIs, streaming, scheduling, concurrent execution and multi-client serving. |

These components share a common Rust foundation while maintaining clear architectural boundaries.

## Technology and Design Principles

Qubivex is built around several engineering principles:

- **Native execution:** Own the tensor computation and inference pipeline.
- **Hardware awareness:** Adapt execution and memory allocation to available resources.
- **Memory efficiency:** Use intelligent caching, expert streaming and dynamic memory planning.
- **Modularity:** Keep model management, inference execution and serving independently usable.
- **Concurrency:** Support multiple inference requests while efficiently sharing model resources.
- **Performance:** Optimise mathematical operations, memory access and hardware utilisation.
- **Extensibility:** Support additional model architectures, quantisation formats and compute backends over time.

## Vision

The long-term vision for Qubivex is to provide an independent foundation for running and serving AI models across a wide range of hardware, from personal computers and developer workstations to dedicated inference servers.

By combining native tensor computation, hardware-aware execution, MoE optimisation, intelligent memory management and integrated model serving, Qubivex aims to make local AI inference more efficient without requiring users to depend on heavyweight external inference platforms.

**Qubivex is not intended to be another wrapper around an existing inference engine. It is an effort to build the inference engine itself.**

---

**Built with Rust. Designed for efficient AI computation. Engineered for hardware-aware inference.**

---

## Contents

- [Why QUBIVEX](#why-qubivex)
- [What works today](#what-works-today)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Configuring the server](#configuring-the-server)
- [Command reference](#command-reference)
- [Model manifests](#model-manifests)
- [Embedding the runtime](#embedding-the-runtime)
- [Supported models and formats](#supported-models-and-formats)
- [Design principles](#design-principles)
- [Roadmap](#roadmap)
- [Repository layout](#repository-layout)
- [Development](#development)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Why QUBIVEX

Large MoE models have a structure that most runtimes ignore:

| | Dense part | Routed experts |
|---|---|---|
| Used by every token | yes | no: only the top-K chosen by the router |
| Share of the weights | small (OLMoE-1B-7B: well under 1 GB) | large (OLMoE-1B-7B: 1,024 experts ≈ 6.4 GB in int8) |
| Where QUBIVEX keeps it | always resident | an expert cache across VRAM, RAM and disk |

Because only a few experts are active per token, the experts can live on fast storage
and be fetched on demand. The cost moves from "how much memory do I have" to "how fast
can I read an expert", and QUBIVEX measures both (`qubivex system`,
`qubivex doctor --storage`) so it can plan memory for your machine.

What QUBIVEX adds over a straight port:

- **One runtime, many models.** An architecture is a registered component, and a model
  is a `manifest.json`. A new checkpoint of a supported architecture loads with no code
  change. Tiny checkpoints of two MoE families already load through the same code
  path.
- **Untrusted files are validated, never repaired.** Every tensor's byte length must
  match its dtype and shape, offsets must fit inside the file, and the whole tensor set
  must match what the architecture's config requires. Problems are reported all at once
  and by name.
- **Placement never changes the output.** Whether an expert came from VRAM, RAM or disk,
  and whatever the cache size, the tokens and logits are bitwise identical.
- **Lossless by default.** Anything that changes numerics (for example quantising
  activations for integer dot products) is opt-in and named.
- **Memory safety where it matters.** The model, hardware and CLI crates contain no
  `unsafe` code. When kernels and expert streaming arrive (Phase 4 onward), `unsafe`
  is allowed only in those crates, and CI will run Miri and Loom on them.

## What works today

| Area | Capability |
|---|---|
| Hardware | CPU model, core tiers (performance/efficiency) and compute-team size, SIMD set, NUMA nodes, RAM, **cgroup memory limits** in containers, GPUs per backend (CUDA, Vulkan, Metal), filesystems with SSD/HDD/network and free space, OS |
| Storage | Sequential read throughput with and without the page cache (`O_DIRECT` / `F_NOCACHE`), random 4 MiB read latency (about one expert) |
| Model files | SafeTensors (single or sharded) and GGUF v2/v3 readers, hardened against malformed and malicious headers |
| Models | Manifest v1, architecture registry, the `transformer_moe` and `transformer_dense` architectures, full cross-validation of manifest, config and tensors, discovery, automatic manifest import |
| Inference | CPU forward pass for `transformer_moe` (OLMoE, Qwen3-MoE) and `transformer_dense` (dense Qwen3, Qwen2/Qwen2.5, Llama-style): lossless kernels for f32, f16, bf16, Q8_0, Q4_K, Q6_K and MXFP4 (read packed, on every backend); an expert cache of any size with leases and LRU eviction; KV cache; greedy, temperature and top-p sampling; chat templates |
| Tokenizers | Hugging Face `tokenizer.json`, or rebuilt from a GGUF file's vocabulary (verified identical to the official tokenizer) |
| Serving | `qubivex serve`: OpenAI-compatible `/v1/chat/completions` and `/v1/completions` (streaming or not), `/v1/models`, `/health`, `/metrics`, `/v1/system`, model load and unload; a bounded queue with priorities and deadlines, shared load of a model, independent KV per conversation, prefix reuse of retained KV (ADR-016), admission against the memory plan, cancellation when a client disconnects, a shutdown that drains (ADR-015) |
| CLI | `qubivex run`, `qubivex serve`, `qubivex bench`, `qubivex system`, `qubivex doctor --storage`, `qubivex models search / pull / list / inspect / analyse / import / migrate / verify / remove / architectures` |
| Deployment | A `Dockerfile` for a non-root Linux image (x86-64 or arm64) with a health check; a drain on SIGTERM as on Ctrl-C; runbooks for systemd, Docker and launchd, and for operating the server ([`docs/deployment/`](docs/deployment)) |

See the [Roadmap](#roadmap) for what is next.

## Installation

QUBIVEX is not published to crates.io and has no prebuilt binaries yet. The installer
builds it from source and installs the `qubivex` binary for your user, without sudo.

**Quick installation**

```sh
curl -fsSL https://raw.githubusercontent.com/kentmarete/qubivex/main/install.sh | bash
```

Piping a script into a shell runs it without showing it to you first. To read it before running it:

```sh
curl -fsSL https://raw.githubusercontent.com/kentmarete/qubivex/main/install.sh -o install.sh
less install.sh
bash install.sh
```

Options go after `bash -s --` when piping, e.g. `... | bash -s -- --branch main`.

**Manual installation**

```sh
git clone https://github.com/kentmarete/qubivex.git
cd qubivex
chmod +x install.sh
./install.sh
```

The installer always builds a fresh clone of the requested branch or tag in a temporary
directory, not the checkout it is run from. To build a checkout you have modified, use
`cargo install --path apps/cli --locked`.

**A specific branch or release**

```sh
./install.sh --branch main
./install.sh --version 0.2.0      # tag v0.2.0 or 0.2.0
```

**Updating**

From version 0.1.1, `qubivex` updates itself. It rebuilds from the branch you installed,
and only when that branch has new commits ([CHANGELOG.md](CHANGELOG.md) lists what each version changed):

```sh
qubivex update --check            # is there a newer version? (installs nothing)
qubivex update                    # update now, in this terminal
qubivex update --detach           # update in the background and return at once
qubivex update --status           # is a background update running? shows its log
```

A background update keeps running if you press Ctrl-C or close the terminal. Its output
goes to `~/.qubivex/update.log` (`tail -f ~/.qubivex/update.log` to follow it). Your
models and `~/.qubivex` are never touched; the new version is used from the next
command. `--branch BRANCH` follows another branch, `--jobs N` limits build jobs.

When the branch you follow has a newer version, commands you run in a terminal end with
a short notice on stderr saying so and suggesting `qubivex update`. It is looked up at
most once a day in the background (`qubivex --version` looks it up at once), never shown when output is piped, with `--json`, or
after `run --quiet`, a server running in the foreground (`serve` without `--detach`)
and `bench`, and `QUBIVEX_NO_UPDATE_CHECK=1` turns it off. See
[Update notices](docs/deployment/installation.md#update-notices).

If `qubivex update` says *unrecognized subcommand*, your version is older than 0.1.1.
Update once with the installer, and use `qubivex update` from then on:

```sh
curl -fsSL https://raw.githubusercontent.com/kentmarete/qubivex/main/install.sh | bash -s -- --update
```

If you built it yourself with `cargo install`, update the same way:
`git pull && cargo install --path apps/cli --locked --force`.

**Uninstalling**

```sh
./install.sh --uninstall          # removes the binary; ~/.qubivex and your models stay
```

**What it does.** It detects the OS and CPU and checks for git, a C compiler and Rust
(at least the workspace's `rust-version`, 1.88 today). It then shallow-clones the
repository into a temporary directory and runs `cargo install --path apps/cli --locked`
(release profile: fat LTO, one codegen unit). The result goes into a staging directory,
is checked with `qubivex --version`, and only then replaces any existing binary with a
rename. It runs `qubivex system` and `qubivex doctor --storage` at the end; these report
on the hardware and never fail the install. It never edits your shell startup files and
never installs Rust unless you agree at the prompt or pass `--install-rust`.

| | |
|---|---|
| Platforms | Linux x86-64 and arm64 (glibc), macOS Apple Silicon and Intel. CI runs the installer on Linux x86-64 and macOS arm64 |
| Requirements | git; a C compiler (`xcode-select --install` on macOS, `build-essential` or `gcc` on Linux) for `ring`; Rust 1.88+; about 2 GB of free disk and several minutes for the build. No Python, CUDA, Vulkan SDK or Xcode |
| Binary | `~/.cargo/bin/qubivex` (`$CARGO_HOME/bin`), or `--install-dir DIR` |
| Models | `~/.qubivex/models` (the CLI's default; `--dir` or `QUBIVEX_MODELS_DIRS` change it) |
| Install record | `~/.qubivex/install-receipt`: directory, branch or tag, commit, used by `--update` and `--uninstall` |

If `~/.cargo/bin` is not on your `PATH`, the installer prints the line to add for your
shell. All options, troubleshooting and upgrade details:
[Installation](docs/deployment/installation.md). To build by hand instead:
`cargo build --release --locked` and `./target/release/qubivex --version`.

**Or as a container** (Linux, CPU backend):

```sh
docker build -t qubivex .
docker run --rm -p 8080:8080 -e QUBIVEX_API_KEY=sk-local qubivex \
  serve --listen 0.0.0.0:8080 --dir /usr/share/qubivex/models --model olmoe-tiny
```

[Linux deployment](docs/deployment/linux-deployment.md) and
[macOS deployment](docs/deployment/macos-deployment.md) cover running it as a service.

## Quick start

The repository ships four tiny models in [`fixtures/models/`](fixtures/models), so
you can try everything without downloading anything.

```sh
# What hardware does QUBIVEX see?
qubivex system

# List the bundled tiny models
qubivex models list --dir fixtures/models
```

```text
ID               FORMAT            LAYERS  EXPERTS    SIZE        STATUS
olmoe-tiny       safetensors bf16  2       8 (top 2)  323.12 KiB  ok
olmoe-tiny-gguf  gguf q8_0         2       8 (top 2)  173.31 KiB  ok
qwen3-moe-tiny   safetensors bf16  2       8 (top 2)  354.88 KiB  ok
```

```sh
# Look inside one
qubivex models inspect olmoe-tiny --dir fixtures/models
```

```text
Model    olmoe-tiny (Tiny OLMoE-style fixture)
Dir      fixtures/models/olmoe-tiny
Arch     transformer_moe 1.0.0
Shape    2 layers, hidden 64, vocab 256, 8 experts (top 2), context 4096
Bytes    323.12 KiB total: 192.00 KiB routed experts, 131.12 KiB dense; largest expert 12.00 KiB
Dtypes   bf16 323.12 KiB
Files
  fixtures/models/olmoe-tiny/model.safetensors  330.41 KiB
Tensors  69
  attention           12  64.50 KiB
  embedding            1  32.00 KiB
  norms                5  640 B
  output head          1  32.00 KiB
  routed experts      48  192.00 KiB
  router               2  2.00 KiB
Config   {...}
```

### Using a real model

1. Download a supported checkpoint, either a Hugging Face directory (`config.json` and
   `*.safetensors`) or a GGUF file. For example, the official OLMoE GGUF:

   ```sh
   mkdir -p ~/.qubivex/models/olmoe-1b-7b-0125-instruct
   cd ~/.qubivex/models/olmoe-1b-7b-0125-instruct
   curl -LO https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF/resolve/main/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf
   ```

   The file is about 4.2 GB, so have about 5 GB free. If the download is interrupted,
   resume it with `curl -C - -LO <same URL>`. The full-precision SafeTensors checkpoint
   is about 14 GB.

   The model can live anywhere. `~/.qubivex/models` is only the default search
   directory. Elsewhere, add `--dir /path/to/models` to `models` and `run` commands,
   or pass the model's own folder as `--model /path/to/folder`.

2. Let QUBIVEX write a manifest. It detects the tensor layout by validating each
   candidate against the real tensors:

   ```sh
   qubivex models import ~/.qubivex/models/olmoe-1b-7b-0125-instruct \
       --id olmoe-1b-7b-0125-instruct --set norm_topk_prob=false --write
   ```

   Some facts are not recorded in every checkpoint. GGUF files, for instance, do not
   always say whether the top-K expert weights are renormalised. QUBIVEX then stops and
   names the missing value, and you supply it with `--set KEY=VALUE`. Take the value
   from the model's original `config.json` (OLMoE: `norm_topk_prob=false`; Qwen3-MoE:
   `norm_topk_prob=true`).

3. List and inspect it. `~/.qubivex/models` is the default model directory, so no
   `--dir` is needed:

   ```sh
   qubivex models list
   qubivex models inspect olmoe-1b-7b-0125-instruct
   ```

4. Generate:

   ```sh
   qubivex run --model olmoe-1b-7b-0125-instruct --prompt "The capital of France is" --max-tokens 12
   ```

   ```text
   The capital of France is Paris.

   The official language of France is French.
   ```

   Add `--chat` to wrap the prompt in the model's chat template, and
   `--expert-cache-mb 64` to stream experts through a small cache. The text stays the
   same; only the speed changes.

   The first run is slower, because it reads the experts from disk; later runs find
   them in the operating system's page cache.

## Configuring the server

`qubivex serve` can take every setting from a TOML file. There is no default location and
the server does not look for one: it reads a file only when you name it with
`--config <path>` or the `QUBIVEX_CONFIG` environment variable. Without either it uses
flags, environment variables and built-in defaults.

By convention the file lives at:

| Platform | Path | Running it as a service |
|---|---|---|
| macOS | `~/.qubivex/serve.toml` | launchd agent, [`docs/deployment/macos-deployment.md`](docs/deployment/macos-deployment.md) |
| Linux | `/etc/qubivex/serve.toml` | systemd unit, [`docs/deployment/linux-deployment.md`](docs/deployment/linux-deployment.md) |

**1. Create the file.** This generates a random API key and admin token and writes them
into a file only you can read:

```sh
mkdir -p ~/.qubivex
umask 077
cat > ~/.qubivex/serve.toml <<EOF
[serve]
listen = "127.0.0.1:8080"
dirs = ["$HOME/.qubivex/models"]
models = ["qwen2.5-0.5b-instruct"]
backend = "cpu"
api_key = "$(openssl rand -hex 24)"
admin_token = "$(openssl rand -hex 24)"
context = 8192
default_max_tokens = 512
max_generation_tokens = 4096
EOF
chmod 600 ~/.qubivex/serve.toml   # required: the server refuses a readable file holding secrets
```

Keys are the flag names with `_` for `-` (`qubivex serve --help` lists them; see
[`qubivex serve`](#qubivex-serve---model-iddir-options) for the full table). Unknown keys
are errors, so a misspelt setting stops the server at start instead of being ignored.

**2. Start the server with it**, either way:

```sh
qubivex serve --config ~/.qubivex/serve.toml

# or once, in your shell profile
export QUBIVEX_CONFIG=~/.qubivex/serve.toml
qubivex serve
```

The first lines it prints give the address, for example
`serving ["qwen2.5-0.5b-instruct"] on http://127.0.0.1:8080 (OpenAI API under /v1)`.

**3. Point clients at it.** The base URL is `http://<host>:<port>/v1`, and every `/v1`
request sends `Authorization: Bearer <api_key>`; loading and unloading models use
`Authorization: Bearer <admin_token>`. To read the secrets back:

```sh
grep -E '^(api_key|admin_token)' ~/.qubivex/serve.toml
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="<api_key>")
```

In qubivex-ui, paste them under Settings → API key and Admin token.

**Precedence.** A flag beats its environment variable, which beats the file, which beats the
default. The demo `Makefile` passes `--dir`, `--model`, `--backend`, `--listen` and
`--admin-token` as flags, so with `make up` only the file's other settings take effect:

```sh
make up SERVE_ARGS="--config $HOME/.qubivex/serve.toml"
```

To use the file as written, run `qubivex serve --config …` directly.

**Serving other machines.** `127.0.0.1` accepts connections from this machine only. Set
`listen = "0.0.0.0:8080"`; the server then requires `api_key` (or named client keys, or
`--allow-unauthenticated`). Clients use `http://<this machine's address>:8080/v1`. Add
`cors_origins` for browser apps on other origins, allow the port through the firewall, and
consider one named key per client (`qubivex keys new <client>`, then paste the printed
`[[serve.client_keys]]` table into the file).

## Command reference

Every command accepts `--help`. For every command with syntax, examples and common
workflows in one place, see the [CLI command reference](docs/cli/COMMAND_REFERENCE.md).

### `qubivex run --model <ID|DIR> --prompt TEXT [options]`

Generates text on the CPU, streaming it to standard output, then prints prompt and
generation speed and expert-cache counters to standard error.

| Option | Meaning |
|---|---|
| `--chat` | Wrap the prompt as a user message with the model's chat template |
| `--max-tokens N` | Most tokens to generate (default 128); generation also stops at end-of-sequence |
| `--temperature T`, `--top-p P`, `--seed S` | Sampling. Temperature 0 (the default) is greedy; the same seed gives the same text |
| `--expert-cache-mb N` | Expert cache size (default: every expert resident). Smaller caches stream experts from disk and never change the output |
| `--context N` | Context limit in tokens (default: the model's) |
| `--threads N` | Compute threads (default: the CPU's performance cores) |
| `--quiet` | Do not print the statistics line |
| `--dir DIR` | Model directories to search for the id (as for `models list`) |
 Commands exit with 0 on success, 1 on a runtime error,
and 2 on a usage error.

### `qubivex serve [--model <ID|DIR>]... [options]`

Serves models over an OpenAI-compatible HTTP API (ADR-013). Any OpenAI client works:

```sh
qubivex serve --model olmoe-1b-7b-0125-instruct --model qwen3-0.6b --api-key sk-local
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local")
r = client.chat.completions.create(model="qwen3-0.6b",
        messages=[{"role": "user", "content": "Hello"}], stream=True)
```

**In the background.** Add `--detach` and `qubivex serve` returns once the server
accepts connections, leaving it running after Ctrl-C or the terminal closing:

```sh
qubivex serve --model qwen3-0.6b --api-key sk-local --detach   # start, return when ready
qubivex serve --status                                         # list servers; show the log
qubivex serve --stop                                           # stop all (or --listen ADDR for one)
```

Settings and the port are checked before it starts, and a server that fails while
loading its models reports the end of its log. There is one background server per port;
its log is `~/.qubivex/serve-<port>.log` (replaced at each start) and its pid
`~/.qubivex/serve-<port>.pid`. `--stop` drains open requests as Ctrl-C does and waits up
to 60 s. A detached server does not restart after a crash or a reboot; for that, run it
as a service ([Linux](docs/deployment/linux-deployment.md),
[macOS](docs/deployment/macos-deployment.md)).

| Endpoint | |
|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | Streaming (SSE, `stream_options.include_usage`) or not; `max_tokens`, `temperature`, `top_k`, `top_p`, `seed`, `stop`. Scheduling: `priority` (`low`, `normal`, `high`), `timeout` (seconds, queue included), `user` (the client, for fairness). Refused, not ignored: `n > 1`, tools, logprobs, penalties |
| `GET /v1/models`, `GET /v1/models/{id}` | The loaded models |
| `GET /health`, `GET /metrics` | Liveness; Prometheus metrics (below) |
| `GET /v1/system` | Hardware, each model's memory (plan, ledger, reserved KV, prefix cache, free slots, queue) and state |
| `POST /v1/models/load` `{"model": ID}`, `POST /v1/models/unload` `{"model": ID}` | With `--admin-token` only. Concurrent loads share one load. `POST /v1/admin/models` and `DELETE /v1/admin/models/{id}` are aliases |
| `GET /v1/admin/models/installed` | With `--admin-token` only. Every model under `--dir`, loaded or not, and the ids serving each |
| `GET /v1/admin/models/search`, `POST /v1/admin/models/pull`, `/v1/admin/jobs` | With `--admin-token` only. Search Hugging Face and download into the first `--dir`, as a job the client polls, cancels or retries ([docs/serving/http-api.md](docs/serving/http-api.md#model-downloads)) |

| Option | Default | |
|---|---|---|
| `--config FILE` | `$QUBIVEX_CONFIG` | A TOML file with a `[serve]` table of these settings (below) |
| `--listen ADDR` | `127.0.0.1:8080` | Anything but loopback is refused without an API key (`--api-key` or named keys) or `--allow-unauthenticated` |
| `--api-key KEY` | `$QUBIVEX_API_KEY` | A key shared by every client, required as a bearer token on `/v1` when set. Named keys (below) tell clients apart |
| `--admin-token T` | `$QUBIVEX_ADMIN_TOKEN` | Enables the admin endpoints |
| `--allow-unauthenticated` | off | Serve beyond loopback with no API key |
| `--rate-limit N` | unlimited | Requests per minute each client address may make to `/v1`; more get a 429 with `retry-after`. `/health` and `/metrics` are never limited |
| `--rate-limit-burst N` | `--rate-limit` | Requests a client may make at once after being idle |
| `--cors-origin O` | none | An origin browsers may call from, such as `https://app.example.com`, or `*` (repeatable) |
| `--max-body-bytes N` | 4194304 | A larger request body gets a 413 |
| `--max-prompt-tokens N` | the context | A longer prompt (after the chat template) gets a 400 |
| `--max-generation-tokens N` | the context | A larger `max_tokens` gets a 400 |
| `--max-concurrent N` | 4 | Generations per model at once; more wait up to `--queue-timeout` (30 s), then 429 |
| `--max-queue N` | 32 | Requests per model that may wait; more get a 429 at once |
| `--memory-policy queue\|refuse` | `queue` | When a request's memory is not free yet: wait for it, or answer 503 |
| `--stall-timeout S` | 30 | End a stream the client has stopped reading |
| `--shutdown-grace S` | 30 | How long running requests get to finish at shutdown, before they stop |
| `--prefix-cache-mb N` | 0 | Finished KV to keep per model, so a prompt that repeats a prefix (a chat's earlier turns) skips it. Same tokens; reported as `usage.prompt_tokens_details.cached_tokens`. Not shared between `user` values (ADR-016) |
| `--default-max-tokens N` | 512 | When a request does not set `max_tokens` |
| `--request-timeout S` | 600 | A generation then ends with `finish_reason: "length"` |
| `--log-format text\|json\|off` | `text` | The log on standard error. `json` is one object per line |
| `--no-metrics` | off | Do not serve `GET /metrics` (it answers 404) |
| `--no-context-management` | on | Refuse requests longer than the model's context with a 400, instead of preparing them to fit (older turns condensed into quoted excerpts, long documents cut to their relevant blocks). Requests that fit are never changed. See [Context management](docs/serving/context-management.md) |
| `--context-store DIR` | memory | Keep notes on condensed turns in files, so the next turn reuses them after a restart (`--context-store-mb`, `--context-store-days`, `--context-note-share`) |
| memory, device, `--context`, `--threads` | as `qubivex run` | Per model |

Each conversation has its own KV cache and runs only when the memory plan can hold every
live conversation's KV with one expert slot per layer; until then it waits in the queue.
Priorities decide who starts next, and a waiting request gains priority as it ages. Forward
passes of running conversations take turns, first come first served, and long prompts run
in chunks, so one request cannot hold the others up for long. A client that disconnects
cancels its generation within one chunk or one token. Errors follow OpenAI's shape, carry
the `x-request-id`, and never contain file paths. ADR-015 has the concurrency model.

Ctrl-C (SIGINT) and SIGTERM, which `docker stop` and systemd send, both start the same
drain: the listener closes, running requests get `--shutdown-grace` to finish, and the
process exits with status 0. The full reference is
[`docs/serving/http-api.md`](docs/serving/http-api.md).

**Metrics.** `GET /metrics` is Prometheus text. It needs no key, so keep it off the public
network. Per model (`model` label) unless noted:

| What | Series |
|---|---|
| Time to first token, total latency, scheduler wait | `qubivex_time_to_first_token_seconds`, `qubivex_generation_duration_seconds`, `qubivex_queue_wait_seconds` (histograms, from the request's arrival) |
| Inter-token latency | `qubivex_inter_token_seconds` (histogram) |
| Prompt and generation speed | `qubivex_prompt_tokens_per_second`, `qubivex_generation_tokens_per_second` (histograms, one observation per generation) |
| Model load time | `qubivex_model_load_seconds` (histogram; loads through the admin endpoint) |
| Memory | `qubivex_memory_{dense,expert_cache,kv,activations}_bytes`, `qubivex_memory_budget_bytes`, `qubivex_kv_reserved_positions`; for the process, `qubivex_process_resident_bytes` and `qubivex_process_peak_resident_bytes` |
| Expert cache | `qubivex_expert_cache_{hits,loads,evictions}_total` (hit rate is hits over hits plus loads), `qubivex_expert_cache_bytes` |
| Disk | `qubivex_expert_read_bytes_total` (its rate is the read throughput), `qubivex_expert_load_wait_seconds_total` (over loads: the load latency), `qubivex_expert_read_{retries,timeouts}_total` |
| Serving | `qubivex_generations_active`, `qubivex_queue_depth`, `qubivex_generation_slots_free`, `qubivex_queue_{granted,rejected}_total`, `qubivex_generations_{cancelled,timed_out,failed}_total`, `qubivex_batch_{passes,steps}_total` |
| Requests and tokens, server-wide | `qubivex_requests_total{endpoint,status}`, `qubivex_http_request_duration_seconds{endpoint}`, `qubivex_prompt_tokens_total`, `qubivex_generated_tokens_total` |
| Retained KV | `qubivex_prefix_cache_*` |

Not measured: peak VRAM (Metal shares host memory, and there is no CUDA backend yet) and
memory fragmentation. On macOS the peak resident size is the highest value a scrape has
read, because the kernel's own figure needs FFI.

**Logs.** One line per event on standard error. With `--log-format json`:

```json
{"ts":"2026-11-10T01:14:46.414Z","level":"info","event":"generation_finished","request_id":"req-6af27006-1","model":"olmoe-tiny","sequence_id":1,"finish":"length","prompt_tokens":18,"cached_tokens":0,"completion_tokens":6,"ttft_ms":30.149,"tokens_per_second":1185.95,"duration_ms":34.387}
```

Events: `request` (every API request: endpoint, status, duration and the error code if
any), `generation_started`, `generation_finished`, `generation_failed`, `model_added`,
`model_load_started`, `model_loaded`, `model_load_failed`, `model_unloaded`,
`model_not_found`, `server_started`, `server_stopping`, `server_stopped`,
`serving_without_api_key`, `generation_panicked` and `internal_error`. Lines about a
generation carry the request id, the model id and a sequence id (the generation's number
among those the server has admitted). No line holds a prompt, a message or generated
text: a line is built only from ids, counts, durations and codes. `internal_error` and
`model_not_found` add the runtime's own description, which may name a file and is never
sent to the client.

Settings come from, highest first: a flag, its environment variable, the config file, then
the default. In the file each key is the flag's name with `_` for `-`, and the repeatable
flags are lists named `models`, `dirs` and `cors_origins`; flags given on the command line
replace the file's list. Unknown keys are errors, everything is checked before a model
loads, and a file holding `api_key`, `admin_token` or `client_keys` must not be readable by other users
(`chmod 600`).

```toml
[serve]
listen = "0.0.0.0:8080"
models = ["olmoe-1b-7b-0125-instruct"]
api_key = "sk-local"
rate_limit = 120
cors_origins = ["https://app.example.com"]
max_prompt_tokens = 8192
queue_timeout = 30
```

The rate limit counts by peer address (an IPv6 client by its /64), so behind a reverse
proxy every client shares one allowance, unless clients have named keys.

**Named keys** give each client its own key (ADR-013 amendment 7). `qubivex keys new
CLIENT [--rate-limit N]` prints a key once, and a table to add to the config file; the
server keeps only the key's SHA-256. A request with a named key is rate-limited under that
key (its own `rate_limit`, else the server's), counts as that client for fairness whatever
`user` it sends, and never shares retained KV with another client. The log's
`generation_started` line names the client. `qubivex keys hash` hashes a key made
elsewhere, read from standard input. Keys change with a restart.

```toml
[[serve.client_keys]]
client = "billing-app"
key_sha256 = "…"   # from qubivex keys new
rate_limit = 600   # optional, with rate_limit_burst
```

With `--prefix-cache-mb`, a finished conversation's KV is kept, and the next request from
the same `user` that starts with the same tokens copies it instead of running them again. On
OLMoE-1B-7B a chat's second turn of 714 tokens took 0.57 s instead of 6.59 s, with the same
text. A request that needs the memory takes it back first, and so does memory pressure.

### `qubivex system [--json]`

Prints the hardware profile and the resources available right now:

- the OS and kernel;
- the CPU model, logical and physical cores, and core tiers. The **compute team** is
  every physical core outside the slowest tier: on a CPU with efficiency cores, a
  barrier-synchronised team runs at the pace of its slowest thread;
- run-time SIMD features (for example `avx2`, `neon`, `i8mm`) and NUMA nodes;
- total RAM, the **cgroup limit** when running in a container, and RAM free now. Inside
  a container, the cgroup's room is what counts, not the machine's free memory;
- one line per GPU backend: devices found, or why it is unavailable;
- mounted filesystems with type, SSD/HDD/network and capacity.

A value that cannot be determined is shown as `unknown (reason)`, never as zero. With
`--json`, every such value is `{"known": ...}` or `{"unknown": "reason"}`. GPU probes
run in a child process with a timeout, so a broken driver cannot hang the command.

### `qubivex doctor --storage [--path DIR] [--size-mib N] [--json]`

Measures the filesystem that holds `DIR` (default: the current directory). This is
where expert loading time comes from. It writes a scratch file of `N` MiB (default
1024), then measures:

- a sequential read that bypasses the page cache (`O_DIRECT` on Linux, `F_NOCACHE` on
  macOS), in 8 MiB requests;
- random 4 MiB uncached reads (median and 90th percentile), about the size of one expert;
- a buffered sequential read with the file evicted from the cache;
- the direct-I/O gain, the uncached rate divided by the buffered rate.

It refuses to run unless the scratch file plus 1 GiB fits in the free space, and it
removes the scratch file afterwards, even on error.

### `qubivex models list [--dir DIR]... [--json]`

Lists every model directory (a directory holding `manifest.json`) found in each model
directory or one level below it. Every model is fully validated, and a broken model is
listed with its error instead of being skipped.

Model directories, in order of precedence:

1. `--dir DIR` (repeatable);
2. `QUBIVEX_MODELS_DIRS`, `:`-separated;
3. `~/.qubivex/models`.

### `qubivex models inspect <ID|DIR> [--dir DIR]... [--json] [--tensors]`

Shows a model's dimensions, byte breakdown, files, dtypes, tensor counts by role and its
parsed architecture config. The byte breakdown covers routed experts (streamable) versus
dense (resident), and the largest single expert, which is the unit the expert cache
moves. `--tensors` lists every tensor with its dtype, shape and role. `<ID>` is
looked up in the model directories; a path to a model directory also works.

### `qubivex models analyse <ID|DIR> [options]`

Says whether a model can run on this machine, and what it would take:

```bash
qubivex models analyse olmoe-1b-7b-0125-instruct
qubivex models analyse olmoe-1b-7b-0125-instruct --ram-budget 2GiB --ctx 8192 --json
```

The verdict is one of: everything in RAM, runs while reading some experts from disk, or
does not fit. It lists the RAM to start, to reach the context, and to keep every expert
cached, then this machine's RAM and what each backend would do. It reads only headers and
changes nothing. "Does not fit" is an answer, so the command still exits 0; scripts should
read `assessment.verdict` from `--json`. It takes the options of `qubivex plan`, which shows
the placement behind the verdict. `analyze` also works.

### `qubivex models verify <ID|DIR> [--record] [--threads N]`

Checks every file against the checksums in its manifest, then every expert against
`experts.qvxsum`, which it records if there are none. `--record` records both again from
the files as they are, after replacing them on purpose; nothing else accepts a changed
file. `qubivex models validate` is an alias.

### `qubivex models migrate <ID|DIR> [--write] [--no-checksums]`

Brings a manifest up to the current schema (1.1), adding the source from the registry and
the size and checksum of every file. Prints the result unless given `--write`, which
replaces `manifest.json` and reads every file once. A checksum already recorded stays, so
migrating cannot hide a file that changed. Models keep working without this: 1.0 manifests
load as they are.

### `qubivex models import <DIR|FILE.gguf> [options]`

Writes a `manifest.json` for a checkpoint:

| Option | Meaning |
|---|---|
| `--id ID` | Model id used on the command line (default: the directory or file name, sanitised) |
| `--name NAME` | Display name |
| `--set KEY=VALUE` | A config value the checkpoint does not record, by its `config.json` name (repeatable). `VALUE` is parsed as JSON when possible (`true`, `1e-6`), otherwise taken as a string |
| `--write` | Write `manifest.json` next to the weights instead of printing it |
| `--force` | Replace an existing `manifest.json` |

The importer finds the weight files: a `model.safetensors.index.json`, all
`*.safetensors`, or a single `.gguf`. It then tries each architecture
(`transformer_moe`, then `transformer_dense`), tensor-name layout, q/k-norm mode and
(for `transformer_dense`) q/k/v biases, and
keeps the first combination under which every tensor validates. If none does, it
reports the problems of the closest candidate. A tied output head reads the embedding;
a copy of it stored under the head's name is listed in `overrides.ignore_tensors`. It records shard sizes,
which are checked at every load, and the dominant dtype. With `--write` it also records
each file's checksum and the per-expert checksums, unless given `--no-checksums`.

### `qubivex models search <QUERY> [--limit N] [--json]`

Finds models on Hugging Face, most downloaded first.

### `qubivex models pull <OWNER/NAME> [options]`

Downloads a model and installs it, with no other tools needed:

```bash
qubivex models pull Qwen/Qwen3-0.6B
qubivex models pull owner/Model-GGUF --file Model-Q4_K_M.gguf --set norm_topk_prob=false
```

Only the files a model needs are fetched, each is checked against its published checksum,
and the model appears in the models directory only when complete. If a pull is interrupted,
the same command continues it. A repository with several weight files needs `--file`.

| Option | Meaning |
|---|---|
| `--file PATH` | A file to fetch, by its path in the repository (repeatable) |
| `--revision REV` | A branch, tag or commit. The exact commit is recorded either way |
| `--id ID`, `--name NAME` | The model id and display name |
| `--set KEY=VALUE` | A config value the checkpoint lacks, as for `models import` |
| `--dir DIR` | The models directory to install into |
| `--concurrency N` | Files fetched at once (default 4) |

Private and gated models read `HF_TOKEN`, or the token `hf auth login` saved; there is no
token flag, because arguments show up in process listings. `HF_ENDPOINT` selects a mirror.

### `qubivex models remove <ID> [--dir DIR]... [--yes]`

Deletes a model from its models directory. Without `--yes` it only says what would be
deleted. It refuses symbolic links and models outside the directory's top level, and
does not check whether a running server has the model loaded.

### `qubivex models architectures`

Lists the architectures this build supports and what each executes: weight formats,
inputs, position scheme and RoPE scalings, norms, attention options and FFN strategies.
It ends with the weight formats each backend has kernels for.

## Model manifests

A model directory holds the weights, `config.json` (for SafeTensors) and a
`manifest.json`. The manifest **does not repeat dimensions**: those are read from
`config.json` or the GGUF metadata. It names the files and the architecture, and adds
only what the checkpoint does not say. A manifest for a SafeTensors checkpoint:

```json
{
  "schema_version": "1.0.0",
  "model": { "id": "qwen3-moe-tiny", "name": "Tiny Qwen3-MoE-style fixture" },
  "architecture": {
    "id": "transformer_moe",
    "version": "1.0.0",
    "config": { "tensor_names": "hf_fused", "qk_norm": "per_head" }
  },
  "weights": {
    "format": "safetensors",
    "shards": [{ "path": "model.safetensors", "size": 365960 }],
    "config": "config.json"
  },
  "tokenizer": { "kind": "huggingface", "path": "tokenizer.json" },
  "quantization": "bf16"
}
```

| Field | Purpose |
|---|---|
| `schema_version` | Manifest schema version. This build reads `1.x.x` |
| `model.id` | Stable id: `a-z`, `0-9`, `.`, `_`, `-`; up to 128 characters |
| `architecture.id` / `version` | A registered architecture. Accepted when the major version matches and the minor is not newer than the build's |
| `architecture.config` | Architecture options the checkpoint does not declare (below) |
| `weights.format` | `safetensors` or `gguf` (a GGUF model has exactly one shard and no `config`) |
| `weights.shards[]` | Paths relative to the model directory. Optional `size` (checked at load) and `sha256` |
| `tokenizer` | `{"kind": "huggingface", "path": "tokenizer.json"}` or `{"kind": "gguf"}` |
| `context_length`, `capabilities`, `quantization` | Optional metadata |
| `overrides.config` | Values missing from `config.json` / GGUF metadata. A value the checkpoint also states must agree with it |
| `overrides.ignore_tensors` | Tensors present in the files but deliberately unused |

**`transformer_moe` options** (`architecture.config`):

| Key | Values | Default |
|---|---|---|
| `tensor_names` | `"hf"` (one tensor per expert, as released Hugging Face checkpoints), `"hf_fused"` (stacked experts, as newer `transformers` saves), `"gguf"` (standard GGUF names), or `{"base": <preset>, "<slot>": "<pattern>"}` to rename individual tensors, with `{L}` for the layer and `{E}` for the expert | `"hf"` for SafeTensors, `"gguf"` for GGUF |
| `qk_norm` | `"none"`, `"full"` (one norm across all heads), `"per_head"` | `"none"` |
| `router_scoring` | `"softmax"`, `"sigmoid"` | `"softmax"` |

Manifests are strict. Unknown fields, absolute paths, `..` and a schema or architecture
version this build does not implement are all errors. The full JSON Schema is in
[`docs/model-support/manifest.schema.json`](docs/model-support/manifest.schema.json).

**Trust order.** Tensor headers, checked against the real file sizes, take precedence
over the config, which takes precedence over the manifest. At load, QUBIVEX lists every
missing tensor, wrong shape and unexpected tensor in one error. A wrong manifest fails
loudly instead of producing wrong numbers.

## Embedding the runtime

`qubivex-runtime` works inside another Rust program, with no server, CLI or async runtime.
Share one `Arc<Engine>` and give each request a thread:

```rust
let meta = ModelMetadata::load(&dir, &ArchitectureRegistry::with_builtins())?;
let engine = Engine::load(meta, EngineOptions::default())?;
let request = GenerationRequest::new(Prompt::Text("Hello".into()));
engine.run_request(&request, &AtomicBool::new(false), |event| {
    if let GenerationEvent::Text(piece) = event {
        print!("{piece}");
    }
    true // false stops the generation
})?;
```

A complete program is in
[`crates/qubivex-runtime/examples/embed.rs`](crates/qubivex-runtime/examples/embed.rs).

## Supported models and formats

**Architectures:**
- `transformer_moe`, a decoder-only transformer with RMSNorm, RoPE attention (MHA, GQA
  or MQA, optional q/k norm) and routed SwiGLU experts in every layer, with softmax or
  sigmoid routing and optional top-K renormalisation.
- `transformer_dense`, the same attention (plus optional q/k/v projection biases) with
  one dense SwiGLU FFN in every layer. The
  forward pass shares the embedding, attention, KV cache and head with
  `transformer_moe`; only the FFN differs. It runs on the CPU; on Metal its matmuls are
  placed one by one (same bits, slower than the CPU for now).

| Model family | Status |
|---|---|
| OLMoE (for example `allenai/OLMoE-1B-7B-0125-Instruct`) | Supported by configuration in per-expert SafeTensors, stacked SafeTensors and GGUF layouts. Validated on tiny checkpoints and on the full-size Q4_K_M GGUF |
| Qwen3-MoE (for example `Qwen/Qwen3-30B-A3B`) | Supported by configuration in per-expert and stacked SafeTensors layouts. Tested on tiny checkpoints; not yet on a full-size one |
| Dense Qwen3 (for example `Qwen/Qwen3-0.6B`) | `transformer_dense` by configuration (per-head q/k norm, GQA, tied head). Validated on the full-size bf16 SafeTensors checkpoint: 32 greedy tokens equal transformers', logits within 1.2e-5 |
| Dense Qwen2 / Qwen2.5 (for example `Qwen/Qwen2.5-0.5B-Instruct`) | `transformer_dense` by configuration (q/k/v biases found by the importer, GQA, tied or separate head). Validated on the full-size Qwen2.5-0.5B-Instruct bf16 SafeTensors checkpoint: 32 greedy tokens, logits within 1.1e-5, chat template text and ids, and a chat reply equal transformers'; Metal and Vulkan give the CPU's tokens. GGUF files of this family need `tokenizer.json` (their GGUF pre-tokenizer is not rebuilt yet) |
| Dense Llama-style (no q/k norm, GQA, tied or separate head), including Llama 3.x with `llama3` RoPE scaling | `transformer_dense` by configuration. Tested on a tiny checkpoint and on Llama-3.2-3B against transformers |
| Shared-expert or partly dense MoE (Qwen2-MoE, DeepSeek, GLM) | Refused with a clear message for now |
| Output-projection or FFN biases, non-SiLU activations, RoPE scaling other than `llama3` (YaRN, linear, dynamic, multimodal RoPE and similar, in `rope_scaling` or `rope_parameters`), sliding-window attention | Refused with a clear message for now |

**Containers:** SafeTensors (single file or sharded with `model.safetensors.index.json`)
and GGUF v2/v3, little-endian, single file.

**Dtypes:** `f32`, `f16`, `bf16`, and the GGML block types `Q4_0`, `Q4_1`, `Q5_0`,
`Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` and `Q8_K`. I-quants (`IQ*`)
are not supported yet.

Adding a model family that fits `transformer_moe` or `transformer_dense` takes a
manifest, not code. A new
mechanism (for example multi-head latent attention) is a new architecture registered
with `ArchitectureRegistry`, and runtime code does not change.

## Design principles

These invariants are enforced by tests and CI
([`docs/architecture/QUBIVEX_DESIGN.md`](docs/architecture/QUBIVEX_DESIGN.md)):

1. **Placement decides speed, never bits.** Outputs are identical whatever the cache
   capacity or the device an expert ran on.
2. **Prediction never routes.** Prefetching may read router state, never change it.
3. **No model names in shared code.** `cargo xtask check` rejects model-family names in
   `crates/` and `apps/`. Models are described only by manifests.
4. **Lossy is opt-in and named.**
5. **Untrusted inputs are validated, never repaired.**
6. **Errors fail the request, not the process.**

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1 | Rust workspace, core types, CI. ADR-002 tensor-engine decision: own kernels, no Candle | Done |
| 2 | Hardware detection, `qubivex system`, `qubivex doctor --storage` | Done |
| 3 | Model containers, manifest, architecture registry, validation, `qubivex models` | Done (checked on the real OLMoE-1B-7B Q4_K_M GGUF) |
| 4 | CPU inference prototype: kernels, tokenizer, a minimal expert store, generation | Done: matches `transformers` to under 1e-6 relative; identical output at every expert-cache size |
| 5 | Memory planner: fits the model to RAM, VRAM and cgroup limits | Done |
| 6 | Full expert streaming: tiered cache, I/O pool, packed expert files | Done |
| 7 | Predictive expert prefetching | Router lookahead and the disk-saturation throttle done; off by default |
| 8 | GPU backends: CUDA, Vulkan, Metal | Metal slices 1–6 done (bit-identical; 1.4× the CPU at decode, 2× at prefill); Vulkan bit-identical but slower than the CPU (ADR-019); CUDA blocked on hardware |
| 9 | OpenAI-compatible HTTP server and serving | Done: `qubivex serve` (ADR-013); the OpenAI SDK works against real models |
| 10–11 | Hardening, packaging, documentation | Done: limits, metrics and logs on the gateway; a Docker image; deployment runbooks and the documentation set under [`docs/`](docs/README.md) |

The phase plan, exit criteria and risks are in
[`docs/architecture/MIGRATION_PLAN.md`](docs/architecture/MIGRATION_PLAN.md).
Current progress and test results are in
[`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md).

## Repository layout

```text
apps/cli/                 the `qubivex` binary (logic in lib.rs; main.rs is thin)
crates/qubivex-core/      ids, Bytes, DType and GGML block sizes, Shape, config types
crates/qubivex-hardware/  hardware profile, resource snapshots, storage measurement
crates/qubivex-model/     SafeTensors/GGUF readers, tensor index, manifest,
                          architecture registry, transformer_moe/dense, discovery, import
crates/qubivex-tokenizer/ tokenizers and chat templates
crates/qubivex-compute/   tensors, views, the backend trait
crates/qubivex-backend-*/ CPU (lossless SIMD kernels) and Metal backends
crates/qubivex-arch/      the forward pass (shared decoder, MoE or dense FFN), KV cache
crates/qubivex-expert-stream/  expert store: pools, leases, I/O threads, prefetch
crates/qubivex-memory/    footprint, memory planner, ledger, pressure monitor
crates/qubivex-runtime/   the engine: loading, generation, admission
crates/qubivex-api/       the OpenAI-compatible HTTP gateway (`qubivex serve`)
crates/qubivex-scheduler/ who runs and when: bounded queue, priorities, memory admission
crates/qubivex-kv-cache/  which retained KV a prompt can reuse: prefix index, budget, LRU
xtask/                    repository checks and fixture generator (`cargo xtask ...`)
fixtures/models/          tiny generated models used by tests and the quick start
spikes/                   standalone experiments (ADR-002 tensor-engine benchmark)
docs/                     architecture, runtime, model management, serving, deployment,
                          performance, decisions (ADRs), guidelines
Dockerfile                the server image
```

Crates are added in the phase that first gives them tested code (ADR-001). A dependency
rule (`cargo xtask check-deps`) keeps the layering one-way: for example, the model crate
never depends on compute backends.

## Development

```sh
cargo test --workspace                                   # every test
cargo clippy --workspace --all-targets -- -D warnings   # lints (CI treats warnings as errors)
cargo fmt --all --check
cargo xtask check                                        # dependency rules, model-name guard, fixtures
cargo deny check                                         # advisories, licences, sources (needs cargo-deny)
```

CI runs all of these on Linux x86-64 and macOS arm64, plus a build and test on the
minimum supported Rust version, 1.88.

**Fixtures.** `fixtures/models/` is generated deterministically by
`cargo xtask gen-fixtures`, and `cargo xtask check` fails if the committed files drift
from the generator. After changing the generator, regenerate and commit.

**Tests against real checkpoints** are opt-in, so CI stays offline:

```sh
QUBIVEX_REAL_MODEL_FILES=/path/a.safetensors:/path/b.gguf \
QUBIVEX_REAL_MODEL_DIRS=/path/to/model-dir \
cargo test -p qubivex-model --test real_files -- --nocapture
```

**Guidelines.** Read [`docs/development/RUST_GUIDELINES.md`](docs/development/RUST_GUIDELINES.md)
before contributing. In short:

- domain errors with `thiserror`, and no `unwrap` outside tests;
- checked arithmetic for every size derived from a file;
- `unsafe` only in the designated crates, each block with a `// SAFETY:` comment;
- no model names in shared code.

Architectural changes go through an ADR in [`docs/decisions/`](docs/decisions).

## Documentation

The index is [`docs/README.md`](docs/README.md), which also lists everything that is
not supported.

| Document | Contents |
|---|---|
| [`docs/architecture/`](docs/architecture/overview.md) | Overview, workspace structure, dependency rules, concurrency model |
| [`docs/runtime/`](docs/runtime/inference-engine.md) | The inference engine, tensor engine, MoE routing, expert streaming, memory planner, KV cache |
| [`docs/model-management/`](docs/model-management/model-lifecycle.md) | Downloads, the manifest, the registry, the model lifecycle |
| [`docs/serving/`](docs/serving/http-api.md) | The HTTP API with real payloads, OpenAI compatibility, streaming, the scheduler, concurrent inference |
| [`docs/deployment/`](docs/deployment/linux-deployment.md) | Local development, Linux and macOS deployment, production operations |
| [`docs/performance/`](docs/performance/BENCHMARKING.md) | Benchmarking, memory profiling, the optimisation guide |
| [`QUBIVEX_DESIGN.md`](docs/architecture/QUBIVEX_DESIGN.md) | Architecture, invariants, crate layering, core interfaces |
| [`MIGRATION_PLAN.md`](docs/architecture/MIGRATION_PLAN.md) | Phases, exit criteria, reference model, risks |
| [`COLIBRI_ANALYSIS.md`](docs/architecture/COLIBRI_ANALYSIS.md) | What QUBIVEX keeps, and changes, from Colibri |
| [`docs/decisions/`](docs/decisions) | ADR-001 to ADR-017: workspace, compute, registry, manifest, planner, streaming, backends, cache, descriptors, precision, device execution, gateway, downloads, scheduler, KV, batching |
| [`ADR-002-SPIKE.md`](docs/performance/ADR-002-SPIKE.md) | Kernel benchmarks against Candle and Colibri |
| [`COLIBRI-OLMOE-BENCHMARK.md`](docs/performance/COLIBRI-OLMOE-BENCHMARK.md) | End-to-end decode against Colibri `olmoe` on OLMoE-1B-7B Q4_K_M |
| [`manifest.schema.json`](docs/model-support/manifest.schema.json) | Manifest JSON Schema |
| [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) | What is done, deviations, test results |

## Acknowledgements

QUBIVEX builds on the design and measurements of
[Colibri](https://github.com/JustVugg/colibri) by its authors (Apache-2.0). The expert
streaming approach, the cgroup and memory measurements, and many lessons recorded in
Colibri's history shaped this design. Reference models come from the
[OLMoE](https://huggingface.co/allenai) and [Qwen](https://huggingface.co/Qwen) teams.

## License

The workspace is declared as Apache-2.0 in `Cargo.toml`. A `LICENSE` file with the full
text has not been added to the repository yet.
