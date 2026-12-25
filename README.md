# Apollo

Bare llama.cpp with the conveniences of Ollama.

Your apps talk to llama.cpp's own `llama-server`, with nothing in between: the full OpenAI-compatible API, every
llama.cpp option, and its speed. Apollo is the manager around it:

- **Headless:** `apollo serve` starts the server in the background, `apollo stop` ends it.
- **Models load and unload themselves:** a model loads when a request names it and is unloaded completely after it has
  been idle (5 minutes by default). Only one model is loaded at a time unless you allow more.
- **Plug and play:** `apollo pull owner/repo` downloads a GGUF model from Hugging Face, with its vision projector when it
  has one, and its multi-token prediction (MTP) head when it has one (switched on, for faster writing), and looks up its recommended settings: the sampling in the model's `generation_config.json`, and over it the
  sampling its makers recommend in the model card (thinking mode for general tasks, when the card lists several), with
  the line it came from (`apollo show`). Split models kept in a folder per quantization are found too. Anything
  undocumented is left to llama.cpp's defaults and the settings in the model file itself.
- **Thinking levels, known before a model runs:** when a model is pulled, Apollo reads the thinking levels its own
  chat template names (in the GGUF's metadata) and the one it uses unasked, and reports them to apps
  (`GET /models` on the port after llama-server's, the same shape as Ollama's `thinking`: `{"values": [...],
  "default": "..."}`), so an app can offer each model's real levels without loading it. `apollo show` lists them.
- **An engine you can update:** `apollo engine update` installs the newest official llama.cpp release built for your
  hardware, checks that it starts and sees your GPU before using it, and keeps earlier builds to switch back to.
  `apollo engine build` compiles llama.cpp here instead, for exactly your GPU.

Apollo uses llama-server's router mode: `llama-server` serves every model, starting one process per model as needed.
Ollama (https://github.com/ollama/ollama) served as the documented example of what such a tool should do.

## Requirements

- Linux on x86-64, with systemd for the service.
- Rust 1.85 or newer, to build Apollo.
- For `apollo engine update` (official llama.cpp builds): an NVIDIA driver for CUDA, or Vulkan, or neither for CPU.
- For `apollo engine build` (llama.cpp from source): `git`, `cmake`, a C++ compiler, and for NVIDIA GPUs the CUDA
  toolkit (`nvcc`).

## Install

```sh
git clone https://github.com/OhPorty/Apollo-Engine.git apollo
cd apollo
cargo build --release
./install.sh               # apollo in every terminal, and its server from boot (asks for sudo)
apollo engine update       # llama.cpp for your hardware
apollo pull unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL
```

## Defaults

Apollo gives llama-server these settings for every model; `[defaults]` in config.toml goes over them. Each was measured
on an RTX 2060 (6 GB) with Qwen3.6-35B-A3B against Ollama running the same model with the same test:

| Setting | Why |
|---|---|
| `parallel = 1` | one conversation slot: it gets the whole window and its own prompt cache |
| `no-mmproj-offload = true` | the vision encoder runs on the CPU; on the GPU it takes ~1 GB that llama-server's fitting otherwise gives to the model: writing went from 21 to 32 tokens/s, and an image turn took no longer overall |
| `spec-draft-backend-sampling = true` | drafted tokens are sampled on the GPU |
| `spec-draft-n-max = 2` | for models that draft (an MTP head): 2 wrote fastest of 2, 3 and 4 |

With them, through each one's API, same model (Q4_K_M with its MTP head), same prompts, 64k window:

| | Ollama 0.40.19 | Apollo (llama.cpp b12911) |
|---|---|---|
| reading a 23k-token prompt | 189 tokens/s | 250 tokens/s |
| writing (long prompt / code / tool call / image) | 25.4 / 26.6 / 30.5 / 27.6 tokens/s | 29.9 / 29.3 / 31.7 / 29.1 tokens/s |

## Use

```sh
apollo engine update                                       # install llama.cpp
apollo serve                                               # start the server (http://127.0.0.1:11435)
apollo pull unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL        # download a model (quantization optional)
apollo list                                                # downloaded models
apollo show qwen3.6                                        # a model's files and settings, and where they come from
```

Then point any OpenAI-compatible client at `http://127.0.0.1:11435/v1`, with the model's full name
(`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL`) as the model. llama-server's web interface is at `http://127.0.0.1:11435`.

| Command | |
|---|---|
| `apollo serve [--foreground]` | start the server (in the background, or in the foreground for systemd) |
| `apollo stop` | stop it and unload every model |
| `apollo status` | the llama.cpp build in use, the server, loaded models |
| `apollo key [--new]` | the key apps send once other computers can reach the server (`host` in config.toml); `--new` replaces it (restart the server, then give apps the new one) |
| `apollo pull owner/repo[:QUANT]` | download a model; it asks first (see below). Again on a downloaded model, it updates it: whatever changed on Hugging Face since is downloaded (nothing else), it asks again with the last answers as the defaults, and refreshes its settings |
| `apollo list` / `apollo ps` | downloaded / loaded models |
| `apollo top [-n secs]` | loaded models, system RAM and GPU memory, redrawn every second until Ctrl+C (like `watch -n 1 apollo ps`) |
| `apollo show <model>` | files, settings and their sources |
| `apollo load <model>` / `apollo unload <model>` | load now / unload now |
| `apollo rm <model>` | delete a downloaded model |
| `apollo engine update [--tag bNNNN]` | install the newest (or a given) official llama.cpp build and use it |
| `apollo engine build [--tag bNNNN]` | build llama.cpp from source for this GPU and use it |
| `apollo engine list` / `use <build>` / `rm <build>` | installed builds; switch; remove |

`apollo pull` asks before it downloads anything, each question with a default that Enter takes:

- the quantization, when none is named (sizes shown);
- whether to download the vision projector, and whether to use multi-token prediction, when the model has them;
- which n-gram table, for a model with one (Qwen4's "engram") whose repository also offers it at other precisions:
  the one the model comes with, or another. When the model keeps its table in a part of its own (Qwen4's part 2 of
  2), the one chosen is put in that part's place before the model downloads, renumbered as that part, so the one
  it came with is never downloaded; such a model gets `offline = true`, so a load doesn't fetch it after all (only
  `apollo pull` downloads its files). Otherwise the one chosen goes to `tables/` and is given with `--ple`. Every
  n-gram table is read from the SSD as the model needs it (`lazy-mode = on`), never held in RAM or VRAM, so a more
  precise table costs disk space, not memory;
- how many loops, for a looped model (Nemotron-Labs Dory2.0): one that runs a shared block of layers several times
  for each token, more loops for more accuracy at more compute. The answer is 1 up to the most the model was trained
  for (its file's `loop_conditioning.max_loops`, else its `num_loops`), the file's own count by default, and is
  given to llama-server as `override-kv = <arch>.num_loops=int:N`;
- the KV cache's precision: f16 (llama.cpp's default), q8_0 (half the memory) or q4_0 (a quarter).

The answers are kept in `models.toml` and shown by `apollo show`. Flags answer ahead: `--no-vision`, `--no-mtp`,
`--table Q8_0` (or `bundled`), `--loops 2`, `--kv q8_0`; `--yes` asks nothing and takes the defaults, as does a pull without a
terminal (a script).

A model can be named by any part of its name that matches only one model (`apollo show qwen3.6`).

## Files

Everything lives in `~/.apollo` (or `$APOLLO_HOME`):

| | |
|---|---|
| `config.toml` | your settings: where it listens (`host`), port, idle time, how many models at once, a Hugging Face token, llama-server settings for every model (`[defaults]`) or for one (`[models."owner/repo:QUANT"]`). Written with explanations the first time, never rewritten. |
| `api-key` | the key every request needs once `host` lets other computers in (`"0.0.0.0"` for your network): made on first use, readable by you only; `apollo key` prints it. Send it as `Authorization: Bearer <key>`, to llama-server and to the port after it (windows, thinking levels) |
| `models.toml` | the recommended settings Apollo found for each model, with their sources |
| `presets.ini` | generated from the two for llama-server |
| `engines/` | installed llama.cpp builds; `current` points at the one in use |
| `tables/` | n-gram tables given with `--ple` (for a model whose table isn't a part of its own); one no model uses any more is removed |
| `models/` | downloaded models, in llama.cpp's own cache layout; files a newer download of the same model replaced are removed after each pull and when the server starts |
| `logs/apollo.log` | the server's log |

## Building

```sh
cargo build --release      # the binary is target/release/apollo
cargo test                 # add -- --ignored for the tests that reach Hugging Face
```

To install it the way Ollama installs itself, with `apollo` in every terminal and its server running from boot:

```sh
./install.sh               # /usr/local/bin/apollo and the apollo systemd service (asks for sudo); again after each rebuild
./install.sh --remove      # takes both away; ~/.apollo, with your models, stays
```

The service runs as you (Apollo keeps models and settings in your `~/.apollo`) and restarts only after a crash, so
`apollo stop` stops it until the next boot or `sudo systemctl start apollo`.

Linux only for now (official builds for CUDA, Vulkan and CPU).

This project was written with the help of Claude.
