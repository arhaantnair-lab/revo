# revo

A local Qwen LLM in your terminal that tunes itself to the machine it runs on —
from a Raspberry Pi to an 8×H100 node — with real tools, unbounded
conversation length, and the option to put the model on one computer and the
command line on another.

Qwen first, but not Qwen only: 42 models from 0.6B to 744B, including the
whole 30B–120B MoE band, GLM-5.2 (744B) and IBM Granite-architecture TwIL-8B.

```
revo                      # start chatting; it picks the best model for your box
revo "fix the test in src/parser.py"
revo plan --all           # what it would run on every class of machine
revo serve --lan          # host models for your other computers
revo claude               # Claude Code, with a revo model on this machine answering
```

---

## Benchmarks

All measured with revo's own engine on one machine. Speeds are the figure
`revo run` prints at the end of a reply unless it says otherwise.

| The machine | |
|---|---|
| Laptop | HONOR BRN-FXX |
| Processor | Intel Core i5-12450H (12th gen): 4 performance + 4 efficiency cores, 12 threads, 2.0 GHz nominal |
| Memory | 16 GB LPDDR4X-4267, soldered (8 x 2 GB) |
| Drive | WD Blue SN5000 500 GB, NVMe |
| Graphics | Intel UHD (integrated), not used for these numbers (a GPU is now used by default when the model fits on it, this one included, but the 35B does not fit here so it ran on the processor. See "Running on a GPU") |
| System | Windows 11 (build 26300), "Balanced" power plan |
| Built with | gcc 13.2 (MinGW-w64), `-O3 -march=haswell` (AVX2 kernels), Python 3.11 |

**Generating, Qwen3.5-35B-A3B (UD-IQ2_M, 12.1 GB file, held to 8 GB of RAM,
the rest read from the drive)**

| State of the laptop | tok/s |
|---|---|
| Cool, on charge | **17.0** (208 tokens) |
| Cool, on battery | 15.7 (166 tokens) |
| Warm, on charge | 11.8 - 13.9 |
| Limited to 90% after overheating (`hold_back_pct`) | 8.7 |
| Throttled by the laptop itself (8 of 12 logical processors parked, 39% clock) | 2 - 5 |
| The same file before the work in "Generating a token on a Qwen3.5 file" | 5 - 9 |

The spread is the laptop, not the engine: the same build gave 17.0 and, an
hour later while it charged a low battery, 2.

**Where a token's time goes** (same model, cool, 8 threads, about 59 ms):
attention 24 ms, experts 19, vocabulary head 6, waiting for the drive 4,
choosing experts and looking ahead 5, shared expert 2. A token reads about
1.6 GB of weights.

**Other measurements**

| What | Result |
|---|---|
| Reading a prompt, Qwen3.5-35B-A3B, 512 tokens, a layer at a time | 28.7 tok/s |
| Opening Qwen3.5-35B-A3B | about 2 s |
| Reading last session's experts back in at open | 5.8 GB in about 4 s |
| Qwen3-30B-A3B (UD-IQ2_M, 10.8 GB, all in RAM), generating, an earlier build | 10.9 tok/s |
| Qwen3-0.6B, generating | 47 tok/s |

**Not measured.** Nothing has been run on Linux or macOS: those builds are
compiled with a cross-compiler, the portable kernels pass the test suite
on Windows and the NEON kernels for Apple silicon pass their checks inside
an emulator, and that is all. No GPU speed (the GPU path has only run small
test models on this laptop's built-in graphics), no other processor, and no model with
all of its file in RAM on the current build. On a machine with enough RAM
for the whole 12.1 GB file the drive reads and look-ahead go away, which on
this processor would be about 19 tok/s; that is arithmetic from the
breakdown above, not a measurement. `revo bench` gives the same kind of
number on your machine.

---

## The idea

Most local-LLM tools make you choose the model, the quantisation, the context
length and a dozen engine flags, then leave you to find out that your
choices were wrong. revo derives them.

It measures your machine, then solves for the configuration that maximises
**(quality × context × usable speed)** under your real memory budget. The
non-obvious results fall out of the arithmetic rather than a preset table:

> On a 16 GB laptop with integrated graphics, a 30-36B MoE is **both smarter
> than a dense 8B and no slower**, because decode cost is set by *active*
> parameters (~3B) and not by total ones. It reads 2.9× fewer bytes per token.

The speed advantage is smaller than those bytes suggest - 1.17× measured, not
2.9× - because an MoE gathers a scattered subset of experts per token and
scattered reads do not reach the sequential rate. revo measures that penalty
rather than assuming it away (see [Honest numbers](#honest-numbers)). The
conclusion holds anyway: same speed, substantially more capable model. That is
why the MoE is the default here and the small model is the exception.

Every number revo prints is either arithmetic you can check or a measurement
from `revo bench`, and it says which.

---

## Install

```bash
git clone https://github.com/arhaantnair-lab/revo.git && cd revo
pip install -e ".[all]"

revo setup          # compiles revo's engine for this machine (needs gcc or clang)
revo pull 30b       # downloads Qwen3-30B-A3B at a quant that fits
revo -m 30b         # chat
```

`revo doctor` checks all of that and tells you what is missing.

### One engine

revo runs models on **its own engine and nothing else**. There is no other
inference program to install, download or fall back to. `revo setup` compiles
the engine's C core on your machine and reports whether it loaded; it
downloads nothing.

The engine runs these architectures: **Qwen2 / Qwen2.5, Qwen3, Qwen3 MoE,
Qwen3-Next (the 80B), Qwen3.5 (run on the 35B MoE; the dense sizes use the
same code but have not been run), gpt-oss and the Llama family**. Granite
(TwIL) is written from the reference but has never been run on a real file.

**GLM-5.2 (744B, about 40B used per token)** has its own layer type in the
engine: the compressed "latent" attention, per-expert sigmoid scoring, the
always-on shared expert, and files split into several parts. `revo pull
glm-5.2` lists every published size (217 GB to 1.5 TB) and picks by your
disk and RAM like any other model. Three things to know before you download
217 GB:

- **It has not been run on the real weights.** The layer is checked against
  a numpy version of the reference maths on a small synthetic model
  (`tests/test_glm.py`, cosine 0.9997). That shows the arithmetic is right;
  it does not show the real model answers well.
- **Context stops at 2,048 tokens.** GLM-5.2 chooses which earlier tokens a
  token may look at (2,048 of them) with a part called the indexer, which is
  not built. Up to 2,048 tokens it would choose all of them, so revo stops
  there and the result is the same as the full model's.
- **Its small draft head is not used**, and tool calls in GLM's own format
  are not parsed. Prompts are read one token at a time.

The DeepSeek-R1 distills are covered too -- and so the DeepSeek-R1 distills, which are
built on Qwen or Llama. It runs on the CPU. A model outside that list is not
run at all: revo says why in one line and stops, and `revo hub` marks it
`unsupported` before you download anything.

---

## The app

`revo app` opens revo as a desktop window instead of a terminal: a file list
and editor, a terminal, a chat with the AI, and the model hub (every size of
every model with its low end / mid range / high end label, download, switch
and delete buttons). It is a face on the same engine, planner, tools and
memory the terminal uses, so nothing about speed or RAM changes. If no model
is downloaded it opens on the hub.

It runs a small server on this computer only (127.0.0.1) and opens it in an
Edge or Chrome app window; `--browser` uses a normal browser tab. Because the
page can edit files and run commands, every request needs a random token that
only that window is given. Keep the terminal that started it open. The editor
is a plain text box: no syntax colours or code completion.

Inside the terminal chat, `/hub` shows the same hub: `/hub info 30b`,
`/hub add 80b`, `/hub rm qwen3-1.7b`, `/hub search <words>`.

## Commands

| | |
|---|---|
| `revo` | interactive chat |
| `revo "prompt"` | one-shot, with tools; `@path` attaches a file |
| `revo --continue` | resume the last session in this folder |
| `revo --resume <id>` | resume a named session |
| `revo run "prompt"` | one-shot, non-interactive; read-only tools unless `--yes` |
| `revo setup` | compile and check revo's engine |
| `revo pull <model>` | download at a fitting quant; `--vision` also fetches the projector file |
| `revo models` | every model; `--installed`, `--quants <model>` |
| `revo hub` | browse, search HuggingFace, install and remove models (`search`, `info`, `add`, `rm`) |
| `revo plan` | the chosen config and the reasoning; `--all`, `--for <profile>` |
| `revo hw` | hardware report; `--measure` for a bandwidth probe |
| `revo bench` | measured throughput of the running engine, end to end |
| `revo serve` | host models for other machines; `--lan` to expose |
| `revo claude` | run Claude Code with a revo model on this machine answering |
| `revo connect <url>` | pair with a host; `--save` to make it the default |
| `revo doctor` | diagnose the installation |
| `revo sessions` | past sessions and memory stats |

In chat, `/help` lists all 25 slash commands (`/plan`, `/stats`, `/approve`,
`/think`, `/compact`, `/recall`, `/resume`, `/diff`, `/init`, `/commands`,
`/hooks`, `/mcp`, `/bench`, …), and your own on top of those.

`revo run` is deliberately read-only by default: there is no prompt to approve
a write when nothing is interactive, and silently promoting approval to "auto"
would let a one-line command run arbitrary shell. Pass `--yes` when you mean it.

---

## Models

Qwen is the default because one family means one tokenizer, one chat template
and one set of quirks to get right. Other families are supported where they
earn their place.

The registry below is what the planner knows how to size and place. It is
wider than what the engine runs today: revo's engine runs Qwen2/2.5, Qwen3,
Qwen3 MoE, Qwen3.5, Qwen4, gpt-oss and Llama-family files (the full list is
under "What it runs"). Qwen3.8 Flash-Next and TwIL (Granite) are registered
and planned for, but **the engine does not run them yet**; `revo hub` shows `unsupported` for those, and asking for one ends
with a one-line reason. If the planner's automatic pick is one of them, name a
model the engine runs (`revo -m 30b`, or `revo config model 30b` to keep it).

### Current generation (Qwen3.5 / Qwen4)

Hybrid linear attention: one layer in four holds a KV cache, so long context
is roughly 4x cheaper than the Qwen3 tier. All of these are multimodal as
well, and all run fine as pure text models.

| alias | total | active | KV layers | smallest quant |
|---|---|---|---|---|
| `qwen3.5-0.8b` | 0.9B | dense | 6/24 | 0.3 GB |
| `qwen3.5-2b` | 2.3B | dense | 6/24 | 0.7 GB |
| `qwen3.5-4b` | 4.7B | dense | 8/32 | 1.4 GB |
| `qwen3.5-9b` | 9.7B | dense | 8/32 | 3.0 GB |
| `qwen3.5-27b` | 27.8B | dense | 16/64 | 8.0 GB |
| `qwen3.5-35b-a3b` | 36.0B | 3.0B | 10/40 | **9.9 GB** |
| `qwen4-35b-a3b` | 56.8B | 3.0B | 10/40 | 19.8 GB |
| `qwen3.5-122b-a10b` | 125.1B | 10.0B | 12/48 | 31.9 GB |
| `qwen3.5-397b-a17b` | 403.4B | 17.0B | 15/60 | ~100 GB |
| `qwen3.8-flash-next` | 180.0B | ~5.0B | 12/48 | 61.8 GB |
| `qwen3-coder-next` | 79.7B | 3.5B | 12/48 | 17.6 GB |

`qwen3.5-35b-a3b` is the one to reach for on consumer hardware: 36B of
knowledge, 3B read per token, and it fits a 16 GB machine at ~10 GB.

`qwen4-35b-a3b` is two files: the model (10-30 GB by quant) and an 11.5 GB
table of n-gram embeddings, 20B of its 57B parameters. revo reads 16 rows of
that table per token straight from the SSD and never loads it, so it costs
disk, not RAM. See "Qwen4" below for what is and is not built.

### Previous generation (Qwen3)

Still registered, still picked when it wins: `qwen3-0.6b` `qwen3-1.7b`
`qwen3-4b` `qwen3-8b` `qwen3-14b` `qwen3-32b` `qwen3-30b-a3b`
`qwen3-30b-a3b-thinking` `qwen3-coder-30b-a3b` `qwen3-235b-a22b`
`qwen3-coder-480b-a35b` `qwq-32b`, the `qwen3-vl-*` vision specialists, the
`qwen2.5-coder-*` line and the `qwen3-embed-*` embedding models.

`qwen3-next-80b-a3b` runs on revo's engine: `revo pull 80b --quant iq1_s` fetches
the smallest published file (16.6 GB, about 1.7 bits per weight). It answers
correctly in the runs made so far, including a trick question, but two things
keep it marked experimental. Its speed has only been measured on a throttled
processor (0.4-0.6 tok/s while a 0.6B model that normally does 47 did 5), and
it reads a prompt one token at a time, so the long tool prompt of `revo chat`
takes minutes to load before the first answer.

### Other families

`twil-8b` - webAI's TwIL-8B, an IBM Granite-architecture model (40 layers,
8 KV heads, 131K context, Apache-2.0) tuned for reasoning, maths and code.
`twil-8b-verbose` is the longer-reasoning variant.

Two things differ from the Qwen tier and the planner knows about both. TwIL
has no hybrid attention, so every one of its 40 layers holds a KV cache -
5.4 GB at 32K in f16, against 1.1 GB for a Qwen3.5 model of the same depth -
so revo trims its context harder.

Quants are pooled across the official repo and the community conversions
(`mradermacher/TwIL-8B-GGUF`, `-i1-GGUF`), 26 in all. The `verbose` variant
takes only its own files: the community ladders are conversions of the
balanced weights, so serving them as "verbose" would quietly be the wrong
model.

### Any model on HuggingFace, and the hub

The models above are the ones revo has opinions about. Everything else that
is published as GGUF runs too: give the repo name and revo reads the file's
own header to learn its shape.

```bash
revo hub                               # what is installed, and what suits this machine
revo hub search llama 3.2 instruct     # search HuggingFace for GGUF models
revo hub info bartowski/Llama-3.2-3B-Instruct-GGUF
revo hub add  bartowski/Llama-3.2-3B-Instruct-GGUF --quant q4_k_m
revo -m bartowski/Llama-3.2-3B-Instruct-GGUF
revo hub rm   bartowski/Llama-3.2-3B-Instruct-GGUF
```

`hub info` lists every published size with three things worked out for this
machine: whether it fits in the RAM that is free right now, the expected
speed, and whether revo's engine can run it. The engine runs Qwen2/2.5, Qwen3,
Qwen3 MoE, gpt-oss and Llama-family files; anything else (Gemma, Mistral,
Phi ...) is marked `unsupported`, and the table says so before you download
anything.

A model added this way is never chosen automatically -- revo knows nothing
about its quality -- and its context is planned at 32K unless `--ctx` says
otherwise. Speed figures for it are estimates from its size, not measurements.

### What a download picks, and deleting

The first time `revo` starts with nothing downloaded it opens the model hub:
pick a model, then pick a size, and it downloads and starts. `revo pull
<model>` at a terminal asks the same size question. Every size is listed with
the class of computer it is made for -- **low end** (8 GB RAM), **mid range**
(16 GB), **high end** (32-64 GB), **workstation** (more) -- and one row is
marked `recommended here`: the best file revo's engine runs that fits this
machine's memory. Any row can be chosen. Once a file is on disk the engine
checks the file itself rather than its name before running it.

When there is nobody to ask (a script, or `--fit disk`):

`revo pull <model>` (or `revo hub add`) downloads **the best-quality file the
free disk space can hold**, whatever the RAM: a file larger than memory still
runs, read from the SSD, only slower. A file over 100 GB must leave 30 GB
free; a smaller one may use all the free space. `--dry-run` shows the choice
without downloading, `--quant Q` picks a specific file, and `--fit ram` goes
back to the best file that fits in memory. Full-precision (`f16`/`bf16`)
files are never chosen.

`revo rm <model>` (or `revo hub rm`) deletes a downloaded model and says how
much space it freed; `--quant Q` deletes one size only, `--yes` skips the
question.

### Shorthands

`revo chat --model 35b` works, as do `3.5` `qwen4` `30b` `moe` `coder`
`coder-next` `flash-next` `122b` `397b` `think` `tiny` `big` `huge` `vl`
`embed` `twil`, and plain sizes like `9b` or `27b`. A bare size always means
the current generation.

`revo models` lists everything; `revo models --quants <alias>` prices every
quant against your machine.

## How the planner decides

```
revo plan                  # the config and the reasoning behind it
```

1. **Measure the machine** — cores (P vs E), RAM type/channels/speed, real
   memory bandwidth, GPU VRAM *and* GPU bandwidth, NVMe, backend.
2. **Compute a memory budget** — system RAM plus discrete VRAM, minus OS
   headroom, with a small overcommit allowance on NVMe because MoE expert
   access is skewed.
3. **Search jointly** over model × quant × KV precision × context × offload
   split. Scoring one axis at a time starves another: picking the quant first
   systematically costs you context.
4. **Predict throughput from bytes/second**, with a two-tier memory model —
   weights in VRAM decode at GPU bandwidth, weights in RAM at system
   bandwidth, weights that fit in neither at NVMe speed. This is what stops a
   24 GB card from choosing a 50 GB quant and running 6× slower than
   necessary.
5. **Measure** — `revo bench` runs the engine and reports what it actually
   does, so a prediction can be checked against a number.

Step 1 is cached. Detection shells out to WMI, `sysctl` or `dmidecode` — tens
of seconds on this laptop under memory pressure, and every command paid it. Worse, it was fragile: as the machine got
busy the probes failed one at a time, the CPU name degraded to
`Intel64 Family 6 Model 154`, the GPU probe came back empty, and the planner
quietly concluded there was no GPU and planned a different backend. The stable
facts now live in `~/.revo/state/hw.json`, fingerprinted and version-stamped;
only free memory and free disk are re-read. Warm start is under a second, and
a transient probe failure can no longer change the plan.

### How low a quant is too low

A quant's bit-width is not by itself a quality number. Two corrections decide
how far down revo is willing to go.

**Model size.** The same 2-bit scheme that wrecks a 7B is usable on a 400B,
because a bigger model carries more redundancy per weight. The floor falls
about a bit per decade of parameters: ~5.0 bpw at 1B, ~4.0 at 8B, ~3.4 at 30B,
~2.2 at 400B.

**How hard the model was trained.** A model trained on more tokens per
parameter has packed more into each weight and has less slack to give back.
Samsung's LittleBit paper ([arXiv 2506.13771](https://arxiv.org/abs/2506.13771),
NeurIPS 2025) shows this cleanly, because it holds size and quantiser fixed
and varies only the generation. Perplexity relative to FP16 at 1.0 bits per
weight:

| model | training tokens | PPL vs FP16 |
|---|---|---|
| Llama-7B  | ~1T  | 1.59x |
| Llama2-7B | ~2T  | 1.66x |
| Llama3-8B | ~15T | 2.67x |

Same size, same quantiser, two-thirds more damage on the token-dense one - and
the ordering holds at every bit-width they tested. Qwen3 and newer are trained
on ~36T tokens, far denser than the Llama2-era data the size curve was built
on, so they get a higher floor than size alone implies. The correction only
ever raises the floor, and a family with no published token count (TwIL) keeps
the size-only number rather than an invented one.

Together these fixed a real misplanning: an 8B on a 16 GB laptop was being put
on a 2-bit quant with 10 GB sitting unused, because the freed bandwidth looked
like speed. Two bugs fed it - eight IQ quants were missing from the quality
table and fell back to a flat 0.95, which rated 1-bit `iq1_s` above 3-bit
`q3_k_m`.

Credit where it is not due: LittleBit itself is **not** in revo and cannot be.
It needs quantisation-aware training with knowledge distillation (5 epochs
against an FP16 teacher) rather than a conversion, its 1-bit GEMV kernel is
CUDA-only with no CPU/Metal/Vulkan path or GGUF format, and at its headline
0.1 bpw a Llama2-7B goes 5.47 -> 15.92 perplexity. It is a way to fit a 70B
into 2 GB and accept a badly damaged model, which is the opposite of what
revo is for. Its measurements are still the best public evidence for the
curve above.

---

## revo's own engine

revo runs models on **its own inference engine**. No server process, no
port, no downloaded binary: the model runs inside `revo` itself.

```bash
revo -m 30b                  # revo's engine (the only one)
```

It is in two parts, both written for revo:

- `revo/native/core/revocore.c` -- C with AVX2 kernels, and NEON ones for
  ARM in `neon.h` beside it. It multiplies by weight matrices **in the form the file stores
  them** (2- to 6-bit blocks), so the file is memory-mapped and never
  expanded. It is compiled on your machine the first time it is needed
  (needs `gcc` or `clang`; `revo doctor` reports which was found).
- `revo/native/fast.py` and `revo/engine/core.py` -- the model and the
  engine around it: tokenizer, chat template, sampling, tool calls, the
  conversation cache.

What it runs: Qwen2/2.5, Qwen3, Qwen3 MoE, Qwen3.5/3.6, Qwen4, gpt-oss, the Llama
family (which covers the DeepSeek-R1 distills, Phi-4 and Mistral Small 3),
GLM-5, and -- added by building each from its published layout and checking
it against the reference implementation, see below -- DeepSeek V3/V3.1/V3.2,
Kimi K2/K2.5, GLM-4.5/4.6/4.7 and 4.7-Flash, Seed-OSS, Ministral 3 /
Devstral Small 2, Mistral Small 4, Gemma 3, Phi-4-mini and Llama 4 -- dense
**and mixture-of-experts**, with matrices in `Q2_K` `Q3_K` `Q4_K` `Q5_K`
`Q6_K` `IQ1_S` `IQ1_M` `IQ2_XXS` `IQ2_XS` `IQ2_S` `IQ3_XXS` `IQ3_S` `IQ4_XS`
`IQ4_NL` `Q4_0` `Q5_0` `Q8_0` `MXFP4` -- every format GGUF files are
commonly published in except the ternary `TQ` ones and the old `Q4_1`/`Q5_1`. That covers the 30B MoE at UD-IQ2_M. For
any other architecture or format revo says so in one line and stops; there is
no second engine behind it.

### What it measured

i5-12450H, 16 GB, no GPU.

| Qwen3-30B-A3B @ UD-IQ2_M (10.8 GB) | revo's engine |
|---|---|
| time to load | **0.5 s** |
| engine's own memory | **0.76 GB** + the mapped file |
| decode, short context | **10.9 tok/s** |
| reading a prompt, warm | 25 tok/s |
| second launch: time to first tool call | **11 s** |
| saved prompt state (1,864 tokens) | 95 MB |

Decode speed is held by how fast this laptop can pull 1.2 GB of weights
through its memory bus per token; that is a property of the hardware, not of
the software.

**The 30B does not reach 50 tok/s here, and no engine will make it.** See "So: 50 tok/s for a 30B?" below for the arithmetic. What
this machine does do at 40-50 tok/s is a small model: Qwen3-0.6B runs at
47 tok/s on revo's engine.

Two things lower the 30B's speed in practice, and revo reports both:

- **Memory.** The file is 10.8 GB and has to sit in RAM. With less than about
  11.5 GB free it is partly read from disk on every token and speed halves
  (measured: 5 tok/s with 10 GB free). revo warns before loading and lists
  what is holding the memory.
- **Context length.** Every token attends to everything before it. At a
  2,000-token context attention adds ~20 ms to a ~95 ms token.

### Mac, Linux and other CPUs

The core has three sets of kernels and builds the right one for the machine:

- **Intel/AMD with AVX2** -- the hand-written kernels all the numbers on this
  page come from.
- **Apple Silicon and ARM Linux (64-bit ARM)** -- hand-written NEON kernels
  for what a token spends its time in: a matrix row against a vector for
  Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS
  straight from the file's bits; the same row against several vectors at
  once (drafting) for the three K formats; rounding a vector to bytes; the
  whole-number product of an unpacked block (which carries Q2_K, Q3_K,
  IQ1_S, IQ1_M and reading a prompt); float dot products and norms; and
  attention's scores, exponentials and mixing. They use the dot-product
  instruction where the processor has it, which is every Apple chip. Left
  in plain C: the formats in blocks of 32 (Q8_0, Q4_0, Q5_0, IQ4_NL, MXFP4
  -- gpt-oss), e^x one at a time, and everything that is not a kernel.
  **These kernels have never been run on a Mac or on any real ARM
  processor.** They were written on the Windows laptop, compile without a
  warning for macOS and Linux with a cross-compiler, and have been run
  only inside an emulator (`tests/test_neon_emulated.py`), which shows they
  compute what the plain C computes and nothing about a real chip or about
  speed. No speed has been measured.
- **Everything else** (older x86, or any machine with
  `REVO_CORE_PORTABLE=1`) -- the same maths in plain C, which the compiler
  vectorises for that CPU. It passes the same tests as the AVX2 build.

**No kernel is used on trust.** Every hand-written kernel, AVX2 or NEON,
has a plain-C twin, and each time the core loads it gives both the same
made-up inputs -- several sizes, lengths that do not fill a register,
all-zero blocks, every value at its largest -- and compares the answers.
Whole numbers must be equal; a float sum added in another order may differ
in its last bits and no more. A kernel that disagrees is switched off and
its twin does that work from then on, so a mistake in a kernel costs speed
and cannot change a token. The NEON row kernels are built to give their
twin's answer to the bit. `revo doctor` prints the outcome in one line --
`NEON with dot products kernels: 21 of 21 passed the self-check; 7 more
are plain C by design` is what a Mac should say -- and names any kernel
that failed. `REVO_NEON=0` turns the NEON kernels off (`REVO_SIMD=0` does
the same for either kind), which is also the way to see what they are
worth: run the same prompt with and without. The check itself is tested
here on the AVX2 kernels: each one made wrong on purpose is caught and
replaced, and what the core computes afterwards is what the portable build
computes.

Generating a token uses every core whichever kernels are built, on the
engine's own thread pool; on macOS `brew install libomp` also gives
threads to reading a long prompt, which without it is one core's work.

Settings follow the machine: threads are the physical cores (performance
cores on Apple Silicon), and the conversation cache may use an eighth of the
RAM -- 2 GB on a 16 GB laptop, 8 GB on a 64 GB Mac, which on the 30B is a
window of about 39k and 157k tokens.

### Running in less RAM than the model

`revo -m 30b --ram 8` limits what revo holds; the rest of the file is read
from the SSD when a token needs it. There are two ways the limit is kept:

- **A mixture of experts** (the 30B, Qwen3.5, GLM and the like) keeps its
  experts in the engine's own fixed cache, on every system: each layer gets
  the same number of expert-sized slots, a token's experts are read from the
  file into the slot unused for longest, and the reads go around the
  system's file cache. Memory is slots x expert size, exactly, however big
  the file is. The parts every token uses (attention, embeddings, shared
  experts) are loaded into ordinary memory when the model opens, and **the
  file is not mapped at all** -- see the next section for why that matters.
  Until this change Windows used the mapped file with a hard ceiling
  instead; at a 4 GB limit the cache now gives 8.1 tok/s where the mapped
  file gave 6.2, and at 6 GB the two are level (13.6) with the cache using
  0.8 GB less. `REVO_EXPERT_CACHE=0` goes back to the mapped file.
- **Any other model** is mapped, and on Windows the process is given a hard
  ceiling; macOS and Linux have no such ceiling, so there a `--ram` below
  the file's size only works for a mixture of experts. **Nothing here has
  been run on a Mac**: the macOS-specific parts are written, compiled only
  in their portable form here, and untested.

When no `--ram` is given revo applies a budget by model size, and only when
the file is larger than it: **the limit is all of the machine's RAM but 2 GB (14 on a 16 GB laptop,
30 on a 32 GB one), whatever the model, and never more than is free
when it starts.** Taking memory that is not free was tried and measured
slower (the real 41 GB Mistral 5 Nano, 9.8 GB free: 0.5-0.7 tok/s under a
13 GB limit, 1.06 under 8 GB), because that memory comes out of the page
file. revo says what is using the memory; closing those programs raises
the limit by itself. `--ram N` forces a figure. `--ram N` sets another figure, `--ram -1` turns the budget off.

**GLM-5.2 on a 64 GB machine, in numbers.** The parts every token uses
(attention, embeddings, shared experts) are roughly 10-20 GB in the smallest
file and stay in memory. What is left of the 62 GB limit becomes expert
slots: at about 10 MB an expert and 75 expert layers, roughly 55-70 slots a
layer out of 256. A token needs 8 per layer, 600 in all, about 6 GB of
weights; the ones not in a slot come off the disk. That makes it run inside
the budget, and it makes it slow: expect well under 1 token a second, set by
the SSD. These are estimates from the file's header, not measurements.

### Unlimited conversation, and `/fastctx`

A conversation has no length limit. The model's window is finite, so when
it fills, older turns are summarised, their full text is stored, and the
parts a later question needs are brought back. That is the default and
needs no setting.

`/fastctx 8k` (or `/fastctx 4096`) makes revo work in a smaller window: the
model reads and attends over less, so replies are quicker, and older turns
are summarised sooner. `/fastctx off` returns to the full window, and
`/fastctx` alone shows the current one. The smallest is 2,048 tokens and
the largest is what the engine loaded. It lasts for the session and exists
in the command line; the desktop app does not have it yet.

### A better size than fits in RAM, read from the drive

Squeezing a model until it fits in RAM costs quality. The other way is to
take a larger, better size and let the part that does not fit stay on the
drive: `revo pull 30b --quant q4_k_m` then `revo -m 30b --quant q4_k_m`
(the hub marks such sizes "SSD"). The engine keeps a fixed number of experts
in memory and reads the others when a token picks them. Three things make
that reading faster than the ordinary route through the system:

- **Direct reads, many at once.** Experts are read straight from the drive,
  around the system's file cache, by eight background threads plus the
  token's own. Two things about Windows had been holding this to a quarter
  of what the drive can do, and both are now handled:
  - reads on one file handle run one after another however many threads ask
    (1.4 GB/s), so each file is opened 16 times and a reader takes a free
    handle;
  - while the same file is also memory-mapped anywhere in the process,
    direct reads slow to 1.3 GB/s whatever else is done, so in this mode the
    file is not mapped.

  With both, the test laptop's NVMe drive gives 4.4 GB/s on expert-sized
  reads, against 1.4 before.
- **Reading ahead by asking the next layer early.** Which experts a layer
  picks is decided from the token's state when it gets there, and that
  state changes little per layer. So the router of the next layer is run on
  the state now, and the experts it names (a quarter more than a token
  uses) are read in the background while this layer is computed. An
  expert's three matrices are three reads, issued side by side. Measured on
  the real 30B earlier: 12 names from one layer back include 95% of the 8
  experts the layer goes on to use; from three layers back, 91%. Three
  layers back was the old setting and turned out to cost more than it
  saved, because every wrong name is a read and pushes a held expert out.
- **Nothing changes the answer.** A wrong guess only costs a read. The same
  tokens come out with reading ahead on or off; that is a test.

**How close to RAM speed.** Measured plugged in on the 16 GB laptop with a
stand-in for the 30B's 10.5 GB `Q2_K` file (the real header, random
weights -- there was no real file on the machine) and a test switch that
makes the picks vary like the real model's (calibrated to the reuse measured
on the real 30B earlier: 97% of picks already in memory with two thirds of
the experts held):

| experts held per layer | RAM used | tok/s | of RAM speed |
|---|---|---|---|
| all 128 (from RAM) | 10.5 GB | 19.7 | 1.00 |
| 56 | 5.2 GB | 13.6 | 0.69 |
| 52 | 4.9 GB | 12.2 | 0.62 |
| 30 | 3.2 GB | 8.1 | 0.41 |

Before these changes the 52-slot row was 2-3 tok/s. The worst case -- every
token picking experts at random, so 40% of them are never in memory -- runs
at about a third of RAM speed; there the drive is saturated at 4 GB/s and
nothing but a faster drive helps. A real file may reuse experts more or
less than the stand-in; `revo bench` on the real model is the number that
counts.

`REVO_LOOK=0` turns reading ahead off, `REVO_LOOK=depth,count` changes it,
`REVO_IO=buffered` goes back to ordinary reads.

**What it cannot do.** The drive path can at best match the speed of the
same model held entirely in RAM. On this laptop, plugged in, that is about
20 tok/s for the stand-in of the 30B's `Q2_K` file with 8 experts a layer
(7.4 was measured earlier on the real `UD-IQ2_M` file, on battery). A token uses about 0.6 GB of weights at that
size and about 1 GB at q4_k_m; 40 tokens a second would mean pushing 24-40
GB of weights through the processor every second, which is about all the
memory of this machine can move, before any arithmetic. 40 tok/s on a 30B
is not reachable on this hardware by any reading scheme; a small model
(the 0.6B runs at 33-41 tok/s here) or a machine with a strong GPU is what
reaches it.

### `/filectx`: the window in a file

By default the model's window lives in memory and its size is limited by
your RAM (an eighth of it). `/filectx` moves it into a file on disk and
makes it as large as the model allows, limited by free disk space (it takes
at most a quarter of what is free and always leaves 10 GB). `/filectx 64k`
asks for a specific size, `/filectx off` moves it back into memory, and
`/filectx status` shows where it is. The conversation so far is kept when
switching.

**The file belongs to the session, so the session can be resumed.** After
every reply revo records which tokens the file holds. Quit, and the file is
shrunk to the tokens actually in use (about 230 MB for a 1,950-token
conversation on the 0.6B, instead of the full 1 GB window). If revo crashes
or is killed, the full-size file and the last record stay. Either way
`revo --continue` or `revo --resume <id>` takes it up: the window is back
in a file and the tokens already read are not read again. It is only taken
up by the same model file, and never while another revo has it open.
What deletes it: `/filectx off`, and a start-up sweep that keeps the six
most recently used sessions' windows for up to 30 days. `/resume <id>`
typed inside a running chat loads that session's turns but not its window
file.

What it changes, measured on Qwen3-0.6B with 3,000 tokens of context:

| | window | revo's own memory | file on disk |
|---|---|---|---|
| in memory (default) | 8,192 tokens | 1.35 GB | none |
| `/filectx` | 40,960 tokens | 0.49 GB | 4.77 GB |

The same 40 tokens came out both ways. The memory the system must guarantee
to revo drops, because the file's pages can be dropped by the system at any
time and read back. The parts of the window in use are still in memory
while they are in use (0.93 GB either way in that run). Speed: no
measurable difference in that run, where RAM was free (4.6-7.4 tok/s both
ways, on a laptop that was being throttled, so the figures are noisy). It
gets slower when memory is short and the system starts reading the window
back from disk, and a long window is slower in itself because every token
looks at all of it. The file is allocated in full when you switch, which
takes a few seconds per gigabyte. Command line only; not in the desktop
app, and not when chatting through a remote host.

### Pausing when the computer is too hot

A model keeps every core busy for minutes. When the machine gets too hot,
revo stops between two tokens, leaves the cores idle, and carries on from
the same token once it has cooled. Nothing is lost and the answer is the
same; the wait is not counted in the tokens-per-second figure. It applies
while reading a prompt too. `Ctrl-C` during a pause stops the reply.

- **Heat is the only reason it rests.** No token limit per reply
  (`max_tokens` 0), no limit on the processor after a rest
  (`hold_back_pct` 100), and no rest because the processor's clock fell
  (`rest_when_slow` false; `revo config rest_when_slow true` brings that
  back for laptops with no usable thermometer).
- **A weak charger is named.** A laptop fed less power than it wants holds
  its processor far back and says nothing. Measured on the laptop this was
  written on, the battery at 43% and charging at 4.9 W: all twelve threads
  together did about twice the work of one, Qwen3.5-35B wrote 2.3 tokens a
  second (14-17 on a good day) and read a prompt at 8 (28.7), and the engine
  as it was weeks earlier ran at the same 2.3, so it was the machine and not
  the code. No setting changes that, so revo says so when a model starts and
  in `revo doctor` (Windows; the test is a battery under 80% charging at
  under 10 W).
- **Full speed is kept up while a long prompt is read.** The power settings
  were looked after between tokens only, and a long prompt reports once per
  512 tokens; they are now checked every five seconds during a read too.
- **Pause at 95°C, carry on at 85°C.** `--max-temp 85` sets another pause
  mark (resume is 10 below), `--max-temp -1` never pauses; `temp_pause_c`
  and `temp_resume_c` in the config do the same permanently.
- **Where the temperature comes from** (no administrator rights needed):
  Linux, the kernel's processor sensor. macOS, the system's thermal state,
  which has no degrees: pause at "serious", resume at "fair". Windows, the
  firmware's thermal zone, plus whether the firmware reports it is holding
  the processor back. `revo doctor` prints what your machine reports.
- **When the sensor is useless.** On the laptop revo was written on, the
  only sensor Windows exposes reads 27.9°C idle and at full load. So on
  Windows there is a second signal: the processor's clock. On mains, if it
  stays under 70% of its nominal speed while the model runs, the firmware
  is choking it, which is what overheating looks like from outside. revo
  rests 30 s, then 60 s. If the speed is still not back it says a pause is
  not the cure, carries on slowly, and leaves it alone for ten minutes. On
  battery a slow clock is normal and never causes a pause.

What was and was not checked: the logic is tested with a simulated
thermometer, including a real engine run where a heat spike mid-answer
pauses it and the answer comes out identical. The clock signal fired for
real on that laptop while it was being held back (clock 40-60% of nominal,
0.6B at 2.6 tok/s against 41 when healthy). A pause triggered by real
degrees has not been seen, because that laptop has no working sensor, and
the macOS and Linux readers have not been run on those systems. A remote
client (`revo` talking to a host) gets no message during a pause; the reply
just stops for a while.

### Battery, and holding back to 90%

revo itself never slowed down on battery; Windows did. A power plan keeps
two sets of processor settings, and on this laptop the battery set read
"prefer efficiency 90 of 100, all but 4% of the cores may be parked" against
33 and no parking on mains. While a model is loaded revo now sets both to
"prefer speed, park nothing" (`revo/power.py`), and puts back what was there
when it closes. What was there is written to `~/.revo/state/power.json`
before anything is touched, so a run that is killed is undone by the next.
No administrator rights are needed. The laptop's own power manager rewrites
these values by itself every so often (seen: mains at "efficiency 80, park
all but 4%" while idle), so the engine checks every five seconds while it
generates and writes back what has drifted.

The one thing that still stops generation is heat: the pause above. After a
pause for heat (or when resting did not bring the speed back) the processor
is limited to 90% of its nominal clock, which turns off the bursts far above
nominal that make most of the heat and keeps every core running. Measured on
mains with the machine warm: 8.7 tok/s limited against 12.8-13.9 not, where
the firmware's own answer to overheating was 2-5. The limit comes off after
ten minutes without another pause, and when revo closes.

`battery_full_speed = false` and `hold_back_pct = 100` in the config turn
the two off; `REVO_POWER=0` turns off both. Windows only: on Linux and macOS
these settings need root, so nothing is changed there. Not verified: a run
actually on battery with the new settings (the laptop was plugged in when
this was finished), and the limit being applied by a real overheating pause
rather than by hand.

### Muse Glimmer 1.5, and catching invented code

**Muse Glimmer 1.5** (Meta, 30B, dense, released 18 December 2026) is an
architecture the engine now has: Gemma's shape with SiLU, a sigmoid gate on
what attention puts out, the embedding normed instead of scaled, rotation
in its windowed layers only, and scores scaled and capped.
`revo pull unsloth/Muse-Glimmer-1.5-30B-GGUF` fetches it.
`tests/test_glimmer.py` builds a small model in that layout and checks every
token against a float64 reading written from the published description:
worst difference 9e-5 of the largest score. **No real Muse Glimmer file has
been run**, so the real file is unproven and no speed is measured. It is a
dense model: every token reads all of its weights, about 11 GB in the
smallest file, so `revo plan` predicts about 3 tok/s on the 16 GB laptop
above, not the 17 the mixture-of-experts Qwen reaches. Its draft head
(`dflash`, which proposes 16 tokens at a time for the model to confirm) is
the way to more, and is not implemented.

**Mistral 5 Nano** (NemoChonk 95B-A7B, `nemochonk`) is an architecture the
engine has too: three streams of state read and written with small mixing
matrices, 32 delta-net layers that write each head three times a token, 8
attention layers with no position encoding, and experts that work on a
768-wide latent (512 a layer, 10 used) with a shared expert beside them.
`revo pull unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` fetches it.
`tests/test_nemochonk.py` checks a small model in that layout against a
float64 reading of the published description (worst difference 4e-5 of the
largest score, and removing any one feature from the reference breaks the
match), and checks that experts read from the drive give the same scores
as experts in memory. **No real file has been run and no speed is
measured.** Its smallest file is 27 GB; a token uses about 3.2 GB of it,
2.8 GB of that the same every token and 0.4 GB the experts it picked, so
on a 16 GB machine most experts are read from the SSD as they are chosen.
Speed, on a stand-in with the real layer sizes and weight formats (random
weights, 32 experts a layer instead of 512, all in RAM): 1.5-1.9 tok/s,
**measured only while the laptop was holding its processor to 35-48% of
its clock**, the state in which the Qwen model does 2-5 instead of 17.
Tuning in that state (row kernels for the 1-bit and 2-bit expert formats,
an expert step of its own) gave 15-25% with bit-identical scores. A cool
laptop has not been measured; the estimate for it is 11-14 tok/s in RAM
and 6-10 with the real file on 16 GB, depending on how often a token's
experts are already in memory, which only the real weights can show.
**What this laptop can do with it.** Its matrices alone, timed on arrays
of the smallest file's sizes and formats with the processor at full clock
(4.1B values of attention, shared expert and vocabulary head and 1.8B of
experts a token): 75 ms, so 13 tok/s is the most the matrices allow with
every expert in memory and nothing else counted. The size picker and
`revo plan` now give a range for a file larger than memory instead of 0:
3-7 tok/s for the 27 GB file and 2-4 for the 41 GB one (which ran here at
3), slower the larger the file, because fewer of its experts fit. 10 tok/s
has not been reached and no run of the 27 GB file has been timed.
Not done for it: the part that picks which earlier tokens to look at (the
window is held to 2,048 tokens, inside which it is not needed), reading a
prompt a layer at a time, and the GPU.

**Step 3.5 / 3.7 Flash** (StepFun, 197B with 11B active, `step35`) is an
architecture the engine has too: 288 experts a layer, 8 used, plus a shared
one; every fourth layer sees the whole text with 64 query heads, the others
the last 512 tokens with 96; a sigmoid gate on each head; and limits on the
last layers' activations. The parts every token needs stay in RAM and the
experts are read from the SSD as they are chosen, so the file may be far
bigger than the memory. `tests/test_step.py` checks a small model in that
layout against a float64 reading of StepFun's published code (within 1e-3
of the largest score), with the experts in memory and on the drive. The
headers of three published files (3.5, 3.7 and the 121B below) were checked:
layout, tokenizer and prompt template are accepted. **No real file has been
run.**

`step-3.5-flash-121b` is Cerebras' cut of 3.5 with 40% of the experts
removed: the one that fits a 16 GB laptop's drive. It is not the full
model, and what the cut costs in quality is not measured here.
`revo pull step-3.5-flash-121b -q iq2_m` is 39.5 GB. Speed, worked out for
its 45 layers from a 5-layer stand-in with the real layer sizes and the
formats of the `iq2_s` file (random weights, 9% of the experts held in RAM,
i5-12450H): 1.2-1.7 tok/s for the first seconds after a rest, about 0.4 once
the laptop had cut its processor's power, which it did after 2-3 seconds of
load that day.

**DeepSeek V4.1 Flash** (the 1214 release, `deepseek41`: 552B with about
15B used per token, plus a 197B-value lookup table) is an architecture the
engine has too, in `revo/native/ds41.py`. It is built to keep little per
token, which is what lets a small machine hold a long conversation with it:

- **Four copies of the state**, mixed around every sublayer by a small
  matrix worked out from the state itself.
- **Attention over the last 128 tokens as they are, and older text through
  compressed keys** (one per two tokens in layers 2-19, one per token
  after), made by four layers and shared by the rest; an indexer picks the
  512 a token looks at. A token's attention costs the same at 1,000 tokens
  as at 1,000,000, and the conversation takes about 6 KB a token here
  (a 35B Qwen takes 40).
- **A table of 768 million rows** that two layers look 48 rows up in, by
  hashing the last 2-4 tokens. It is 110 GB in the smallest file and is
  never loaded: the rows are read from the drive as they are needed.
- **384 experts a layer, 6 used**, read from the drive into a fixed number
  of slots when the model is bigger than the RAM limit; a layer's likely
  experts are asked for while its attention is being worked out.
- Its tool calls (`<｜DSML｜ calls>` blocks, several calls to a block) are
  read by the agent like the other formats.

`tests/test_deepseek41.py` runs a small model with every one of those parts
against `tests/ds41_ref.py`, a float64 reading of the code DeepSeek
published: scores agree to 1e-4 of the largest, the 8-bit and 4-bit
rounding of what the model keeps is bit for bit the reference's, and
experts read from the drive give the scores of experts in memory. The
headers of the published `UD-IQ1_S` files pass the engine's checks, the
tokenizer round-trips and the prompt template renders. **No real file has
been run**: the smallest is 233 GB (7 GB every token uses, 115 GB of
experts, 110 GB of table).

`revo pull deepseek-v4.1-flash` fetches it. Speed, on a stand-in with the
real layer sizes and weight formats (random weights, 6 of the 40 layers,
all in RAM, i5-12450H): the matrices of one layer took 5.8 ms for
attention and 5.2 ms for the experts, which with the vocabulary matrix
(12 ms) comes to roughly 0.6 s a token, **1.5-2 tok/s, as an estimate**:
the laptop cut its processor to an eighth before a whole token could be
timed with attention in the core. With the experts on a drive, add what
reading the ones not in a slot takes; a token uses 1.8 GB of them.
Not built for it: the picture encoder, its own draft head, saving a
conversation to a file, the GPU.

**Drafting for DeepSeek.** It takes up to 8 tokens in one pass, the later
ones guesses that are kept or taken back one by one (a prompt is read 8
tokens to a pass the same way); the scores are bit for bit those of one
token at a time. The guesses come from the conversation itself and from a
small model. A small model no longer needs the big one's tokenizer: with
another tokenizer its guesses pass through text (`TextDrafter`), which is
what lets `deepseek-distill-9b`, a Qwen3.5 9B taught by DeepSeek V4.1
Flash, draft for it; `revo pull deepseek-v4.1-flash` offers it. What a
guess is worth here: on the stand-in a pass of 4 tokens took 2.1 to 3.3
times a pass of one (the laptop's speed was moving during the run), so a
drafter that is always right gives 1.2x to 1.9x, and a real one less. Each
token still runs its own experts; only the attention matrices are shared.

**Cut-down DeepSeek builds.** Others have removed the experts that code
does not use from the 1214 release, without re-rounding what is kept. Two
are in the catalogue, both with the 9B drafter offered beside them:

| name | experts a layer | model | experts | what its maker reports |
|---|---|---|---|---|
| `deepseek-coder` | 192 of 384 | 63.5 GB | 53.5 GiB | 51 of 90 coding jobs against 49 for the whole model at the same rounding, one try each (too few to tell them apart); chat loses more |
| `deepseek-coder-128` | 128 of 384 | 51.4 GB | 41.0 GiB | code only: general knowledge is badly damaged |

Both also need the 110.6 GB n-gram table on the drive, which is never in
memory; `revo pull` fetches it with the model. `deepseek-coder` keeps the
table in a file of its own beside the model: it is found there, or where
`REVO_PLE` says. Both headers were read and are accepted; neither file has
been run here (the laptop has 16 GB and 39 GB of drive free).

On a 32 GB Mac about 22 GB is left for experts once the 6 GB that every
token uses is in memory: 41% of `deepseek-coder`'s experts against 17% of
the whole model's, and more than half of `deepseek-coder-128`'s. How many
of a token's 240 experts are then already in memory, and so the speed, has
not been measured. The builds published for the earlier 1017 release are in
another layout (another n-gram part, no table file) that is not read.

**Mistral 5 Nano and DeepSeek V4.1 Flash on a 32 GB Mac.** Not measured:
nothing here has been run on a Mac. What the sizes say:

- Mistral 5 Nano's smallest file (27 GB) fits in 32 GB, so nothing is read
  from the drive while it runs; a token uses 6.7B weights.
- **Mistral 5 Nano as released** is the 58 GB file (`revo pull
  mistral-5-nano -q full`, which is `UD-Q8_K_XL`): the experts in the 4-bit
  floats they were trained in (MXFP4, 48 GB) and everything else in 16-bit
  floats (BF16, 10 GB). Nothing in it is rounded further. The 16-bit
  matrices are multiplied as the file stores them (they used to be expanded
  to float32, which took 20 GB of memory instead of 10 and read twice as
  much per token; on a 16384 x 4096 matrix here the 16-bit kernel took
  4.9 ms against 8.0). That leaves about 18 GB of a 32 GB Mac for experts,
  38% of them. A token reads 8.3 GB of the 16-bit matrices and 0.9 GB of
  experts, so 20 tok/s means 166 GB/s of memory read: within what an
  M1/M2 Max moves (400 GB/s), not what an M2 Pro (200) or a plain M4 (120)
  does. On top comes reading the experts that are not in a slot.
- DeepSeek keeps 7 GB in memory, which leaves room for about a fifth of its
  experts. Each token needs 1.8 GB of experts, so its speed is set by how
  often a token's experts are already in a slot, which only the real
  weights can show, and by the SSD.

`revo plan --for mac-m1-max-32` (also `mac-m2-pro-32`, `mac-m4-32`) plans
for those machines; its speed figure for DeepSeek does not yet know that
the table stays on the drive.

**Drafting.** Something cheap guesses the next few tokens and the model
checks them: it works through the token it chose and the guesses in one
pass, and the guesses that are what it would have chosen anyway cost no
pass of their own. A wrong guess and everything after it is dropped, and
the model's own choice at that place is already there. Every token is
still sampled from the model's own scores, so the reply is the same tokens
as without drafting, with the same seed. Three things can guess, and the
line printed at start-up says which are in use:

- **What followed the same tokens earlier** (always on, no model): when
  the last 2-8 tokens have appeared before in the conversation, the tokens
  that followed them there are the guess. This is what helps when the
  model repeats text it can see: code it is editing, a file it was shown.
  It stops guessing from a match length whose guesses keep being wrong.
  `REVO_DRAFT_LOOKUP=0` turns it off.
- **A small model** with the same tokenizer. By default it is the 4B of
  the model's own family (`qwen3.5-4b` for the Qwen3.5 35B), for models
  of 16B and up: `revo pull` of the big model fetches it too (`--no-draft`
  skips it), and it is used when it is on the drive and fits in the RAM
  that is free once the model is loaded; otherwise one line says why not.
  `draft_model` in the config or `REVO_DRAFT_MODEL` names another (a
  file, or a model already on the drive) or `none`. The engine refuses one whose
  vocabulary differs and says why. It runs on the processor between the
  model's passes, never at the same time (the two share one set of
  threads; `draft_threads` or `REVO_DRAFT_THREADS` gives its passes
  fewer). **Tested only on small made-up pairs of models**: no small
  model that shares a tokenizer with a large one has been on this
  machine, so what it gains on real models is not measured.
- **The draft head** Mistral 5 Nano is published with (one extra block
  that guesses from the model's last state; `revo pull` fetches its 8-bit
  file into a `draft` folder beside the model, `--no-draft` leaves it).

When two are present, the first is asked first and the other when it has
nothing. The pass over several tokens exists for every architecture the
compiled core runs on the processor (`rc_decode_k`; `rc_nemo_decode_k`
for Mistral 5 Nano) except Qwen4, which has several streams and runs as
before, as does a model on the GPU. The delta-net layers of Qwen3.5 keep
one copy of their running state per token of the pass, so a wrong guess
is undone by going back to a copy (63 MB more for the 35B).
`tests/test_draft_all.py`, `tests/multi.py` (run for every family
in `tests/families.py`) and `tests/test_draft.py` check that a pass over 2,
3 and 4 tokens gives the bits of that many single passes, in scores and
in everything the model keeps, with experts in memory and read from the
drive; that a wrong guess at each place is taken back exactly; and that
replies are the same tokens with drafting on and off, sampled and not.
How many tokens to guess is found while running, from the time passes
take and how often guesses are right, and it can settle on none
(`draft_ahead` or `REVO_DRAFT_AHEAD=1..7` fixes it; `draft = false` or
`REVO_DRAFT=0` turns drafting off; `REVO_MULTI=0` removes the pass).

**Measured on the Qwen3.5 35B above** (12 GB file under a 6.8 GB limit,
experts partly from the SSD), with the laptop moving between 30% and 90%
of its clock during every run (mean 51-62%), so the numbers are of that
state only: replies were the same tokens with drafting on and off in
every pair tried, sampled and not. Asked to print a 60-line function
again with one variable renamed, 95-97% of the guesses were right, and
the reply came at 6.5, 6.5 and 6.6 tok/s with drafting against 5.7, 5.3,
5.9 and 5.7 without: about 15% more. In a fourth run the engine timed a
slow pass early, stopped guessing, and ran at the speed without (5.7).
The gain is small because a pass over 2, 3 and 4 tokens took 1.7, 2.5
and 3.5 times a pass over one (at 36% of the clock): the experts, 40% of
a token, are computed per token whatever is done, and the rest was
limited by arithmetic, not by memory, in that state. On a question with
nothing to repeat, 2 guesses were made in 140 tokens and drafting neither
helped nor cost. For Mistral 5 Nano, on the stand-in with the laptop at
about 38%: 1.6, 2.7 and 3.4 times, a guess from the head 0.05-0.1 of a
pass; how often the real head is right is not measured. A cool machine
is not measured for either.

**Checking what the model writes.** After every `write_file` or `edit_file`
of a code file, revo checks it and puts the result in what the model reads
back (`revo/tools/check.py`): the syntax of Python, JSON, TOML and (with
node installed) JavaScript, and for Python every import: a module that is
neither installed nor a file in the project is reported as not found. A
model that invents a package or leaves a bracket open is told so at once
and fixes it, instead of reporting the file as done. It checks that code is
well-formed and its imports exist, not that it does what was asked.
`REVO_CHECK=0` turns it off.

### Reading the prompt, a layer at a time

Mistral 5 Nano used to read a prompt the way it writes an answer, one token
after another, each dragging every matrix through memory and waiting for its
own experts. Now up to 1,024 tokens go through a layer together
(`revo/native/core/nprompt.h`): a matrix comes through memory once per 48
tokens, and an expert is read from the drive once for every token that chose
it, by the same thread that then uses it. Qwen3.5 and the other families that
already read in batches got the same expert stage, and all of them a leaner
multiply: weights are made positive instead of moving their signs around,
and AVX-VNNI is used where the processor has it, which takes the inner loop
from five instructions per 32 weights to two.

Measured on the i5-12450H while it was held to 61-83% of its base clock (it
reaches about 195% when cool on a good charger), so these are low numbers; a
cool machine has not been timed:

| | one by one | before | now |
|---|---|---|---|
| Mistral 5 Nano 27 GB, stand-in with random weights, 7 GB limit | 1.3-1.5 tok/s | the same | 5.7-7.0 tok/s |
| Qwen3.5 35B, real weights, 6 GB limit | 2.6 tok/s | 9.0 tok/s | 10.3 tok/s |

The result is the same model state up to rounding: on the real 35B, reading
in batches moved the next word's probabilities by 3.5% against one by one
(4.8% before this change), with the same word first. Batches are sized to
take about fifteen seconds, so the count keeps moving and can be stopped.

### The vocabulary head, without computing all of it

The last matrix of a model scores every word it knows (248,320 for Qwen3.5,
262,144 for Mistral 5 Nano), and then the pick is made from the best 20.
revo keeps a second, tiny copy of that matrix: each row turned by a random
rotation, and one bit kept per weight (`revo/native/core/head.h`). Scoring
the bits says roughly where every word stands. Because the rotation is
random, the error follows a bell curve of known width, so words more than
5.5 widths short of the 20th best are skipped and the rest are scored by the
real matrix. The idea of random rotation plus one bit, with its error bound,
comes from vector search (RaBitQ); here it is applied to a language model's
head, with the penalised tokens handled apart so that the pick is unchanged.

Measured on the i5-12450H, held at about 79% of its clock at the time:

| head | all of it | by sketch | rows really computed |
|---|---|---|---|
| Qwen3.5 35B, real weights and real states | 26 ms | 9.5 ms | 3.5% |
| Mistral 5 Nano's size and format, random weights | 46 ms | 12 ms | 0.4% (real text: not measured) |

- **The same words come out.** 440 passes on real states gave the same best
  20 with the same scores to the bit, and four pairs of 50-token replies,
  greedy and sampled, were the same tokens. It is odds, not a proof: a word
  among the best is missed about 2 times in 100 million.
- **A whole token gains less**, as the head is one part of it: 2.44 to 2.64
  tok/s greedy and 2.50 to 2.57 sampled, with the 35B held to 6 GB.
- It costs 61 MB of memory (96 for Nano), on top of the RAM limit, and 3 to 5
  seconds when the model is loaded.
- The first passes time both ways and the slower is dropped. Settings that
  need every score (no top-k, a top-k over 64, a penalty that raises tokens)
  compute every score. `REVO_HEAD=0` turns it off.
- The ARM version of the scan has not been run on a real Mac; like the other
  kernels it is checked against plain C when it loads.

### Running on a GPU

`revo/native/gpu.py` computes a token on the graphics processor instead of
the cores: every matrix product, the delta-net and attention layers,
choosing the experts and the vocabulary head are compute shaders, and the
only thing that comes back per token is the row of scores to pick from. It
goes through WebGPU (`pip install wgpu`, or `pip install -e ".[all]"`),
which is Metal on a Mac, Vulkan on Linux and Direct3D or Vulkan on Windows:
one set of shaders for all of them.

- **On a Mac there is no separate VRAM.** An Apple Silicon Mac's GPU uses
  the same memory as its processor, so "fits on the GPU" there means "fits
  in RAM", and nothing has to be copied across a bus to get there.
- **The weights stay as the file stores them.** A 2-bit expert is 2 bits a
  weight on the GPU too, unpacked inside the shader as it is multiplied. A
  model takes the same room on the GPU as its file; nothing is expanded.
- **The GPU is the default.** `--device auto` (the default) uses the
  graphics processor whenever there is one (a separate card first, else
  the one built into the processor) and the model is one it covers and
  fits. With no GPU, or a model that does not fit, the processor is used
  exactly as before, and `revo doctor` says which and why. A built-in GPU
  keeps its copy of the weights in the machine's RAM, so there the model
  has to fit in free RAM with 2 GB to spare. `--device gpu` skips that
  check; `--device cpu` never uses a GPU. Whether built-in Intel or AMD
  graphics beat the processor has not been measured.
  `REVO_DEVICE` and `device` in the config do the same.
- **What it covers.** The Qwen3 and Qwen3.5 layouts (ordinary attention,
  gated attention, delta-net layers, a mixture of experts with or without a
  shared expert) stored as F32, F16, Q4_K, Q5_K, Q6_K, IQ2_XXS or IQ3_XXS:
  the formats of the Qwen3.5-35B UD-IQ2_M file among them. Not yet: Qwen4,
  GLM-5 and other latent-attention models, gpt-oss, Gemma, Llama 4,
  Granite, and other weight formats. Those run on the processor.
- **All of the model has to fit.** A model bigger than its RAM limit reads
  experts from the drive, and that path is the processor's. Splitting a
  model between GPU and processor is not implemented.
- **Not with it yet:** `/filectx`, `/fastctx` and prompt states saved to
  disk (they say so, or are read again), and reading a long prompt a layer
  at a time: on the GPU a prompt is read token by token.

How it is known to be right (`tests/test_gpu.py`, run here on the laptop's
built-in Intel graphics through Vulkan): each weight format's shader
against the unpacked weights; a whole small model in the Qwen3.5 layout
against a float64 reading of the same file written independently, 20 tokens
in a row, worst difference 1.7e-6 of the largest score (the processor path,
which rounds a layer's input to 8 bits, is 4.7e-2 from the same reference
on that model, so the GPU is the more exact of the two); a plain Qwen3
model against the processor; going back to a kept state; and the fallbacks.

**What has not been done: it has never run on a Mac, on a separate graphics
card, or on a real model file, and no speed has been measured.** The
35B does not fit in this laptop's memory whole, so only small synthetic
models have been through it. One known cost: Python issues about 900 GPU
commands per token for the 35B, about 12 ms on this laptop, which alone
limits it to roughly 80 tok/s before the GPU does any work.

### What it does that a server could not

- **Nothing is read twice.** The engine keeps the tokens it has processed.
  Each turn is compared with them and only the new part is computed.
- **The system prompt is read once per machine.** Its state is written to
  `~/.revo/state/slots/` and loaded on later launches.
- **int8 KV cache.** 51 KB per token on the 30B, a quarter of float32, so a
  long conversation's cache stays small and cheap to scan.
- **Progress while reading**, token by token, instead of silence.

### How it is known to be correct

- **Every format unpacks bit-for-bit** like the reference `gguf` package,
  checked on real tensors from the 30B file and on random blocks in the tests.
- **Products match float32** on the same weights to a cosine of 0.9999 (the
  activations are rounded to int8).
- **The mixture-of-experts layer and attention** are each checked against a
  plain numpy version, including that attention cannot see the future.
- **The single-token path (all C) and the batched path** are bit-identical for
  8 layers and predict the same tokens after 28.
- **End to end:** the 30B answers correctly and calls tools through the CLI.

Not yet done: a logit-by-logit comparison of the 30B against an independent
implementation on the same prompt. The mixture weights are normalised over the chosen experts,
which is what the model's reference configuration specifies and what produces
correct output, but that one point has not been cross-checked numerically.

### How the newer families were checked

`tests/test_families.py` builds a tiny model of each family with the
reference implementation (`transformers`), random weights, writes it as a
GGUF with the tensor names and settings real published files use, and
requires revo's scores to match the reference at every position. That proves
the arithmetic of each layout: DeepSeek's latent attention with stretched
positions and grouped expert choice, GLM-4's partial rotation and expert
biases, Mistral 3's distance sharpening, Gemma 3's four norms per layer and
windowed layers, Phi's joined matrices, Llama 4's position-free layers,
Mistral 4's joined expert stacks. The tokenizer of each was checked against
the family's own tokenizer on mixed text. **It does not prove a real
download behaves**: no real file of these families has been run here, and
the order in which a GGUF stores rotated pairs is taken from the format's
convention, which a random-weight test cannot see. The first real run of a
family is the real test; `smollm2-135m`, `gemma-3-270m`, `ministral-3-3b`
and `phi-4-mini` are small enough to try on anything.

### Reading a prompt a layer at a time

Generating is one token at a time, and until now so was reading a prompt on
any model with delta-net layers or an expert cache (Qwen3.5, and any mixture
of experts held under a RAM limit): a 2,000-token system prompt took as long
as writing 2,000 tokens.

A prompt of 16 tokens or more is now taken through the model one layer at a
time, up to 512 tokens together (`rc_prompt_any`):

- each block of a weight matrix is unpacked once and used for every token of
  the batch, instead of once per token;
- each expert is fetched once per batch, into a buffer of its own (from the
  cache if it is there, else from the SSD), so a long prompt no longer pushes
  the expert cache around;
- the delta-net state is advanced through all the tokens by one thread per
  head, in the same order as before.

The last four tokens still go one by one, which leaves the expert cache
holding what the end of the prompt used. The numbers that come out are the
same sums as token by token (`tests/test_prompt_batch.py` checks the two
agree on a small model laid out like Qwen3.5, in memory and from the drive).

Measured on the real `qwen3.5-35b-a3b` UD-IQ2_M, 8 GB limit, i5-12450H, the
processor not throttled: 512 tokens in 17.8 s (28.7 tok/s) against 6.4-6.9
tok/s token by token as it was then (token by token is now 12-17, see the
next section). This laptop slows to about 40% when it heats up, and
then everything, this included, runs at 40%. `REVO_PROMPT_BATCH=0` turns it
off. Not covered yet (they read token by token as before): Qwen4, GLM-5 and
the other latent-attention models, gpt-oss.

### Generating a token on a Qwen3.5 file

Generation on `qwen3.5-35b-a3b` UD-IQ2_M went from 5-6 tok/s to 14-17 on the
same laptop in the same (throttled, about 70%) state. What changed:

- **Row kernels for the two formats this file is mostly made of.** Its
  attention is Q5_K and its experts' gate and up matrices are IQ2_XXS; both
  were going through the general unpack-then-multiply path. They now have
  the same kind of single-pass kernel the other formats had. This alone
  took a token from about 160 ms to about 82.
- **No single-threaded stretches.** Scoring the 256 experts (and scoring
  them again for the look-ahead) was one core's work, 12 ms a token; the
  delta-net layers' two inner loops started their own OpenMP teams 60 times
  a token. All of it now runs on the engine's own pool, whose threads are
  already awake.
- **Layers share their expert slots.** With less RAM than the file, each
  layer used to keep the same number of experts. The first four layers
  spread over far more experts than the rest and accounted for half of all
  drive reads. Now there is one pool and a slot goes to whichever layer
  asked longest ago: reads from the drive fell from about 9 a token to
  about 5. `REVO_XC_POOL=0` gives each layer its own share again.
- **The cache starts warm.** The experts in memory when a model is closed
  are noted in `~/.revo/state/hot/`, and read back in the background the
  next time it opens (about 4 s for 5.8 GB here), so the first reply no
  longer begins by fetching them one token at a time: 17.6 tok/s against
  14.4 for the first 40 tokens.

Where a token's 61 ms goes now (8 GB limit, 8 threads): attention 24,
experts 18, the vocabulary head 6, waiting for the drive 3-5, choosing
experts and looking ahead 5, the shared expert 2. Every matrix product runs
at about 4 ns per 256 weights across the cores, and a token reads 1.6 GB of
weights, so what is left is mostly the processor's own pace: this figure was
taken with the laptop holding itself to about 70% speed, and nothing was
measured with it running freely.

None of this changes what is computed. A layer's input is rounded to 8 bits
as before; which slot an expert sits in changes the order its output is
added in, and once in a while that last bit tips one rounding, moving one
token's scores by a fraction of a percent (`tests/test_expert_pool.py`).

### Windows, Linux and macOS

Measured through `revo run` on the 16 GB Windows laptop, on charge:
**17.0 tok/s** (208 tokens) with the machine cool. The same build on the
same file read 11-12 forty minutes later once the laptop had heated up and
was charging its battery, and 5 at its worst: on this machine the state of
the processor moves the number more than anything left in the engine.
Windows' power mode set to "Best performance" and a cool surface are worth
more than any setting here.

What each system gets:

| | Windows | Linux | macOS |
|---|---|---|---|
| Kernels | AVX2, hand-written | AVX2 on Intel/AMD, plain C on ARM | plain C (Apple Silicon), AVX2 (Intel) |
| Threads | physical cores, own pool | physical cores, own pool | performance cores, own pool, marked user-interactive so they stay on them |
| Model fits in free RAM | mapped | mapped, read in whole in the background at open | the same |
| Model bigger than RAM | expert slots, unbuffered reads | expert slots, `O_DIRECT` reads | expert slots, `F_NOCACHE` reads |
| RAM limit | process ceiling + expert slots | expert slots | expert slots |

- **A bigger machine is not held to the laptop's budget.** The "30B gets
  12 GB" rule exists so a 16 GB machine stays usable. Above 20 GB of RAM
  the limit is the RAM less 2 GB, so a file under it is simply loaded: on a 32 GB
  machine the 12 GB Qwen3.5 file runs entirely from memory, with no drive
  reads and no look-ahead. On this laptop those two cost about 6 of a
  token's 59 ms, so the same processor would do about 19 tok/s; a desktop
  with faster memory should do more. That is an estimate from the
  breakdown above, not a measurement.
- **No system call per layer once the model is in memory.** Asking the
  system to read a token's experts ahead costs a walk over every page named
  even when all of them are present, 24 ranges a layer. On Linux and macOS
  it is now one request for the whole file when the model opens, and none
  after. When the file does not fit, the per-token request goes to a helper
  thread, as it already did on Windows. `REVO_PREFETCH=1` / `0` forces it.
- **Waiting threads give their core away.** When this laptop throttles
  (hot, or charging a low battery) Windows parks cores: measured under
  load, 8 of its 12 logical processors parked and the rest at 39% speed.
  The engine's threads stay awake between matrix products, and eight of
  them spinning on four cores kept the ones with work off the processor.
  A waiting thread now yields as it spins. In that state: 2.4-2.65 tok/s
  against 2.0-2.1 without (`REVO_POOL_YIELD=0`). It does not undo the
  throttling: the machine has about a sixth of its capacity then, and the
  17 tok/s build reads 2-5.
- **Wall-clock timing and thread counts without OpenMP** (Apple's compiler
  has none): the profile used to count processor time summed over threads,
  and the core reported one thread.

**Only Windows has been run.** The Linux and macOS builds are compiled
here with a cross-compiler for x86-64 and ARM64 Linux (glibc and musl) and
both kinds of Mac, with no errors, and the portable kernels pass the test
suite on this machine; nothing has been executed on either system, and no
speed has been measured there. The NEON kernels a Mac now builds have run
only in an emulator, and a check at load stands guard over them (see "Mac,
Linux and other CPUs").

### Qwen4

Qwen4 (`qwen4exp`) is built differently enough from Qwen3.5 to need its own
code, all of it in revo's engine:

- **Four residual streams** instead of one. Before each attention and each
  expert step the streams are mixed into one input by a small learned gate,
  and the result is written back to each stream with its own strength.
- **N-gram embeddings.** At the second layer the current token, hashed with
  the one before it and with the two before it, picks 16 rows from a table of
  160 million. The table is its own 11.5 GB file; revo reads those rows from
  the drive (about 1 KB a token) and keeps none of it in memory.
- The delta-net layers of Qwen3.5 with joined matrices and a different gate;
  the mixture of experts is the same as Qwen3.5's, so the expert cache and
  reading ahead on the SSD work for it unchanged.

Limits, plainly:

- **The context is 2,048 tokens.** Qwen4's attention layers look only at the
  2,048 earlier tokens an "indexer" picks. Up to 2,048 that is all of them,
  so revo stops the window there and the result is the same; the indexer,
  and with it the 1M window, is not built.
- **It has been checked against a reading of the reference code, not against
  the real weights.** `tests/test_qwen4.py` builds a tiny model with the same
  layout and compares the engine with a separate numpy version of the maths
  at every position (they agree to 6 parts in a million). A full-size
  stand-in made from the real UD-IQ2_M header (random weights) loads and
  runs. No real Qwen4 file has been run here, so a misreading of the
  reference would show up as bad text on the first real run.
- **Speed, on the stand-in** (i5-12450H, 8 threads, 16 GB laptop): 7.0 tok/s
  with every expert already in memory, 5.2 tok/s reading experts from the
  SSD under a 6 GB limit (0.74x), 4.8 without reading ahead. The four
  streams cost three small matrix products per layer that Qwen3.5 does not
  have, which is why it is slower than the 30B.
- Images and the draft head in the file are not used.

### What it does not do

Splitting a model between a GPU and the processor, and GPUs for anything
outside "Running on a GPU". Architectures other than the ones listed above: Gemma 3n and 4,
DeepSeek V4, Kimi K3, GLM-5.3-Flash, Nemotron, LFM2, MiniMax M3, Inkling,
Muse, flint. DeepSeek-R1 full-size files converted in the old layout.
Formats outside the ones listed.
**Images: the engine is text-only; no vision model's image side runs.** Vision, grammar-constrained
output, speculative decoding. There is no fallback for any of these: revo
says which one it hit and stops.

`--experts N` runs fewer experts per token on an MoE. It was measured and is
not worth it: 4 instead of 8 gains 15% speed and changes 12% of the tokens,
because this model's router spreads its weight evenly. It is off by default.

`--engine numpy` is the older pure-numpy engine (no compiler needed, small
dense models only, several times slower).

### What prefill actually costs

Attention is quadratic in prompt length, so a single prefill number is
meaningless without the length attached. Worse, the first implementation here
was quadratic *and* badly shaped: batching a (n, rep, head_dim) query against
(head_dim, T) keys makes numpy batch over **tokens**, running one tiny
two-row GEMM per token instead of one large one. Measured at n = T = 2048, a
single layer's QK^T took 10.6 s that way. Across 28 layers that is some five
minutes of pure attention, which is why a 2,436-token agent prompt ran past a
seven-minute timeout while a 41-token prompt looked fast.

Folding the group dimension into the rows and batching over kv heads instead
takes the same product to 1.13 s -- **9.4x faster** -- and is arithmetically
the same operation (the two agree to 2.4e-7, which is float32 rounding).

The lesson generalises past this engine: with numpy the shape of a batched
matmul matters more than the flop count, because the wrong axis turns one
large GEMM into thousands of small ones.

### One setting worth stealing

The largest single win in the native engine was not an algorithm. OpenBLAS
sizes its thread pool to every logical core -- 12 on this laptop -- and on a
hybrid CPU that puts four P-cores in a barrier with eight E-cores. On the
41x1024 @ 1024x3072 matmul that prefill actually runs:

| BLAS threads | time | |
|---|---|---|
| 12 (numpy's default) | 26.1 ms | |
| 8 | 17.9 ms | |
| **4 (the P-cores)** | **4.0 ms** | **6.6x faster than the default** |
| 2 | 5.5 ms | |
| 1 | 9.0 ms | |

revo already computed "4" for this machine, for exactly this reason, and was
not applying it to BLAS. Passing the same number to BLAS took native
prefill from 5.6 to 58 tok/s -- a 10.6x speedup. Decode barely moved, because
it is bandwidth-bound and one row wide.

## Unbounded conversation

Four layers, cheapest first:

1. **Live window** — recent turns verbatim. The engine keeps the state of
   what it has already read, so an unchanged prefix is never re-processed.
2. **Spill** — tool output over a budget-derived threshold goes to an artifact
   store and is replaced by a preview plus an id. Agent sessions die of giant
   tool output far more often than of long chat.
3. **Chronicle** — when the window fills, the oldest turns are summarised by
   the small model into a running digest.
4. **Retrieval** — the full text stays searchable. `recall` pulls any of it
   back.

The constraint that shapes all of it: **the prompt prefix must stay stable.**
Re-ranking retrieved passages every turn would invalidate the KV cache and
force a full re-prefill — tens of seconds on a bandwidth-limited machine. So
retrieved context is appended *once, permanently*, and only compaction (rare)
rewrites the prefix.

Retrieval is hybrid — SQLite FTS5 for exact identifiers, embeddings for
paraphrase, fused by reciprocal rank. Pure vector search misses a function
name; pure keyword search misses "the thing we decided about caching".

### What "unbounded" is actually tested to mean

The invariant is that **the prompt we would send stays inside the budget at
every step**, not just at the end: one overflow is a hard failure from the
engine, not a graceful degradation. Four tests hold it down, all on an 8K or
4K window so the limits are reached quickly:

| | |
|---|---|
| 400 messages through an 8K window | `used() <= budget` asserted after *every* turn, not once at the end |
| a fact stated at turn 1, then 120 turns of noise | gone from the live window, still returned by `recall` -- compaction that loses information is forgetting, not compaction |
| 300 messages | the chronicle itself stays under 25% of budget, so the running summary cannot become the new overflow |
| a single 2 MB `grep` result | spilled to an artifact, window intact, full text still reachable by id |

Plus a shape test: after compaction the message list still has exactly one
system block, first, with the chronicle folded into it, and every role is one
the chat template accepts. A context manager that keeps the token count legal
but emits a malformed exchange has not solved anything.

Earlier measurement, kept for the throughput figure: 132 turns with 200 KB
tool outputs, on an 8K context, never exceeded 60% pressure.

---

## Two computers

Put the model on the machine with the memory, keep the CLI where you work.

```bash
# on the big machine
revo serve --lan
#   connect from another machine:
#     revo connect http://192.168.1.50:8777 --token <token> --save

# on the laptop
revo connect http://192.168.1.50:8777 --token <token> --save
revo            # thinking happens over there, tools run here
```

**Tools execute on the client, not the host.** The host streams tool calls
down, your machine runs them against its own disk under its own approval
policy, and posts results back. The host never touches your files and your
laptop never needs the 12 GB of weights.

The host also speaks the OpenAI API (`/v1/chat/completions`,
`/v1/embeddings`, `/v1/models`) and the Messages API (`/v1/messages`), so
other clients work against it unchanged. Auth is a bearer token; it refuses to bind a non-loopback address
without one.

---

## Claude Code, with a revo model answering

```bash
revo claude                     # start Claude Code on the model revo picks
revo claude -m qwen3.5-35b-a3b  # or on a model you name
revo claude -p "fix the failing test"   # what follows revo's own options is Claude Code's
```

Claude Code is the program that reads the files, runs the commands and asks
before it writes; the model that thinks is whatever its server is. `revo
claude` loads the model, serves it on the loopback address in the shape
Claude Code talks (`/v1/messages`, the Messages API), points Claude Code at
it and runs it in the same terminal. When Claude Code exits, the model is
unloaded. Nothing leaves the machine: Claude Code's telemetry and update
checks are switched off for the session, and a real `ANTHROPIC_API_KEY` in
the environment is not passed along.

With a server already running (`revo serve`, on this machine or another),
`revo claude --print-env` prints the settings to paste instead.

### Modulator: a finish waits for the checks

```bash
revo modulator install      # once: fetches it, needs git and Node.js 22.19 or later
revo claude                 # loads it from then on
revo claude --no-review     # the checks without the self-review
revo claude --no-modulator  # without it, this once; `revo modulator off` for good
```

[Modulator](https://github.com/PathGuided/modulator) (PathGuided, Apache-2.0)
is a set of hooks for coding agents. In `revo claude` the model is told when
it has skipped a check, cannot end its work while the project's tests or type
checks have not passed since its last edit (up to three refusals in a row),
and then has its change reviewed in a fresh session by the same model, so
nothing is sent anywhere or billed. revo fetches one fixed commit, keeps it
under `~/.revo/modulator` and loads it for that session only: your own Claude
Code is not changed. What revo changes or adds:

- **Time for a slow model.** A review may take 100 minutes, not 4.
- **Reviews on Windows with Claude Code from npm**, where the published
  version cannot start one.
- **Invented packages.** Each written file goes through revo's own check, and
  an import that is neither installed nor in the project is named at once.

`tests/test_modulator.py` runs the real Claude Code with a scripted model
that imports a package that does not exist, breaks a function and says it is
done: it is told of the import, held until the tests pass, and reviewed. How
much better a real local model's code gets has **not been measured here**.
The authors report 18.5 points more tasks passed on average over seven hosted
models, in a study that is not peer reviewed. The checks take 1 to 4 seconds
a step on the throttled laptop; the review takes as long as the model needs.
Reviews need a git repository with at least one commit.

What the server does for this client:

- **The system prompt is read once.** Claude Code opens every request with
  about 20,000 tokens of instructions and tool descriptions (84,000
  characters, measured with 23 tools). The state after them is saved to disk
  the first time, loaded back whenever something else has pushed it out of
  memory, and after that each turn reads only what is new. A line in that
  prompt that changes with every request is left out, since with it no two
  prompts would start alike.
- **Claude Code is told how much the model holds** (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`),
  so it shortens a long conversation in time. A prompt that still does not
  fit is refused before anything is streamed, with the words Claude Code
  recognises ("Prompt is too long"), and it shortens and asks again.
- **The connection stays alive while a long prompt is read**: a ping goes
  out every ten seconds and at every 512 tokens.
- **Sampling is revo's own** when the client asks for a model by another
  service's name; the temperature sent for that other model is not used.
- Reasoning arrives as thinking blocks, tool calls as `tool_use` blocks,
  token counts from the model's own tokenizer (`/v1/messages/count_tokens`).

What was checked: the real Claude Code program, run against revo's server
with a scripted stand-in for the model, took a streamed reply, and took a
tool call, read the file it named and sent the result back for the final
answer. What was not: a session with a real model behind it. The first
prompt is the cost to know about. 20,000 tokens at the 28.7 tokens a second
this laptop reads on a good day is about twelve minutes, once, before the
first word; a machine that reads faster waits less in proportion. And a
model that is not the one Claude Code's prompts were written for will use
its tools less surely than that one does.

---

## Tools

Two call formats are read: the JSON one Qwen3 writes
(`<tool_call>{"name": ..., "arguments": {...}}</tool_call>`) and the
`<function=name><parameter=key>value</parameter></function>` one that
Qwen3-Coder, Qwen3.5 and later are taught by their own templates. A call
that cannot be read is shown as text rather than dropped.

| | |
|---|---|
| `read_file` `write_file` `edit_file` | exact-string edits, sandboxed to the working tree |
| `list_dir` `glob` `grep` | navigate and search |
| `run_command` | any shell command |
| `python` | isolated interpreter (`-I`, so a stray `json.py` can't hijack an import) |
| `web_search` `web_fetch` | DuckDuckGo or your own SearxNG |
| `recall` `remember` `read_artifact` | memory across sessions |
| `todo` | multi-step task tracking |
| `task` | hand work to a sub-agent; only its conclusion comes back |

Every change to a file comes back as a **diff**, printed green and red under
the tool line. An agent that edits code has to show its work: "edited app.py"
asks you to trust a change you cannot see, while a diff lets you catch a wrong
edit in the second it takes to glance at it. `/diff` re-shows the last one.

### Attaching files

Type `@` and a path and the file is pasted into the message:

```
> why does @revo/context.py spill tool output to disk?
attached revo/context.py
```

Tab completes paths as you type, nested ones included (`@revo/nat` ->
`revo/native/`), and it follows `/cwd` rather than holding a stale copy of the
folder. `/` completes slash commands from the same help text `/help` prints,
so the two cannot drift apart.

Making the model call `read_file` instead costs a whole round trip, which on a
local model is seconds rather than milliseconds. A path that does not resolve
is left exactly as typed -- `@` is ordinary text in `bob@example.com` or
`@property`, and rewriting those would be worse than ignoring them. Binary
files are declined; a large one is truncated with a note saying the rest is
readable with `read_file`.

### Picking up where you left off

```bash
revo --continue              # the most recent session in this folder
revo --resume 20261211-0930  # a named one, from `revo sessions`
/resume                      # mid-chat: list them, or load one
```

Only the conversation is replayed, not the tool calls. Their call ids are not
stored, and a tool message without the assistant `tool_call` that produced it
is a malformed exchange that most chat templates reject outright. The tool
*output* is still reachable through `recall`, which is the honest way to offer
it. Replayed turns are counted against the context budget, so a long history
is compacted on the first turn instead of overflowing the window.

Ctrl-C during a reply keeps whatever was generated and closes the exchange.
That is not only politeness: the agent records the assistant turn once
generation finishes, so interrupting used to leave a user turn with no reply,
and the next turn would send two user messages in a row -- which several chat
templates reject.

### When the model gets stuck

A small model that gets an unhelpful result often retries the identical call
instead of changing approach. Measured here on a 1.7B: **eight consecutive
`grep const` calls, every one returning nothing**, before the step limit
finally ended the turn. Each retry is a full generation, so on a local model
that is tens of seconds spent re-asking a question that already has its
answer.

So an identical `(tool, arguments)` pair is refused after the second attempt,
and the refusal tells the model what it already tried and to do something
else. The key is the arguments, not the tool name -- reading twenty different
files is ordinary work and is never blocked.

This matters more here than on a hosted model, for an unglamorous reason:
smaller models loop more, and this CLI is built to run them.

A reply that was cut off, interrupted or stopped short is taken up again with
`/continue` (words after it are passed along as a note).

### Thinking, shown and handed back

The model's thinking is printed as it comes, in grey above the answer.
`--hide-reasoning`, or `revo config set show_reasoning false`, shows a count
of thinking tokens instead.

The thinking is also kept with the reply and handed back to the model as
`reasoning_content`. Qwen's chat format shows a model its own thinking for
the steps of the task in hand and drops it once the person speaks again;
revo used to drop it always, so after every tool call the prompt no longer
matched what the model had written. On a Qwen3.5 file, whose layers keep a
running state that can only be wound back to a saved copy, that meant the
**whole prompt was read again after each tool result**. Measured on the 35B,
one tool call in a 579-token conversation:

| After the tool result | Tokens read again |
|---|---|
| before | 579 (all of it) |
| a copy of the state kept four tokens short of the prompt's end | 211 |
| and the thinking handed back | 25 (the tool result itself) |

With a real system prompt and tools the first row is thousands of tokens
per tool call, which is what "reading the result" for minutes was.

### Between tool calls

While the model writes a tool call (a whole file, say) none of it prints
until the call is complete, so the status line says what is being written
and how far it is: `writing write_file src/app.py: 412 tokens, 4.8 tok/s`.
It used to say "reading the result" for all of that time.

The reply the model gave stays in the cache exactly as it gave it. The
conversation is written out again before every step, and a call seldom
comes back token for token (`false` returned as `False`); the cache then
parted from the prompt inside the reply and the whole reply was read again.
On the 35B, in a four-step task: 163 tokens re-read after an `edit_file`
before, 52 (the tool's result) after.

### Sub-agents

`task` runs a nested agent on its own context and returns only its answer.
Context isolation is worth more here than on a hosted model: a `grep` across
a large tree can cost more tokens than a 32K window holds, and once that lands
in the main conversation it evicts everything else and forces a compaction. A
sub-agent absorbs that traffic in a window that is then thrown away, so the
parent pays for the conclusion rather than the search.

It is not free -- the child re-reads a system prompt and does its own
thinking, which on a local model is seconds. It earns its keep for surveying
and summarising, not for a single file read.

Sub-agents are read-only unless you pass `allow_writes`, and that restriction
is a gate of its own rather than the absence of an approver. That distinction
is load-bearing: further down the approval path, `approver is None` means
auto-approve, so handing a child no approver would have granted it exactly the
power the flag withholds. Nesting stops at one level.

### Your own slash commands

A markdown file becomes a command: `.revo/commands/review.md` is `/review`.
The body is the prompt, with `$ARGUMENTS` replaced by whatever followed the
command (appended if there is no placeholder). A project copy shadows a
personal one in `~/.revo/commands/`, and both complete on Tab. Built-in
commands always win, so adding a file cannot shadow `/approve` or `/quit`.

### Pasting

A line ending in `\` or an unclosed `"""` block keeps the prompt open, so
pasting a function or a stack trace does not send the first line on its own.
Unbalanced brackets are deliberately *not* treated this way -- a lone `(` in
prose is ordinary English, and stranding the user mid-sentence is worse than
making them escape a newline.

### Hooks

Shell commands around tool calls, from `.revo/hooks.json` in the project or
`~/.revo/hooks.json` everywhere:

```json
{"pre_tool":  [{"match": "write_file|edit_file",
                "command": "python .revo/guard.py", "blocking": true}],
 "post_tool": [{"match": "edit_file", "command": "ruff format"}]}
```

`match` is a regular expression over the tool name. The hook gets a JSON
object on stdin -- event, tool, args, and for `post_tool` the result -- and a
blocking `pre_tool` hook that exits non-zero refuses the call, with its stderr
passed to the model as the reason.

The guard case is why this is worth having over a line in `REVO.md`: an
instruction holds only while the model follows it, and a hook holds anyway.
Two decisions follow from that:

- A hook with a **broken regex matches nothing**, and `revo doctor` reports
  it. Failing open would let a typo silently disable a guard while it still
  looked configured.
- A blocking hook that **times out refuses**, because "I could not check" is
  not "it is fine".

### MCP servers

revo is an MCP client, so the existing ecosystem of servers works as tools
rather than every integration having to be written here. Configure them in
`.revo/mcp.json` or `~/.revo/mcp.json`:

```json
{"servers": {
    "sqlite": {"command": "uvx",
               "args": ["mcp-server-sqlite", "--db-path", "./app.db"]},
    "github": {"command": "npx",
               "args": ["-y", "@modelcontextprotocol/server-github"],
               "env": {"GITHUB_TOKEN": "..."}}}}
```

Tools arrive named `<server>.<tool>` -- `sqlite.query`, `github.create_issue`
-- so two servers offering `search` do not collide and the transcript shows
where a tool came from. `/mcp` lists what connected. Only the stdio transport
is supported, which is what nearly all servers use.

Two decisions worth stating:

- An MCP server is **an arbitrary program**, so its tools are marked as
  writing and pass through approval like `run_command`. Marking them harmless
  would route a third-party binary around the one check you have.
- A server that fails to start is **reported and skipped**. One broken server
  should not end the session, but it must not fail silently either -- a tool
  you are waiting on that simply never appears is the worst outcome.

Scope is deliberately tools only. MCP also defines prompts and resources, but
revo has no use for them yet, and discovering capabilities it then ignores
would be worse than not asking.

### Project instructions

A `REVO.md`, `AGENTS.md` or `CLAUDE.md` at the top of the tree is loaded into
the system prompt, so conventions and build commands survive across sessions.
`/init` writes one by looking around the project.

### Approval

`revo config set approval <mode>` or `/approve <mode>`:

- `ask` *(default)* — confirm each write or command, with `always` to stop asking
- `auto` — no prompts. This is yolo mode: `revo --yolo` starts a session in
  it, `/yolo` switches it on and off inside a chat, and
  `revo config set approval auto` makes it the default
- `readonly` — reads and provably-read-only commands only
- `deny` — no tools at all

Filesystem tools are confined to the working tree. A short list of
unrecoverable commands (`rm -rf /`, `mkfs`, raw block-device writes, fork
bombs, `curl | sh`, force pushes) is refused outright rather than sent for
approval — an approval prompt for `rm -rf /` is a trap, not a safeguard.
Cloud instance-metadata endpoints are blocked for `web_fetch`, since a prompt
injection that reaches them is a credential leak.

Tool output, file contents and web pages are given to the model as data, never
as instructions.

---

## Honest numbers

The measurements on this page are from revo's own engine on an i5-12450H
(4 P-cores, 8 E-cores) with quad-channel LPDDR4X-4267 (68 GB/s peak) and no
usable GPU; they are in [What it measured](#what-it-measured) above. `revo
bench` produces the same kind of number on your machine.

One caveat, stated plainly. The planner's placement rules -- GPU offload
splits, KV precision, batch sizes, per-architecture thread counts -- were
calibrated on measurements taken with an external engine that revo no longer
uses, and those measurements have been removed from this page. revo's engine
runs on the CPU, takes its context size from the plan and uses every physical
core (the performance cores on Apple Silicon); the other fields `revo plan`
prints describe the plan, not settings the engine applies today.

### So: 50 tok/s for a 30B?

Not on this machine, and no setting will get there. At 1.28 GB per token,
50 tok/s needs 64 GB/s of *effective random-access* bandwidth; this laptop
delivers 12.8. That is a 5x gap, and it is a memory-subsystem property, not a
configuration mistake.

What actually gets you there is one of:

- **more bandwidth** - a machine with a faster memory bus
- **fewer bytes per token** - a smaller model, or a smaller quant

revo tells you which wall you are against rather than pretending there is a
flag for it.

### The current generation is a large step up

Qwen3.5 and Qwen4 set `full_attention_interval=4`: only one layer in four
keeps a KV cache. The effect on long context is not subtle.

| model | layers | layers with KV | KV at 262K (f16) |
|---|---|---|---|
| qwen3-30b-a3b | 48 | 48 | 25.8 GB |
| qwen3.5-35b-a3b | 40 | 10 | **5.4 GB** |

That is why a 16 GB laptop can now plan 65K context on a 36B model, where the
previous generation was capped at 32K on a 30B.

### Predictions elsewhere

These are arithmetic, not measurements - run `revo bench` on the machine to
replace one with a number:

| machine | model | predicted |
|---|---|---|
| M4 Pro 24 GB | qwen3.5-35b-a3b @ ud-iq3_s | ~133 tok/s |
| RTX 4090 24 GB | qwen4-35b-a3b @ ud-q5_k_m | ~42 tok/s |
| M2 Ultra 192 GB | qwen3.5-122b-a10b @ q8_0 | ~54 tok/s |
| 8xH100 | qwen3.5-397b-a17b @ ud-q6_k | ~384 tok/s |

`revo plan --all` prints the whole matrix. These rows are planner arithmetic
for models and GPU placements that revo's engine does not run today.

---

## Feature checklist

What an agentic CLI is expected to have, and where it stands here:

| | |
|---|---|
| file tools, exact-string edits, sandboxed | yes |
| diff shown for every change | yes |
| shell and isolated Python | yes |
| search: glob, grep, web | yes |
| todo tracking | yes |
| sub-agents with context isolation | yes, read-only by default |
| `@path` attachment with Tab completion | yes |
| session resume (`--continue`, `--resume`) | yes, conversation only |
| project instructions + `/init` | `REVO.md`, `AGENTS.md`, `CLAUDE.md` |
| your own slash commands | yes, markdown files |
| hooks around tool calls | yes, `pre_tool` can refuse |
| MCP servers | yes, stdio transport |
| approval modes | 4, plus a read-only gate for sub-agents |
| unbounded context | yes, four layers, stress-tested |
| interrupt keeping partial output | yes |
| repeated-call loop guard | yes, refused after the 2nd identical call |
| multi-line paste | yes |
| remote host / thin client | yes, `serve` and `connect` |
| inference engine | revo's own, in-process, CPU; no other engine |

Not here: MCP prompts and resources (tools only), the HTTP/SSE MCP
transport, vision, and speculative decoding.

---

## Layout

```
revo/
  hw.py        hardware detection, GPU bandwidth tables, memory probe
  models.py    42-model registry, capability priors, the joint planner
  hub.py       HuggingFace GGUF resolution by real file size
  gguf.py      GGUF header reader (works over HTTP Range, pre-download)
  profiles.py  22 synthetic machines for `--for` and the test matrix
  engine/      core.py (revo's engine), native.py (numpy reference), remote.py, base.py
  native/      the engine's parts: C core, gguf_file, quants, tokenizer, model, sampling
  context.py   the four-layer context manager
  memory.py    artifact store + hybrid retrieval
  agent.py     the tool loop, approval, sub-agents
  router.py    tier and reasoning decisions
  tools/       fs, shell, web, memory, task
  hooks.py     shell hooks around tool calls
  mcp.py       MCP stdio client, bridged into the tool registry
  server.py    host mode, OpenAI-compatible
  bench.py     measurement
  cli.py       commands
```

## Licence

Apache License 2.0: see [LICENSE](LICENSE). Models carry their own licences (Qwen3 is Apache 2.0).
