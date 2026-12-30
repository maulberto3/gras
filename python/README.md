# gras-engine — evolve and train neural networks from Python

`gras` does not hand-design the network: it searches. A population of small
graphs is born, trained and ranked on one seeded stream, and the race ends with
a measured table — every net, ranked — plus the artifacts of what happened.
Architectures are compared while they train, so nothing waits for a generation
to end, and the same seed gives the same run back.

The Rust crate is [`gras`](https://crates.io/crates/gras); this package is its
Python binding.

**Distribution:** `gras-engine` · **import:** `gras` (the PyPI names `gras` and
`gras-py` are unavailable, so only the install name differs).

```bash
pip install gras-engine
```

### CPU or CUDA — chosen at build time

PyPI publishes only the sdist (the wheel is a plain `linux` tag, not
manylinux, and carries no libtorch), so `pip install` compiles the extension on
your machine and the backend is baked into that binary. There is no runtime
switch: the default is CPU, and CUDA is one extra build argument.

```bash
# CUDA build — needs the CUDA libtorch at build AND import time
export LIBTORCH_PATH=~/.flodl/libtorch/precompiled/cu128
pip install gras-engine --config-settings="build-args=--features cuda"
# or, on older tooling: MATURIN_PEP517_ARGS="--features cuda" pip install gras-engine
```

Environment variables never select the backend — `LIBTORCH_PATH` only says
*where* libtorch is, while the feature says *which device the compiled code
uses*. `gras.built_with_cuda` reports which one you got, so a notebook or a test
can refuse to assume a GPU it was not built for. A CPU build still works against
a CUDA libtorch — it simply stays on CPU. The reverse (a CUDA build with a
CPU-only libtorch) imports fine, because `libtorch_cuda.so` is loaded at run
time rather than linked, and fails on the first clock when the engine creates
its CUDA device.

```python
import gras

cfg = gras.RaceConfig(pop_size=10, champion_count=1, max_steps=5)
engine = gras.RaceEngine("data/mnist", cfg, seed=42)
engine.run()                # 'MaxSteps'
print(engine.run_dir)       # results/<timestamp>/ — history.csv, nets/, champions.json
```

## Requirements

- **CPython ≥ 3.12.** 0.2 builds one `abi3` extension (`cp312-abi3`), so the
  same compiled module works on 3.12, 3.13 and 3.14.
- **A build toolchain, because PyPI has only the sdist.** `pip install` runs
  cargo on your machine, so the Rust toolchain is needed to build the binding
  and a C++ toolchain (linker + libstdc++, e.g. `build-essential`) to link
  libtorch. Rust and C++ are install-time requirements only — a wheel built
  elsewhere needs neither at run time.
- **Linux x86_64.** The wheel the CI builds carries a plain `linux` tag, which
  PyPI refuses, so nothing prebuilt is ever installed.
- **libtorch, which is not bundled.** The extension links `libtorch_cpu.so` and
  `libc10.so` at run time, so the machine needs a libtorch distribution whose
  ABI matches the build (libtorch 2.x).

Point the package at libtorch with one environment variable:

```bash
export LIBTORCH_PATH=/path/to/libtorch    # the directory that contains lib/
```

**Where to put it:** `fdl libtorch download` writes `./libtorch` in the project
it runs from — the import (below) finds it there, and `fdl setup` points the
build at it. Otherwise any directory containing `lib/` works with
`LIBTORCH_PATH` pointing at it while the extension is built; the shared
convention is `~/.flodl/libtorch/precompiled/{cpu,cu128}` side by side, so one
machine holds both backends.

On import, `gras` looks for `libtorch_cpu.so` in `LIBTORCH_PATH`, then
`./libtorch`, then `$FLODL_VARIANT` and `{cpu, cuda, cu128}` under
`~/.flodl/libtorch/precompiled`, and
loads it with `ctypes` before the extension imports — so `LD_LIBRARY_PATH` is
not required. If nothing is found you get an ImportError naming libtorch, not
the loader's message. A CUDA build also loads `libtorch_cuda.so` from the same
root.

## Three ways in

```python
import gras, numpy as np

cfg = gras.RaceConfig(pop_size=8, max_steps=3)

# 1. a dataset directory: inputs.bin/targets.bin (or CSV, converted once)
gras.RaceEngine("data/mine", cfg, seed=42).run()

# 2. your own arrays — written as native f32, then the same constructor
X, Y = np.random.rand(1000, 32).astype("float32"), np.random.rand(1000, 4).astype("float32")
gras.RaceEngine.from_arrays(X, Y, "data/mine", cfg, task="regression", seed=42).run()

# 3. a gym/gymnasium environment (discrete actions) — `pip install gymnasium`
import gymnasium as gym
gras.RaceEngine.gym(gym.make("CartPole-v1"), cfg, lr=1e-2, seed=42).run()
```

`task=` presets the loss and the rest of the recipe is chosen by name, while
`RaceConfig` takes the search space. Both tables below are read from
`gras.menus()` in the build you installed, so a name this page shows is a name
that engine accepts:

<!-- gen:py-menus -->
**`RaceConfig(...)` knobs**

| kwarg | accepted strings |
|---|---|
| `activation_pool` | `identity`, `relu`, `gelu`, `silu`, `selu`, `tanh`, `sigmoid`, `mish`, `leaky_relu`, `elu`, `gelu_tanh`, `softplus`, `hardswish`, `hardsigmoid`, `sin`, `cos`, `softmax`, `log_softmax` |
| `combine_op_pool` | `add`, `mean`, `max`, `min`, `mul`, `sub`, `div` |
| `crossover_cull_policy` | `least_fit`, `most_fit`, `fitness`, `inverse_fitness`, `random`, `most_tickets_prob`, `least_fit_most_updates`, `most_fit_least_updates` |
| `crossover_ops_pool` | `one_point`, `uniform` |
| `crossover_selection` | `roulette-updates`, `roulette`, `tournament` |
| `feature_split` | `full`, `random`, `exclusive`, `chunks` |
| `log_level` | `none`, `summ`, `minimal`, `debug`, `trace` |
| `mutation_cull_policy` | `least_fit`, `most_fit`, `fitness`, `inverse_fitness`, `random`, `most_tickets_prob`, `least_fit_most_updates`, `most_fit_least_updates` |
| `standardize_op_pool` | `identity`, `layernorm`, `rmsnorm`, `instancenorm`, `groupnorm` |
| `train_ticket` | `most-fit`, `most-fit-fewest-updates`, `most-fit-most-updates`, `least-fit-fewest-updates`, `least-fit-most-updates`, `least-fit` |

**Trainer and RL menus** — read from the same dict, keyed as `menus()` keys them:

| menu entry | accepted strings |
|---|---|
| `algo` | `reinforce` |
| `fitness` | `cross_entropy`, `accuracy`, `balanced_accuracy`, `top_k_accuracy`, `auroc`, `f1`, `precision`, `recall`, `mse`, `mae`, `rmse`, `mape`, `r2`, `explained_variance` |
| `loss` | `cross_entropy`, `label_smoothing_ce`, `mse`, `l1`, `smooth_l1`, `bce_with_logits`, `focal`, `kl_div`, `poisson_nll` |
| `lr_schedule` | `constant`, `step_decay`, `exponential`, `multistep`, `cosine`, `onecycle`, `cyclic`, `warmup` |
| `metric` | `accuracy`, `balanced_accuracy`, `top_k_accuracy`, `auroc`, `f1`, `precision`, `recall`, `cross_entropy`, `mse`, `mae`, `rmse`, `mape`, `r2`, `explained_variance` |
| `optimizer` | `adam`, `adamw`, `sgd`, `rmsprop`, `adagrad`, `nadam`, `radam` |
| `task` | `classification`, `regression` |
<!-- /gen:py-menus -->

Two entries are not the keyword literally: `metric` is passed as `metrics=[…]`
(plural, a list of informative columns), and `algo=` belongs to
`RaceEngine.gym(...)` alone — `from_arrays()` and a plain `RaceEngine(...)` have
no algorithm to pick. `gras.losses()`, `gras.metrics()`, `gras.optimizers()` and
the rest list one concept at a time, and `gras.defaults()` is every numeric
default a fresh `RaceConfig()` holds. An unknown name is refused when the engine
is built — before the first step — with the valid set in the message.

The latest engine controls are also available on `RaceConfig`:
`train_ticket_max` (`1.0` = no cap), `shield_rank_one` (`False`),
`batch_resample` (`True`), and `evolve_every_fitness` (`0.0` = off).
They are included in `gras.defaults()` and recorded in `engine.json`.

## Determinism is the product

Same seed + same config ⇒ the same run, on the same build: the same
`history.csv` stream, the same culls, the same births. The guarantee is per
build, not universal — CPU and CUDA kernels are different arithmetic.

## What a run leaves on disk

`results/<timestamp>/` (or `run_dir=`), all plain files:

| file | what |
|---|---|
| `engine.json` | the run: seed, clocks, search space, trainer recipe, data dir |
| `history.csv` | every measured clock: net, fitness, loss, your metric columns |
| `attempts.csv` | every evolution roll, including the ones that did nothing — the columns before the last three are the mutation novelty gate: Δ to the nearest blueprint, candidates spent, the floor; the last column is the culled net's score at cull time |
| `nets/<hash>.json` | one blueprint: genome, feature masks, per-port activations |
| `nets/<hash>.safetensors` / `.optim` | its weights / its optimizer moments |
| `champions.json` | the ranking a compatible next run can inherit as founders |
| `final-field.csv` | the stopping table — the report you read |
| `ckpt.json` | the resume frontier |

## Resuming

```python
engine = gras.RaceEngine.resume("results/2026-11-07_1200_ab12")
engine.run()
```

The recipe comes back out of `engine.json`, so a bare call continues the
recorded run: same seed, same search space, same trainer. Keyword arguments
(`max_steps=`, `loss=`, …) are overrides of that record, and a different recipe
is refused by name rather than silently raced. The budget is absolute —
`max_steps=30` on a 20-clock run runs 10 more clocks.

An RL run needs its environment handed back (`resume(dir, env=gym.make(...))`):
the trainer IS the environment, and a gym instance is not on disk. A world that
draws its own randomness outside `reset(seed)` cannot be resumed in either
language, and the parity guard says so.

## Limits, stated plainly

- `run()` is all-or-nothing and **holds the GIL** for the whole race — one race
  per thread, no per-clock control, no Python callbacks.
- `RaceEngine.gym` is **discrete-action only**; a Box action space needs a
  different policy head and objective.
- A Python loss or fitness closure is not accepted: the loss *is* the autograd
  graph, and rankings must be re-derivable. The compiled name menus are the
  contract; Rust is the door for anything custom.
- The wheel is Linux x86_64. It is `linux_x86_64`, not `manylinux`: the
  wheel needs the system's libtorch, so it cannot claim to be self-contained.


## More

- Tour notebook: `python/notebooks/python_bindings_tour.ipynb` — self-contained
  cells, from a directory run to gym, arrays and the CPU/CUDA check.
- Rust crate: https://crates.io/crates/gras · docs: https://docs.rs/gras
- Source, issues and the publishing notes:
  https://github.com/maulberto3/gras
