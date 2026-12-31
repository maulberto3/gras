# gras

**Neuroevolution for Rust** — evolve the architecture while gradient descent
trains the weights, on one continuous, deterministic stream.

**In one sentence.** You bring the data (or the game), the loss and the
optimizer; gras brings a population of candidate networks, keeps them training
side by side, retires the ones that fall behind, and hands back the best one
with a record of how it was found.

**The picture in your head.** Ten runners share a track. Every tick — gras calls
it a *clock* — each runner is offered one split and gets a time. At the next
tick, the slowest lane gets a new
runner: sometimes a blend of two good runners, sometimes a fresh one. Nobody
waits for a "generation" to end — the race is the loop. The runners here are
neural networks, the splits are your training batches, and the times are whatever
you say "better" means.

Docs: [**docs.rs/gras**](https://docs.rs/gras).

## Is this for me?

You'll feel at home if:

- **You already have a training loop** — a tabular dataset, or an environment
  with discrete actions — and the open question is the *network*, not the
  optimizer.
- **You want search folded into training.** There is no separate scoring phase:
  candidates train, get measured, and are replaced on the same clock.
- **You need the answer to be reproducible.** Same seed + same config ⇒ the same
  run, down to the batches and `history.csv`.
- **You can put a libtorch build in your workspace.** gras does not bundle it;
  [Install](#install) says exactly what it needs.

None of that sounds like your problem? [What gras is not](#what-gras-is-not) is
the honest exit.

## The idea, one layer at a time

### Layer 1 — One net, one step, one number

Start with a single candidate network. On clock 7 it trains on batch 7 and is
scored on an eval batch. That score is a noisy thing to trust on its own: one
lucky batch can make a mediocre net look brilliant.

So gras keeps the **last five readings** (`K = 5`) and ranks on their **centre**.
By default the centre is the *median*, which one spike cannot move:

| clock | 1 | 2 | 3 | 4 | 5 | centre |
|---|---:|---:|---:|---:|---:|---:|
| reading | 0.62 | 0.71 | 0.66 | 0.74 | 0.73 | **0.71** |

A later batch scoring 0.95 would pull a plain mean upward. The median barely
moves, so a net cannot buy its place with one good draw. Prefer a mean anyway?
`arithmetic` and `signed-log` are one setter away (`set_fitness_mean_type`).

These five readings are rounded on purpose — they make the median argument land
in one glance. The tables that *are* measurements say so, and are copied from a
recorded run in the tour notebook (Layer 2 and Layer 6).

That is the whole ranking story: **one number per net, built from its own recent
readings.** Everything later reads this same number.

### Layer 2 — Now ten of them, on the same clock

Now put ten candidates in the race (the default population). Every clock they
all step on the *same* seeded stream — the same train batch, the same eval batch
— so the comparison is fair. Each net keeps its own weights and optimizer state;
they share the schedule, not the parameters.

Take four of them mid-run, each with its own five-reading window:

<!-- gen:leaders -->
_Measured in the tour notebook (`python/notebooks/python_bindings_tour.ipynb`): seed
13827759280116606227, 10 nets over 10 clocks. Fitness is `accuracy` and higher is
better, so rank 1 holds the largest centre._

| net | window centre | rank |
|---|---:|---:|
| A | 0.2188 | 1 |
| B | 0.2188 | 2 |
| C | 0.1875 | 3 |
| D | 0.1719 | 4 |
<!-- /gen:leaders -->

Ten nets means ten of these numbers, recomputed as readings arrive. Nothing is
averaged across nets, and no net is compared on a batch another net did not see.
By default each clock draws a fresh random train batch with replacement;
`set_batch_resample(false)` (CLI `--batch-resample false`) walks one shuffled
pass round-robin instead.

### Layer 3 — Now a ranking, and a way out

The ranking gives the field an order. When a replacement slot opens, the weakest
net is the first to go — but "weakest" is read with the update count beside it on
both channels: the default cull takes the weak net that has ALREADY spent
its updates (`--crossover-cull-policy` and `--mutation-cull-policy` both default to
`least-fit-most-updates`), so a newborn that has not been paid yet outranks it and
gets its updates before its tombstone. Both channels also offer the probabilistic
`fitness` (fitter nets are culled more often) and `inverse-fitness` (weaker nets
are culled more often) arms, alongside `least-fit`, `most-fit`, `most-fit-least-updates`,
`most-tickets-prob` and `random`; every cullable net keeps a chance and the draw
is seeded per clock.

By default rank 1 is cullable like every other net. `set_pop_shield_rank_one(true)`
(CLI `--shield-rank-one`) turns on a shield on rank 1 for the whole run. The shield
follows the PLACE, not the identity — whoever stands first is protected, and a net
that loses the top spot loses the shield on the same clock. Both channels honour it
when it is on.

The timing is worth saying plainly: **at the top of a clock, gras uses the
readings it already has to decide who leaves; then the survivors step.** A net
is not culled the instant it has a bad batch. It is culled when the next slot
opens, and that happens continually rather than at a generation boundary.

### Layer 4 — Now two ways to fill the empty lane

A vacated slot does not stay empty. There are two ways in:

- **Crossover** draws two parents and builds a child from them. The default draw
  is `roulette-updates`: it weights each parent by its fitness place and its
  updates place, so nets that are both fit and well trained are more likely to be
  picked, but nothing is locked out. Plain `roulette` weights fitness only. The
  fitter parent is the base by default,
  and inherited genes can drift slightly (`drift_prob = 0.1`). If the two parents
  cannot be combined, the roll is a no-op — a failed crossover never inserts a
  random net.
- **Mutation** inserts a fresh random immigrant, built from the configured
  search pools. A novelty floor (`d_min = 0.4`) keeps it from being a near-copy
  of a blueprint the run already made.

Each channel has a turnover share — 10% crossover, 5% mutation. Read per UPDATES
(`--evolve-every-updates`, the examples' default `20`), the share is dealt once the
median net has gained that many updates: on a tabular run that is roughly every
four clocks, and on an NLP run where one clock is one long step it is once every
twenty updates per net — evolution is not allowed to outrun learning. The fraction
carries between clocks. There is no clock-based fallback: both channels follow
their pace formula forever until learning earns the next roll. `--evolve-every-updates 0` restores
the clock-paced arithmetic (one roll per channel at the default population of
10). `--evolve-every-fitness <speed>` (builder `set_evolution_every_fitness`)
switches the pace to the field's learning speed in fitness per clock instead:
the direction-aware best smoothed fitness is read each clock, its gain is
smoothed over a few clocks, and the rolls scale from that rate — a gain of
`<speed>` per clock deals the full clock batch, half deals half, and a flat
field deals none. Each channel is capped at one population per clock. When
`--evolve-every-updates` is also non-zero (the examples' default is `20`), it
gates the pace: no rolls deal until the median net has gained that many updates
since the last deal, so a population that has not trained enough cannot evolve
on inherited fitness. The fitness pace supersedes the updates pace's old
roll arithmetic while it is non-zero.

### Layer 5 — Now tickets: not everyone trains every clock

Here is the layer that changed the old picture. By default, a live net is not
guaranteed an update on a given clock. It gets a **training ticket** with some
probability, scaled by how well it ranks and how few updates it has had. The
default ticket (`least-fit-fewest-updates`) pays the BOTTOM of the field that has
trained least — the ladder back up is funded from below, where a weak net still
has updates to spend, while the comfortable leader sometimes rests.

If the ticket is denied, the net idles: no train batch, no eval batch, no new
reading. (Set `learn_only` and it still acts and is measured, just without the
weight update.) So the honest version of "everyone keeps learning" is: **the
field keeps being measured, and the ticket decides who gets to improve.**

A ticket cap (`set_train_ticket_max`, CLI `--ticket-max`) limits the share of
the graded field that may win a ticket in one clock: `1.0` in the crate means
no cap, and the examples default to `0.25`.

If you want the constant-training behaviour, set `p_min = 1.0`; that is the
off-switch for the whole lottery. The band, the legs and the learn-only mode are
all knobs, not hard-coded choices.

### Layer 6 — Now the whole race, once more

Put the layers together and one clock looks like this:

1. **Replace first.** Using the last readings, open the clock's crossover and
   mutation slots, evict the victims, and insert the children.
2. **Then step.** Offer every live net its ticket; the ones that get one train
   and are scored on the shared stream. Denied nets idle.
3. **Read.** Each trained net pushes its reading into its own five-slot window;
   the ranking number is the window's centre.
4. **Check the exit.** A step budget, a custom stop closure, or Ctrl+C ends the
   run; otherwise the next clock repeats.

Every 25 clocks (the checkpoint cadence) the live frontier and weights are
written, so a killed run resumes from the same directory with the same seed and
schedule. At the end the directory holds the whole story: `engine.json` (seed,
config, trainer recipe), `history.csv` (every measured clock), `nets/<hash>.json`
(the blueprints), `final-field.csv` (the stopping table) and `champions.json`
(the ranking the next run can inherit).

<!-- gen:artifacts -->
_From the same run as the table above: 48 rows over 10 clocks._

| artifact | what it holds | this run |
|---|---|---:|
| `engine.json` | seed, config, trainer recipe | seed 13827759280116606227, 10 clocks |
| `history.csv` | one row per live net per clock | 48 rows |
| `nets/<hash>.json` | the blueprints | 10 files |
| `final-field.csv` | the stopping table | 10 rows — 8 ranked, 2 unmeasured; top `F = 0.2188` |
| `champions.json` | the ranking the next run can inherit | 1 |
<!-- /gen:artifacts -->

The engine's own default budget is 10 clocks: enough to watch the loop turn,
not enough to search. The examples set their own, much larger budgets.

### The words, briefly

| word | what it means here |
|---|---|
| **clock** | one pass of the race loop; every live net is offered a step |
| **net / candidate** | one network in the population |
| **population / field** | the live nets, taken together |
| **reading** | one fitness measurement, taken on an eval batch |
| **window** | the last `K` readings; `K = 5` by default (every reading, whatever weights produced it — `policy_scoped_fitness` is off by default) |
| **centre** | the ranking number: the window's median by default |
| **roll** | one replacement slot, crossover or mutation |
| **ticket** | permission to take the clock's weight update |
| **champion** | a top-ranked net saved for the next run |
| **precision** | the width nets are built at: `f32` (default) or `bf16`, recorded with the run |

## Why gras?

- **Discover architectures — don't hand-design them.** Evolution searches node
  count, width, activations, merge ops, normalization, wiring, and optionally
  which features reach which input port, so the search never pauses for a
  separate scoring phase.
  Two default wiring rules keep the graph honest: `input_reach` decides how much
  raw input the hidden layer may read directly, and a second wire into the same
  node is refused because it carries no new tensor.
- **No generation boundaries.** Replacement happens on the clock, not at the end
  of an epoch, so a weak net does not occupy a seat for a whole generation.
- **Reproducible by design.** Seed + config + the same code ⇒ the same run. That is also
  why the arithmetic width is a recorded decision, not an ambient one: `precision` is
  `f32` (the default) or `bf16`, every net, every saved weight tensor and `engine.json`
  carry it, losses and metrics stay `f32`, and a resume rebuilds at the recorded width
  instead of adopting another one from the caller.
- **Your learning loop, our search loop.** Bring the loss, optimizer,
  environment and fitness; the crate owns culling, births, bookkeeping and
  reporting around them.
- **Steady beats lucky.** The median window means one lucky batch cannot promote
  a net or one bad batch bury it.
- **Runs compound.** A run ends with a ranked `champions.json`; with
  `champion_previous_load` turned on (off by default, in the crate and in every
  example), a compatible next run can start from those champions.
- **A recipe by name.** Losses, optimizers, learning-rate schedules and
  metrics/fitnesses ship built in — as enums and closures in Rust.

## What gras is not

- **Not an autograd or tensor library.** libtorch does the math; gras is the
  search, the step-race and the record around your trainer.
- **Not a hyperparameter sweep over one architecture.** Every candidate is a
  different graph: node count, width, activations, merge ops, wiring, and
  optionally a per-port feature split.
- **Not distributed.** One race per thread (the engine is `!Send`).
- **Not a step-by-step controller.** `run()` is all-or-nothing; there are no
  per-clock callbacks. That is deliberate, not a missing feature.
- **Not a model hub.** Artifacts are plain files in the run directory — JSON,
  CSV, safetensors — with no database and no service to operate.

## Install

```bash
cargo add gras
# CUDA (GPU) support:
cargo add gras --features cuda
```

`gras` links libtorch dynamically and does not vendor it: headers and libraries
at compile time, shared objects at run time. `flodl-sys` reads `LIBTORCH_PATH`
(falling back to `/usr/local/libtorch`), so any arrangement that exports that
variable works, and CUDA builds need a CUDA-enabled libtorch.

`fdl setup` — from `cargo install flodl-cli` — detects the hardware, downloads
the matching libtorch and points the variable at it. This repository's
`env_setup.sh` does the same for local development, searching in order:

1. `./libtorch`, or `./libtorch/{cpu,cuda,cu128}` — where `fdl libtorch download`
   puts a build by default;
2. `~/.flodl/libtorch/precompiled/{cpu,cu128,cuda}` — fdl's shared copy, so
   every project on a machine reuses one download per backend;
3. `/usr/local/libtorch`.

```bash
source env_setup.sh         # CPU
source env_setup.sh cuda    # CUDA: skips directories without libtorch_cuda.so
```


## Get started

- **Python.** `pip install gras-engine` — this same engine, compiled as a CPython
  extension. It installs from source and has its own requirements, so it has its
  own README: [`python/README.md`](python/README.md).
- Examples: `examples/mnist.rs` (tabular) and `examples/cartpole.rs` (RL) — each
  is self-contained, with `--help` describing its flags.
- Language models: `examples/transformer.rs` races next-character predictors over
  a text corpus. Hidden nodes default to `attn`, and the Input node defaults to a
  `[vocab, 32]` embedding table reading token **ids** instead of one-hot rows —
  no `[batch, time, vocab]` tensor, so a larger vocabulary stays buildable.
  `--body-pool linear` restores the dense baseline, `--emb 0` restores one-hot,
  and `--fitness loss` ranks on the NLL instead of next-token accuracy
  (`--fitness soft` ranks on the gold token's mean probability — no accuracy
  lattice, so nets that agree on the hit count stop tying). `--attn-ffn false`
drops the residual SwiGLU block for the historical attention-only body,
  `--loss-balance 0.5` re-weights the training NLL by inverse character
  frequency, `--position-weight 0.5` blends the training NLL toward later
  window positions with more left context (`0` = equal positions, `1` = full
  linear ramp; fitness is unchanged), `--lr-schedule cosine(0.1)` picks the
  schedule, `--sample 0.8` draws each checkpoint generation card from the net's
  softmax, and the final stop cards always show greedy (`0`) beside sampled `T=1`.
  The corpus can be prepared first (`--lowercase` is on by default; `--ascii-only`,
  `--strip-markdown`, `--vocab-min-count` and `--keep-chars` are optional), and
  `--heads-pool` (default `1,2,4,8`) searches only head counts that divide the
  node width with an even slice per head. The block roadmap is in
  [`LLM_ARCHITECTURE_ROADMAP.md`](LLM_ARCHITECTURE_ROADMAP.md).
- API docs: **https://docs.rs/gras** · repository:
  **https://github.com/maulberto3/gras**

## License

MIT — see [LICENSE](LICENSE).
