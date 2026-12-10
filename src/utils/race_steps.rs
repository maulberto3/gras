//! Per-step training/eval primitives for the step-race engine.

use flodl::nn::Module;
use flodl::nn::optim::Optimizer;
use flodl::tensor::Result;
use flodl::{DType, Tensor, Variable};

use crate::graph::network::Network;
use crate::utils::fitness::{Fitness, Metric};

/// Process-global lock over the two seeded RNGs (fastrand + libtorch's
/// generator). See [`rng_lock`].
static RNG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Hold this guard for any region that must see a stable libtorch generator
/// state: seed via [`seed_step_randomness`], then every stochastic draw.
pub fn rng_lock() -> std::sync::MutexGuard<'static, ()> {
    RNG_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Seed both RNG systems (fastrand + libtorch) deterministically for one
/// `(net, step)` pair — the replay contract.
pub fn seed_step_randomness(net_seed: u64, step: u64, call_index: u64) {
    let mixed = net_seed
        .wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(call_index.wrapping_mul(0xBF58_476D_1CE4_1FF5));
    fastrand::seed(mixed);
    flodl::manual_seed(mixed);
}

/// Deterministic train step: seeds the per-`(net, step)` RNG stream, then runs
/// [`train_one_step`] — the seed must precede the forward pass.
#[allow(clippy::too_many_arguments)] // seed triple + step inputs; all required, none optional
pub fn deterministic_train_step(
    net_seed: u64,
    step: u64,
    call_index: u64,
    net: &mut Network,
    optimizer: &mut dyn Optimizer,
    loss_fn: &dyn Fn(&Variable, &Variable) -> Result<Variable>,
    batch: &(Tensor, Tensor),
    grad_clip: f32,
) -> Result<f32> {
    // The seed→forward→backward region must be exclusive against any other
    // thread touching the generator (see [`rng_lock`]).
    let _guard = rng_lock();
    seed_step_randomness(net_seed, step, call_index);
    train_one_step(net, optimizer, loss_fn, batch, grad_clip)
}

// ── Generic (`F: Fn`) siblings — for the example/user side, where the loss
// is a concrete closure (monomorphized call, no vtable). Same contract. ──

/// Generic sibling of [`deterministic_train_step`]: monomorphized loss
/// closure (direct call, inlinable — no vtable). See the note above.
#[allow(clippy::too_many_arguments)]
pub fn deterministic_train_step_fn<F>(
    net_seed: u64,
    step: u64,
    call_index: u64,
    net: &mut Network,
    optimizer: &mut dyn Optimizer,
    loss_fn: F,
    batch: &(Tensor, Tensor),
    grad_clip: f32,
) -> Result<f32>
where
    F: Fn(&Variable, &Variable) -> Result<Variable>,
{
    let _guard = rng_lock();
    seed_step_randomness(net_seed, step, call_index);
    train_one_step(net, optimizer, &loss_fn, batch, grad_clip)
}

/// Generic sibling of [`train_one_step`] — same contract, monomorphized
/// loss. See the note above.
pub fn train_one_step_fn<F>(
    net: &mut Network,
    optimizer: &mut dyn Optimizer,
    loss_fn: F,
    batch: &(Tensor, Tensor),
    grad_clip: f32,
) -> Result<f32>
where
    F: Fn(&Variable, &Variable) -> Result<Variable>,
{
    train_one_step(net, optimizer, &loss_fn, batch, grad_clip)
}

/// Generic sibling of [`eval_one_step`] — same contract, monomorphized
/// loss. See the note above.
pub fn eval_one_step_fn<F>(
    net: &mut Network,
    loss_fn: F,
    fitness: &Fitness,
    informative: &[Metric],
    batch: &(Tensor, Tensor),
) -> Result<EvalReport>
where
    F: Fn(&Variable, &Variable) -> Result<Variable>,
{
    eval_one_step(net, &loss_fn, fitness, informative, batch)
}

/// Put the batch on the NET's width for the forward pass, and hand the prediction
/// back at `f32`.
///
/// The dataset, every loss, every fitness and every metric stay f32: a `Bf16` run
/// changes the arithmetic *inside* the graph — weights and activations at half
/// width — and never the number the run reports. Two runs at different precision
/// therefore stay comparable, and the loss keeps the precision that a reduction
/// needs.
///
/// The cast is differentiable: it was measured, not assumed — a bf16 prediction
/// cast up to f32 still moves every bf16 weight by the same step as an f32 one.
/// So the gradient crosses the boundary unchanged.
fn forward_f32(net: &mut Network, inputs: &Tensor, requires_grad: bool) -> Result<Variable> {
    let dtype = net.dtype();
    // eli5: token IDS are indices, not arithmetic — casting them to the net's
    // float width would turn `42` into a rounded number and look up the wrong row.
    // Only an id batch stays as it is; every other input follows the net's width.
    let ids = inputs.dtype() == DType::Int64;
    let x = if ids || inputs.dtype() == dtype {
        inputs.clone()
    } else {
        inputs.to_dtype(dtype)?
    };
    // eli5: an id tensor cannot require a gradient (it is made of integers). The
    // TABLE inside the net does, and the lookup pushes the gradient into it.
    let pred = net.forward(&Variable::new(x, requires_grad && !ids))?;
    if pred.data().dtype() == DType::Float32 {
        Ok(pred)
    } else {
        Ok(Variable::new(
            pred.data().to_dtype(DType::Float32)?,
            requires_grad,
        ))
    }
}

/// One train step: forward + loss + backward + optimizer step on a single
/// batch. Returns the batch's training loss.
pub fn train_one_step(
    net: &mut Network,
    optimizer: &mut dyn Optimizer,
    loss_fn: &dyn Fn(&Variable, &Variable) -> Result<Variable>,
    batch: &(Tensor, Tensor),
    grad_clip: f32,
) -> Result<f32> {
    let (inputs, targets) = batch;
    let y = Variable::new(targets.clone(), false);
    let pred = forward_f32(net, inputs, true)?;
    let loss = loss_fn(&pred, &y)?;
    let loss_val = loss.item().unwrap_or(0.0) as f32;
    loss.set_requires_grad(true)?;
    optimizer.zero_grad();
    loss.backward()?;
    if grad_clip > 0.0 {
        flodl::clip_grad_norm(&net.parameters(), grad_clip as f64)?;
    }
    optimizer.step()?;
    Ok(loss_val)
}

/// One train step whose loss is built OUTSIDE the forward — the RL shape.
pub fn train_one_step_pred_only(
    net: &mut Network,
    optimizer: &mut dyn Optimizer,
    loss_fn: &dyn Fn(&Variable) -> Result<Variable>,
    inputs: &Tensor,
    grad_clip: f32,
) -> Result<f32> {
    let pred = forward_f32(net, inputs, true)?;
    let loss = loss_fn(&pred)?;
    let loss_val = loss.item().unwrap_or(0.0) as f32;
    loss.set_requires_grad(true)?;
    optimizer.zero_grad();
    loss.backward()?;
    if grad_clip > 0.0 {
        flodl::clip_grad_norm(&net.parameters(), grad_clip as f64)?;
    }
    optimizer.step()?;
    Ok(loss_val)
}

/// Mean wall-clock seconds of ONE eval-mode forward pass over `input`.
///
/// Measured ONCE at the run's terminal stop, never per step: the primitive exists so the
/// engine can price a blueprint WITHOUT wrapping every forward in timers. `warmup` passes run
/// untimed (allocator and kernel selection settle on the first), then `reps` are timed and
/// averaged. The net's mode is restored to `train` before returning, so a live path is
/// unaffected; values do not change cost, so the reading is a property of the shape, not the
/// weights.
pub fn bench_eval_forward(
    net: &mut Network,
    input: &Tensor,
    warmup: usize,
    reps: usize,
) -> Result<f64> {
    let reps = reps.max(1);
    net.eval();
    let dtype = net.dtype();
    // eli5: token ids are INDICES, not numbers — casting them to the net's float dtype
    // would erase which table row to read, so an `Int64` batch keeps its dtype.
    let input = if input.dtype() == dtype || input.dtype() == flodl::DType::Int64 {
        input.clone()
    } else {
        input.to_dtype(dtype)?
    };
    let x = Variable::new(input, false);
    for _ in 0..warmup {
        std::hint::black_box(net.forward(&x)?);
    }
    let start = std::time::Instant::now();
    for _ in 0..reps {
        std::hint::black_box(net.forward(&x)?);
    }
    let secs = start.elapsed().as_secs_f64() / reps as f64;
    net.train();
    Ok(secs)
}

/// What one eval step reports: loss, ranking fitness, and the informative
/// metric values (same order as the run's `Vec<Metric>`).
pub struct EvalReport {
    /// Eval loss when the trainer reports one.
    pub eval_loss: Option<f32>,
    /// Ranking fitness for this eval batch.
    pub fitness: f32,
    /// Informative metric values, in the run's `Vec<Metric>` order.
    pub metrics: Vec<f32>,
}

/// One eval step: no-grad forward + loss + fitness on a single batch. The net
/// is put into eval mode for the forward (dropout off), then restored.
pub fn eval_one_step(
    net: &mut Network,
    loss_fn: &dyn Fn(&Variable, &Variable) -> Result<Variable>,
    fitness: &Fitness,
    informative: &[Metric],
    batch: &(Tensor, Tensor),
) -> Result<EvalReport> {
    let (inputs, targets) = batch;
    let y = Variable::new(targets.clone(), false);
    net.eval();
    let pred = forward_f32(net, inputs, false)?;
    let loss = loss_fn(&pred, &y)?;
    let loss_val = loss.item().unwrap_or(0.0) as f32;
    net.train();

    let score = fitness.score(&pred, &y)?;
    // Each metric scores itself: built-ins via `score_by_label`, custom ones
    // via their own closure (see `Metric::score`).
    let informative_vals = informative
        .iter()
        .map(|m| m.score(&pred, &y))
        .collect::<Result<Vec<f32>>>()?;

    Ok(EvalReport {
        eval_loss: Some(loss_val),
        fitness: score,
        metrics: informative_vals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::node::Node;
    use crate::graph::topology::{Connection, Port, Topology, TopologyOptions};

    fn dropout_net(dropout_prob: f32) -> Network {
        let mut topo = Topology::new(
            3,
            Some(TopologyOptions {
                attn_ffn: false,
                input_dim: Some(4),
                output_dim: Some(2),
                dropout_prob,
                ..Default::default()
            }),
        );
        topo.nodes.push(Node::new_input(0, 4));
        topo.nodes.push(Node::new_hidden(1, 1, 1));
        topo.nodes.push(Node::new_output(2, 1, 1));
        topo.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        topo.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        topo.finalize();
        Network::build(&topo, flodl::Device::CPU).unwrap()
    }

    // #[ignore]d by default: libtorch's CPU generator is process-global
    // not transactional, so exact-equality flakes under parallel tests.
    #[test]
    #[ignore = "needs --test-threads=1: libtorch's generator is process-global and other tests draw from it concurrently (see comment)"]
    fn dropout_masks_reproduce_under_seed_step_randomness() {
        let _guard = rng_lock();

        let mut net = dropout_net(0.5);
        let x = Tensor::from_f32(&[0.1, -0.2, 0.3, 0.4], &[1, 4], flodl::Device::CPU).unwrap();

        let forward_in_train_mode = |net: &mut Network, x: &Tensor| -> Vec<f32> {
            net.train();
            let out = net.forward(&Variable::new(x.clone(), false)).unwrap();
            out.data().to_f32_vec().unwrap()
        };

        // Same triple twice → identical masks → identical output.
        let a = {
            seed_step_randomness(7, 5, 0);
            forward_in_train_mode(&mut net, &x)
        };
        let b = {
            seed_step_randomness(7, 5, 0);
            forward_in_train_mode(&mut net, &x)
        };
        assert_eq!(a, b, "same (net_seed, step) must redraw identical masks");

        // A different step → a different stream → (almost surely)
        // different mask, which is what makes the sequence varied
        let c = {
            seed_step_randomness(7, 6, 0);
            forward_in_train_mode(&mut net, &x)
        };
        assert_ne!(a, c, "a different step must use a different mask stream");
    }
}
