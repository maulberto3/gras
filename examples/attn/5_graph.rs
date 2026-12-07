// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! Rung 3: **a net is a map, not a queue.**
//!
//! In a stack, layer 4 always eats layer 3. In a map, a node can read anyone who
//! came before, so a later node can go back and grab an early tensor. Gras builds
//! maps. This file draws a small one by hand — no `gras::Network`, just the same
//! wiring the engine would do — to pin down the one rule that decides how an
//! attention node has to be shaped:
//!
//! ```text
//! node1  attention(x)                      d -> d
//! node2  GELU(Linear(node1))               d -> d
//! node3  ports[a = node1, b = node2], merge = Add
//!        -> LayerNorm -> attention         d -> d
//! ```
//!
//! `node3` reaches back to `node1`, the tensor `node2` already used. In a stack
//! that would be impossible — there is no "layer 4 that also reads layer 2".
//!
//! The catch is the ORDER. Gras adds the incoming wires together first, and only
//! then runs the node's own layer. So:
//!
//! ```text
//! attention(a + b)   is not   a + attention(b)
//! ```
//!
//! Gras's `combine_inputs` really does merge first (`src/graph/network.rs:629`).
//! That means "x + attention(x)" cannot be one node with two wires: the adding
//! has to happen in a **later node whose only job is the add**. The last number
//! printed is how big the shortcut's mistake is.
//!
//! The wiring as an adjacency matrix — `x` means "this node reads that node":
//!
//! ```text
//!   reads:      input   node1   node2   node3
//!   input          .       .       .       .
//!   node1          x       .       .       .
//!   node2          .       x       .       .
//!   node3          .       x       x       .     <- two ports in, one hop each
//! ```
//!
//! `node3` has TWO incoming edges: the whole reason it needs a `combine_op`.
//! That op is elementwise on the two incoming tensors of identical shape:
//!
//! ```text
//!   node1 (a)              node2 (b)              merge = Add
//!   [ 0.5 -1.2  0.3 ...]   [ 0.1  0.4 -0.2 ...]   [ 0.6 -0.8  0.1 ...]
//!   [-0.3  0.8  0.1 ...] + [ 0.7  0.1 -0.4 ...] = [ 0.4  0.9 -0.3 ...]
//!   [ 0.2  0.0 -0.6 ...]   [-0.4  0.3  0.5 ...]   [-0.2  0.3 -0.1 ...]
//! ```
//!
//! The merged tensor is what the layer sees. Note the matrix is square and
//! elementwise: swapping `a` and `b` gives the same bits, which is why port
//! order is free. It is also why "a + attention(b)" is NOT reachable this way —
//! the add happened before attention, not after it.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_5_graph
//! ```

use gras::flodl::nn::{LayerNorm, Linear, Module, MultiheadAttention, RotaryEmbedding};
use gras::flodl::{Device, Tensor, TensorOptions, Variable};

const B: i64 = 2;
const T: i64 = 8;
const D: i64 = 16;
const HEADS: i64 = 2;

// The cast, IDENTICAL to rung 4 so only the wiring changes: B=2, T=8, D=16,
// heads=2, head_dim=8. Let the dims be boring; the lesson is the graph.
// Grids below are EXCERPTS of 16-wide rows (first 3 columns, `...` marks the
// cut) and of 8+8=16 rows (first 3 shown, labelled).

fn f32_cpu() -> TensorOptions {
    TensorOptions {
        dtype: gras::flodl::DType::Float32,
        device: Device::CPU,
    }
}

/// Largest absolute difference between two tensors of the same shape.
fn max_abs_diff(a: &Variable, b: &Variable) -> gras::flodl::tensor::Result<f32> {
    let (a, b) = (a.data().to_f32_vec()?, b.data().to_f32_vec()?);
    Ok(a.iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

fn main() -> gras::flodl::tensor::Result<()> {
    gras::flodl::manual_seed(7);

    // One attention and one LayerNorm, deliberately REUSED by node1 and node3:
    // with identical weights, the only thing that can differ between the two
    // orders below is the order itself.
    let rope = RotaryEmbedding::new(D / HEADS, T)?;
    let attn = MultiheadAttention::new(D, HEADS)?.rotary(rope)?;
    let ln = LayerNorm::new(D)?;
    let dense = Linear::new(D, D)?;
    let mask = Tensor::ones(&[T, T], f32_cpu())?.triu(1)?;

    let x = Variable::new(Tensor::randn(&[B, T, D], f32_cpu())?, false);

    println!("attn_5_graph: d={D} heads={HEADS} T={T} — a graph, not a stack\n");
    println!("  wiring:");
    println!("    node1  attn(ln(x))                    <- input");
    println!("    node2  gelu(Linear(node1))            <- node1");
    println!("    node3  attn(ln(node1 + node2))        <- node1 AND node2 (two ports)");
    println!("          node3.combine_op = Add");
    println!("\n  node3 reads node1 directly, one hop past node2: a skip, not layer 4.\n");
    println!("  as a matrix of 'who reads whom' (row reads column):");
    println!("                 in    n1    n2    n3");
    println!("    in           .     .     .     .");
    println!("    node1        x     .     .     .");
    println!("    node2        .     x     .     .");
    println!("    node3        .     x     x     .   <- two incoming edges = merge op\n");

    // --- node1: the attention half of a block --------------------------------
    let h1 = ln.forward(&x)?;
    let node1 = attn.forward_ext(&h1, &h1, &h1, Some(&mask))?;

    // --- node2: a plain dense node feeding off node1 -------------------------
    let node2 = dense.forward(&node1)?.gelu()?;

    // --- node3: merge the two ports FIRST, then run the layer ---------------
    // This is what `combine_inputs` does in the engine: an elementwise Add of
    // the gathered port tensors, one tensor, then the node's layer.
    let merged = node1.add(&node2)?;
    let h3 = ln.forward(&merged)?;
    let node3 = attn.forward_ext(&h3, &h3, &h3, Some(&mask))?;

    assert_eq!(node1.shape(), vec![B, T, D]);
    assert_eq!(node2.shape(), vec![B, T, D]);
    assert_eq!(node3.shape(), vec![B, T, D]);
    println!("  every node: [{B}, {T}, {D}] -> [{B}, {T}, {D}]           ok");

    // --- port order is irrelevant for Add ------------------------------------
    // The merge is elementwise, so A+B and B+A are the same bits. That is why a
    // genome can list ports in any order it likes, and why `CombineOp` is only
    // ever elementwise (Add/Mean/Multiply/... — no concat, no attention).
    let swapped = node2.add(&node1)?;
    assert_eq!(
        max_abs_diff(&merged, &swapped)?,
        0.0,
        "Add(A, B) and Add(B, A) differ"
    );
    println!("  Add(node1, node2) == Add(node2, node1) bit for bit       ok");

    // --- the rule: merge-before-layer is NOT residual-after-layer ------------
    // The shortcut a "residual as a second port" design would rely on: add the
    // skip AFTER attention instead of before. Same weights, same inputs, so any
    // difference is the order and nothing else.
    //
    //   what node3 does:        attn( ln( a + b ) )
    //   the shortcut:               a + attn( ln( b ) )
    //
    //   a       [ 0.5 -1.2  0.3 ...]        b       [ 0.1  0.4 -0.2 ...]
    //   a+b     [ 0.6 -0.8  0.1 ...]        ln(b)   [ 0.3  0.7 -0.1 ...]
    //   ln(a+b) [ 0.2 -0.5  0.4 ...]        attn(.) [ 0.9 -0.3  0.6 ...]
    //   attn(.) [ 0.7 -0.1  0.2 ...]        a + .   [ 1.4 -1.5  0.9 ...]
    //
    //   Two different grids — a residual cannot be expressed as a port.
    let h_skip = ln.forward(&node2)?;
    let attn_skip = attn.forward_ext(&h_skip, &h_skip, &h_skip, Some(&mask))?;
    let shortcut = node1.add(&attn_skip)?;

    let gap = max_abs_diff(&node3, &shortcut)?;
    assert!(gap > 1e-6, "the two orders coincided — pick another seed");
    println!("\n  max| attn(ln(a + b)) - (a + attn(ln(b))) | = {gap:.6}");
    println!("  not zero: the merge happens BEFORE the layer, so a residual cannot");
    println!("  be a second port. It has to be its own downstream node with combine=Add.");
    println!();
    println!("  NOTE (efficiency): a skip connection is also what lets depth train at all");
    println!("  (ResNet's gradient highway). Add is the cheap merge: 1 FLOP per element.");
    println!("  Mean costs a divide, Multiply a second mul — and Multiply on many ports");
    println!("  tends to vanish toward 0, so it is the worst default of the three.");
    println!("  Production stacks fuse add+layernorm into one kernel; gras has no fusion,");
    println!("  so the separate add node costs a real pass — and is still the only");
    println!("  correct shape available today.");
    println!(
        "\nattn_5_graph: non-sequential wiring works; the residual node is the one rule — rung 6 trains it."
    );
    Ok(())
}
