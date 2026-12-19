//! Frozen reference numbers for the graph — the N0 step of the attention plan.
//!
//! eli5: these tests are a photograph of one small genome, taken today. Later
//! steps are allowed to move code around, but they are *not* allowed to change
//! the photograph. If a number here moves, the step changed behaviour — and
//! that is a bug to fix, not a golden to re-shoot.
//!
//! Why a photo and not a shape assertion: the attention work rewrites how a
//! node's inside is stored (`Network.layers` becomes a `Vec<NodeBody>`). Shape
//! tests would all still pass while the arithmetic drifted by a rounding step,
//! so the numbers have to be pinned by value.

use flodl::{Device, Module, Tensor, Variable};

use crate::graph::network::Network;
use crate::graph::node::Node;
use crate::graph::topology::Topology;
use crate::utils::seed::topo_hash;

/// The frozen genome: 2 features in, one 3-wide hidden node, 1 output. Small
/// enough to read, deep enough to exercise gather → combine → Linear, and it
/// has exactly the three node kinds every later step must keep working.
fn golden_graph() -> Topology {
    let mut graph = Topology::new(0, None);
    // eli5: the widths are stated, not inferred — an inferred width is a
    // different genome every time a default moves.
    graph.options.input_dim = Some(2);
    graph.options.output_dim = Some(1);
    // eli5: one port each — an unwired port makes the builder add a hidden
    // projection weight, which `param_estimate` does not count, so the golden
    // genome stays fully wired and its estimate stays truthful.
    graph.nodes.push(Node::new_input(0, 1));
    let mut hidden = Node::new_hidden(1, 1, 1);
    hidden.hidden_dim = Some(3);
    graph.nodes.push(hidden);
    let mut output = Node::new_output(2, 1, 1);
    output.hidden_dim = Some(1);
    graph.nodes.push(output);
    // eli5: one seed picks the wiring, the other picks the starting weights, so
    // the whole genome is two integers and nothing else.
    graph.options.topology_seed = 7;
    graph.options.weight_seed = Some(42);
    graph.refresh_labels();
    graph.finalize();
    graph
}

/// A fixed batch — four rows, two features, hand-written so no RNG is involved
/// (`[-1, 1]` pairs plus a zero row, which is the case a bias bug hides in).
fn golden_input() -> Variable {
    let data = Tensor::from_f32(
        &[1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.5, 0.5],
        &[4, 2],
        Device::CPU,
    )
    .expect("a 4x2 f32 tensor builds");
    Variable::new(data, false)
}

/// xxh3 over the little-endian f32 bytes — one number that moves if any single
/// weight or output bit moves.
fn bits_hash(values: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_64(&bytes)
}

/// The blueprint's identity is its canonical JSON hash — the same string that
/// names `nets/<hash>.json` and every row of `history.csv`.
#[test]
fn golden_spec_hash_is_frozen() {
    let graph = golden_graph();
    let json = graph.to_json().expect("a built genome serialises");
    assert_eq!(topo_hash(&json), GOLDEN_SPEC_HASH);
}

/// The estimate the engine prints before building must equal the real count —
/// a wrong estimate is a wrong memory/time budget, not a cosmetic number.
#[test]
fn golden_param_estimate_matches_the_built_network() {
    let graph = golden_graph();
    let net = Network::build(&graph, Device::CPU).expect("the golden genome builds");
    // eli5: `parameters()` counts TENSORS (one weight + one bias per Linear),
    // while the estimate counts numbers — the flat export is what compares.
    assert_eq!(net.parameters().len(), GOLDEN_PARAM_TENSORS);
    let weights = net.export_weights().expect("weights export");
    assert_eq!(
        weights.len() - 2,
        graph.param_estimate(),
        "estimate must equal the built element count"
    );
    assert_eq!(graph.param_estimate(), GOLDEN_PARAMS);
}

/// Starting weights: the seeded draw is part of the photograph, so an RNG or
/// draw-order change (the Python loader pins this too) fails here first.
#[test]
fn golden_weight_bits_are_frozen() {
    let graph = golden_graph();
    let net = Network::build(&graph, Device::CPU).expect("the golden genome builds");
    let weights = net.export_weights().expect("weights export");
    assert_eq!(bits_hash(&weights), GOLDEN_WEIGHT_HASH);
}

/// One forward sweep's outputs. This is the row that catches a body swap
/// which "looks right" but computes a different Linear.
///
/// eli5: weights and the genome stay exact hashes, but the forward pass is
/// compared with a small tolerance. Different CPUs and libtorch threading can
/// add the same float numbers in a slightly different order, which moves the
/// last bit. A real arithmetic change moves the values much more than this.
#[test]
fn golden_forward_values_are_frozen() {
    let graph = golden_graph();
    let net = Network::build(&graph, Device::CPU).expect("the golden genome builds");
    let out = net.forward(&golden_input()).expect("golden input forwards");
    assert_eq!(out.data().shape(), &[4, 1]);
    let values = out.data().to_f32_vec().expect("output reads back");
    assert_eq!(values.len(), GOLDEN_FORWARD_VALUES.len());
    for (i, (got, want)) in values.iter().zip(GOLDEN_FORWARD_VALUES).enumerate() {
        assert!(
            (got - want).abs() <= GOLDEN_FORWARD_TOL,
            "output {i}: got {got}, want {want} (tolerance {GOLDEN_FORWARD_TOL})"
        );
    }
}

/// The `nets/<hash>.json` path: a saved blueprint reloaded from disk must be
/// the *same* genome — same hash, same wiring, same weights — because replay
/// rebuilds from that file and nowhere else.
#[test]
fn golden_json_reload_rebuilds_the_same_genome() {
    let graph = golden_graph();
    let json = graph.to_json().expect("a built genome serialises");
    let reloaded = Topology::from_json(&json).expect("the saved genome loads");

    assert_eq!(reloaded.connections.len(), graph.connections.len());
    assert_eq!(topo_hash(&reloaded.to_json().unwrap()), GOLDEN_SPEC_HASH);

    let before = Network::build(&graph, Device::CPU).expect("original builds");
    let after = Network::build(&reloaded, Device::CPU).expect("reloaded builds");
    assert_eq!(
        bits_hash(&before.export_weights().expect("weights export")),
        bits_hash(&after.export_weights().expect("weights export"))
    );
    assert_eq!(
        before
            .forward(&golden_input())
            .unwrap()
            .data()
            .to_f32_vec()
            .unwrap(),
        after
            .forward(&golden_input())
            .unwrap()
            .data()
            .to_f32_vec()
            .unwrap()
    );
}

/// A second genome: one `hidden_attn` body in the middle, `d -> d`.
///
/// eli5: the first golden cannot cover attention (it has none), so this one does
/// — and it must rebuild the same weights from its JSON, or replay dies at the
/// first net that happens to carry the gene.
fn golden_attn_graph() -> Topology {
    let mut graph = Topology::new(0, None);
    graph.options.input_dim = Some(4);
    graph.options.output_dim = Some(4);
    // eli5: the rope table and causal mask are built for this T and refuse any other.
    graph.options.seq_len = Some(4);
    graph.options.weight_seed = Some(42);
    let mut input = Node::new_input(0, 1);
    input.hidden_dim = Some(4);
    graph.nodes.push(input);
    let mut hidden = Node::new_hidden(1, 1, 1);
    hidden.hidden_dim = Some(4);
    hidden.body = crate::graph::node::NodeBodyGene::Attn { heads: 2 };
    graph.nodes.push(hidden);
    let mut output = Node::new_output(2, 1, 1);
    output.hidden_dim = Some(4);
    graph.nodes.push(output);
    graph.refresh_labels();
    graph.finalize();
    graph
}

/// The attention genome is the SAME workload as the Linear one, so its extra
/// cost is visible as a number: `4d² + 4d` instead of `d² + d` for the middle node.
#[test]
fn an_attention_body_estimates_and_builds_to_the_same_count() {
    let graph = golden_attn_graph();
    let net = Network::build(&graph, Device::CPU).expect("an attn genome builds");
    // input 4x4+4 = 20, attn 4*(4*4)+4*4 = 80, output 4x4+4 = 20.
    assert_eq!(graph.param_estimate(), GOLDEN_ATTN_PARAMS);
    let weights = net.export_weights().expect("weights export");
    assert_eq!(weights.len() - 2, GOLDEN_ATTN_PARAMS);
}

/// It accepts its own `T` and keeps the rank; a different `T` is refused.
#[test]
fn an_attention_body_takes_its_own_time_axis_only() {
    let graph = golden_attn_graph();
    let net = Network::build(&graph, Device::CPU).expect("an attn genome builds");
    let ok = Tensor::from_f32(&vec![0.3; 2 * 4 * 4], &[2, 4, 4], Device::CPU).unwrap();
    let out = net
        .forward(&Variable::new(ok, false))
        .expect("T=4 forwards");
    assert_eq!(out.data().shape(), &[2, 4, 4]);

    let wrong = Tensor::from_f32(&vec![0.3; 2 * 5 * 4], &[2, 5, 4], Device::CPU).unwrap();
    assert!(
        net.forward(&Variable::new(wrong, false)).is_err(),
        "a net built for T=4 must refuse T=5"
    );
}

/// The gene round-trips through JSON and rebuilds the same weights.
#[test]
fn the_attention_gene_survives_a_json_reload() {
    let graph = golden_attn_graph();
    let json = graph.to_json().expect("serialises");
    let reloaded = Topology::from_json(&json).expect("loads");
    assert_eq!(
        reloaded.nodes[1].body,
        crate::graph::node::NodeBodyGene::Attn { heads: 2 }
    );
    assert_eq!(reloaded.options.seq_len, Some(4));

    let before = Network::build(&graph, Device::CPU).expect("original builds");
    let after = Network::build(&reloaded, Device::CPU).expect("reloaded builds");
    assert_eq!(
        before.export_weights().unwrap(),
        after.export_weights().unwrap(),
        "a replay must rebuild the same attention weights"
    );
}

// ── the photograph ────────────────────────────────────────────────────────

/// 16 hex chars, `xxh3` of the canonical blueprint JSON.
const GOLDEN_SPEC_HASH: &str = "9e7e803ba6116c7a";
/// Learnable elements: one Linear per node, `in·out + out`.
const GOLDEN_PARAMS: usize = 55;
/// Parameter tensors the same genome hands to an optimizer (weight + bias each).
const GOLDEN_PARAM_TENSORS: usize = 6;
/// Hash of every weight in `export_weights` order. Re-shot when the initial draw moved from a
/// uniform to a ±2σ truncated normal (see `utils::seed::trunc_normal`) — the draw's SHAPE
/// changed, deliberately, and every number below it moved with it.
const GOLDEN_WEIGHT_HASH: u64 = 7_917_290_579_990_620_155;
/// Expected `[4, 1]` forward output values, in row order.
const GOLDEN_FORWARD_VALUES: [f32; 4] = [0.161_235_1, -0.233_188_93, -0.035_976_91, -0.070_834_555];
/// Forward outputs may move by a few float rounding steps across CPUs/runners.
const GOLDEN_FORWARD_TOL: f32 = 1e-5;
/// Attention genome: `4·4²+4·4` in the middle node instead of `4²+4`.
const GOLDEN_ATTN_PARAMS: usize = 120;
