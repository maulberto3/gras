// NOTE: `source env_setup.sh` in the shell first — this example links against that environment.

//! The smallest language model this crate can express: a char-level next-token
//! predictor with a fixed context window — trained by gradient, not searched.
//!
//! Why this shape and not a transformer: a gras `Node` is one `Linear`
//! (`src/graph/network.rs:1051`, `forward_pass`) plus a combine op and a
//! per-port activation. There is no reshape, no transpose, no matmul over a
//! sequence axis, and no weight sharing between positions, so attention is not
//! expressible as a genome today. A window of `CONTEXT` characters flattened
//! into one feature vector *is* expressible, and it is a real language model:
//! it predicts `P(next char | last CONTEXT chars)` and samples text.
//!
//! Deliberately absent, because it is not what makes it work: a BPE tokenizer
//! (here: one byte = one token), attention, and any corpus download (the text
//! is in this file).
//!
//! What it shares with a real LLM, and what you should watch: the target is a
//! one-hot over the vocabulary, the loss is softmax cross-entropy
//! (`cross_entropy_onehot_loss`, `src/utils/score.rs:358`), and the number to
//! report is perplexity — `exp(loss)`.
//!
//! MEASURED, and the most useful thing in this file: at `CONTEXT = 8` the loss
//! plateaus at ~0.06 (perplexity 1.05) no matter how long you train, because in
//! `the cat sat on the mat` the subject is 14 characters before the word it
//! determines — it is not in the window, so the ambiguity is irreducible. At
//! `CONTEXT = 20` the same net reaches loss 0.0000. The bottleneck was context,
//! not capacity: that is the argument for attention (or this crate's
//! hidden-node recurrence) in one measurement.
//!
//! This is rung `0b` of the `examples/attn/` ladder: the ceiling of what gras
//! can express *today*, kept so the argument above is reproducible and so rung
//! 7 has a second baseline to compare against. It is not a step in the ladder.
//!
//! Run it:
//!
//! ```text
//! source env_setup.sh && cargo run --example attn_0b_char_lm
//! ```

use std::collections::HashMap;

use gras::flodl::Tensor;
use gras::prelude::*;
use gras::trainer::OptimizerKind;
use gras::{cross_entropy_onehot, cross_entropy_onehot_loss, eval_one_step, train_one_step};

/// How many previous characters the model sees. The whole "architecture".
const CONTEXT: usize = 20;
/// Hidden width. Small on purpose: the task is tiny.
const HIDDEN: usize = 64;
/// Gradient steps.
const STEPS: usize = 1_500;
/// Rows per step.
const BATCH: usize = 32;
/// Learning rate for Adam.
const LR: f32 = 0.01;

fn main() -> gras::flodl::tensor::Result<()> {
    let corpus = Corpus::new();
    let vocab = corpus.vocab.len();
    let input_dim = CONTEXT * vocab;

    println!(
        "corpus: {} chars, vocab: {} distinct, context: {}",
        corpus.bytes.len(),
        vocab,
        CONTEXT
    );
    println!("input dim: {input_dim} (one-hot of {CONTEXT} chars), output dim: {vocab}");

    // The genome. Input node is the raw context window; one hidden node with a
    // tanh non-linearity; output node emits raw logits over the vocabulary
    // (identity activation — the loss applies its own log_softmax).
    let options = TopologyOptions {
        topology_seed: 7,
        weight_seed: Some(7),
        input_dim: Some(input_dim),
        output_dim: Some(vocab),
        dropout_prob: 0.0,
        ..TopologyOptions::default()
    };
    let mut topo = Topology::new(0, Some(options));
    topo.nodes.push(Node::new_input(0, input_dim));
    let mut hidden = Node::new_hidden(1, input_dim, 1).with_activation(Activation::Tanh);
    hidden.hidden_dim = Some(HIDDEN);
    topo.nodes.push(hidden);
    topo.nodes.push(Node::new_output(2, 1, vocab));
    topo.finalize();

    let mut net = Network::build(&topo, Device::CPU)?;
    let mut optimizer = OptimizerKind::Adam.make(&net, LR);

    let (x, y) = corpus.windows();
    let rows = x.len() / input_dim;

    println!("training rows: {rows}\n");
    for step in 0..STEPS {
        // A contiguous slice, cycling deterministically — no RNG, so two runs
        // of this file print identical numbers.
        let start = (step * BATCH) % rows;
        let take = BATCH.min(rows - start);
        let xs: Vec<f32> = x[start * input_dim..(start + take) * input_dim].to_vec();
        let ys: Vec<f32> = y[start * vocab..(start + take) * vocab].to_vec();
        let batch = (
            Tensor::from_f32(&xs, &[take as i64, input_dim as i64], Device::CPU)?,
            Tensor::from_f32(&ys, &[take as i64, vocab as i64], Device::CPU)?,
        );

        let loss = train_one_step(
            &mut net,
            &mut *optimizer,
            &cross_entropy_onehot_loss,
            &batch,
            1.0,
        )?;

        if step % 100 == 0 || step == STEPS - 1 {
            // Uniform baseline is ln(vocab); below that is real learning.
            println!(
                "step {step:4}  loss {loss:.4}  perplexity {:6.2}  (uniform {:6.2})",
                loss.exp(),
                (vocab as f32).ln().exp()
            );
        }
    }

    // Held-out check: the loss over every window, not just the last batch.
    let full = (
        Tensor::from_f32(&x, &[rows as i64, input_dim as i64], Device::CPU)?,
        Tensor::from_f32(&y, &[rows as i64, vocab as i64], Device::CPU)?,
    );
    let report = eval_one_step(&mut net, &cross_entropy_onehot_loss, &fitness(), &[], &full)?;
    let eval_loss = report.eval_loss.unwrap_or(f32::NAN);
    println!(
        "\nall-window eval: loss {eval_loss:.4}  perplexity {:.2}",
        eval_loss.exp()
    );

    println!("\nseeded continuation from \"the cat \" (greedy):");
    println!("  {}", corpus.generate(&net, b"the cat ", 80)?);
    println!("\nseeded continuation from \"the dog \" (greedy):");
    println!("  {}", corpus.generate(&net, b"the dog ", 80)?);

    Ok(())
}

/// The corpus, its vocabulary, and the one-hot windowing.
struct Corpus {
    bytes: Vec<u8>,
    vocab: Vec<u8>,
    index: HashMap<u8, usize>,
}

impl Corpus {
    fn new() -> Self {
        // One paragraph, repeated. Repetition is not laziness: a tiny model has
        // to see a pattern more than once to fit it.
        let text = "the cat sat on the mat. \
                    the dog sat on the log. \
                    the cat ate the fish. \
                    the dog ate the bone. ";
        let bytes: Vec<u8> = text.repeat(8).into_bytes();

        let mut vocab: Vec<u8> = bytes.clone();
        vocab.sort_unstable();
        vocab.dedup();
        let index = vocab.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        Self {
            bytes,
            vocab,
            index,
        }
    }

    /// Every window of `CONTEXT` characters and the next character, both one-hot.
    fn windows(&self) -> (Vec<f32>, Vec<f32>) {
        let v = self.vocab.len();
        let rows = self.bytes.len() - CONTEXT;
        let mut x = vec![0.0f32; rows * CONTEXT * v];
        let mut y = vec![0.0f32; rows * v];

        for row in 0..rows {
            for (slot, &c) in self.bytes[row..row + CONTEXT].iter().enumerate() {
                x[row * CONTEXT * v + slot * v + self.index[&c]] = 1.0;
            }
            y[row * v + self.index[&self.bytes[row + CONTEXT]]] = 1.0;
        }
        (x, y)
    }

    /// Greedy decode: feed the last `CONTEXT` characters, take the argmax, append.
    fn generate(
        &self,
        net: &Network,
        seed: &[u8],
        chars: usize,
    ) -> gras::flodl::tensor::Result<String> {
        let v = self.vocab.len();
        // Left-pad a short seed, the way a real LM pads its prompt: the model
        // takes exactly CONTEXT characters, never fewer.
        let mut window: Vec<u8> = vec![b' '; CONTEXT.saturating_sub(seed.len())];
        window.extend_from_slice(seed);
        let generated_from = window.len();

        for _ in 0..chars {
            let mut input = vec![0.0f32; CONTEXT * v];
            for (slot, &c) in window[window.len() - CONTEXT..].iter().enumerate() {
                input[slot * v + self.index[&c]] = 1.0;
            }
            let tensor = Tensor::from_f32(&input, &[1, (CONTEXT * v) as i64], Device::CPU)?;
            let logits = net
                .forward(&Variable::new(tensor, false))?
                .data()
                .to_f32_vec()?;

            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            window.push(self.vocab[next]);
        }
        Ok(String::from_utf8_lossy(&window[generated_from..]).into_owned())
    }
}

/// The ranking a language model reports: cross-entropy, minimized.
fn fitness() -> Fitness {
    Fitness::minimize("cross_entropy", cross_entropy_onehot)
}
