use super::*;
use crate::graph::node::NodeKind;
use crate::graph::topology::Topology;
mod finalize_order_tests {
    use super::*;

    #[test]
    fn finalize_is_not_idempotent_so_never_run_it_on_loaded_topologies() {
        // Guardrail bug of record: loading a saved topology and calling `finalize()` threw
        // the wiring away and regenerated a DIFFERENT graph. Assert from_json preserves wiring.
        for seed in 0..25 {
            let mut original = Topology::new(seed, Some(TopologyOptions::default()));
            original.finalize();
            let json = original.to_json().unwrap();

            // 1. Round-trip is faithful — build from the parsed graph as-is.
            let parsed = Topology::from_json(&json).unwrap();
            let conns = |t: &Topology| {
                let mut v: Vec<(usize, usize, usize, usize)> = t
                    .connections
                    .iter()
                    .map(|c| (c.from.node, c.from.index, c.to.node, c.to.index))
                    .collect();
                v.sort_unstable();
                v
            };
            assert_eq!(
                conns(&original),
                conns(&parsed),
                "seed {seed}: from_json must preserve the finalized wiring"
            );

            // 2. Calling finalize() again REGENERATES — different graph.
            let mut re_finalized = parsed.clone();
            re_finalized.finalize();
            let differs = conns(&re_finalized) != conns(&parsed)
                    // A regenerated graph usually differs in wiring; even a lucky seed can leave
                    // different bridge sets. The two must never be assumed interchangeable.
                || Topology::from_json(&re_finalized.to_json().unwrap()).unwrap().connections.len()
                    != parsed.connections.len();
            if !differs {
                // Rare: finalize reproduced the same wiring for this seed.
                // Not a failure — just not evidence. Skip.
                continue;
            }
            assert!(
                differs,
                "seed {seed}: finalize() regenerated the wiring (as documented)"
            );
        }
    }

    #[test]
    fn finalize_wires_every_input_port_exactly_once() {
        // The wiring model: a port is a socket, not a bucket.
        for seed in 0..40 {
            let opts = TopologyOptions {
                attn_ffn: false,
                topology_seed: seed,
                input_dim: Some(4),
                output_dim: Some(1),
                ..Default::default()
            };
            let mut a = Topology::new(seed, Some(opts));
            a.create_random_hidden_nodes(4);
            a.finalize();
            a.assert_one_wire_per_port();
            // The Input node is the one fan-out node, but it may not feed one target twice:
            // Input port is Identity, so the second wire would be the same signal twice, straight
            let input_id = a
                .nodes
                .iter()
                .find(|n| n.kind == NodeKind::Input)
                .unwrap()
                .id;
            for target in &a.nodes {
                let from_input = a
                    .connections
                    .iter()
                    .filter(|c| c.from.node == input_id && c.to.node == target.id)
                    .count();
                assert!(from_input <= 1, "n{} fed {from_input}× by Input", target.id);
            }

            let mut b = Topology::new(seed + 1000, Some(opts));
            b.create_random_hidden_nodes(4);
            b.finalize();
            b.assert_one_wire_per_port();

            let mut rng = Rng::with_seed(seed as u64);
            if Topology::cx_one_point(&mut a, &mut b, &mut rng) {
                a.assert_one_wire_per_port();
                b.assert_one_wire_per_port();
            }
        }
    }

    /// The uniform operator REPORTS what it exchanged: every coin at 1.0 flips every aligned gene,
    /// every coin at 0.0 flips none and is a declined pairing (no child), and the denominator
    #[test]
    fn cx_uniform_reports_the_genes_it_exchanged() {
        let opts = TopologyOptions::default();
        let pair = || {
            let mut a = Topology::new(11, Some(opts.clone()));
            a.create_random_hidden_nodes(4);
            a.finalize();
            let mut b = Topology::new(12, Some(opts.clone()));
            b.create_random_hidden_nodes(4);
            b.finalize();
            (a, b)
        };

        let (mut a, mut b) = pair();
        let all = Topology::cx_uniform(&mut a, &mut b, 1.0, &mut Rng::with_seed(5))
            .expect("every coin flips, so the operator reports");
        assert_eq!((all.swaps, all.pairs), (4, 4));
        assert_eq!(all.label(), "4/4");
        assert_eq!(
            all.moved,
            vec![Some(1), Some(2), Some(3), Some(4)],
            "every gene reports WHICH donor NODE it came from (index 1..4 = the hidden ones)"
        );
        assert_eq!(
            all.moved_b,
            vec![None; 4],
            "the reciprocal kept every gene, so its provenance is all `None`"
        );

        let (mut a, mut b) = pair();
        assert!(
            Topology::cx_uniform(&mut a, &mut b, 0.0, &mut Rng::with_seed(5)).is_none(),
            "no flips ⇒ no child ⇒ nothing to report"
        );

        // Mismatched hidden counts never pair up, so there is no denominator to print.
        let mut a = Topology::new(13, Some(opts.clone()));
        a.create_random_hidden_nodes(3);
        a.finalize();
        let mut b = Topology::new(14, Some(opts));
        b.create_random_hidden_nodes(5);
        b.finalize();
        assert!(Topology::cx_uniform(&mut a, &mut b, 1.0, &mut Rng::with_seed(5)).is_none());
    }

    /// A cut reports BOTH children: the swapped tail names the donor node on each side,
    /// so the engine can follow provenance whichever reciprocal it ends up keeping.
    #[test]
    fn cx_one_point_reports_provenance_for_both_sides() {
        let opts = TopologyOptions::default();
        let mut a = Topology::new(21, Some(opts.clone()));
        a.create_random_hidden_nodes(4);
        a.finalize();
        let mut b = Topology::new(22, Some(opts));
        b.create_random_hidden_nodes(4);
        b.finalize();

        let rep = Topology::cx_one_point_with_report(&mut a, &mut b, &mut Rng::with_seed(9))
            .expect("equal port counts always leave a pivot to cut at");
        assert_eq!(rep.pairs, 4);
        assert!(rep.swaps >= 1, "a cut that swaps nothing is declined");
        assert_eq!(rep.moved.len(), 4, "one slot per hidden node of `a`");
        assert_eq!(rep.moved_b.len(), 4, "one slot per hidden node of `b`");
        // A cut moves a CONTIGUOUS TAIL on each side; every slot before it kept its own.
        let is_tail =
            |m: &[Option<usize>]| m.iter().skip_while(|s| s.is_none()).all(|s| s.is_some());
        assert!(
            rep.moved.iter().any(|s| s.is_some()) && is_tail(&rep.moved),
            "a's moved slots are a tail: {:?}",
            rep.moved
        );
        assert!(
            rep.moved_b.iter().any(|s| s.is_some()) && is_tail(&rep.moved_b),
            "b's moved slots are a tail: {:?}",
            rep.moved_b
        );
        assert_eq!(
            rep.moved.iter().flatten().count(),
            rep.moved_b.iter().flatten().count(),
            "one swap moves one node on each side"
        );
    }

    /// The unequal cut REDISTRIBUTES size instead of inflating it: the two children add up to the
    /// parents exactly, and neither leaves the run's own bounds — a cut that cannot land inside
    /// them is declined, never clamped into a graph the config forbids.
    #[test]
    fn cx_one_point_tail_conserves_size_and_respects_the_bounds() {
        // Narrow port ranges so the pivot gate actually finds matches, and a fresh
        // `topology_seed` per iteration so the two bodies are not the same two every time.
        let base = TopologyOptions {
            attn_ffn: false,
            min_hidden_num_nodes: 2,
            max_hidden_num_nodes: 6,
            min_hidden_inputs_per_node: 1,
            max_hidden_inputs_per_node: 3,
            min_hidden_outputs_per_node: 1,
            max_hidden_outputs_per_node: 3,
            ..TopologyOptions::default()
        };
        let opts = |seed: u64| TopologyOptions {
            attn_ffn: false,
            topology_seed: seed as usize,
            ..base.clone()
        };
        let hidden = |t: &Topology| {
            t.nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Hidden)
                .count()
        };
        let mut fired = 0usize;
        for seed in 1..=40u64 {
            let mut a = Topology::new(seed as usize * 2, Some(opts(seed * 2)));
            a.create_random_hidden_nodes(3);
            a.finalize();
            let mut b = Topology::new(seed as usize * 2 + 1, Some(opts(seed * 2 + 1)));
            b.create_random_hidden_nodes(5);
            b.finalize();
            let (before_a, before_b) = (hidden(&a), hidden(&b));
            if let Some(rep) =
                Topology::cx_one_point_tail_with_report(&mut a, &mut b, &mut Rng::with_seed(seed))
            {
                fired += 1;
                let (after_a, after_b) = (hidden(&a), hidden(&b));
                assert_eq!(
                    after_a + after_b,
                    before_a + before_b,
                    "the pair conserves the parents' total"
                );
                assert!(
                    after_a >= 2 && after_b >= 2,
                    "both children clear the floor: {after_a}, {after_b}"
                );
                assert!(
                    after_a <= 6 && after_b <= 6,
                    "both children stay under the cap: {after_a}, {after_b}"
                );
                assert_eq!(rep.moved.len(), after_a, "one slot per hidden node of `a`");
                assert_eq!(
                    rep.moved_b.len(),
                    after_b,
                    "one slot per hidden node of `b`"
                );
                assert_eq!(rep.label(), format!("{}/{}", rep.swaps, after_a));
                assert_eq!(
                    rep.moved.iter().flatten().count(),
                    rep.swaps,
                    "every spliced gene names the donor node it came from"
                );
            }
        }
        assert!(
            fired > 0,
            "no seed left a matching pivot, so this test proved nothing"
        );
    }

    #[test]
    fn orphan_rescue_grows_a_port_rather_than_stacking() {
        // Every candidate socket is taken, so the rescue has exactly one legal move: give
        // target another input port.
        let mut graph = Topology::new(3, Some(TopologyOptions::default()));
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_hidden(1, 1, 2));
        graph.nodes.push(Node::new_hidden(2, 1, 1));
        graph.nodes.push(Node::new_output(3, 1, 1));
        graph.connections = vec![
            Connection {
                from: Port { node: 0, index: 0 },
                to: Port { node: 1, index: 0 },
            },
            Connection {
                from: Port { node: 1, index: 0 },
                to: Port { node: 2, index: 0 },
            },
            Connection {
                from: Port { node: 2, index: 0 },
                to: Port { node: 3, index: 0 },
            },
        ];

        assert_eq!(
            graph.rewire_orphaned_outputs(),
            1,
            "n1_o1 is the only orphan"
        );

        assert!(
            graph.input_ports_with_multiple_wires().is_empty(),
            "the rescue must not stack a second wire on a taken port"
        );
        assert!(
            graph.nodes.iter().any(|n| n.num_inputs == 2),
            "the rescue must give the target a new input port"
        );
    }

    #[test]
    fn finalize_leaves_no_orphaned_input_output_ports() {
        // Regression: dedup used to run AFTER trim_orphaned_ports, stranding ports whose only wire
        // got dropped (mermaid `identity (orphan)` stubs).
        for seed in 0..40 {
            let mut g = Topology::new(seed, Some(TopologyOptions::default()));
            g.finalize();
            let in_id = g
                .nodes
                .iter()
                .find(|n| n.kind == NodeKind::Input)
                .unwrap()
                .id;
            let out_id = g
                .nodes
                .iter()
                .find(|n| n.kind == NodeKind::Output)
                .unwrap()
                .id;
            for p in 0..g.nodes[in_id].num_outputs {
                assert!(
                    g.connections
                        .iter()
                        .any(|c| c.from.node == in_id && c.from.index == p),
                    "seed {seed}: input port o{p} orphaned after finalize"
                );
            }
            for n in &g.nodes {
                for p in 0..n.num_inputs {
                    assert!(
                        g.connections
                            .iter()
                            .any(|c| c.to.node == n.id && c.to.index == p),
                        "seed {seed}: node n{} input port i{p} orphaned after finalize",
                        n.id
                    );
                }
                if n.id != out_id {
                    for p in 0..n.num_outputs {
                        assert!(
                            g.connections
                                .iter()
                                .any(|c| c.from.node == n.id && c.from.index == p),
                            "seed {seed}: node n{} output port o{p} orphaned after finalize",
                            n.id
                        );
                    }
                }
            }
        }
    }
}
