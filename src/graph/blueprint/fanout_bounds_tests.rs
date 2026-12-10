use super::*;
use crate::graph::node::NodeKind;
use crate::graph::topology::Topology;
mod fanout_bounds_tests {
    use super::*;

    #[test]
    fn finalize_respects_max_inputs_per_node() {
        // The setters bound CREATION; verify finalize never grows a node's declared input
        // count past the configured maximum (fan-in rescue only uses declared ports).
        for seed in 0..60 {
            let opts = TopologyOptions {
                attn_ffn: false,
                min_hidden_inputs_per_node: 2,
                max_hidden_inputs_per_node: 3,
                min_hidden_outputs_per_node: 2,
                max_hidden_outputs_per_node: 3,
                ..Default::default()
            };
            let mut g = Topology::new(seed, Some(opts));
            g.create_random_hidden_nodes(5);
            g.finalize();
            for n in &g.nodes {
                if n.kind == NodeKind::Hidden {
                    assert!(
                        n.num_inputs <= 3,
                        "seed {seed}: n{} has {} inputs (max 3)",
                        n.id,
                        n.num_inputs
                    );
                }
            }
        }
    }

    /// `input_reach` is the DEPTH knob. `1.0` keeps the historical wiring (an Input port per hidden
    /// node, so every node may read the raw input); `0.0` leaves the deep layer fed by hidden nodes,
    /// with one wire per socket either way and no cycle.
    #[test]
    fn input_reach_trades_input_width_for_depth() {
        let build = |seed: usize, reach: f32| {
            let opts = TopologyOptions {
                attn_ffn: false,
                topology_seed: seed,
                input_dim: Some(4),
                output_dim: Some(1),
                input_reach: reach,
                ..Default::default()
            };
            let mut g = Topology::new(seed, Some(opts));
            g.create_random_hidden_nodes(8);
            g.finalize();
            g
        };
        let input_wires = |g: &Topology| {
            let in_id = g
                .nodes
                .iter()
                .find(|n| n.kind == NodeKind::Input)
                .unwrap()
                .id;
            g.connections
                .iter()
                .filter(|c| c.from.node == in_id)
                .count()
        };
        let deep_nodes = |g: &Topology| {
            let in_id = g
                .nodes
                .iter()
                .find(|n| n.kind == NodeKind::Input)
                .unwrap()
                .id;
            g.nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Hidden)
                .filter(|n| {
                    !g.connections
                        .iter()
                        .any(|c| c.from.node == in_id && c.to.node == n.id)
                })
                .count()
        };
        for seed in 0..25 {
            let full = build(seed, 1.0);
            let narrow = build(seed, 0.0);
            full.assert_one_wire_per_port();
            narrow.assert_one_wire_per_port();
            full.validate().expect("reach 1.0 must validate");
            narrow.validate().expect("reach 0.0 must validate");
            assert!(
                input_wires(&full) >= 7,
                "seed {seed}: reach 1.0 keeps ~one Input port per hidden node, got {}",
                input_wires(&full)
            );
            assert!(
                input_wires(&narrow) <= 3,
                "seed {seed}: reach 0.0 must stop feeding the raw input to the deep layer, got {}",
                input_wires(&narrow)
            );
            assert!(
                deep_nodes(&narrow) >= 5,
                "seed {seed}: reach 0.0 must leave the net DEEPER, only {} node(s) are purely deep",
                deep_nodes(&narrow)
            );
            assert!(
                input_wires(&narrow) < input_wires(&full),
                "seed {seed}: the knob must deepen the net, not widen it"
            );
            // Earlier-only sources ⇒ still a DAG: every hidden wire goes forward.
            for c in &narrow.connections {
                assert!(
                    c.from.node < c.to.node,
                    "seed {seed}: wire n{}_o{} -> n{}_i{} runs backwards",
                    c.from.node,
                    c.from.index,
                    c.to.node,
                    c.to.index
                );
            }
        }
    }

    /// The per-net draw: inside the range, pinned when `min == max`, and genuinely varied.
    #[test]
    fn draw_input_reach_samples_inside_its_range() {
        let mut opts = TopologyOptions::default();
        opts.min_input_reach = 0.2;
        opts.max_input_reach = 0.8;
        let mut rng = Rng::with_seed(7);
        let mut seen: Vec<f32> = Vec::new();
        for _ in 0..64 {
            let v = opts.draw_input_reach(&mut rng);
            assert!((0.2..=0.8).contains(&v), "{v} escaped 0.2..=0.8");
            seen.push(v);
        }
        seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            seen.first().unwrap() != seen.last().unwrap(),
            "a range must actually vary the gene"
        );

        opts.min_input_reach = 0.4;
        opts.max_input_reach = 0.4;
        assert_eq!(
            opts.draw_input_reach(&mut rng),
            0.4,
            "a pinned range is a constant"
        );

        // A reversed range still samples inside it rather than panicking.
        opts.min_input_reach = 0.9;
        opts.max_input_reach = 0.1;
        let v = opts.draw_input_reach(&mut rng);
        assert!((0.1..=0.9).contains(&v));
    }

    #[test]
    fn exclusive_feature_masks_partition_without_sharing() {
        // Exclusive is a true partition: every feature lands in exactly one port,
        // no two branches can ever see the same feature.
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(6),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(11, Some(opts));
        g.create_random_hidden_nodes(4);
        g.finalize();
        g.assign_feature_masks(FeatureSplitPolicy::Exclusive);

        let input = g.nodes.iter().find(|n| n.kind == NodeKind::Input).unwrap();
        let masks = input.feature_masks.as_ref().expect("masks assigned");
        assert_eq!(masks.len(), input.num_outputs, "one mask per output port");
        for feat in 0..6 {
            let owners = masks.iter().filter(|m| m[feat] == 1).count();
            assert_eq!(owners, 1, "feature {feat} must belong to exactly one port");
        }
        let placed: usize = masks
            .iter()
            .map(|m| m.iter().filter(|b| **b == 1).count())
            .sum();
        assert_eq!(placed, 6, "every feature is used exactly once");
    }

    #[test]
    fn random_feature_masks_are_per_port_and_cover_every_input() {
        // Random flips an independent coin per (port, feature), then repairs every feature
        // nobody picked: overlap stays allowed, but no input may be invisible.
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(8),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(3, Some(opts));
        g.create_random_hidden_nodes(6);
        g.finalize();
        g.assign_feature_masks(FeatureSplitPolicy::Random);

        let input = g.nodes.iter().find(|n| n.kind == NodeKind::Input).unwrap();
        let masks = input.feature_masks.as_ref().expect("masks assigned");
        assert_eq!(masks.len(), input.num_outputs);
        assert!(
            masks.iter().all(|m| m.len() == 8),
            "every mask spans input_dim"
        );
        assert!(masks.iter().flatten().all(|b| *b <= 1), "masks are 0/1");
        for feat in 0..8 {
            assert!(
                masks.iter().any(|m| m[feat] == 1),
                "fresh Random must cover feature {feat}"
            );
        }
        let ones: usize = masks
            .iter()
            .map(|m| m.iter().filter(|b| **b == 1).count())
            .sum();
        assert!(
            ones > 0 && ones < masks.len() * 8,
            "random masks should be mixed, got {ones} ones"
        );
    }

    #[test]
    fn chunks_are_balanced_contiguous_and_ordered() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(7),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(12, Some(opts));
        g.nodes.push(Node::new_input(0, 3));
        g.assign_feature_masks(FeatureSplitPolicy::Chunks);

        let masks = g.input_feature_masks().expect("chunks assigned");
        assert_eq!(
            masks,
            vec![
                vec![1, 1, 1, 0, 0, 0, 0],
                vec![0, 0, 0, 1, 1, 0, 0],
                vec![0, 0, 0, 0, 0, 1, 1],
            ],
            "earlier ports take the remainder, blocks stay contiguous"
        );
    }

    #[test]
    fn a_broken_chunks_claim_is_relabelled_crossover() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(13, Some(opts));
        g.nodes.push(Node::new_input(0, 3));
        g.install_input_feature_masks(
            &[vec![0, 1, 0, 0], vec![1, 0, 0, 0], vec![0, 0, 1, 1]],
            Some(FeatureSplitPolicy::Chunks),
        );
        assert_eq!(
            g.options.feature_split,
            Some(FeatureSplitPolicy::Crossover),
            "out-of-order rows cannot keep the chunks label"
        );
    }

    #[test]
    fn crossover_serde_accepts_the_old_inherited_spelling() {
        assert_eq!(
            serde_json::to_string(&FeatureSplitPolicy::Crossover).unwrap(),
            "\"crossover\""
        );
        let old: FeatureSplitPolicy = serde_json::from_str("\"inherited\"").unwrap();
        assert_eq!(old, FeatureSplitPolicy::Crossover);
    }

    #[test]
    fn feature_masks_are_refused_off_the_input_node_and_at_the_wrong_width() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        // Wrong width: a mask must span exactly `input_dim`.
        let mut g = Topology::new(5, Some(opts));
        g.create_random_hidden_nodes(2);
        g.finalize();
        let idx = g
            .nodes
            .iter()
            .position(|n| n.kind == NodeKind::Input)
            .unwrap();
        let ports = g.nodes[idx].num_outputs.max(1);
        g.nodes[idx].feature_masks = Some(vec![vec![1u8, 0u8]; ports]); // 2 entries, not 4
        assert!(
            g.validate().is_err(),
            "a feature mask of the wrong width must be refused"
        );

        // Masks on a non-Input node: the split is an Input-side feature.
        let mut g2 = Topology::new(5, Some(opts));
        g2.create_random_hidden_nodes(2);
        g2.finalize();
        let hidden = g2
            .nodes
            .iter()
            .position(|n| n.kind == NodeKind::Hidden)
            .unwrap();
        g2.nodes[hidden].feature_masks = Some(vec![vec![1u8; 4]]);
        assert!(
            g2.validate().is_err(),
            "only Input nodes may carry feature masks"
        );
    }

    #[test]
    fn finalize_carries_masks_through_the_port_remap() {
        // Crossover re-finalizes both parents, and those parents already carry masks from their own
        // build.
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(13, Some(opts));
        g.create_random_hidden_nodes(3);
        g.finalize();
        g.assign_feature_masks(FeatureSplitPolicy::Exclusive);
        let before = g.input_feature_masks().expect("the split is present");

        // The rebuild itself: the rows must survive it, at the FINAL port count.
        g.finalize();
        let after = g
            .input_feature_masks()
            .expect("finalize must carry the split, not wipe it");
        let input = g.nodes.iter().find(|n| n.kind == NodeKind::Input).unwrap();
        assert_eq!(after.len(), input.num_outputs, "one row per final port");
        assert!(
            after.iter().all(|m| m.len() == 4),
            "every carried row keeps its width"
        );
        assert_eq!(after[0], before[0], "surviving ports keep their own row");
        g.validate().expect("carried masks must validate");
    }

    #[test]
    fn feature_masks_survive_the_blueprint_round_trip() {
        // The split is genome, so the masks must come back identical from the blueprint JSON —
        // file (not the weights) is also the Python side of the contract, so the field has
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(9, Some(opts));
        g.create_random_hidden_nodes(2);
        g.finalize();
        g.assign_feature_masks(FeatureSplitPolicy::Random);

        let json = g.to_json().unwrap();
        assert!(
            json.contains("feature_masks"),
            "the field must be part of the blueprint"
        );
        let back: Topology = serde_json::from_str(&json).unwrap();
        let idx = back
            .nodes
            .iter()
            .position(|n| n.kind == NodeKind::Input)
            .unwrap();
        assert_eq!(
            back.nodes[idx].feature_masks, g.nodes[idx].feature_masks,
            "masks must round-trip byte for byte"
        );

        // Old JSON predates the field: it must load as "no split".
        let legacy: Node = serde_json::from_value(serde_json::json!({
            "id": 0, "num_inputs": 0, "num_outputs": 2, "kind": "Input",
            "hidden_dim": null, "activation": "Identity",
            "port_activations": null, "combine_op": null, "standardize": null,
        }))
        .unwrap();
        assert_eq!(
            legacy.feature_masks, None,
            "serde default keeps old JSON loadable"
        );
    }

    /// The crossover path's installer: an inherited row lands on its own port, a port with no
    /// inherited row starts UNMASKED (every feature reaches it), and the result always validates
    #[test]
    fn install_feature_masks_maps_rows_and_seeds_new_ports_on_a_donor_view() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(23, Some(opts));
        g.create_random_hidden_nodes(3);
        g.finalize();
        fn input_of(t: &Topology) -> &crate::graph::node::Node {
            t.nodes.iter().find(|n| n.kind == NodeKind::Input).unwrap()
        }
        let ports = input_of(&g).num_outputs;
        assert!(
            ports >= 2,
            "fixture needs at least two input ports, got {ports}"
        );

        g.install_input_feature_masks(&[vec![0, 1, 1, 1]], None);
        let masks = input_of(&g)
            .feature_masks
            .clone()
            .expect("rows were installed");
        assert_eq!(masks.len(), ports, "one row per port");
        assert_eq!(masks[0], vec![0, 1, 1, 1], "the inherited row rides port 0");
        assert!(
            masks[1..].iter().all(|m| m == &vec![0, 1, 1, 1]),
            "a port with no inherited row starts on the donor's view, not a free full vector"
        );
        g.validate().expect("installed masks must validate");
        assert_eq!(
            g.input_feature_masks().expect("readable"),
            masks,
            "input_feature_masks must read back exactly what was installed"
        );
    }

    /// No inherited rows at all (neither parent carried a split, no policy): the input stays
    /// genuinely unmasked — no rows, no policy — rather than getting cover-all rows (which would be
    #[test]
    fn install_feature_masks_with_no_rows_leaves_the_net_unsplit() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(24, Some(opts));
        g.create_random_hidden_nodes(2);
        g.finalize();
        g.install_input_feature_masks(&[], None);
        assert!(
            g.input_feature_masks().is_none(),
            "no inherited rows means no masks at all"
        );
        assert_eq!(g.options.feature_split, None);
        g.validate().expect("unmasked topology must validate");
    }

    /// The LABEL follows the CONTENT, in the one place rows are installed: an inherited row set
    /// with no stated provenance is `Crossover`, never `None`.
    #[test]
    fn installing_inherited_rows_stamps_a_matching_policy() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let build = || {
            let mut g = Topology::new(25, Some(opts));
            g.create_random_hidden_nodes(3);
            g.finalize();
            g
        };

        // No provenance supplied → `Crossover` (the only true statement).
        let mut g = build();
        g.install_input_feature_masks(&[vec![0, 1, 0, 0]], None);
        assert_eq!(g.options.feature_split, Some(FeatureSplitPolicy::Crossover));
        assert!(g.input_feature_masks().is_some());

        // Stated provenance is kept verbatim.
        let mut g = build();
        g.install_input_feature_masks(&[vec![1, 0, 1, 0]], Some(FeatureSplitPolicy::Random));
        assert_eq!(g.options.feature_split, Some(FeatureSplitPolicy::Random));

        // A fresh draw stamps the policy it drew under, too.
        let mut g = build();
        g.assign_feature_masks(FeatureSplitPolicy::Exclusive);
        assert_eq!(g.options.feature_split, Some(FeatureSplitPolicy::Exclusive));

        // And `Crossover` is never drawable: it does not invent rows.
        let mut g = build();
        g.assign_feature_masks(FeatureSplitPolicy::Crossover);
        assert!(
            g.input_feature_masks().is_none(),
            "Crossover is provenance, not a draw rule"
        );
        assert_eq!(g.options.feature_split, None);
        assert!(!FeatureSplitPolicy::Crossover.is_drawable());
    }

    /// `Exclusive` is the one checkable claim a split makes — every feature owned EXACTLY once —
    /// a row set that fails it cannot wear the label.
    #[test]
    fn a_cover_all_port_beside_a_partition_is_not_labelled_exclusive() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(29, Some(opts));
        g.create_random_hidden_nodes(2);
        g.finalize();
        let input = g
            .nodes
            .iter()
            .position(|n| n.kind == NodeKind::Input)
            .unwrap();

        // 2 | 0 | 1 | 1 over 4 features: every feature in exactly one port,
        // accounting is 100% and the label stands.
        g.options.feature_split = Some(FeatureSplitPolicy::Exclusive);
        g.nodes[input].feature_masks = Some(vec![
            vec![1, 1, 0, 0],
            vec![0, 0, 0, 0],
            vec![0, 0, 1, 0],
            vec![0, 0, 0, 1],
        ]);
        g.reconcile_split_policy();
        assert_eq!(
            g.options.feature_split,
            Some(FeatureSplitPolicy::Exclusive),
            "a true partition keeps its label"
        );

        // The same rows plus one port that keeps EVERYTHING: features 0 and 1 now belong
        // to two ports, the accounting is 200%, and `exclusive` is a lie.
        g.nodes[input].feature_masks = Some(vec![
            vec![1, 1, 0, 0],
            vec![0, 0, 0, 0],
            vec![0, 0, 1, 0],
            vec![0, 0, 0, 1],
            vec![1, 1, 1, 1],
        ]);
        g.reconcile_split_policy();
        assert_eq!(
            g.options.feature_split,
            Some(FeatureSplitPolicy::Crossover),
            "a cover-all port breaks the partition, so the label follows the rows"
        );
    }

    /// Old records (and nets written by the crossover bug) load with rows under a `None` policy.
    #[test]
    fn loading_a_topology_with_rows_and_no_policy_repairs_the_label() {
        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(4),
            output_dim: Some(1),
            ..Default::default()
        };
        let mut g = Topology::new(26, Some(opts));
        g.create_random_hidden_nodes(2);
        g.finalize();
        g.assign_feature_masks(FeatureSplitPolicy::Exclusive);
        let mut json: serde_json::Value = serde_json::from_str(&g.to_json().unwrap()).unwrap();
        json["options"]
            .as_object_mut()
            .unwrap()
            .remove("feature_split"); // exactly what the old crossover path persisted
        let loaded = Topology::from_json(&json.to_string()).unwrap();
        assert_eq!(
            loaded.options.feature_split,
            Some(FeatureSplitPolicy::Crossover)
        );
        assert!(loaded.input_feature_masks().is_some());

        // An honest blueprint is left untouched.
        let again = Topology::from_json(&g.to_json().unwrap()).unwrap();
        assert_eq!(
            again.options.feature_split,
            Some(FeatureSplitPolicy::Exclusive)
        );
    }
}
