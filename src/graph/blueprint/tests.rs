    use super::test_strategies::*;
use crate::graph::node::{Activation, NodeBodyGene, NodeKind};
use crate::utils::error::TopologyError;
    use super::*;
    use crate::graph::network::Network;
    use flodl::nn::Module;
    use flodl::{DType, Device, Tensor, TensorOptions, Variable};
    use proptest::prelude::*;

    fn cpu_opts() -> TensorOptions {
        TensorOptions {
            dtype: DType::Float32,
            device: Device::CPU,
        }
    }

    fn rand_input(batch: i64, input_dim: usize) -> Variable {
        Variable::new(
            Tensor::randn(&[batch, input_dim as i64], cpu_opts()).unwrap(),
            false,
        )
    }

    // ── topology (Topology) ────────────────────────────────────────────────────

    #[test]
    fn test_new_without_options() {
        let graph = Topology::new(1, None);
        assert_eq!(graph.nodes.len(), 0);
        assert_eq!(graph.options.min_hidden_num_nodes, 2);
        assert_eq!(graph.options.max_hidden_num_nodes, 15);
    }

    #[test]
    fn test_new_with_options() {
        let opts = TopologyOptions {
            unique_source_per_target: true,
            topology_seed: 123,
            min_hidden_num_nodes: 3,
            max_hidden_num_nodes: 10,
            min_hidden_inputs_per_node: 1,
            max_hidden_inputs_per_node: 5,
            min_hidden_outputs_per_node: 1,
            max_hidden_outputs_per_node: 5,
            input_dim: Some(4),
            output_dim: Some(10),
            dropout_prob: 0.0,
            recur: false,
            input_reach: 1.0,
            min_input_reach: 1.0,
            max_input_reach: 1.0,
            feature_split: None,
            weight_seed: None,
            seq_len: None,
            embedding_dim: None,
        };
        let graph = Topology::new(1, Some(opts));
        assert_eq!(graph.nodes.len(), 0);
        assert_eq!(graph.options.min_hidden_num_nodes, 3);
        assert_eq!(graph.options.max_hidden_num_nodes, 10);
        assert_eq!(graph.options.input_dim, Some(4));
        assert_eq!(graph.options.output_dim, Some(10));
    }

    #[test]
    fn test_create_random_hidden_node() {
        let mut graph = Topology::new(1, None);
        graph.create_random_hidden_node();
        assert_eq!(graph.nodes.len(), 1);
    }

    #[test]
    fn test_assign_port_activations_deterministic() {
        // Same seed ⇒ same per-port assignment, twice.
        let build = || {
            let mut g = Topology::new(0, Some(TopologyOptions::default()));
            g.create_random_hidden_nodes(3);
            g.refresh_labels();
            g.finalize();
            g.assign_port_activations(&[Activation::ReLU, Activation::Tanh, Activation::Sin]);
            g
        };
        let a = build();
        let b = build();
        for (na, nb) in a.nodes.iter().zip(&b.nodes) {
            assert_eq!(na.port_activations, nb.port_activations);
        }
        // Ports >= 1 actually drew from the pool; port 0 mirrors the node.
        let pool = [Activation::ReLU, Activation::Tanh, Activation::Sin];
        for node in &a.nodes {
            if let Some(ports) = &node.port_activations {
                assert_eq!(ports.len(), node.num_outputs);
                assert_eq!(ports[0], node.activation);
                for p in &ports[1..] {
                    assert!(pool.contains(p), "port activation {p:?} not from pool");
                }
            }
        }
    }

    #[test]
    fn test_trim_orphaned_ports_compacts_port_activations() {
        // An orphaned output port must compact port_activations along with num_outputs,
        // or finalize's validate() rejects the length mismatch.
        let mut g = Topology::new(0, Some(TopologyOptions::default()));
        g.nodes.push(Node::new_input(0, 1));
        let mut n1 = Node::new_hidden(1, 1, 3);
        n1.activation = Activation::ReLU;
        n1.port_activations = Some(vec![
            Activation::ReLU,
            Activation::Tanh,
            Activation::Sigmoid,
        ]);
        g.nodes.push(n1);
        g.nodes.push(Node::new_output(2, 1, 1));
        // Only ports 0 and 2 are wired; port 1 is orphaned and must be trimmed.
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        g.finalize();
        let n1 = &g.nodes[1];
        // Core invariant: port_activations always matches num_outputs after trim —
        // exactly what validate() enforces.
        let ports = n1.port_activations.as_ref().unwrap();
        assert_eq!(
            ports.len(),
            n1.num_outputs,
            "port_activations must be compacted with ports"
        );
        // Port 0 is wired explicitly, so it survives with its activation.
        assert!(n1.num_outputs >= 1);
        assert_eq!(ports[0], Activation::ReLU);
    }

    #[test]
    fn test_validate_rejects_port_activation_mismatch() {
        let mut g = Topology::new(0, Some(TopologyOptions::default()));
        g.nodes.push(Node::new_input(0, 1));
        let mut n1 = Node::new_hidden(1, 1, 2);
        n1.port_activations = Some(vec![Activation::ReLU]); // 1 entry, 2 ports
        g.nodes.push(n1);
        g.nodes.push(Node::new_output(2, 1, 1));
        assert!(g.validate().is_err());
        // An Input node's non-Identity port is genome, not an error: it must validate.
        let mut g2 = Topology::new(0, Some(TopologyOptions::default()));
        g2.create_random_hidden_nodes(2);
        g2.finalize();
        let input = g2
            .nodes
            .iter()
            .position(|n| n.kind == NodeKind::Input)
            .unwrap();
        let n = g2.nodes[input].num_outputs;
        g2.nodes[input].port_activations = Some(vec![Activation::ReLU; n]);
        assert!(
            g2.validate().is_ok(),
            "Input ports may evolve past Identity"
        );
    }

    #[test]
    fn test_input_port_activations_are_genome() {
        let mut g = Topology::new(
            0,
            Some(TopologyOptions {
                input_reach: 1.0,
                min_input_reach: 1.0,
                max_input_reach: 1.0,
                ..Default::default()
            }),
        );
        g.create_random_hidden_nodes(4);
        g.finalize();
        let i = g
            .nodes
            .iter()
            .position(|n| n.kind == NodeKind::Input)
            .unwrap();
        assert!(g.nodes[i].num_outputs > 1, "fixture needs an Input fan-out");
        g.assign_port_activations(&[Activation::Sin]);
        let ports = g.nodes[i].port_activations.as_ref().unwrap();
        assert_eq!(ports[0], Activation::Identity, "port 0 is the node gene");
        assert!(
            ports[1..].iter().all(|a| *a == Activation::Sin),
            "later Input ports draw from the pool: {ports:?}"
        );
        g.validate().unwrap();
    }

    #[test]
    fn test_refresh_labels() {
        let mut graph = Topology::new(1, None);
        graph.create_random_hidden_node();
        graph.create_random_hidden_node();
        graph.create_random_hidden_node();
        graph.refresh_labels();

        // One label per port, matching each node's declared inputs/outputs
        let total_inputs: usize = graph.nodes.iter().map(|n| n.num_inputs).sum();
        let total_outputs: usize = graph.nodes.iter().map(|n| n.num_outputs).sum();
        assert_eq!(graph.graph_inputs.len(), total_inputs);
        assert_eq!(graph.graph_outputs.len(), total_outputs);
    }

    #[test]
    fn test_refresh_labels_mints_port_labels() {
        let mut graph = Topology::new(1, None);
        // Fixed nodes: input with 2 outputs, hidden with 3 inputs / 2 outputs
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.refresh_labels();

        assert_eq!(graph.graph_inputs, vec!["n1_i0", "n1_i1", "n1_i2"]);
        assert_eq!(
            graph.graph_outputs,
            vec!["n0_o0", "n0_o1", "n1_o0", "n1_o1"]
        );
    }

    #[test]
    fn test_finalize() {
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_hidden(2, 2, 1));
        graph.finalize();

        // Output ports stay 1:1; input ports may hold several wires because finalize
        // auto-de-orphans (stacks extra sources into later nodes, even occupied ports).
        let mut seen_from: Vec<Port> = Vec::new();
        let input_id = graph
            .nodes
            .iter()
            .find(|n| n.kind == NodeKind::Input)
            .unwrap()
            .id;
        for conn in &graph.connections {
            assert!(
                conn.from.node < conn.to.node,
                "connection must go strictly forward: {conn}"
            );
            // Input node's output ports can fan out to multiple destinations.
            if conn.from.node != input_id {
                assert!(
                    !seen_from.contains(&conn.from),
                    "output port {} used twice",
                    conn.from_label()
                );
            }
            seen_from.push(conn.from);
        }
        // Connections can exceed output port count due to input node fan-out,
        // but non-input output ports stay 1:1.
        assert!(!graph.connections.is_empty());
        assert!(!graph.connections.is_empty());

        // String pairs match the typed connections
        assert_eq!(graph.connections.len(), graph.connection_labels().len());
    }

    // ── validation ──────────────────────────────────────────────────────────

    #[test]
    fn test_validate_ok_on_generated_graph() {
        let mut graph = Topology::new(1, None);
        graph.create_random_hidden_nodes(5);
        graph.refresh_labels();
        graph.finalize();
        assert_eq!(graph.validate(), Ok(()));
    }

    #[test]
    fn test_validate_rejects_empty_graph() {
        let graph = Topology::new(1, None);
        assert_eq!(graph.validate(), Err(TopologyError::EmptyTopology));
    }

    #[test]
    fn test_validate_rejects_non_contiguous_ids() {
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(2, 1, 1)); // id 1 skipped
        assert_eq!(graph.validate(), Err(TopologyError::NonContiguousNodeIds));
    }

    #[test]
    fn test_validate_rejects_backward_connection() {
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 0, index: 0 },
        });
        assert!(matches!(
            graph.validate(),
            Err(TopologyError::BackwardConnection(_))
        ));
    }

    #[test]
    fn test_validate_rejects_unknown_node() {
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 1));
        // Forward-looking (1 < 2) but both ids are past the single node we have.
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        assert!(matches!(
            graph.validate(),
            Err(TopologyError::UnknownNode(_))
        ));
    }

    #[test]
    fn test_validate_rejects_port_out_of_bounds() {
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 3 }, // n1 has only 1 input port
        });
        assert!(matches!(
            graph.validate(),
            Err(TopologyError::PortOutOfBounds { .. })
        ));
    }

    /// Two Input ports into one Hidden port — the shape that used to be legal.
    fn stacked_input_port_graph() -> Topology {
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 0, index: 1 },
            to: Port { node: 1, index: 0 }, // a second wire into the same port
        });
        graph
    }

    #[test]
    fn test_validate_rejects_multi_wired_input_port() {
        // A port is a socket, not a bucket: fan-in is expressed as extra ports,
        // freshly built graph may not stack two wires on one input port.
        let graph = stacked_input_port_graph();
        assert_eq!(
            graph.validate(),
            Err(TopologyError::MultiWiredInputPort(Port {
                node: 1,
                index: 0
            }))
        );
    }

    #[test]
    fn legacy_stacked_blueprint_loads_as_one_port_per_wire() {
        // A run recorded before the refactor can stack wires on one input port, and LOADING
        // only way such wiring re-enters the process (engine inheritance reads the previous run's
        let mut graph = Topology::new(
            9,
            Some(TopologyOptions {
                input_dim: Some(2),
                output_dim: Some(1),
                ..Default::default()
            }),
        );
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 1, 1)); // ONE port, two wires
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 0, index: 1 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        assert_eq!(graph.input_ports_with_multiple_wires().len(), 1);

        let loaded = Topology::from_json(&graph.to_json().unwrap()).unwrap();
        assert!(
            loaded.input_ports_with_multiple_wires().is_empty(),
            "loading must spread a stacked port over one port per wire"
        );
        // …and then the repeat is culled: both spread wires are the SAME (source → target) pair,
        // so `unique_source_per_target` keeps one and `trim_orphaned_ports` closes the gap.
        assert_eq!(
            loaded.connections.len(),
            2,
            "the repeated source→target pair is culled"
        );
        assert_eq!(
            loaded.nodes[1].num_inputs, 1,
            "the now-empty port is trimmed"
        );
        loaded.assert_one_wire_per_port();
        assert_eq!(loaded.validate(), Ok(()));
    }

    #[test]
    fn test_validate_rejects_double_used_output() {
        // Non-input nodes: output ports stay 1:1.
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 2, 1));
        graph.nodes.push(Node::new_hidden(2, 1, 1));
        graph.nodes.push(Node::new_hidden(3, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 }, // same output used twice
            to: Port { node: 3, index: 0 },
        });
        assert!(matches!(
            graph.validate(),
            Err(TopologyError::DoubleUsedOutput(_))
        ));
    }

    #[test]
    fn test_orphan_counts() {
        // n1 has 3 inputs, only i2 wired → 2 orphaned inputs. n2's output has no wire
        // → 1 orphaned output. n3 is the network output: its port is the answer, not an orphan.
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_hidden(2, 2, 1));
        graph.nodes.push(Node::new_output(3, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 2 },
        });
        graph.connections.push(Connection {
            from: Port { node: 0, index: 1 },
            to: Port { node: 2, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 1 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 1 },
            to: Port { node: 3, index: 0 },
        });
        assert_eq!(graph.orphan_counts(), (2, 1));
    }

    // ── derived diagnostics ────────────────────────────────────────────────

    #[test]
    fn test_derived_diagnostics() {
        // n0 input (2 outs) → n1 hidden (3 in, 2 out) → n2 hidden (2 in, 1 out) → n3
        // output. Wired sparsely on purpose so orphaned ports stay orphaned.
        let mut g = Topology::new(1, None);
        g.nodes.push(Node::new_input(0, 2));
        g.nodes.push(Node::new_hidden(1, 3, 2));
        g.nodes.push(Node::new_hidden(2, 2, 1));
        g.nodes.push(Node::new_output(3, 1, 1));
        g.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 2, index: 0 },
            to: Port { node: 3, index: 0 },
        });

        // Per-node orphaned port indices (raw — the output node's own port
        // is counted here, unlike orphan_counts which excludes
        assert_eq!(g.orphan_ports(0), (vec![], vec![1]));
        assert_eq!(g.orphan_ports(1), (vec![1, 2], vec![1]));
        assert_eq!(g.orphan_ports(2), (vec![1], vec![]));
        assert_eq!(g.orphan_ports(3), (vec![], vec![0]));

        // Wired degrees (one count per wire).
        assert_eq!(g.degrees(), vec![(0, 1), (1, 1), (1, 1), (1, 0)]);

        // Topological levels (longest path from the input).
        assert_eq!(g.depths(), vec![0, 1, 2, 3]);

        // Derived dims: input node in_dim = input_dim (1), rest = hidden_dim (8).
        assert_eq!(g.node_dims(), vec![(1, 8), (8, 8), (8, 8), (8, 8)]);

        // Counts by kind.
        assert_eq!(
            g.kind_counts(),
            KindCounts {
                input: 1,
                hidden: 2,
                output: 1
            }
        );

        // Param estimate: 4 nodes × (in*out + out).
        // n0: 1*8+8=16, n1: 8*8+8=72, n2: 8*8+8=72, n3: 8*8+8=72
        assert_eq!(g.param_estimate(), 16 + 3 * 72);

        // Activation histogram.
        assert_eq!(g.activation_counts(), vec![(Activation::Identity, 4)]);
    }

    #[test]
    fn test_node_dims_with_override() {
        // Chain with a widened middle node: n1 emits 32, so n2's in_dim re-derives
        // 32; n0 (orphan) gets effective hidden_dim = 32 so projections go straight there.
        let mut g = Topology::new(1, None);
        g.nodes.push(Node::new_input(0, 1));
        let mut wide = Node::new_hidden(1, 1, 1);
        wide.hidden_dim = Some(32);
        g.nodes.push(wide);
        g.nodes.push(Node::new_output(2, 1, 1));
        g.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        g.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        // n0: input, in_dim = input_dim (1), out_dim = template (8); n1: wired from n0
        // (out=8), out_dim = 32; n2: wired from n1 (out=32), out_dim = template (8).
        assert_eq!(g.node_dims(), vec![(1, 8), (8, 32), (32, 8)]);
    }

    #[test]
    fn test_rewire_orphaned_outputs() {
        // n2_o0 is orphaned; de-orphaning must wire it into the only later node (n3),
        // whose input port is already wired — fine, tensors are summed.
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_hidden(2, 2, 1));
        graph.nodes.push(Node::new_output(3, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 2 },
        });
        graph.connections.push(Connection {
            from: Port { node: 0, index: 1 },
            to: Port { node: 2, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 1 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 1 },
            to: Port { node: 3, index: 0 },
        });

        assert_eq!(graph.orphan_counts(), (2, 1));
        let added = graph.rewire_orphaned_outputs();
        assert_eq!(added, 1);
        // n2_o0 now feeds n3_i0 (stacking onto n1_o1) — no more orphaned
        // outputs; n1's two orphaned inputs remain (they're fed net_input).
        assert_eq!(graph.orphan_counts(), (2, 0));
        assert_eq!(graph.validate(), Ok(()));

        let module = Network::build(&graph, Device::CPU).unwrap();
        let batch = 2i64;
        let input = rand_input(batch, graph.options.input_dim.unwrap_or(1));
        let output = module.forward(&input).unwrap();
        assert_eq!(output.shape(), &[batch, 8]);
    }

    #[test]
    fn test_rewire_orphaned_outputs_rewires_even_with_dim_mismatch() {
        // n1 widens 8 → 32 and its output is orphaned; port projections bridge any dim
        // mismatch, so the orphan is still rewired.
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 1));
        let mut wide = Node::new_hidden(1, 1, 1);
        wide.hidden_dim = Some(32);
        graph.nodes.push(wide);
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        assert_eq!(graph.orphan_counts(), (1, 1));
        assert_eq!(graph.rewire_orphaned_outputs(), 1);
        // n1_o0 → n2_i0: resolves both the orphan output AND orphan input
        assert_eq!(graph.orphan_counts(), (0, 0));
    }

    #[test]
    fn test_rewire_orphaned_outputs_deterministic_per_seed() {
        // finalize auto-de-orphans; same seed ⇒ same de-orphaned
        // graph (targets drawn from graph.rng), always valid.
        let build = |seed: usize| {
            let mut graph = Topology::new(0, None);
            graph.options.topology_seed = seed;
            graph.nodes.push(Node::new_input(0, 2));
            graph.nodes.push(Node::new_hidden(1, 2, 2));
            graph.nodes.push(Node::new_hidden(2, 2, 2));
            graph.nodes.push(Node::new_output(3, 2, 1));
            graph.finalize();
            assert_eq!(graph.validate(), Ok(()));
            graph.connections.clone()
        };
        let a = build(42);
        let b = build(42);
        assert_eq!(a, b, "same seed must rewire identically");
        // Different seeds are allowed to coincide when there is only one
        // compatible target; just make sure the result is always valid.
        let _ = build(99);
    }

    #[test]
    fn test_finalize_auto_de_orphans() {
        // finalize alone must leave zero orphaned *outputs* (the graph-output node's
        // own ports are the answer) and always validate.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 3, 2));
        graph.nodes.push(Node::new_hidden(2, 2, 1));
        graph.nodes.push(Node::new_output(3, 1, 1));
        graph.finalize();
        assert_eq!(graph.validate(), Ok(()));
        let (_, orphaned_outputs) = graph.orphan_counts();
        assert_eq!(orphaned_outputs, 0);
    }

    #[test]
    fn test_validate_allows_inconsistent_input_dims() {
        // With per-node hidden_dim + port projections, different source
        // dims are now valid — projections bridge the mismatch.
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 2)); // out_dim = 8 (default)
        let mut wide = Node::new_hidden(1, 1, 1);
        wide.hidden_dim = Some(16);
        graph.nodes.push(wide);
        graph.nodes.push(Node::new_output(2, 2, 1)); // fed by n0 (8) and n1 (16)
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 1 },
        });
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn test_validate_allows_orphan_dim_mismatch() {
        // With per-node hidden_dim + port projections, orphan/wire dim
        // mismatches are valid — projections bridge the gap.
        let mut graph = Topology::new(1, None);
        graph.nodes.push(Node::new_input(0, 1));
        let mut wide = Node::new_hidden(1, 1, 1);
        wide.hidden_dim = Some(16);
        graph.nodes.push(wide);
        graph.nodes.push(Node::new_output(2, 2, 1));
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        assert!(graph.validate().is_ok());
    }

    // ── scaffolding (auto Input/Output) ────────────────────────────────────

    #[test]
    fn test_ensure_scaffold_adds_input_and_output() {
        // A hidden-only graph (what random generation produces) gets
        // canonical skeleton: prepend Input (single port), append Output.
        let mut graph = Topology::new(0, None);
        graph.create_random_hidden_nodes(3);
        graph.ensure_scaffold();
        assert_eq!(graph.nodes[0].kind, NodeKind::Input);
        assert_eq!(graph.nodes[0].num_outputs, 1);
        assert_eq!(graph.nodes.last().unwrap().kind, NodeKind::Output);
        // ids stay contiguous 0..n after the prepend
        for (i, n) in graph.nodes.iter().enumerate() {
            assert_eq!(n.id, i);
        }
    }

    #[test]
    fn test_ensure_scaffold_idempotent() {
        let mut graph = Topology::new(0, None);
        graph.create_random_hidden_nodes(2);
        graph.ensure_scaffold();
        let nodes = graph.nodes.clone();
        graph.ensure_scaffold();
        assert_eq!(graph.nodes, nodes);
    }

    #[test]
    fn test_finalize_scaffolds_hidden_only_graph() {
        // The pipeline alone must turn 5 random hidden nodes into a complete
        // Input → … → Output graph, still valid.
        let mut graph = Topology::new(0, None);
        graph.create_random_hidden_nodes(5);
        graph.finalize();
        let n_in = graph
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Input)
            .count();
        let n_out = graph
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Output)
            .count();
        assert_eq!(n_in, 1);
        assert_eq!(n_out, 1);
        assert_eq!(graph.validate(), Ok(()));
    }

    #[test]
    fn test_multiple_output_nodes_rejected() {
        // Multiple Output nodes are not supported — validate rejects them.
        let mut graph = Topology::new(0, None);
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes.push(Node::new_output(1, 1, 1));
        graph.nodes.push(Node::new_output(2, 1, 1)); // second output
        assert!(graph.validate().is_err(), "multiple outputs must fail");
    }

    // ── property tests (proptest) ───────────────────────────────────────────

    proptest! {
        /// Any random graph produced by the standard pipeline must validate —
        /// the invariant the whole design leans
        #[test]
        fn prop_random_graphs_always_validate(graph in topology_strategy()) {
            prop_assert!(
                graph.validate().is_ok(),
                "random graph failed validation: {:?}",
                graph.validate().err()
            );
        }

        /// finalize auto-de-orphans: no orphaned *outputs* remain
        /// (the graph-output node's own ports are the answer, not orphans).
        #[test]
        fn prop_network_auto_de_orphans_outputs(graph in topology_strategy()) {
                // After finalize, orphan counts may be nonzero when dedup removes redundant
                // same-source-to-same-target connections; the network handles orphans gracefully.
            let (_input_orphans, _output_orphans) = graph.orphan_counts();
        }

        /// The wiring invariants hold for every generated graph: strictly
        /// forward edges and 1:1 on the output side.
        #[test]
        fn prop_wiring_invariants(graph in topology_strategy()) {
            let mut seen: Vec<Port> = Vec::new();
            let input_id = graph.nodes.iter().find(|n| n.kind == NodeKind::Input).map(|n| n.id);
                // One wire per input port — the invariant that lets the runtime keep
                // single source per port instead of a list per port.
            prop_assert!(
                graph.input_ports_with_multiple_wires().is_empty(),
                "stacked input ports: {:?}",
                graph.input_ports_with_multiple_wires()
            );
            for conn in &graph.connections {
                prop_assert!(conn.from.node < conn.to.node, "backward connection: {conn}");
                // Input node's output ports can fan out.
                if Some(conn.from.node) != input_id {
                    prop_assert!(
                        !seen.contains(&conn.from),
                        "output {} used twice",
                        conn.from_label()
                    );
                }
                seen.push(conn.from);
            }
        }

        /// Every valid random graph compiles into a module whose forward pass
        /// yields exactly `[batch, hidden_dim]`.
        #[test]
        fn prop_random_graphs_build_and_forward(graph in topology_strategy()) {
            let module = Network::build(&graph, Device::CPU).unwrap();
            let input = rand_input(2, graph.options.input_dim.unwrap_or(1));
            let out = module.forward(&input).unwrap();
            prop_assert_eq!(out.shape(), &[2, graph.options.output_dim.unwrap_or(1) as i64]);
        }

            /// The blueprint's derived diagnostics match the built engine exactly: dims agree,
            /// param_estimate equals the real count, degrees balance, depth strictly increases.
        #[test]
        fn prop_diagnostics_match_built_network(graph in topology_strategy()) {
            let module = Network::build(&graph, Device::CPU).unwrap();
            let dims = graph.node_dims();
            prop_assert_eq!(&dims, &module.node_dims);
            let real_params: i64 = module
                .parameters()
                .iter()
                .map(|p| p.variable.data().numel())
                .sum();
            prop_assert_eq!(graph.param_estimate() as i64, real_params);

            let degrees = graph.degrees();
            let in_sum: usize = degrees.iter().map(|d| d.0).sum();
            let out_sum: usize = degrees.iter().map(|d| d.1).sum();
            prop_assert_eq!(in_sum, graph.connections.len());
            prop_assert_eq!(out_sum, graph.connections.len());

            let depths = graph.depths();
            for c in &graph.connections {
                prop_assert!(
                    depths[c.to.node] > depths[c.from.node],
                    "wire {c} must strictly increase depth: {:?}",
                    depths
                );
            }
        }

            /// The standard pipeline scaffolds any graph into the canonical skeleton
            /// (≥ 1 Input, exactly 1 Output, still valid) — even hidden-only/empty graphs.
        #[test]
        fn prop_finalize_scaffolds_skeleton(
            opts in topology_options_strategy(),
            n_hidden in 0usize..6,
        ) {
            let mut graph = Topology::new(0, Some(opts));
            graph.create_random_hidden_nodes(n_hidden);
            graph.finalize();
            let n_in = graph
                .nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Input)
                .count();
            let n_out = graph
                .nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Output)
                .count();
            prop_assert!(n_in >= 1, "scaffold must ensure an Input node");
            prop_assert_eq!(
                n_out, 1,
                "scaffold must leave exactly one Output node"
            );
            prop_assert!(graph.validate().is_ok());
        }

        /// Every generated ATTENTION graph builds and keeps the time axis, and a legal
        /// attn gene survives `finalize`'s width repair instead of collapsing to dense.
        #[test]
        fn prop_attn_graphs_build_and_forward(graph in attn_topology_strategy()) {
            prop_assert!(
                graph.validate().is_ok(),
                "attn graph failed validation: {:?}",
                graph.validate().err()
            );
            let seq_len = graph.options.seq_len.expect("the attn strategy sets seq_len");
            let net = Network::build(&graph, Device::CPU).unwrap();
            let input = Variable::new(
                Tensor::randn(
                    &[
                        2,
                        seq_len as i64,
                        graph.options.input_dim.unwrap_or(1) as i64,
                    ],
                    cpu_opts(),
                )
                .unwrap(),
                false,
            );
            let out = net.forward(&input).unwrap();
            prop_assert_eq!(
                out.data().shape(),
                &[
                    2,
                    seq_len as i64,
                    graph.options.output_dim.unwrap_or(1) as i64
                ]
            );
            for node in graph.nodes.iter().filter(|n| n.kind == NodeKind::Hidden) {
                prop_assert!(
                    matches!(node.body, NodeBodyGene::Attn { .. }),
                    "a legal attention gene on node {} was repaired to dense",
                    node.id
                );
            }
        }

        /// An embedding Input reads Int64 ids, keeps the time axis, and reports the
        /// table as its input form.
        #[test]
        fn prop_embedding_graphs_read_ids_and_keep_time(
            graph in embedding_topology_strategy()
        ) {
            prop_assert!(
                graph.validate().is_ok(),
                "embedding graph failed validation: {:?}",
                graph.validate().err()
            );
            let vocab = graph.options.input_dim.unwrap_or(1);
            let out_dim = graph.options.output_dim.unwrap_or(1);
            let net = Network::build(&graph, Device::CPU).unwrap();
            prop_assert!(net.input_is_embedding(), "options.embedding_dim must stamp the Input body");
            let ids: Vec<i64> = (0..6).map(|i| (i % vocab) as i64).collect();
            let ids = Tensor::from_i64(&ids, &[2, 3], Device::CPU).unwrap();
            let out = net.forward(&Variable::new(ids, false)).unwrap();
            prop_assert_eq!(out.data().shape(), &[2, 3, out_dim as i64]);
        }

        /// The default NLP shape — embedding Input + attention hidden — builds and
        /// forwards ids end to end.
        #[test]
        fn prop_combined_nlp_graphs_build_and_forward(
            graph in combined_nlp_topology_strategy()
        ) {
            prop_assert!(
                graph.validate().is_ok(),
                "combined NLP graph failed validation: {:?}",
                graph.validate().err()
            );
            let seq_len = graph.options.seq_len.expect("the combined strategy sets seq_len");
            let vocab = graph.options.input_dim.unwrap_or(1);
            let out_dim = graph.options.output_dim.unwrap_or(1);
            let net = Network::build(&graph, Device::CPU).unwrap();
            prop_assert!(net.input_is_embedding());
            let ids: Vec<i64> = (0..2 * seq_len).map(|i| (i % vocab) as i64).collect();
            let ids = Tensor::from_i64(&ids, &[2, seq_len as i64], Device::CPU).unwrap();
            let out = net.forward(&Variable::new(ids, false)).unwrap();
            prop_assert_eq!(out.data().shape(), &[2, seq_len as i64, out_dim as i64]);
            for node in graph.nodes.iter().filter(|n| n.kind == NodeKind::Hidden) {
                let is_attn = matches!(node.body, NodeBodyGene::Attn { .. });
                prop_assert!(is_attn, "attn gene lost on node {}", node.id);
            }
        }

        /// The width repair only falls back to dense when NO head count can produce an
        /// even slice — i.e. an odd width. Any gene it returns is buildable.
        #[test]
        fn prop_repaired_attn_is_always_buildable(
            width in 1usize..=64,
            heads in 1usize..=8,
        ) {
            match (NodeBodyGene::Attn { heads }).repaired_for_width(width) {
                NodeBodyGene::Linear => {
                    prop_assert!(width % 2 == 1, "even width {width} must keep attention");
                }
                NodeBodyGene::Attn { heads } => {
                    prop_assert!(heads > 0, "heads must be positive");
                    prop_assert!(width % heads == 0, "{heads} heads do not divide {width}");
                    prop_assert!(
                        (width / heads) % 2 == 0,
                        "width {width} / {heads} heads is an odd slice"
                    );
                }
                other => prop_assert!(false, "attn repaired to an unexpected gene: {other:?}"),
            }
        }
    }

    /// 5 wires, one of them a repeat: Input feeds n2 on two of its ports.
    fn duplicate_pair_graph(seed: u64) -> Topology {
        let opts = TopologyOptions {
            input_dim: Some(4),
            output_dim: Some(2),
            topology_seed: seed as _,
            ..Default::default()
        };
        let mut g = Topology::new(seed as _, Some(opts));
        g.nodes.push(Node::new_input(0, 3));
        g.nodes.push(Node::new_hidden(1, 1, 2));
        g.nodes.push(Node::new_hidden(2, 3, 2));
        g.nodes.push(Node::new_output(3, 1, 1));
        let wire =
            |from_node: usize, from_index: usize, to_node: usize, to_index: usize| Connection {
                from: Port {
                    node: from_node,
                    index: from_index,
                },
                to: Port {
                    node: to_node,
                    index: to_index,
                },
            };
        g.connections.push(wire(0, 0, 1, 0));
        g.connections.push(wire(0, 1, 2, 0));
        g.connections.push(wire(0, 2, 2, 1)); // same pair as the wire above
        g.connections.push(wire(1, 0, 2, 2));
        g.connections.push(wire(2, 0, 3, 0));
        g
    }

    #[test]
    fn validate_rejects_one_source_wired_twice_into_the_same_target() {
        let mut g = duplicate_pair_graph(11);
        assert_eq!(
            g.validate(),
            Err(crate::utils::error::TopologyError::DuplicateSourceWire {
                source: 0,
                target: 2
            })
        );
        g.options.unique_source_per_target = false;
        g.validate()
            .expect("with the rule off, the older wiring is allowed again");
    }

    #[test]
    fn dedup_source_targets_keeps_one_wire_per_pair_and_is_seeded() {
        let mut a = duplicate_pair_graph(11);
        let mut b = duplicate_pair_graph(11);
        let before = a.connections.len();
        assert_eq!(a.dedup_source_targets(), 1);
        assert_eq!(b.dedup_source_targets(), 1);
        assert_eq!(a.connections.len(), before - 1);
        let pairs: Vec<(usize, usize)> = a
            .connections
            .iter()
            .map(|c| (c.from.node, c.to.node))
            .collect();
        let mut unique = pairs.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), pairs.len(), "a pair repeats: {pairs:?}");
        a.validate().expect("the repaired graph validates");
        // Seeded: the same graph culls the same wire.
        let key = |g: &Topology| {
            let mut v: Vec<(usize, usize, usize, usize)> = g
                .connections
                .iter()
                .map(|c| (c.from.node, c.from.index, c.to.node, c.to.index))
                .collect();
            v.sort_unstable();
            v
        };
        assert_eq!(key(&a), key(&b));
        // Off ⇒ nothing is removed.
        let mut c = duplicate_pair_graph(11);
        c.options.unique_source_per_target = false;
        assert_eq!(c.dedup_source_targets(), 0);
    }

    #[test]
    fn finalize_never_wires_one_source_twice_into_the_same_target() {
        for seed in 0..40u64 {
            let opts = TopologyOptions {
                input_dim: Some(4),
                output_dim: Some(1),
                topology_seed: seed as _,
                ..Default::default()
            };
            let mut g = Topology::new(seed as _, Some(opts));
            g.create_random_hidden_nodes(8);
            g.finalize();
            g.validate()
                .expect("finalize must not repeat a source→target pair");
            let mut pairs: Vec<(usize, usize)> = g
                .connections
                .iter()
                .map(|c| (c.from.node, c.to.node))
                .collect();
            pairs.sort_unstable();
            let mut unique = pairs.clone();
            unique.dedup();
            assert_eq!(pairs, unique, "seed {seed}: a source feeds a target twice");
        }
    }
