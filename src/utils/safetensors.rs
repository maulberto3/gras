//! Safetensors export — write a built [`Network`]'s parameters
//! `.safetensors` file (Hugging Face's simple tensor serialization format).
//!
//! The format is deliberately tiny: an 8-byte little-endian header length,
//! a JSON header mapping tensor names to `{dtype, shape, data_offsets}`,
//! then the raw byte blobs. PyTorch loads it natively:
//!
//! ```python
//! from safetensors.torch import load_file
//! tensors = load_file("champion-0b9891b7.safetensors")
//! ```
//!
//! Naming convention — node bodies plus bridge tensors, all required:
//!
//! - one body per graph node, named by its kind:
//!   - Linear: `node<N>.weight` `[out, hidden]` and `node<N>.bias` `[out]` (when present);
//!   - Attention: `node<N>.attn.q_proj.*`, `k_proj`, `v_proj`, `out_proj`, plus
//!     `node<N>.attn.proj.*` for the `in -> d` adapter when the wires are another width;
//!   - Embedding: `node<N>.embedding.weight` `[vocab, dim]`;
//! - one Linear per **cross-dim bridge** (a wire whose source and target dims
//!   differ) ⇒ `proj<N>_<port>_<src>.weight` `[in_dim, src_dim]` (+ `.bias`),
//!   indexed by target node, target port, and the source's index on that port.
//!
//! A Python-side mirror builds the matching module per body, applies the
//! `proj*` layers to the wires that need them, and `load_state_dict`-style
//! copies by the same names — no gras code needed at inference. Writing only
//! the linear family produces a net that looks right and behaves like a
//! stranger: the bridges stay at their random init, and on a net with mixed
//! dims those bridges sit on the critical path. Non-linear bodies used to be
//! rejected here entirely; that made their champions impossible to export.
//!
//! Round-trip: [`export_safetensors`] writes it, [`load_safetensors`] reads
//! it back into an already-built [`Network`] (shapes must match —
//! blueprint is still the source of topology truth). This is what lets
//! guardrail re-check the CHAMPION's trained weights, not a newborn's.

use std::path::{Path, PathBuf};

use flodl::nn::Parameter;
use flodl::tensor::{DType, Result, Tensor, TensorError};

use crate::graph::network::Network;

/// One tensor to serialize: name, dtype, shape, raw little-endian bytes.
struct TensorBlob {
    name: String,
    dtype: &'static str,
    shape: Vec<i64>,
    data: Vec<u8>,
}

/// Collect a network's parameters in safetensors naming convention. **Every**
/// trained tensor must be here — missing port bridges silently cripple a net.
fn collect_tensors(net: &Network) -> Result<Vec<TensorBlob>> {
    let mut blobs = Vec::new();
    for (idx, body) in net.layers.iter().enumerate() {
        // eli5: every body names its own tensors relative to the node. A new body
        // therefore cannot be forgotten here — it has to answer this call.
        for (suffix, parameter) in body.named_parameters() {
            push_parameter(&mut blobs, &format!("node{idx}.{suffix}"), &parameter)?;
        }
    }
    // `proj<N>_<port>_0`: one bridge per input port, so the trailing source index
    for (node, ports) in net.port_projections.iter().enumerate() {
        for (port, proj) in ports.iter().enumerate() {
            if let Some(linear) = proj {
                push_linear(&mut blobs, &format!("proj{node}_{port}_0"), linear)?;
            }
        }
    }
    Ok(blobs)
}

/// Append one parameter under its fully qualified name.
fn push_parameter(blobs: &mut Vec<TensorBlob>, name: &str, parameter: &Parameter) -> Result<()> {
    let data = parameter.variable.data();
    blobs.push(TensorBlob {
        name: name.to_string(),
        dtype: dtype_tag(data.dtype()),
        shape: data.shape(),
        data: data.to_blob()?,
    });
    Ok(())
}

/// Append one Linear's weight (+ optional bias) under `prefix`.
fn push_linear(blobs: &mut Vec<TensorBlob>, prefix: &str, layer: &flodl::nn::Linear) -> Result<()> {
    push_parameter(blobs, &format!("{prefix}.weight"), &layer.weight)?;
    if let Some(bias) = &layer.bias {
        push_parameter(blobs, &format!("{prefix}.bias"), bias)?;
    }
    Ok(())
}

/// Short safetensors dtype tag (`"F32"`, `"BF16"`, …). These are the spellings the
/// safetensors format itself uses, so a bf16 checkpoint stays readable by other
/// tools that follow the spec.
fn dtype_tag(dt: DType) -> &'static str {
    match dt {
        DType::Float16 => "F16",
        DType::BFloat16 => "BF16",
        DType::Float32 => "F32",
        DType::Float64 => "F64",
        other => unreachable!("unexpected parameter dtype {other:?}"),
    }
}

/// The inverse of [`dtype_tag`]: the dtype a recorded tag denotes. An unknown tag
/// is an error, not a silent f32 — a checkpoint whose width we cannot name must
/// not be guessed at.
fn tag_dtype(tag: &str) -> Result<DType> {
    match tag {
        "F16" => Ok(DType::Float16),
        "BF16" => Ok(DType::BFloat16),
        "F32" => Ok(DType::Float32),
        "F64" => Ok(DType::Float64),
        other => Err(TensorError::new(&format!(
            "safetensors: unknown dtype tag {other:?}"
        ))),
    }
}

/// Serialize collected blobs into the safetensors byte format.
/// Layout: `[u64 LE header_len][header JSON][padded data blobs]`.
fn serialize(blobs: &[TensorBlob]) -> Result<Vec<u8>> {
    // Data section starts right after the header; offsets are absolute
    // from the start of the data section (the safetensors convention).
    let mut offset = 0usize;
    let mut entries = Vec::with_capacity(blobs.len());
    let mut data = Vec::new();
    for b in blobs {
        let end = offset + b.data.len();
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{},{}]}}",
            b.name, b.dtype, b.shape, offset, end
        ));
        data.extend_from_slice(&b.data);
        offset = end;
    }
    let header = format!("{{{}}}", entries.join(","));
    // Header length must be a multiple of 8 per spec — pad with spaces.
    let len = header.len();
    let padded = len.div_ceil(8) * 8;
    let mut header_bytes = header.into_bytes();
    header_bytes.resize(padded, b' ');

    let mut out = Vec::with_capacity(8 + padded + data.len());
    out.extend_from_slice(&(padded as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    Ok(out)
}

/// Write a built [`Network`]'s parameters to `path` in safetensors; returns
/// path. Works on CPU/CUDA (blobs copied to host little-endian).
pub fn export_safetensors(net: &Network, path: &Path) -> Result<PathBuf> {
    let blobs = collect_tensors(net)?;
    if blobs.is_empty() {
        return Err(TensorError::new(
            "network has no parameters — nothing to export",
        ));
    }
    let bytes = serialize(&blobs)?;
    std::fs::write(path, bytes)
        .map_err(|e| TensorError::new(&format!("failed to write {}: {e}", path.display())))?;
    Ok(path.to_path_buf())
}

/// Read a safetensors file into `net`'s parameters **in place**. Completeness
/// is enforced: a partial file is rejected, never left at random init.
pub fn load_safetensors(net: &mut Network, path: &Path) -> Result<()> {
    let raw = std::fs::read(path)
        .map_err(|e| TensorError::new(&format!("failed to read {}: {e}", path.display())))?;
    if raw.len() < 8 {
        return Err(TensorError::new("safetensors file too short"));
    }
    let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&raw[8..8 + hdr_len])
            .map_err(|e| TensorError::new(&format!("bad safetensors header: {e}")))?;
    let data_start = 8 + hdr_len;

    let mut copied = 0usize;
    for (idx, body) in net.layers.iter_mut().enumerate() {
        for (suffix, mut parameter) in body.named_parameters() {
            copied += load_parameter(
                &header,
                &raw[data_start..],
                &format!("node{idx}.{suffix}"),
                &mut parameter,
            )?;
        }
    }
    for (node, ports) in net.port_projections.iter_mut().enumerate() {
        for (port, proj) in ports.iter_mut().enumerate() {
            if let Some(linear) = proj {
                copied += load_linear(
                    &header,
                    &raw[data_start..],
                    &format!("proj{node}_{port}_0"),
                    linear,
                )?;
            }
        }
    }
    // Same count as `Network::parameters()`; checked AFTER loading
    // partial file cannot pass.
    use flodl::nn::Module;
    let expected = net.parameters().len();
    if copied != expected {
        return Err(TensorError::new(&format!(
            "incomplete safetensors: {} copied {copied} tensor(s) but the network has {expected} — \
             refusing a partial load (missing weights would silently stay at their fresh init)",
            path.display()
        )));
    }
    Ok(())
}

/// Copy one fully named parameter from the header. Returns `1` so the caller can
/// verify coverage against [`Network::parameters`](flodl::nn::Module::parameters).
fn load_parameter(
    header: &serde_json::Map<String, serde_json::Value>,
    data: &[u8],
    name: &str,
    parameter: &mut Parameter,
) -> Result<usize> {
    let entry = header
        .get(name)
        .ok_or_else(|| TensorError::new(&format!("safetensors missing {name}")))?;
    copy_entry(entry, data, &mut parameter.variable)?;
    Ok(1)
}

/// Copy one Linear's weight (+ bias when the layer has one) from the header.
/// Returns the number of tensors copied so the caller can verify coverage.
fn load_linear(
    header: &serde_json::Map<String, serde_json::Value>,
    data: &[u8],
    prefix: &str,
    layer: &mut flodl::nn::Linear,
) -> Result<usize> {
    let mut copied = 0usize;
    let w = header
        .get(&format!("{prefix}.weight"))
        .ok_or_else(|| TensorError::new(&format!("safetensors missing {prefix}.weight")))?;
    copy_entry(w, data, &mut layer.weight.variable)?;
    copied += 1;
    if let Some(bias) = &mut layer.bias {
        let b = header
            .get(&format!("{prefix}.bias"))
            .ok_or_else(|| TensorError::new(&format!("safetensors missing {prefix}.bias")))?;
        copy_entry(b, data, &mut bias.variable)?;
        copied += 1;
    }
    Ok(copied)
}

/// Copy one header entry's blob into a parameter variable, checking shape.
/// tensor is built on CPU then moved to the parameter's device (CUDA-safe).
fn copy_entry(
    entry: &serde_json::Value,
    data: &[u8],
    variable: &mut flodl::Variable,
) -> Result<()> {
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .ok_or_else(|| TensorError::new("bad tensor entry"))?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    let [a, b] = [
        entry["data_offsets"][0].as_u64().unwrap_or(0) as usize,
        entry["data_offsets"][1].as_u64().unwrap_or(0) as usize,
    ];
    let blob = data
        .get(a..b)
        .ok_or_else(|| TensorError::new("tensor offsets out of bounds"))?;
    let shape_i64: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    // The FILE states its width; build at that width, then adopt the parameter's.
    // The cast is what lets a bf16 run inherit f32 champions (and replay an older
    // checkpoint) instead of refusing them.
    let file_dtype = tag_dtype(entry["dtype"].as_str().unwrap_or("F32"))?;
    let t = Tensor::from_blob(blob, &shape_i64, file_dtype, flodl::tensor::Device::CPU)?;
    let cur = variable.data();
    let t = if t.dtype() != cur.dtype() {
        t.to_dtype(cur.dtype())?
    } else {
        t
    };
    if cur.shape() != t.shape() {
        return Err(TensorError::new(&format!(
            "shape mismatch: file {:?} vs network {:?}",
            t.shape(),
            cur.shape()
        )));
    }
    // Place the host tensor on the parameter's device (no-op on CPU,
    // crucial step on CUDA — see the doc comment).
    let t = t.to_device(cur.device())?;
    variable.set_data(t);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::network::Network;
    use crate::graph::node::Node;
    use crate::graph::topology::Topology;

    /// A small hand-built graph: input(2) → hidden(4→4) → output(4→1).
    fn small_topo() -> Topology {
        let mut graph = Topology::new(42, None);
        graph.nodes.push(Node::new_input(0, 2));
        graph.nodes.push(Node::new_hidden(1, 1, 1));
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.refresh_labels();
        graph.finalize();
        graph
    }

    #[test]
    fn safetensors_roundtrip_header_and_blobs() {
        let graph = small_topo();
        let net = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "gras_st_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.safetensors");
        export_safetensors(&net, &path).unwrap();

        let raw = std::fs::read(&path).unwrap();
        // 1. Header length prefix: u64 LE, multiple of 8, fits in file.
        let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        assert_eq!(hdr_len % 8, 0, "header must be 8-aligned");
        assert!(8 + hdr_len < raw.len());

        // 2. Header JSON parses; every entry has F32 dtype + valid offsets.
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&raw[8..8 + hdr_len]).unwrap();
        assert_eq!(header.len(), 2 * net.layers.len(), "weight+bias per layer");
        for (name, entry) in &header {
            assert!(name.starts_with("node"), "unexpected tensor name {name}");
            assert_eq!(entry["dtype"].as_str().unwrap(), "F32");
            let [a, b] = [
                entry["data_offsets"][0].as_u64().unwrap() as usize,
                entry["data_offsets"][1].as_u64().unwrap() as usize,
            ];
            assert!(b > a);
            assert!(8 + hdr_len + b <= raw.len(), "blob out of bounds");
            // shape numel * 4 == blob length
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(shape.iter().product::<usize>() * 4, b - a);
        }

        // 3. Named tensors exist and shapes are sane.
        assert!(header.contains_key("node0.weight"));
        assert!(header.contains_key("node1.weight"));

        // 4. ROUND-TRIP: load the file back into a rebuilt network
        //    verify parameters are byte-identical to the exported ones.
        let mut net2 = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        load_safetensors(&mut net2, &path).unwrap();
        for (b1, b2) in net.layers.iter().zip(net2.layers.iter()) {
            let (l1, l2) = (b1.as_linear().unwrap(), b2.as_linear().unwrap());
            assert_eq!(
                l1.weight.variable.data().to_blob().unwrap(),
                l2.weight.variable.data().to_blob().unwrap()
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A graph with MISMATCHED node dims, so `bridge_diff_dims` creates real
    /// port projections (the shape the old exporter half-saved).
    fn bridged_topo() -> Topology {
        use crate::graph::topology::{Connection, Port};
        let mut graph = Topology::new(7, None);
        let mut input_node = Node::new_input(0, 4);
        input_node.hidden_dim = Some(128); // 4 → 128
        graph.nodes.push(input_node);
        let mut h1 = Node::new_hidden(1, 1, 1);
        h1.hidden_dim = Some(32); // 128 → 32 (a cross-dim bridge)
        graph.nodes.push(h1);
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        graph.refresh_labels();
        graph.finalize();
        graph
    }

    /// Input embedding → attention hidden (with a width adapter) → output.
    fn mixed_body_topo() -> Topology {
        use crate::graph::node::NodeBodyGene;
        use crate::graph::topology::{Connection, Port, TopologyOptions};

        let opts = TopologyOptions {
            attn_ffn: false,
            input_dim: Some(8),
            output_dim: Some(4),
            seq_len: Some(4),
            embedding_dim: Some(8),
            ..Default::default()
        };
        let mut graph = Topology::new(11, Some(opts));
        graph.nodes.push(Node::new_input(0, 1));
        graph.nodes[0].body = NodeBodyGene::Embedding { dim: 8 };
        let mut hidden = Node::new_hidden(1, 1, 1);
        hidden.hidden_dim = Some(4);
        hidden.body = NodeBodyGene::Attn { heads: 1 };
        graph.nodes.push(hidden);
        graph.nodes.push(Node::new_output(2, 1, 1));
        graph.connections.push(Connection {
            from: Port { node: 0, index: 0 },
            to: Port { node: 1, index: 0 },
        });
        graph.connections.push(Connection {
            from: Port { node: 1, index: 0 },
            to: Port { node: 2, index: 0 },
        });
        graph.refresh_labels();
        graph.finalize();
        graph
    }

    #[test]
    fn safetensors_roundtrip_includes_attention_and_embedding_bodies() {
        use flodl::nn::Module;

        let graph = mixed_body_topo();
        let net = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "gras_st_body_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mixed.safetensors");
        let expected = net.parameters().len();

        export_safetensors(&net, &path).unwrap();
        let raw = std::fs::read(&path).unwrap();
        let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&raw[8..8 + hdr_len]).unwrap();
        assert_eq!(header.len(), expected, "one entry per parameter tensor");
        for name in [
            "node0.embedding.weight",
            "node1.attn.proj.weight",
            "node1.attn.proj.bias",
            "node1.attn.q_proj.weight",
            "node1.attn.out_proj.bias",
        ] {
            assert!(
                header.contains_key(name),
                "missing {name}: {:?}",
                header.keys()
            );
        }

        let mut net2 = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        load_safetensors(&mut net2, &path).unwrap();
        for (a, b) in net.parameters().iter().zip(net2.parameters().iter()) {
            assert_eq!(
                a.variable.data().to_blob().unwrap(),
                b.variable.data().to_blob().unwrap(),
                "parameter mismatch after body round-trip"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn safetensors_roundtrip_includes_port_projections() {
        let graph = bridged_topo();
        let net = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "gras_st_proj_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bridged.safetensors");

        use flodl::nn::Module;
        let expected = net.parameters().len();
        // Export must cover EVERY parameter, bridges included.
        export_safetensors(&net, &path).unwrap();
        let raw = std::fs::read(&path).unwrap();
        let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&raw[8..8 + hdr_len]).unwrap();
        assert_eq!(
            header.len(),
            expected,
            "file must carry one entry per parameter tensor (bridges included)"
        );
        assert!(
            header.keys().any(|k| k.starts_with("proj")),
            "a bridged net's file must contain proj* entries; got {:?}",
            header.keys().collect::<Vec<_>>()
        );

        // Round-trip: every parameter (layers AND projections) is restored
        // byte-identically into a freshly built net.
        let mut net2 = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        load_safetensors(&mut net2, &path).unwrap();
        for (a, b) in net.parameters().iter().zip(net2.parameters().iter()) {
            assert_eq!(
                a.variable.data().to_blob().unwrap(),
                b.variable.data().to_blob().unwrap(),
                "parameter mismatch after round-trip"
            );
        }

        // A PARTIAL file must be rejected loudly, never silently applied —
        // silence is how a guardrail reported 25/500 on a 500 champion.
        let truncated = dir.join("partial.safetensors");
        let only_header_len = 8 + hdr_len;
        std::fs::write(&truncated, &raw[..only_header_len]).unwrap();
        let mut net3 = Network::build(&graph, flodl::tensor::Device::CPU).unwrap();
        assert!(
            load_safetensors(&mut net3, &truncated).is_err(),
            "a partial safetensors must be rejected, not partially loaded"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
