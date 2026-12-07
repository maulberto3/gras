//! File I/O for the run's on-disk state: `engine.json`, per-net snapshots, the frontier
//! manifest (`ckpt.json`) and the resume truncation helper.
//!
//! eli5: `persistence` owns the SHAPES (what a header or a net snapshot contains); this
//! owns the ACT of writing them, plus the crash-safe temp-file dance every writer shares.

use std::path::Path;

use flodl::tensor::Result;
use serde::{Deserialize, Serialize};

use super::persistence::{NetState, RunHeader, default_true};
use crate::utils::error::EngineError;

// ── File I/O ───────────────────────────────────────────────────────────────

/// Write the run header to `engine.json` in `dir`.
pub fn write_engine_json(dir: &Path, header: &RunHeader) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|source| EngineError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    let path = dir.join("engine.json");
    let json = header.to_json()?;
    // Atomic: `engine.json` is what a resume reads first, so a kill mid-write
    // must leave the previous header, never half of the new one.
    write_atomic(&path, json.as_bytes(), true)
}

// ── Frontier manifest (`ckpt.json`) ────────────────────────────────────────

/// Schema of [`FrontierManifest`].
pub const FRONTIER_MANIFEST_SCHEMA: u32 = 2;

/// Keep the parts of each span at or before `target` (a span that crosses
/// cut short; one that starts after it is dropped).
pub(crate) fn clamp_spans(spans: &[(usize, usize)], target: usize) -> Vec<(usize, usize)> {
    spans
        .iter()
        .filter(|(s, _)| *s <= target)
        .map(|(s, e)| (*s, (*e).min(target)))
        .collect()
}

/// One net's entry in the frontier manifest: its identity and the clock it had last MEASURED
/// tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontierNet {
    /// Full topology hash — the file name in `nets/`.
    pub hash: String,
    /// Clock this net was replayed to at the tick (`last_metrics.step`).
    pub step: usize,
}

/// The frontier as a POINT-IN-TIME SET: which nets were live when the durability tick ran, and how
/// far each had measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrontierManifest {
    /// [`FRONTIER_MANIFEST_SCHEMA`].
    pub schema: u32,
    /// The clock the NEXT step will run (completed clocks + 1) — the number
    /// `CoreEngine::step_clock` must answer after a resume, independent of any net's own lag
    pub next_clock: usize,
    /// The run's seed at the tick; a resume refuses a mismatch.
    pub run_seed: u64,
    /// The live set, sorted by hash so the file's bytes are deterministic.
    pub nets: Vec<FrontierNet>,
    /// Whether this tick exported every live net's weights (`nets/<hash>.safetensors`). `false`
    /// at a stop run with `save_weights_at_stop` off: the net JSONs are current while the
    /// weights on disk are older, so a resume must refuse instead of loading a stale state.
    /// Legacy files read `true` (the stop always exported before the knob).
    #[serde(default = "default_true")]
    pub weights: bool,
}

/// The temporary sibling a [`write_atomic`] rename goes through.
fn tmp_sibling(path: &Path) -> std::path::PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Write `bytes` to `path` via a temporary sibling + rename, so a process killed mid-write leaves
/// the OLD file intact instead of a truncated one.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8], sync: bool) -> Result<()> {
    use std::io::Write;
    let tmp = tmp_sibling(path);
    let io = |e: std::io::Error, p: &Path| EngineError::Io {
        path: p.display().to_string(),
        source: e,
    };
    {
        let mut file = std::fs::File::create(&tmp).map_err(|e| io(e, &tmp))?;
        file.write_all(bytes).map_err(|e| io(e, &tmp))?;
        if sync {
            file.sync_all().map_err(|e| io(e, &tmp))?;
        }
    }
    std::fs::rename(&tmp, path).map_err(|e| io(e, path))?;
    Ok(())
}

/// Write the frontier manifest for this tick (`<run_dir>/ckpt.json`).
pub fn write_frontier_manifest(dir: &Path, manifest: &FrontierManifest) -> Result<()> {
    let json = serde_json::to_string_pretty(manifest)
        .map_err(|e| EngineError::Json(format!("ckpt.json serialize: {e}")))?;
    write_atomic(&dir.join("ckpt.json"), json.as_bytes(), true)
}

/// Read `<run_dir>/ckpt.json`.
pub fn load_frontier_manifest(dir: &Path) -> Result<Option<FrontierManifest>> {
    let path = dir.join("ckpt.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(EngineError::Io {
                path: path.display().to_string(),
                source,
            }
            .into());
        }
    };
    let manifest: FrontierManifest = serde_json::from_str(&raw)
        .map_err(|e| EngineError::Json(format!("ckpt.json parse: {e}")))?;
    if manifest.schema != FRONTIER_MANIFEST_SCHEMA {
        let why = if manifest.schema == 1 {
            "schema 1 recorded net STATES only, so resuming it would need the retired \
             replay path — finish that run with the build that started it"
        } else {
            "re-run the experiment, or resume it with the build that wrote it"
        };
        return Err(EngineError::InvalidOptions(format!(
            "ckpt.json reports schema {} but this build resumes schema {} only — {why}",
            manifest.schema, FRONTIER_MANIFEST_SCHEMA
        ))
        .into());
    }
    if manifest.nets.is_empty() {
        return Err(EngineError::InvalidOptions(
            "ckpt.json lists no nets — the frontier snapshot is empty, so there is nothing \
             to resume; the run dir is corrupt"
                .to_string(),
        )
        .into());
    }
    Ok(Some(manifest))
}

/// Drop the rows of `<run_dir>/<file>` that belong to clock `next_clock` or later, returning how
/// many went.
pub fn truncate_csv_to_clock(dir: &Path, file: &str, next_clock: usize) -> Result<usize> {
    let path = dir.join(file);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Ok(0);
    };
    let mut kept = String::with_capacity(raw.len());
    let mut dropped = 0usize;
    for (i, line) in raw.lines().enumerate() {
        if i == 0 {
            kept.push_str(line);
            kept.push('\n');
            continue;
        }
        let step = line
            .split(',')
            .next()
            .and_then(|s| s.trim().parse::<usize>().ok());
        match step {
            Some(s) if s >= next_clock => dropped += 1,
            _ => {
                kept.push_str(line);
                kept.push('\n');
            }
        }
    }
    if dropped > 0 {
        write_atomic(&path, kept.as_bytes(), false)?;
    }
    Ok(dropped)
}

/// Load the run header from `engine.json` in `dir`.
pub fn load_engine_json(dir: &Path) -> Result<RunHeader> {
    let path = dir.join("engine.json");
    let raw = std::fs::read_to_string(&path).map_err(|source| EngineError::Io {
        path: path.display().to_string(),
        source,
    })?;
    RunHeader::from_json(&raw)
}

/// Ensure the `nets/` directory exists under `dir`.
pub fn ensure_nets_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir.join("nets")).map_err(|source| EngineError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    Ok(())
}

/// Write (overwrite) one net's state to `nets/<hash>.json`.
pub fn write_net_state(dir: &Path, state: &NetState) -> Result<()> {
    ensure_nets_dir(dir)?;
    let path = dir.join("nets").join(format!("{}.json", state.hash));
    let json = state.to_json()?;
    write_atomic(&path, json.as_bytes(), false)
}

/// Load one net's state from `nets/<hash>.json`.
pub fn load_net_state(dir: &Path, hash: &str) -> Result<NetState> {
    let path = dir.join("nets").join(format!("{}.json", hash));
    let raw = std::fs::read_to_string(&path).map_err(|source| EngineError::Io {
        path: path.display().to_string(),
        source,
    })?;
    NetState::from_json(&raw)
}

/// Remove one net's state file. Returns whether a file was removed.
pub fn remove_net_state(dir: &Path, hash: &str) -> Result<bool> {
    let path = dir.join("nets").join(format!("{}.json", hash));
    if path.exists() {
        std::fs::remove_file(&path).map_err(|source| EngineError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// The run-level context stamped into every net's `meta` block. Built once at engine
/// construction; cheap to pass around.
#[derive(Clone, Debug, Default)]
pub struct RunMetaCtx {
    /// Input feature dimension.
    pub input_dim: usize,
    /// Output dimension.
    pub output_dim: usize,
    /// Shared-stream batch size; `None` in modes with no shared stream (RL),
    /// where the trainer owns the per-step volume.
    pub batch_size: Option<usize>,
    /// Dropout probability the run used.
    pub dropout_prob: f32,
    /// Ranking fitness label.
    pub fitness_label: String,
    /// Ranking direction, as a string.
    pub direction: String,
    /// Population size.
    pub pop_size: usize,
    /// Run seed.
    pub run_seed: u64,
}
