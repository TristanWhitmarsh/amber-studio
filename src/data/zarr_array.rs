//! A Zarr array (v2 or v3) opened through `zarrs`, read chunk by chunk through
//! the shared [`ChunkCache`].
//!
//! We parse the array metadata JSON ourselves (dtype, shape, chunks, fill value)
//! and let zarrs do the decoding. Metadata can come from a consolidated
//! `.zmetadata` file, which avoids one file read per array on slow storage.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use zarrs::array::{Array, ArrayMetadata};
use zarrs::filesystem::FilesystemStore;

use super::blosc_partial::PartialReader;
use super::chunk_cache::{ChunkCache, ChunkData};

/// Chunks at least this large (decoded) are read block by block when they are
/// blosc-compressed Zarr v2 chunks (see `blosc_partial`).
pub const PARTIAL_MIN_CHUNK_BYTES: u64 = 4 << 20;

/// Marker inserted into cache keys of partially decoded blocks.
const BLOCK_MARK: u64 = u64::MAX;
use super::Dtype;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub type Store = Arc<FilesystemStore>;

pub fn open_store(root: &Path) -> Result<Store> {
    Ok(Arc::new(FilesystemStore::new(root).with_context(|| {
        format!("cannot open {}", root.display())
    })?))
}

/// How one array dimension maps to the output box.
#[derive(Clone, Copy, Debug)]
pub enum Sel {
    /// Read a single index of this dimension (e.g. channel, time, optical slice).
    Fixed(u64),
    /// Read `len` indices from `start`, written along output axis `out_axis`
    /// (0 = x, 1 = y, 2 = z).
    Axis {
        out_axis: usize,
        start: u64,
        len: usize,
    },
}

pub struct ZArray {
    id: u64,
    path: String,
    array: Array<FilesystemStore>,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub chunks: Vec<u64>,
    /// The smallest unit that can be read: the inner chunk of a sharded v3
    /// array, otherwise `chunks`.
    pub read_chunks: Vec<u64>,
    pub fill: f64,
    /// `_ARRAY_DIMENSIONS` (v2/xarray) or `dimension_names` (v3), if present.
    pub dim_names: Option<Vec<String>>,
    partial: Option<PartialReader>,
}

impl std::fmt::Debug for ZArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZArray")
            .field("path", &self.path)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .field("chunks", &self.chunks)
            .finish()
    }
}

fn parse_fill(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => match s.as_str() {
            "NaN" => f64::NAN,
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            _ => 0.0,
        },
        _ => 0.0,
    }
}

fn u64_list(v: Option<&Value>) -> Option<Vec<u64>> {
    v?.as_array()?.iter().map(|x| x.as_u64()).collect()
}

impl ZArray {
    /// Open an array at `path` ("/S001", "/l.2/S001", "/0") inside `store`.
    /// `meta` is the array metadata (`.zarray` or `zarr.json` content); when
    /// `None` it is read from disk. `attrs` are the v2 `.zattrs`, used for
    /// `_ARRAY_DIMENSIONS`.
    pub fn open(
        store: &Store,
        root: &Path,
        path: &str,
        meta: Option<Value>,
        attrs: Option<&Value>,
    ) -> Result<ZArray> {
        let rel = path.trim_start_matches('/');
        let meta = match meta {
            Some(m) => m,
            None => {
                let dir = root.join(rel);
                let v3 = dir.join("zarr.json");
                let v2 = dir.join(".zarray");
                let file = if v3.is_file() { v3 } else { v2 };
                let text = std::fs::read_to_string(&file)
                    .with_context(|| format!("cannot read {}", file.display()))?;
                serde_json::from_str(&text)
                    .with_context(|| format!("invalid JSON in {}", file.display()))?
            }
        };

        let zarr_format = meta
            .get("zarr_format")
            .and_then(|v| v.as_u64())
            .unwrap_or(2);
        let (dtype_str, shape, chunks, dim_names) = if zarr_format >= 3 {
            let dt = meta
                .get("data_type")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("{path}: data_type is not a simple type"))?
                .to_string();
            let shape = u64_list(meta.get("shape")).ok_or_else(|| anyhow!("{path}: no shape"))?;
            // Regular chunk grid; with sharding, the decodable unit is the shard
            // (zarrs decodes inner chunks as needed).
            let chunks = u64_list(meta.pointer("/chunk_grid/configuration/chunk_shape"))
                .ok_or_else(|| anyhow!("{path}: only regular chunk grids are supported"))?;
            let names = meta.get("dimension_names").and_then(|v| {
                v.as_array()?
                    .iter()
                    .map(|s| s.as_str().map(str::to_string))
                    .collect::<Option<Vec<_>>>()
            });
            (dt, shape, chunks, names)
        } else {
            let dt = meta
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("{path}: unsupported (structured?) dtype"))?
                .to_string();
            let shape = u64_list(meta.get("shape")).ok_or_else(|| anyhow!("{path}: no shape"))?;
            let chunks =
                u64_list(meta.get("chunks")).ok_or_else(|| anyhow!("{path}: no chunks"))?;
            let names = attrs.and_then(|a| {
                a.get("_ARRAY_DIMENSIONS")?
                    .as_array()?
                    .iter()
                    .map(|s| s.as_str().map(str::to_string))
                    .collect::<Option<Vec<_>>>()
            });
            (dt, shape, chunks, names)
        };
        let dtype = Dtype::parse(&dtype_str)
            .ok_or_else(|| anyhow!("{path}: unsupported dtype {dtype_str}"))?;
        if shape.len() != chunks.len() {
            bail!("{path}: shape and chunks have different lengths");
        }
        let fill = parse_fill(meta.get("fill_value"));

        let partial = partial_reader(&meta, root, rel, dtype, &chunks);

        let metadata: ArrayMetadata = serde_json::from_value(meta.clone())
            .with_context(|| format!("{path}: zarrs cannot parse the array metadata"))?;
        let array = Array::new_with_metadata(store.clone(), path, metadata)
            .map_err(|e| anyhow!("{path}: {e}"))?;

        let read_chunks = meta
            .get("codecs")
            .and_then(|c| c.as_array())
            .and_then(|c| {
                c.iter()
                    .find(|c| c.get("name").and_then(|n| n.as_str()) == Some("sharding_indexed"))
            })
            .and_then(|c| u64_list(c.pointer("/configuration/chunk_shape")))
            .filter(|c| c.len() == chunks.len())
            .unwrap_or_else(|| chunks.clone());
        Ok(ZArray {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            path: path.to_string(),
            array,
            dtype,
            shape,
            chunks,
            read_chunks,
            fill,
            dim_names,
            partial,
        })
    }

    /// True if large chunks are read block by block.
    pub fn uses_partial_reads(&self) -> bool {
        self.partial.is_some()
    }

    fn typed(&self, bytes: Vec<u8>) -> ChunkData {
        macro_rules! conv {
            ($t:ty, $n:expr, $v:ident) => {
                ChunkData::$v(
                    bytes
                        .chunks_exact($n)
                        .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                )
            };
        }
        match self.dtype {
            Dtype::U8 => ChunkData::U8(bytes),
            Dtype::I8 => ChunkData::I8(bytes.into_iter().map(|b| b as i8).collect()),
            Dtype::U16 => conv!(u16, 2, U16),
            Dtype::I16 => conv!(i16, 2, I16),
            Dtype::U32 => conv!(u32, 4, U32),
            Dtype::I32 => conv!(i32, 4, I32),
            Dtype::F32 => conv!(f32, 4, F32),
            Dtype::F64 => conv!(f64, 8, F64),
        }
    }

    /// Copy `out.len()` elements starting at element `start` of chunk `cidx`,
    /// decoding only the blosc blocks involved.
    fn copy_partial(
        &self,
        pr: &PartialReader,
        cache: &ChunkCache,
        cidx: &[u64],
        start: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let Some(index) = pr.index(cidx)? else {
            out.fill(self.fill as f32);
            return Ok(());
        };
        let ts = self.dtype_size();
        let bs_elems = index.blocksize / ts;
        let mut pos = 0usize;
        while pos < out.len() {
            let e = start + pos;
            let j = e / bs_elems;
            let in_block = e - j * bs_elems;
            let n = (bs_elems - in_block).min(out.len() - pos);
            let mut key = cidx.to_vec();
            key.push(BLOCK_MARK);
            key.push(j as u64);
            let block = cache.get_or_decode((self.id, key), || {
                let bytes = super::blosc_partial::read_block(&pr.chunk_path(cidx), &index, j)
                    .with_context(|| format!("{} chunk {:?} block {j}", self.path, cidx))?;
                Ok(self.typed(bytes))
            })?;
            block.copy_run(in_block, &mut out[pos..pos + n]);
            pos += n;
        }
        Ok(())
    }

    fn dtype_size(&self) -> usize {
        match self.dtype {
            Dtype::U8 | Dtype::I8 => 1,
            Dtype::U16 | Dtype::I16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
            Dtype::F64 => 8,
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    fn decode_chunk(&self, idx: &[u64]) -> Result<ChunkData> {
        macro_rules! get {
            ($t:ty, $variant:ident) => {
                match self
                    .array
                    .retrieve_chunk_if_exists::<Vec<$t>>(idx)
                    .map_err(|e| anyhow!("{} chunk {:?}: {e}", self.path, idx))?
                {
                    Some(v) => ChunkData::$variant(v),
                    None => ChunkData::Fill(self.fill),
                }
            };
        }
        Ok(match self.dtype {
            Dtype::U8 => get!(u8, U8),
            Dtype::U16 => get!(u16, U16),
            Dtype::U32 => get!(u32, U32),
            Dtype::I8 => get!(i8, I8),
            Dtype::I16 => get!(i16, I16),
            Dtype::I32 => get!(i32, I32),
            Dtype::F32 => get!(f32, F32),
            Dtype::F64 => get!(f64, F64),
        })
    }

    /// Fetch a decoded chunk through the cache.
    pub fn chunk(&self, cache: &ChunkCache, idx: &[u64]) -> Result<Arc<ChunkData>> {
        cache.get_or_decode((self.id, idx.to_vec()), || self.decode_chunk(idx))
    }

    /// Read a region into `out` (f32, raw units). `sel` has one entry per array
    /// dimension; `out_strides` are the element strides of the output x/y/z axes.
    /// The region must lie inside the array.
    pub fn read_region(
        &self,
        cache: &ChunkCache,
        sel: &[Sel],
        out: &mut [f32],
        out_strides: [usize; 3],
    ) -> Result<()> {
        let nd = self.shape.len();
        if sel.len() != nd {
            bail!(
                "{}: selection has {} dims, array has {nd}",
                self.path,
                sel.len()
            );
        }
        if nd == 0 {
            bail!("{}: zero-dimensional array", self.path);
        }
        let mut lo = vec![0u64; nd];
        let mut hi = vec![0u64; nd];
        let mut ostride = vec![0usize; nd];
        for d in 0..nd {
            match sel[d] {
                Sel::Fixed(i) => {
                    lo[d] = i;
                    hi[d] = i + 1;
                }
                Sel::Axis {
                    out_axis,
                    start,
                    len,
                } => {
                    lo[d] = start;
                    hi[d] = start + len as u64;
                    ostride[d] = out_strides[out_axis];
                }
            }
            if hi[d] > self.shape[d] || lo[d] >= hi[d] {
                bail!(
                    "{}: region {:?}..{:?} outside shape {:?}",
                    self.path,
                    lo,
                    hi,
                    self.shape
                );
            }
        }
        // Chunk strides (C order).
        let mut cstride = vec![1usize; nd];
        for d in (0..nd - 1).rev() {
            cstride[d] = cstride[d + 1] * self.chunks[d + 1] as usize;
        }
        let c_lo: Vec<u64> = (0..nd).map(|d| lo[d] / self.chunks[d]).collect();
        let c_hi: Vec<u64> = (0..nd).map(|d| (hi[d] - 1) / self.chunks[d]).collect();

        let mut cidx = c_lo.clone();
        loop {
            let chunk = match &self.partial {
                Some(_) => None,
                None => Some(self.chunk(cache, &cidx)?),
            };
            // Intersection of the region with this chunk.
            let mut a = vec![0u64; nd];
            let mut b = vec![0u64; nd];
            for d in 0..nd {
                let c0 = cidx[d] * self.chunks[d];
                a[d] = lo[d].max(c0);
                b[d] = hi[d].min(c0 + self.chunks[d]);
            }
            let last = nd - 1;
            let run = (b[last] - a[last]) as usize;
            let mut buf = vec![0f32; run];
            // Iterate over all dims except the last.
            let mut i = a.clone();
            'rows: loop {
                let mut src = 0usize;
                let mut dst = 0usize;
                for d in 0..nd {
                    src += (i[d] - cidx[d] * self.chunks[d]) as usize * cstride[d];
                    dst += (i[d] - lo[d]) as usize * ostride[d];
                }
                let contiguous = ostride[last] == 1;
                {
                    let target: &mut [f32] = if contiguous {
                        &mut out[dst..dst + run]
                    } else {
                        &mut buf
                    };
                    match (&chunk, &self.partial) {
                        (Some(c), _) => c.copy_run(src, target),
                        (None, Some(pr)) => self.copy_partial(pr, cache, &cidx, src, target)?,
                        (None, None) => unreachable!(),
                    }
                }
                if !contiguous {
                    for (k, v) in buf.iter().enumerate() {
                        out[dst + k * ostride[last]] = *v;
                    }
                }
                // advance odometer over dims 0..last
                let mut d = last;
                loop {
                    if d == 0 {
                        break 'rows;
                    }
                    d -= 1;
                    i[d] += 1;
                    if i[d] < b[d] {
                        break;
                    }
                    i[d] = a[d];
                }
            }
            // advance chunk odometer
            let mut d = nd;
            let mut done = true;
            while d > 0 {
                d -= 1;
                cidx[d] += 1;
                if cidx[d] <= c_hi[d] {
                    done = false;
                    break;
                }
                cidx[d] = c_lo[d];
            }
            if done {
                break;
            }
        }
        Ok(())
    }
}

/// Set up block-level partial reads for big blosc chunks of a Zarr v2 array.
fn partial_reader(
    meta: &Value,
    root: &Path,
    rel: &str,
    dtype: Dtype,
    chunks: &[u64],
) -> Option<PartialReader> {
    if std::env::var_os("AMBER_NO_PARTIAL").is_some() {
        return None;
    }
    let v2 = meta.get("zarr_format").and_then(|v| v.as_u64()) == Some(2);
    let blosc = meta.pointer("/compressor/id").and_then(|v| v.as_str()) == Some("blosc");
    let no_filters = match meta.get("filters") {
        None | Some(Value::Null) => true,
        Some(Value::Array(a)) => a.is_empty(),
        _ => false,
    };
    let c_order = meta.get("order").and_then(|v| v.as_str()).unwrap_or("C") == "C";
    let dt = meta.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
    let little =
        dt.starts_with('<') || dt.starts_with('|') || matches!(dtype, Dtype::U8 | Dtype::I8);
    let size = match dtype {
        Dtype::U8 | Dtype::I8 => 1,
        Dtype::U16 | Dtype::I16 => 2,
        Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
        Dtype::F64 => 8,
    };
    let bytes = chunks.iter().product::<u64>() * size;
    if !(v2 && blosc && no_filters && c_order && little && bytes >= PARTIAL_MIN_CHUNK_BYTES) {
        return None;
    }
    let sep = meta
        .get("dimension_separator")
        .and_then(|v| v.as_str())
        .unwrap_or(".")
        .to_string();
    Some(PartialReader::new(root.join(rel), sep))
}

/// Read a JSON file if it exists.
pub fn read_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}
