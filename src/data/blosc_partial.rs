//! Block-level partial reads of blosc-compressed Zarr v2 chunks.
//!
//! A blosc (v1 format) buffer is a 16-byte header, a table of block start
//! offsets and independently compressed blocks. The STPT data has 4096×4096×4
//! chunks (128 MiB decoded, ~70–90 MiB on disk) split into 256 KiB blocks of 32
//! image rows. A 64×64 brick needs ~3 blocks per channel per section, so reading
//! only those blocks cuts file IO by ~50× compared with decoding whole chunks
//! (zarrs' blosc partial decoder still reads the whole chunk file).
//!
//! Decompression of one block is done by c-blosc's `blosc_getitem` on a compact
//! buffer: the original header (with `cbytes` rewritten), an offset table in
//! which every entry points at the one block we read, and that block's bytes.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use parking_lot::Mutex;

const HEADER: usize = 16;
const MEMCPYED: u8 = 0x2;

/// Parsed header and block table of one chunk file.
#[derive(Debug)]
pub struct BloscIndex {
    pub header: [u8; HEADER],
    pub typesize: usize,
    pub nbytes: usize,
    pub blocksize: usize,
    pub cbytes: usize,
    pub memcpyed: bool,
    /// Start offset of each block in the file (empty if memcpyed).
    pub bstarts: Vec<u32>,
}

impl BloscIndex {
    pub fn nblocks(&self) -> usize {
        self.nbytes.div_ceil(self.blocksize)
    }

    /// Decoded length of block `j`.
    pub fn block_len(&self, j: usize) -> usize {
        let start = j * self.blocksize;
        self.blocksize.min(self.nbytes - start)
    }

    /// Byte range of block `j` in the file.
    fn block_range(&self, j: usize) -> (u64, usize) {
        let start = self.bstarts[j] as usize;
        // Blocks are stored in order; the next larger start (or the end) bounds it.
        let end = self
            .bstarts
            .get(j + 1)
            .map(|&e| e as usize)
            .filter(|&e| e > start)
            .unwrap_or(self.cbytes);
        (start as u64, end - start)
    }
}

fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset))?;
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// Read the header and block table of a chunk file. `Ok(None)` if the file does
/// not exist (missing chunk).
pub fn read_index(path: &Path) -> Result<Option<BloscIndex>> {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("open {}", path.display())),
    };
    let h = read_at(&mut f, 0, HEADER).with_context(|| format!("read {}", path.display()))?;
    let mut header = [0u8; HEADER];
    header.copy_from_slice(&h);
    let version = header[0];
    if version != 2 {
        bail!("unsupported blosc format version {version}");
    }
    let flags = header[2];
    let typesize = header[3] as usize;
    let le =
        |i: usize| u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]);
    let nbytes = le(4) as usize;
    let blocksize = le(8) as usize;
    let cbytes = le(12) as usize;
    if blocksize == 0 || typesize == 0 || blocksize > nbytes.max(1) {
        bail!("invalid blosc header");
    }
    let memcpyed = flags & MEMCPYED != 0;
    let mut idx = BloscIndex {
        header,
        typesize,
        nbytes,
        blocksize,
        cbytes,
        memcpyed,
        bstarts: Vec::new(),
    };
    if !memcpyed {
        let n = idx.nblocks();
        let t = read_at(&mut f, HEADER as u64, n * 4)?;
        idx.bstarts = t
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
    }
    Ok(Some(idx))
}

/// Read and decompress block `j` of a chunk file.
pub fn read_block(path: &Path, idx: &BloscIndex, j: usize) -> Result<Vec<u8>> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let len = idx.block_len(j);
    if idx.memcpyed {
        return read_at(&mut f, (HEADER + j * idx.blocksize) as u64, len);
    }
    let (off, clen) = idx.block_range(j);
    let data = read_at(&mut f, off, clen)?;
    let n = idx.nblocks();
    let data_off = HEADER + 4 * n;
    let total = data_off + clen;
    let mut buf = Vec::with_capacity(total);
    buf.extend_from_slice(&idx.header);
    buf[12..16].copy_from_slice(&(total as u32).to_le_bytes());
    let start = (data_off as u32).to_le_bytes();
    for _ in 0..n {
        buf.extend_from_slice(&start);
    }
    buf.extend_from_slice(&data);
    decompress_item(&buf, j, idx)
}

#[cfg(not(target_arch = "wasm32"))]
fn decompress_item(buf: &[u8], j: usize, idx: &BloscIndex) -> Result<Vec<u8>> {
    let len = idx.block_len(j);
    let mut out = vec![0u8; len];
    let start = (j * idx.blocksize / idx.typesize) as i32;
    let nitems = (len / idx.typesize) as i32;
    // SAFETY: `buf` holds a header, a full block table and block `j`'s bytes; every
    // table entry points at those bytes and `cbytes` covers them, so c-blosc only
    // reads inside `buf`. `out` has room for the requested items.
    let r = unsafe {
        blosc_src::blosc_getitem(buf.as_ptr().cast(), start, nitems, out.as_mut_ptr().cast())
    };
    if r < 0 || r as usize != len {
        return Err(anyhow!("blosc_getitem failed ({r}) for block {j}"));
    }
    Ok(out)
}

#[cfg(target_arch = "wasm32")]
fn decompress_item(_buf: &[u8], _j: usize, _idx: &BloscIndex) -> Result<Vec<u8>> {
    Err(anyhow!(
        "blosc partial reads are not available on this target"
    ))
}

/// Per-array state for partial reads: chunk file naming and a small index cache.
pub struct PartialReader {
    dir: PathBuf,
    separator: String,
    indices: Mutex<std::collections::HashMap<Vec<u64>, Option<Arc<BloscIndex>>>>,
}

impl PartialReader {
    pub fn new(dir: PathBuf, separator: String) -> Self {
        Self {
            dir,
            separator,
            indices: Mutex::new(Default::default()),
        }
    }

    pub fn chunk_path(&self, idx: &[u64]) -> PathBuf {
        let key = idx
            .iter()
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(&self.separator);
        self.dir.join(key)
    }

    /// Cached index of a chunk; `None` for a missing chunk.
    pub fn index(&self, idx: &[u64]) -> Result<Option<Arc<BloscIndex>>> {
        if let Some(v) = self.indices.lock().get(idx) {
            return Ok(v.clone());
        }
        let v = read_index(&self.chunk_path(idx))?.map(Arc::new);
        let mut g = self.indices.lock();
        if g.len() > 50_000 {
            g.clear();
        }
        g.insert(idx.to_vec(), v.clone());
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compress with c-blosc and check that every block reads back correctly.
    #[test]
    fn partial_block_roundtrip() {
        let n_items = 300_000usize; // u16 -> 600 KB, several blocks + leftover
        let data: Vec<u16> = (0..n_items).map(|i| (i * 7 % 65_000) as u16).collect();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut comp = vec![0u8; bytes.len() + 16 + 64];
        let lz4 = std::ffi::CString::new("lz4").unwrap();
        let cb = unsafe {
            blosc_src::blosc_compress_ctx(
                5,
                1,
                2,
                bytes.len(),
                bytes.as_ptr().cast(),
                comp.as_mut_ptr().cast(),
                comp.len(),
                lz4.as_ptr(),
                65_536,
                1,
            )
        };
        assert!(cb > 0);
        comp.truncate(cb as usize);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("0.0");
        std::fs::write(&p, &comp).unwrap();
        let idx = read_index(&p).unwrap().unwrap();
        assert_eq!(idx.nbytes, bytes.len());
        assert!(idx.nblocks() > 2);
        for j in 0..idx.nblocks() {
            let b = read_block(&p, &idx, j).unwrap();
            let s = j * idx.blocksize;
            assert_eq!(&b[..], &bytes[s..s + idx.block_len(j)], "block {j}");
        }
        assert!(read_index(&dir.path().join("missing")).unwrap().is_none());
    }
}
