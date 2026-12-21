//! LRU cache of decoded Zarr chunks, bounded by a byte budget.
//!
//! Bricks are usually much smaller than chunks (the STPT test data has
//! 4096×4096×4-channel chunks at full resolution), so neighbouring bricks would
//! otherwise decode the same chunk many times. Concurrent requests for the same
//! chunk wait for one decode instead of decoding it twice.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

/// A decoded chunk in its native element type.
#[derive(Debug)]
pub enum ChunkData {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    /// Missing chunk: every element equals the fill value.
    Fill(f64),
}

impl ChunkData {
    pub fn byte_len(&self) -> usize {
        match self {
            ChunkData::U8(v) => v.len(),
            ChunkData::I8(v) => v.len(),
            ChunkData::U16(v) => v.len() * 2,
            ChunkData::I16(v) => v.len() * 2,
            ChunkData::U32(v) => v.len() * 4,
            ChunkData::I32(v) => v.len() * 4,
            ChunkData::F32(v) => v.len() * 4,
            ChunkData::F64(v) => v.len() * 8,
            ChunkData::Fill(_) => 16,
        }
    }

    /// Copy `n` contiguous elements starting at `src` into `dst` as f32.
    #[inline]
    pub fn copy_run(&self, src: usize, dst: &mut [f32]) {
        let n = dst.len();
        macro_rules! cp {
            ($v:expr) => {
                for (d, s) in dst.iter_mut().zip(&$v[src..src + n]) {
                    *d = *s as f32;
                }
            };
        }
        match self {
            ChunkData::U8(v) => cp!(v),
            ChunkData::U16(v) => cp!(v),
            ChunkData::U32(v) => cp!(v),
            ChunkData::I8(v) => cp!(v),
            ChunkData::I16(v) => cp!(v),
            ChunkData::I32(v) => cp!(v),
            ChunkData::F32(v) => dst.copy_from_slice(&v[src..src + n]),
            ChunkData::F64(v) => cp!(v),
            ChunkData::Fill(f) => dst.fill(*f as f32),
        }
    }
}

/// Key: (array id, chunk grid indices).
pub type ChunkKey = (u64, Vec<u64>);

struct Entry {
    cell: Arc<OnceLock<Option<Arc<ChunkData>>>>,
    bytes: usize,
    stamp: u64,
}

struct Inner {
    map: HashMap<ChunkKey, Entry>,
    /// stamp -> key, for O(log n) LRU eviction.
    order: BTreeMap<u64, ChunkKey>,
    bytes: usize,
    clock: u64,
    hits: u64,
    misses: u64,
}

/// Thread-safe LRU of decoded chunks.
pub struct ChunkCache {
    inner: Mutex<Inner>,
    budget: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkCacheStats {
    pub bytes: usize,
    pub budget: usize,
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
}

impl ChunkCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                map: HashMap::new(),
                order: BTreeMap::new(),
                bytes: 0,
                clock: 0,
                hits: 0,
                misses: 0,
            }),
            budget: budget_bytes,
        }
    }

    pub fn stats(&self) -> ChunkCacheStats {
        let g = self.inner.lock();
        ChunkCacheStats {
            bytes: g.bytes,
            budget: self.budget,
            entries: g.map.len(),
            hits: g.hits,
            misses: g.misses,
        }
    }

    /// Return the cached chunk, or decode it with `decode` (once, even when several
    /// threads ask at the same time).
    pub fn get_or_decode<F>(&self, key: ChunkKey, decode: F) -> anyhow::Result<Arc<ChunkData>>
    where
        F: FnOnce() -> anyhow::Result<ChunkData>,
    {
        let cell = {
            let mut g = self.inner.lock();
            g.clock += 1;
            let clock = g.clock;
            let inner = &mut *g;
            if let Some(e) = inner.map.get_mut(&key) {
                let old = std::mem::replace(&mut e.stamp, clock);
                let c = e.cell.clone();
                if let Some(k) = inner.order.remove(&old) {
                    inner.order.insert(clock, k);
                }
                inner.hits += 1;
                c
            } else {
                inner.misses += 1;
                let c = Arc::new(OnceLock::new());
                inner.map.insert(
                    key.clone(),
                    Entry {
                        cell: c.clone(),
                        bytes: 0,
                        stamp: clock,
                    },
                );
                inner.order.insert(clock, key.clone());
                c
            }
        };

        let mut err = None;
        let value = cell.get_or_init(|| match decode() {
            Ok(d) => Some(Arc::new(d)),
            Err(e) => {
                err = Some(e);
                None
            }
        });

        match value {
            Some(v) => {
                let v = v.clone();
                let mut g = self.inner.lock();
                let size = v.byte_len();
                let mut added = 0;
                if let Some(e) = g.map.get_mut(&key) {
                    if e.bytes == 0 {
                        e.bytes = size;
                        added = size;
                    }
                }
                g.bytes += added;
                self.evict(&mut g, &key);
                Ok(v)
            }
            None => {
                // Failed decode: drop the entry so a later request retries.
                let mut g = self.inner.lock();
                if let Some(e) = g.map.remove(&key) {
                    g.bytes -= e.bytes;
                    g.order.remove(&e.stamp);
                }
                Err(err.unwrap_or_else(|| anyhow::anyhow!("chunk decode failed")))
            }
        }
    }

    fn evict(&self, g: &mut Inner, keep: &ChunkKey) {
        if g.bytes <= self.budget {
            return;
        }
        let mut victims = Vec::new();
        let mut freed = 0usize;
        let excess = g.bytes - self.budget;
        for (stamp, k) in g.order.iter() {
            if freed >= excess {
                break;
            }
            if k == keep {
                continue;
            }
            if let Some(e) = g.map.get(k) {
                if e.bytes > 0 {
                    freed += e.bytes;
                    victims.push((*stamp, k.clone()));
                }
            }
        }
        for (stamp, k) in victims {
            g.order.remove(&stamp);
            if let Some(e) = g.map.remove(&k) {
                g.bytes -= e.bytes;
            }
        }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock();
        g.map.clear();
        g.order.clear();
        g.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn lru_evicts_oldest() {
        let c = ChunkCache::new(250);
        let mk = |n: usize| move || Ok(ChunkData::U8(vec![0; n]));
        c.get_or_decode((0, vec![0]), mk(100)).unwrap();
        c.get_or_decode((0, vec![1]), mk(100)).unwrap();
        // touch 0 so 1 is the oldest
        c.get_or_decode((0, vec![0]), mk(100)).unwrap();
        c.get_or_decode((0, vec![2]), mk(100)).unwrap();
        let s = c.stats();
        assert_eq!(s.entries, 2);
        assert!(s.bytes <= 250);
        let decoded = AtomicUsize::new(0);
        c.get_or_decode((0, vec![0]), || {
            decoded.fetch_add(1, Ordering::SeqCst);
            Ok(ChunkData::U8(vec![0; 100]))
        })
        .unwrap();
        assert_eq!(
            decoded.load(Ordering::SeqCst),
            0,
            "chunk 0 should still be cached"
        );
        c.get_or_decode((0, vec![1]), || {
            decoded.fetch_add(1, Ordering::SeqCst);
            Ok(ChunkData::U8(vec![0; 100]))
        })
        .unwrap();
        assert_eq!(
            decoded.load(Ordering::SeqCst),
            1,
            "chunk 1 should have been evicted"
        );
    }

    #[test]
    fn failed_decode_is_retried() {
        let c = ChunkCache::new(1000);
        assert!(c
            .get_or_decode((1, vec![0]), || Err(anyhow::anyhow!("boom")))
            .is_err());
        assert!(c
            .get_or_decode((1, vec![0]), || Ok(ChunkData::Fill(3.0)))
            .is_ok());
    }

    #[test]
    fn concurrent_requests_decode_once() {
        let c = Arc::new(ChunkCache::new(1 << 20));
        let n = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let c = c.clone();
                let n = n.clone();
                std::thread::spawn(move || {
                    c.get_or_decode((7, vec![1, 2]), || {
                        n.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(20));
                        Ok(ChunkData::U16(vec![1; 10]))
                    })
                    .unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(n.load(Ordering::SeqCst), 1);
    }
}
