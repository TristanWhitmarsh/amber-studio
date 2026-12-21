//! CPU side of the GPU brick cache: atlas slot allocation, LRU eviction, the
//! page table mirror and per-brick channel-lane masks.
//!
//! Channels are assigned to up to 16 GPU "lanes" (4 lanes per RGBA16F atlas
//! texture). A page-table entry is `(slot + 1) | (lane_mask << 16)`, 0 = not
//! resident. The shader treats a brick as usable only if its lane mask covers
//! all active lanes; otherwise it falls back to a coarser level.

use std::collections::HashMap;
use std::ops::Range;

use crate::bricks::{BrickId, BrickLayout};

pub const MAX_LANES: usize = 16;
pub const LANES_PER_GROUP: usize = 4;
pub const MAX_GROUPS: usize = MAX_LANES / LANES_PER_GROUP;
/// Slot indices must fit in 16 bits of a page-table entry.
pub const MAX_SLOTS: u32 = 0xFFFE;
/// Bytes per voxel per group (RGBA16F).
pub const BYTES_PER_VOXEL: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasLayout {
    pub slot_dims: [u32; 3],
    pub slots_per_axis: [u32; 3],
    pub texture_size: [u32; 3],
    pub capacity: u32,
    pub groups: u32,
}

impl AtlasLayout {
    pub fn bytes(&self) -> u64 {
        self.texture_size.iter().map(|&v| v as u64).product::<u64>()
            * BYTES_PER_VOXEL
            * self.groups as u64
    }

    /// Texel origin of a slot.
    pub fn slot_origin(&self, slot: u32) -> [u32; 3] {
        let n = self.slots_per_axis;
        [
            (slot % n[0]) * self.slot_dims[0],
            ((slot / n[0]) % n[1]) * self.slot_dims[1],
            (slot / (n[0] * n[1])) * self.slot_dims[2],
        ]
    }
}

/// Size the atlas from a memory budget: `groups` textures of identical layout,
/// each axis at most `max_dim` texels.
pub fn plan_atlas(
    slot_dims: [u32; 3],
    groups: u32,
    budget_bytes: u64,
    max_dim: u32,
) -> AtlasLayout {
    let slot_bytes = slot_dims.iter().map(|&v| v as u64).product::<u64>() * BYTES_PER_VOXEL;
    let want =
        (budget_bytes / (slot_bytes * groups.max(1) as u64)).clamp(1, MAX_SLOTS as u64) as u32;
    let max_n = [
        (max_dim / slot_dims[0]).max(1),
        (max_dim / slot_dims[1]).max(1),
        (max_dim / slot_dims[2]).max(1),
    ];
    // Grow the axis with the smallest texel extent until we reach `want`.
    let mut n = [1u32; 3];
    while n[0] * n[1] * n[2] < want {
        let mut best = None;
        for a in 0..3 {
            if n[a] < max_n[a] {
                let ext = n[a] * slot_dims[a];
                if best.is_none_or(|(_, e)| ext < e) {
                    best = Some((a, ext));
                }
            }
        }
        match best {
            Some((a, _)) => {
                // Don't overshoot the budget.
                let mut m = n;
                m[a] += 1;
                if m[0] * m[1] * m[2] > want && n[0] * n[1] * n[2] > 1 {
                    break;
                }
                n = m;
            }
            None => break,
        }
    }
    AtlasLayout {
        slot_dims,
        slots_per_axis: n,
        texture_size: [
            n[0] * slot_dims[0],
            n[1] * slot_dims[1],
            n[2] * slot_dims[2],
        ],
        capacity: (n[0] * n[1] * n[2]).min(MAX_SLOTS),
        groups,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    brick: Option<BrickId>,
    last_used: u64,
    pinned: bool,
    lanes: u16,
}

pub fn page_entry(slot: u32, lanes: u16) -> u32 {
    (slot + 1) | ((lanes as u32) << 16)
}

pub struct SlotCache {
    pub atlas: AtlasLayout,
    slots: Vec<Slot>,
    map: HashMap<BrickId, u32>,
    free: Vec<u32>,
    page: Vec<u32>,
    dirty: Option<Range<usize>>,
    frame: u64,
    pub evictions: u64,
}

impl SlotCache {
    pub fn new(atlas: AtlasLayout, layout: &BrickLayout) -> Self {
        Self {
            atlas,
            slots: vec![Slot::default(); atlas.capacity as usize],
            map: HashMap::new(),
            free: (0..atlas.capacity).rev().collect(),
            page: vec![0; layout.total as usize],
            dirty: None,
            frame: 1,
            evictions: 0,
        }
    }

    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }

    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn resident(&self) -> usize {
        self.map.len()
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn pinned(&self) -> usize {
        self.slots.iter().filter(|s| s.pinned).count()
    }

    /// Slot and loaded lane mask of a resident brick.
    pub fn lookup(&self, id: BrickId) -> Option<(u32, u16)> {
        self.map
            .get(&id)
            .map(|&s| (s, self.slots[s as usize].lanes))
    }

    /// Mark a resident brick as used this frame.
    pub fn touch(&mut self, id: BrickId) {
        if let Some(&s) = self.map.get(&id) {
            self.slots[s as usize].last_used = self.frame;
        }
    }

    fn mark_dirty(&mut self, i: usize) {
        self.dirty = Some(match self.dirty.take() {
            None => i..i + 1,
            Some(r) => r.start.min(i)..r.end.max(i + 1),
        });
    }

    fn set_page(&mut self, layout: &BrickLayout, id: BrickId, v: u32) {
        let i = layout.page_index(id) as usize;
        if self.page[i] != v {
            self.page[i] = v;
            self.mark_dirty(i);
        }
    }

    /// Get a slot for `id`: its current slot, a free one, or the least recently
    /// used unpinned slot not used this frame. `None` if the cache is full.
    pub fn allocate(&mut self, layout: &BrickLayout, id: BrickId, pinned: bool) -> Option<u32> {
        if let Some(&s) = self.map.get(&id) {
            self.slots[s as usize].pinned |= pinned;
            self.slots[s as usize].last_used = self.frame;
            return Some(s);
        }
        let slot = match self.free.pop() {
            Some(s) => s,
            None => {
                let frame = self.frame;
                let victim = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.pinned && s.last_used < frame)
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(i, _)| i as u32)?;
                let old = self.slots[victim as usize].brick.take();
                if let Some(old) = old {
                    self.map.remove(&old);
                    self.set_page(layout, old, 0);
                    self.evictions += 1;
                }
                victim
            }
        };
        self.slots[slot as usize] = Slot {
            brick: Some(id),
            last_used: self.frame,
            pinned,
            lanes: 0,
        };
        self.map.insert(id, slot);
        Some(slot)
    }

    /// Record which lanes of a resident brick now hold valid data.
    pub fn set_lanes(&mut self, layout: &BrickLayout, id: BrickId, lanes: u16) {
        if let Some(&s) = self.map.get(&id) {
            self.slots[s as usize].lanes = lanes;
            let v = page_entry(s, lanes);
            self.set_page(layout, id, v);
        }
    }

    /// A lane was reassigned to another channel: its data is stale everywhere.
    pub fn clear_lanes(&mut self, layout: &BrickLayout, mask: u16) {
        let ids: Vec<(BrickId, u32)> = self.map.iter().map(|(k, v)| (*k, *v)).collect();
        for (id, s) in ids {
            let slot = &mut self.slots[s as usize];
            if slot.lanes & mask != 0 {
                slot.lanes &= !mask;
                let v = page_entry(s, slot.lanes);
                self.set_page(layout, id, v);
            }
        }
    }

    /// Remove everything (e.g. after a change of normalisation).
    pub fn clear(&mut self, layout: &BrickLayout) {
        let ids: Vec<BrickId> = self.map.keys().copied().collect();
        for id in ids {
            self.set_page(layout, id, 0);
        }
        self.map.clear();
        let cap = self.slots.len() as u32;
        self.slots = vec![Slot::default(); cap as usize];
        self.free = (0..cap).rev().collect();
    }

    pub fn page_table(&self) -> &[u32] {
        &self.page
    }

    /// Page-table range changed since the last call.
    pub fn take_dirty(&mut self) -> Option<Range<usize>> {
        self.dirty.take()
    }

    /// Number of resident bricks per level.
    pub fn per_level(&self, levels: usize) -> Vec<usize> {
        let mut v = vec![0; levels];
        for id in self.map.keys() {
            if (id.level as usize) < levels {
                v[id.level as usize] += 1;
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::LevelInfo;

    fn layout() -> BrickLayout {
        BrickLayout::new(
            &[LevelInfo {
                name: "0".into(),
                shape: [256, 256, 64],
                voxel_size: [1.0, 1.0, 1.0],
            }],
            [64, 64, 16],
        )
    }

    fn atlas(cap: u32) -> AtlasLayout {
        AtlasLayout {
            slot_dims: [66, 66, 18],
            slots_per_axis: [cap, 1, 1],
            texture_size: [66 * cap, 66, 18],
            capacity: cap,
            groups: 1,
        }
    }

    #[test]
    fn plan_respects_budget_and_limits() {
        let a = plan_atlas([66, 66, 18], 1, 1 << 30, 2048);
        assert!(a.bytes() <= 1 << 30);
        assert!(a.texture_size.iter().all(|&v| v <= 2048));
        assert!(a.capacity > 1000, "{a:?}");
        let small = plan_atlas([66, 66, 18], 4, 64 << 20, 2048);
        assert!(small.bytes() <= 64 << 20);
        assert!(small.capacity >= 1);
        let o = a.slot_origin(a.slots_per_axis[0] + 1);
        assert_eq!(o, [66, 66, 0]);
    }

    #[test]
    fn lru_eviction_skips_pinned_and_current() {
        let l = layout();
        let mut c = SlotCache::new(atlas(3), &l);
        let b = |x| BrickId::new(0, x, 0, 0);
        c.allocate(&l, b(0), true).unwrap();
        c.allocate(&l, b(1), false).unwrap();
        c.allocate(&l, b(2), false).unwrap();
        c.set_lanes(&l, b(1), 1);
        assert_eq!(
            c.page_table()[l.page_index(b(1)) as usize],
            page_entry(1, 1)
        );
        // Everything was used this frame: no slot to give.
        assert!(c.allocate(&l, b(3), false).is_none());
        c.begin_frame();
        c.touch(b(2));
        let s = c.allocate(&l, b(3), false).unwrap();
        assert_eq!(s, 1, "b(1) is the LRU unpinned slot");
        assert!(c.lookup(b(1)).is_none());
        assert_eq!(c.page_table()[l.page_index(b(1)) as usize], 0);
        assert!(c.lookup(b(0)).is_some(), "pinned stays");
        assert!(c.take_dirty().is_some());
        assert!(c.take_dirty().is_none());
    }

    #[test]
    fn clearing_lanes_updates_page_table() {
        let l = layout();
        let mut c = SlotCache::new(atlas(2), &l);
        let id = BrickId::new(0, 1, 1, 1);
        let s = c.allocate(&l, id, false).unwrap();
        c.set_lanes(&l, id, 0b101);
        c.clear_lanes(&l, 0b100);
        assert_eq!(c.lookup(id), Some((s, 0b001)));
        assert_eq!(c.page_table()[l.page_index(id) as usize], page_entry(s, 1));
    }
}
