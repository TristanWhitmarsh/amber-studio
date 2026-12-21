//! Per-channel intensity statistics (computed at a coarse level) for the
//! histogram and auto-contrast.

use anyhow::Result;

use super::{VolumeSource, VoxelBox};

pub const HIST_BINS: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub struct ChannelStats {
    pub min: f32,
    pub max: f32,
    /// Histogram over `[hist_lo, hist_hi]`.
    pub hist: Vec<u32>,
    pub hist_lo: f32,
    pub hist_hi: f32,
    /// Sorted sample (subsampled) used for percentiles.
    sorted: Vec<f32>,
}

impl ChannelStats {
    pub fn from_values(values: &[f32]) -> ChannelStats {
        let mut v: Vec<f32> = values.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            v.push(0.0);
        }
        // Keep at most ~1M samples for percentiles.
        let step = (v.len() / (1 << 20)).max(1);
        let mut sorted: Vec<f32> = v.iter().step_by(step).copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let min = sorted[0];
        let max = *sorted.last().unwrap();
        let mut s = ChannelStats {
            min,
            max,
            hist: vec![0; HIST_BINS],
            hist_lo: min,
            hist_hi: max,
            sorted,
        };
        // Histogram range: min .. a bit above the 99.9th percentile, so a few hot
        // pixels don't squash it.
        let hi = (s.percentile(99.9) * 1.5).min(max).max(min + 1e-6);
        s.hist_hi = hi;
        let scale = HIST_BINS as f32 / (hi - min);
        for &x in &v {
            let b = ((x - min) * scale) as isize;
            let b = b.clamp(0, HIST_BINS as isize - 1) as usize;
            s.hist[b] += 1;
        }
        s
    }

    /// Percentile in 0..100.
    pub fn percentile(&self, p: f64) -> f32 {
        let n = self.sorted.len();
        let i = ((p / 100.0) * (n - 1) as f64).round() as usize;
        self.sorted[i.min(n - 1)]
    }

    /// Default auto-contrast window: median to 99.99th percentile.
    ///
    /// Volume rendering accumulates along every ray, so the floor sits at the
    /// median (typically background / mounting medium) to keep haze out, and the
    /// ceiling high enough that a MIP through hundreds of sections does not
    /// saturate.
    pub fn auto_window(&self) -> (f32, f32) {
        let lo = self.percentile(50.0);
        let mut hi = self.percentile(99.99);
        if hi <= lo {
            hi = self.max.max(lo + 1.0);
        }
        (lo, hi)
    }
}

/// Read all channels of `level` and compute their statistics.
pub fn compute_stats(src: &dyn VolumeSource, level: usize) -> Result<Vec<ChannelStats>> {
    let l = &src.levels()[level];
    let chans: Vec<usize> = (0..src.channels().len()).collect();
    // Read z-slabs in parallel: on network storage this is latency bound.
    let nz = l.shape[2] as usize;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 32)
        .min(nz);
    let per = nz.div_ceil(threads);
    let results: Vec<Result<Vec<Vec<f32>>>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let chans = &chans;
                s.spawn(move || {
                    let z0 = t * per;
                    let z1 = ((t + 1) * per).min(nz);
                    if z0 >= z1 {
                        return Ok(vec![Vec::new(); chans.len()]);
                    }
                    let bx = VoxelBox {
                        origin: [0, 0, z0 as i64],
                        size: [l.shape[0] as usize, l.shape[1] as usize, z1 - z0],
                    };
                    src.read_box_multi(chans, level, bx)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("stats thread panicked")))
            })
            .collect()
    });
    let mut per_channel: Vec<Vec<f32>> = vec![Vec::new(); chans.len()];
    for r in results {
        for (c, d) in r?.into_iter().enumerate() {
            per_channel[c].extend_from_slice(&d);
        }
    }
    Ok(per_channel
        .iter()
        .map(|d| ChannelStats::from_values(d))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_and_hist() {
        let v: Vec<f32> = (0..1001).map(|i| i as f32).collect();
        let s = ChannelStats::from_values(&v);
        assert_eq!(s.min, 0.0);
        assert_eq!(s.max, 1000.0);
        assert_eq!(s.percentile(50.0), 500.0);
        let (lo, hi) = s.auto_window();
        assert_eq!(lo, 500.0);
        assert_eq!(hi, 1000.0);
        assert_eq!(s.hist.iter().sum::<u32>(), 1001);
    }

    #[test]
    fn constant_data() {
        let s = ChannelStats::from_values(&[5.0; 10]);
        let (lo, hi) = s.auto_window();
        assert!(hi > lo);
    }
}
