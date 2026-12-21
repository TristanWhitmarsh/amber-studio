//! Background brick loader: a priority queue of wanted bricks and a pool of
//! worker threads that read `brick + border` through [`VolumeSource`], normalise
//! to f16 and pack 4 lanes per RGBA texel.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use parking_lot::{Condvar, Mutex};

use crate::bricks::BrickId;
use crate::cache::LANES_PER_GROUP;
use crate::data::{VolumeSource, VoxelBox};

/// Linear normalisation `n = (v - lo) * inv` applied before f16 conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Norm {
    pub lo: f32,
    pub inv: f32,
}

impl Norm {
    pub fn apply(&self, v: f32) -> f32 {
        ((v - self.lo) * self.inv).clamp(-1.0, 60000.0)
    }
}

/// One RGBA atlas texture's worth of a job.
#[derive(Clone, Debug)]
pub struct GroupJob {
    pub group: u32,
    /// (source channel, normalisation) per component; `None` = unused lane.
    pub lanes: [Option<(usize, Norm)>; LANES_PER_GROUP],
}

#[derive(Clone, Debug)]
pub struct Job {
    pub id: BrickId,
    pub read_box: VoxelBox,
    pub groups: Vec<GroupJob>,
}

#[derive(Debug)]
pub struct JobResult {
    pub id: BrickId,
    /// (group, RGBA f16 bits, x fastest) per group of the job.
    pub groups: Vec<(u32, Vec<u16>)>,
    /// The job's lane assignment, to check it is still current.
    pub lanes: Vec<(usize, usize)>,
    /// Maximum raw value per source channel within the brick.
    pub channel_max: Vec<(usize, f32)>,
    pub error: Option<String>,
    pub elapsed: Duration,
}

struct Shared {
    queue: Mutex<Vec<Job>>,
    cv: Condvar,
    in_flight: Mutex<HashSet<BrickId>>,
    stop: AtomicBool,
    done: AtomicU64,
    bytes: AtomicU64,
}

pub struct Loader {
    shared: Arc<Shared>,
    pub results: Receiver<JobResult>,
    threads: usize,
}

impl Loader {
    pub fn new(
        src: Arc<dyn VolumeSource>,
        threads: usize,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Vec::new()),
            cv: Condvar::new(),
            in_flight: Mutex::new(HashSet::new()),
            stop: AtomicBool::new(false),
            done: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        });
        let (tx, rx) = crossbeam_channel::unbounded();
        for i in 0..threads.max(1) {
            let shared = shared.clone();
            let src = src.clone();
            let tx = tx.clone();
            let wake = wake.clone();
            std::thread::Builder::new()
                .name(format!("brick-loader-{i}"))
                .spawn(move || worker(shared, src, tx, wake))
                .expect("spawn loader thread");
        }
        Self {
            shared,
            results: rx,
            threads: threads.max(1),
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Replace the queue with `jobs` (highest priority first). Jobs for bricks
    /// already being loaded are dropped.
    pub fn submit(&self, mut jobs: Vec<Job>) {
        {
            let inf = self.shared.in_flight.lock();
            jobs.retain(|j| !inf.contains(&j.id));
        }
        jobs.reverse(); // workers pop from the back
        *self.shared.queue.lock() = jobs;
        self.shared.cv.notify_all();
    }

    pub fn queued(&self) -> usize {
        self.shared.queue.lock().len()
    }

    pub fn in_flight(&self) -> usize {
        self.shared.in_flight.lock().len()
    }

    pub fn is_in_flight(&self, id: &BrickId) -> bool {
        self.shared.in_flight.lock().contains(id)
    }

    /// Called by the main thread when it received the result for `id`.
    pub fn finished(&self, id: &BrickId) {
        self.shared.in_flight.lock().remove(id);
    }

    pub fn completed(&self) -> u64 {
        self.shared.done.load(Ordering::Relaxed)
    }

    pub fn bytes_produced(&self) -> u64 {
        self.shared.bytes.load(Ordering::Relaxed)
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.queue.lock().clear();
        self.shared.cv.notify_all();
    }
}

fn worker(
    shared: Arc<Shared>,
    src: Arc<dyn VolumeSource>,
    tx: Sender<JobResult>,
    wake: Arc<dyn Fn() + Send + Sync>,
) {
    loop {
        let job = {
            let mut q = shared.queue.lock();
            loop {
                if shared.stop.load(Ordering::SeqCst) {
                    return;
                }
                if let Some(j) = q.pop() {
                    shared.in_flight.lock().insert(j.id);
                    break j;
                }
                shared.cv.wait(&mut q);
            }
        };
        let r = process(src.as_ref(), &job);
        shared.done.fetch_add(1, Ordering::Relaxed);
        shared.bytes.fetch_add(
            r.groups.iter().map(|g| g.1.len() as u64 * 2).sum(),
            Ordering::Relaxed,
        );
        if tx.send(r).is_err() {
            return;
        }
        wake();
    }
}

/// Read and pack one job. Public for tests.
pub fn process(src: &dyn VolumeSource, job: &Job) -> JobResult {
    let t = Instant::now();
    let mut channels: Vec<usize> = Vec::new();
    let mut lanes: Vec<(usize, usize)> = Vec::new();
    for g in &job.groups {
        for (k, l) in g.lanes.iter().enumerate() {
            if let Some((c, _)) = l {
                if !channels.contains(c) {
                    channels.push(*c);
                }
                lanes.push((g.group as usize * LANES_PER_GROUP + k, *c));
            }
        }
    }
    let n = job.read_box.len();
    match src.read_box_multi(&channels, job.id.level as usize, job.read_box) {
        Ok(data) => {
            let channel_max = channels
                .iter()
                .zip(&data)
                .map(|(c, d)| (*c, d.iter().copied().fold(f32::MIN, f32::max)))
                .collect();
            let groups = job
                .groups
                .iter()
                .map(|g| (g.group, pack_group(g, &channels, &data, n)))
                .collect();
            JobResult {
                id: job.id,
                groups,
                lanes,
                channel_max,
                error: None,
                elapsed: t.elapsed(),
            }
        }
        Err(e) => JobResult {
            id: job.id,
            groups: Vec::new(),
            lanes,
            channel_max: Vec::new(),
            error: Some(format!("{e:#}")),
            elapsed: t.elapsed(),
        },
    }
}

/// Pack up to 4 channels into RGBA f16 (as raw bits).
pub fn pack_group(g: &GroupJob, channels: &[usize], data: &[Vec<f32>], n: usize) -> Vec<u16> {
    let mut out = vec![0u16; n * 4];
    for (k, lane) in g.lanes.iter().enumerate() {
        let Some((c, norm)) = lane else { continue };
        let Some(ci) = channels.iter().position(|x| x == c) else {
            continue;
        };
        let d = &data[ci];
        for i in 0..n {
            out[i * 4 + k] = half::f16::from_f32(norm.apply(d[i])).to_bits();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_interleaves_lanes() {
        let g = GroupJob {
            group: 0,
            lanes: [
                Some((2, Norm { lo: 0.0, inv: 0.5 })),
                None,
                Some((0, Norm { lo: 1.0, inv: 1.0 })),
                None,
            ],
        };
        let data = vec![vec![1.0, 3.0], vec![4.0, 8.0]]; // channels [0, 2]
        let p = pack_group(&g, &[0, 2], &data, 2);
        let f = |b: u16| half::f16::from_bits(b).to_f32();
        assert_eq!(f(p[0]), 2.0); // ch2 voxel0 = 4 * 0.5
        assert_eq!(p[1], 0);
        assert_eq!(f(p[2]), 0.0); // ch0 voxel0 = (1-1)*1
        assert_eq!(f(p[4]), 4.0); // ch2 voxel1
        assert_eq!(f(p[6]), 2.0); // ch0 voxel1 = 3-1
    }

    #[test]
    fn norm_clamps() {
        let n = Norm { lo: 0.0, inv: 1.0 };
        assert_eq!(n.apply(1e9), 60000.0);
        assert_eq!(n.apply(-5.0), -1.0);
    }
}
