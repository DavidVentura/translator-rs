//! Measures int8 dot-product throughput on the cores an inference engine would
//! run on. MNN's low-memory path runs quantized convolutions and matrix
//! multiplies as int8 `SDOT`, so this predicts how fast a model like Kokoro
//! synthesizes before it is downloaded.

use std::num::NonZeroUsize;
#[cfg(any(target_arch = "aarch64", test))]
use std::time::Duration;

use crate::cpu::CoreId;

/// Each `SDOT` on 128-bit vectors does 16 int8 multiply-adds.
#[cfg(any(target_arch = "aarch64", test))]
const MACS_PER_SDOT: u64 = 16;
/// Independent accumulators per loop iteration: enough to cover the `SDOT`
/// latency on the widest cores, which issue four per cycle.
#[cfg(any(target_arch = "aarch64", test))]
const SDOTS_PER_ITERATION: u64 = 12;
/// About 30 ms on a prime core and 150 ms on a little one: long enough to
/// dwarf scheduling jitter, short enough to finish before thermal throttling.
#[cfg(any(target_arch = "aarch64", test))]
const ITERATIONS: u64 = 12_000_000;
/// Unmeasured work before each round. Power-managed kernels (Qualcomm's
/// core_ctl) take idle cores out of scheduling and only bring them back under
/// sustained load, which a model run provides and a cold probe does not.
#[cfg(target_arch = "aarch64")]
const WARMUP_ITERATIONS: u64 = 24_000_000;
/// The best of a few rounds, so a round that shared its cores with another
/// process does not count.
#[cfg(target_arch = "aarch64")]
const ROUNDS: usize = 3;

/// Billions of int8 multiply-adds per second, summed over every thread.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DotThroughput(pub f64);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DotProbe {
    Measured(DotThroughput),
    /// Arm cores without the dot-product extension (32-bit Arm, Cortex-A53,
    /// A73 and older), where MNN's int8 kernels fall back to widening
    /// multiplies several times slower.
    NoDotProduct,
    /// Not Arm, so the int8 kernels MNN runs here are unrelated to `SDOT`.
    OtherArchitecture,
}

/// Runs `threads` workers pinned to `cores` and reports their combined
/// throughput. Workers split the work evenly, the way MNN splits a layer, so a
/// slow core holds back the total exactly as it holds back a layer.
pub fn probe_int8_dot(cores: &[CoreId], threads: NonZeroUsize) -> std::io::Result<DotProbe> {
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return Ok(DotProbe::NoDotProduct);
        }
        let fastest = (0..ROUNDS)
            .map(|_| run_round(cores, threads))
            .collect::<std::io::Result<Vec<Duration>>>()?
            .into_iter()
            .min()
            .expect("at least one round runs");
        Ok(DotProbe::Measured(throughput(threads, fastest)))
    }
    #[cfg(target_arch = "arm")]
    {
        let _ = (cores, threads);
        Ok(DotProbe::NoDotProduct)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    {
        let _ = (cores, threads);
        Ok(DotProbe::OtherArchitecture)
    }
}

#[cfg(any(target_arch = "aarch64", test))]
fn throughput(threads: NonZeroUsize, elapsed: Duration) -> DotThroughput {
    let macs = threads.get() as u64 * ITERATIONS * SDOTS_PER_ITERATION * MACS_PER_SDOT;
    DotThroughput(macs as f64 / elapsed.as_secs_f64() / 1e9)
}

#[cfg(target_arch = "aarch64")]
fn run_round(cores: &[CoreId], threads: NonZeroUsize) -> std::io::Result<Duration> {
    use std::sync::{Arc, Barrier};
    use std::time::Instant;

    let warmed = Arc::new(Barrier::new(threads.get()));
    let workers = (0..threads.get())
        .map(|_| {
            let warmed = Arc::clone(&warmed);
            let cores = cores.to_vec();
            std::thread::spawn(move || -> std::io::Result<(Instant, Instant)> {
                // Pinning only to cores core_ctl has taken out fails with
                // EINVAL, so a failed first attempt is retried once the
                // warm-up load has brought them back.
                let early = pin_current_thread(&cores);
                // SAFETY: the caller checked that the CPU supports dotprod.
                unsafe { sdot_kernel(WARMUP_ITERATIONS) };
                let pinned = early.or_else(|_| pin_current_thread(&cores));
                // Every worker reaches the barrier, even one that failed to
                // pin, so the others are not left waiting for it.
                warmed.wait();
                pinned?;
                // Each worker times itself: a coordinating thread scheduled late
                // after the barrier would start its clock after the work began.
                let started_at = Instant::now();
                unsafe { sdot_kernel(ITERATIONS) };
                Ok((started_at, Instant::now()))
            })
        })
        .collect::<Vec<_>>();
    let spans = workers
        .into_iter()
        .map(|worker| worker.join().expect("probe worker panicked"))
        .collect::<std::io::Result<Vec<_>>>()?;
    let first_start = spans
        .iter()
        .map(|(start, _)| *start)
        .min()
        .expect("at least one worker runs");
    let last_end = spans
        .iter()
        .map(|(_, end)| *end)
        .max()
        .expect("at least one worker runs");
    Ok(last_end - first_start)
}

#[cfg(target_arch = "aarch64")]
fn pin_current_thread(cores: &[CoreId]) -> std::io::Result<()> {
    // SAFETY: cpu_set_t is plain data, CPU_ZERO/CPU_SET only write inside it,
    // and sched_setaffinity reads exactly size_of::<cpu_set_t>() bytes.
    let result = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for core in cores {
            libc::CPU_SET(core.0 as usize, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set)
    };
    if result != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn sdot_kernel(iterations: u64) {
    // SAFETY: touches only the named vector registers and the counter, which
    // are declared as clobbered; no memory or stack access.
    unsafe {
        std::arch::asm!(
            "movi v12.16b, #1",
            "movi v13.16b, #2",
            "2:",
            "sdot v0.4s, v12.16b, v13.16b",
            "sdot v1.4s, v12.16b, v13.16b",
            "sdot v2.4s, v12.16b, v13.16b",
            "sdot v3.4s, v12.16b, v13.16b",
            "sdot v4.4s, v12.16b, v13.16b",
            "sdot v5.4s, v12.16b, v13.16b",
            "sdot v6.4s, v12.16b, v13.16b",
            "sdot v7.4s, v12.16b, v13.16b",
            "sdot v8.4s, v12.16b, v13.16b",
            "sdot v9.4s, v12.16b, v13.16b",
            "sdot v10.4s, v12.16b, v13.16b",
            "sdot v11.4s, v12.16b, v13.16b",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            n = inout(reg) iterations => _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _,
            options(nostack, nomem),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_runs_on_the_build_machine() {
        let cores = [CoreId(0)];
        let probe = probe_int8_dot(&cores, NonZeroUsize::new(2).unwrap()).unwrap();
        if let DotProbe::Measured(throughput) = probe {
            assert!(throughput.0 > 0.0);
        }
    }

    #[test]
    fn throughput_counts_every_thread() {
        let one_second = Duration::from_secs(1);
        let single = throughput(NonZeroUsize::new(1).unwrap(), one_second);
        let quad = throughput(NonZeroUsize::new(4).unwrap(), one_second);
        assert_eq!(
            single.0,
            (ITERATIONS * SDOTS_PER_ITERATION * MACS_PER_SDOT) as f64 / 1e9
        );
        assert_eq!(quad.0, single.0 * 4.0);
    }
}
