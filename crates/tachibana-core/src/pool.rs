//! Zero-dependency persistent spin-wait thread pool for `tachibana-core`.
//!
//! Replaces per-matmul `std::thread::scope` OS thread creation (`~80–200 µs` per call)
//! with persistent worker threads that briefly spin-wait across consecutive layers of a
//! forward pass (`~1–3 µs` wakeup) before parking on a `Condvar` (0% idle CPU).
//!
//! If multiple caller threads invoke `parallel_for` concurrently (e.g. concurrent chat
//! sessions or `BatchScheduler` workers), contention-free `try_lock` hands the pool to one
//! caller while concurrent callers execute inline on their own threads—preventing nested
//! oversubscription and deadlocks.

#[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
mod imp {
    use std::any::Any;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};

    const SPIN_ITERS: usize = 4096;
    const GEN_MASK: u64 = (1u64 << 48) - 1;

    #[inline]
    fn pack_gen_active(gen: u64, active: usize) -> u64 {
        ((gen & GEN_MASK) << 16) | ((active as u64) & 0xFFFF)
    }

    #[inline]
    fn unpack_gen(packed: u64) -> u64 {
        packed >> 16
    }

    #[inline]
    fn unpack_active(packed: u64) -> usize {
        (packed & 0xFFFF) as usize
    }

    struct Shared {
        /// Packed `(gen << 16) | (active_workers & 0xFFFF)` published atomically per generation so
        /// waking idle workers never observe a different generation's `active_workers`.
        gen_and_active: AtomicU64,
        /// Number of chunks remaining to be claimed in the current job.
        next_chunk: AtomicUsize,
        /// Total chunks in the current job.
        total_chunks: AtomicUsize,
        /// Number of workers that have finished the current generation.
        done_workers: AtomicUsize,
        /// Function pointer + opaque environment pointer valid strictly for the duration of
        /// the current generation (until all `active_workers` increment `done_workers`).
        job_fn: AtomicUsize,
        job_env: AtomicUsize,
        /// First worker panic payload caught during the active generation.
        panic_payload: Mutex<Option<Box<dyn Any + Send>>>,
        /// Set on `WorkPool::drop` so test-scoped pools exit cleanly.
        shutdown: AtomicBool,
        /// Condvar + mutex storing the same packed `(gen << 16) | active` value for cold park/unpark.
        park_mu: Mutex<u64>,
        park_cv: Condvar,
    }

    struct DoneGuard<'a>(&'a Shared);

    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            self.0.done_workers.fetch_add(1, Ordering::Release);
        }
    }

    struct WaitGuard<'a> {
        shared: &'a Shared,
        want_workers: usize,
    }

    impl Drop for WaitGuard<'_> {
        fn drop(&mut self) {
            // Always wait until every active worker exits `func(env, idx)` before returning
            // or unwinding past caller's stack-allocated `env_ptr`.
            while self.shared.done_workers.load(Ordering::Acquire) < self.want_workers {
                std::hint::spin_loop();
            }
        }
    }

    pub struct WorkPool {
        dispatch_lock: Mutex<()>,
        shared: Arc<Shared>,
        n_workers: usize,
        handles: Vec<std::thread::JoinHandle<()>>,
    }

    // Safety: `Shared` holds raw function/env pointers only during active generations where
    // the caller guarantees `F: Fn(usize) + Sync` and `WaitGuard` blocks until every worker finishes.
    unsafe impl Send for WorkPool {}
    unsafe impl Sync for WorkPool {}

    impl Drop for WorkPool {
        fn drop(&mut self) {
            self.shared.shutdown.store(true, Ordering::Release);
            let cur_gen = unpack_gen(self.shared.gen_and_active.load(Ordering::Relaxed));
            let next_gen = cur_gen.wrapping_add(1) & GEN_MASK;
            let packed = pack_gen_active(next_gen, 0);
            {
                let mut pk = self.shared.park_mu.lock().unwrap_or_else(|p| p.into_inner());
                *pk = packed;
                self.shared.gen_and_active.store(packed, Ordering::Release);
                self.shared.park_cv.notify_all();
            }
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }

    impl WorkPool {
        pub fn global() -> &'static WorkPool {
            static POOL: OnceLock<WorkPool> = OnceLock::new();
            POOL.get_or_init(|| {
                let total = std::env::var("TACHIBANA_THREADS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n >= 1)
                    .unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(1)
                            .min(16)
                    });
                Self::new(total)
            })
        }

        fn new(total_threads: usize) -> Self {
            let requested = total_threads.saturating_sub(1).min(u16::MAX as usize);
            let shared = Arc::new(Shared {
                gen_and_active: AtomicU64::new(0),
                next_chunk: AtomicUsize::new(0),
                total_chunks: AtomicUsize::new(0),
                done_workers: AtomicUsize::new(0),
                job_fn: AtomicUsize::new(0),
                job_env: AtomicUsize::new(0),
                panic_payload: Mutex::new(None),
                shutdown: AtomicBool::new(false),
                park_mu: Mutex::new(0),
                park_cv: Condvar::new(),
            });
            let mut handles = Vec::with_capacity(requested);
            let mut spawned = 0usize;
            for _ in 0..requested {
                let sh = shared.clone();
                let wid = spawned;
                match std::thread::Builder::new()
                    .name(format!("tachibana-w{wid}"))
                    .spawn(move || worker_loop(sh, wid))
                {
                    Ok(h) => {
                        handles.push(h);
                        spawned += 1;
                    }
                    Err(_) => break,
                }
            }
            Self { dispatch_lock: Mutex::new(()), shared, n_workers: spawned, handles }
        }

        pub fn max_threads(&self) -> usize {
            self.n_workers + 1
        }

        /// Executes `f(0..n_chunks)` across up to `max_threads` persistent workers plus the
        /// calling thread. Falls back to inline execution if `n_chunks <= 1`, `max_threads <= 1`,
        /// or another caller currently owns the pool.
        #[inline]
        pub fn parallel_for<F>(&self, n_chunks: usize, max_threads: usize, f: F)
        where
            F: Fn(usize) + Sync,
        {
            if n_chunks == 0 {
                return;
            }
            if n_chunks == 1 || max_threads <= 1 || self.n_workers == 0 {
                for i in 0..n_chunks {
                    f(i);
                }
                return;
            }
            let _guard = match self.dispatch_lock.try_lock() {
                Ok(g) => g,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    for i in 0..n_chunks {
                        f(i);
                    }
                    return;
                }
            };

            let clamped_threads = max_threads.min(self.max_threads());
            let want_workers = (clamped_threads.min(n_chunks) - 1).min(self.n_workers);
            if want_workers == 0 {
                for i in 0..n_chunks {
                    f(i);
                }
                return;
            }

            unsafe fn trampoline<F: Fn(usize) + Sync>(env: *const (), idx: usize) {
                let f = &*(env as *const F);
                f(idx);
            }

            let fn_ptr = trampoline::<F> as *const () as usize;
            let env_ptr = (&f as *const F) as usize;

            *self.shared.panic_payload.lock().unwrap_or_else(|p| p.into_inner()) = None;
            self.shared.job_fn.store(fn_ptr, Ordering::Relaxed);
            self.shared.job_env.store(env_ptr, Ordering::Relaxed);
            self.shared.total_chunks.store(n_chunks, Ordering::Relaxed);
            self.shared.next_chunk.store(0, Ordering::Relaxed);
            self.shared.done_workers.store(0, Ordering::Relaxed);

            // Publish packed generation + active worker count with Release ordering so all job fields are visible.
            let cur_gen = unpack_gen(self.shared.gen_and_active.load(Ordering::Relaxed));
            let next_gen = cur_gen.wrapping_add(1) & GEN_MASK;
            let packed = pack_gen_active(next_gen, want_workers);
            {
                let mut pk = self.shared.park_mu.lock().unwrap_or_else(|p| p.into_inner());
                *pk = packed;
                self.shared.gen_and_active.store(packed, Ordering::Release);
                self.shared.park_cv.notify_all();
            }

            let wait_guard = WaitGuard { shared: &self.shared, want_workers };

            // Calling thread dynamically steals chunks alongside workers.
            loop {
                let idx = self.shared.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx >= n_chunks {
                    break;
                }
                f(idx);
            }

            drop(wait_guard);

            if let Some(payload) = self.shared.panic_payload.lock().unwrap_or_else(|p| p.into_inner()).take() {
                std::panic::resume_unwind(payload);
            }
        }
    }

    fn worker_loop(sh: Arc<Shared>, wid: usize) {
        let mut seen_gen = 0u64;
        loop {
            if sh.shutdown.load(Ordering::Acquire) {
                return;
            }
            // Fast spin phase for back-to-back projections in an active token step.
            let mut cur_packed = sh.gen_and_active.load(Ordering::Acquire);
            if unpack_gen(cur_packed) == seen_gen {
                for _ in 0..SPIN_ITERS {
                    std::hint::spin_loop();
                    if sh.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    cur_packed = sh.gen_and_active.load(Ordering::Acquire);
                    if unpack_gen(cur_packed) != seen_gen {
                        break;
                    }
                }
            }
            // Park cleanly on condvar if idle so background CPU drops to 0%.
            if unpack_gen(cur_packed) == seen_gen {
                let mut pk = sh.park_mu.lock().unwrap_or_else(|p| p.into_inner());
                while unpack_gen(*pk) == seen_gen && !sh.shutdown.load(Ordering::Acquire) {
                    pk = sh.park_cv.wait(pk).unwrap_or_else(|p| p.into_inner());
                }
                if sh.shutdown.load(Ordering::Acquire) {
                    return;
                }
                cur_packed = *pk;
            }
            seen_gen = unpack_gen(cur_packed);

            let active = unpack_active(cur_packed);
            if wid >= active {
                continue;
            }
            let _done = DoneGuard(&sh);
            let total = sh.total_chunks.load(Ordering::Relaxed);
            let fn_addr = sh.job_fn.load(Ordering::Relaxed);
            let env_addr = sh.job_env.load(Ordering::Relaxed);
            let func: unsafe fn(*const (), usize) = unsafe { std::mem::transmute(fn_addr) };

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                let idx = sh.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                unsafe { func(env_addr as *const (), idx) };
            }));
            if let Err(payload) = res {
                let mut slot = sh.panic_payload.lock().unwrap_or_else(|p| p.into_inner());
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::AtomicUsize;

        #[test]
        fn parallel_for_concurrent_churn_and_varying_worker_counts() {
            let pool = Arc::new(WorkPool::new(4));
            assert_eq!(pool.max_threads(), 4);

            // Alternate between 1, 2, 3, and 4 threads across rapid & parked generations.
            for iter in 0..200usize {
                let n_chunks = (iter % 17) + 1;
                let max_t = (iter % 4) + 1;
                let hits: Vec<AtomicUsize> = (0..n_chunks).map(|_| AtomicUsize::new(0)).collect();
                pool.parallel_for(n_chunks, max_t, |idx| {
                    hits[idx].fetch_add(1, Ordering::Relaxed);
                });
                for (idx, h) in hits.iter().enumerate() {
                    assert_eq!(h.load(Ordering::Relaxed), 1, "iter {iter} chunk {idx}");
                }
                if iter % 50 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }

            // Concurrent callers safely contend via try_lock and run inline without deadlock.
            let mut callers = Vec::new();
            for tid in 0..6usize {
                let p = pool.clone();
                callers.push(std::thread::spawn(move || {
                    for iter in 0..100usize {
                        let n_chunks = 12;
                        let max_t = ((tid + iter) % 4) + 1;
                        let hits: Vec<AtomicUsize> = (0..n_chunks).map(|_| AtomicUsize::new(0)).collect();
                        p.parallel_for(n_chunks, max_t, |idx| {
                            hits[idx].fetch_add(1, Ordering::Relaxed);
                        });
                        for h in &hits {
                            assert_eq!(h.load(Ordering::Relaxed), 1);
                        }
                    }
                }));
            }
            for c in callers {
                c.join().unwrap();
            }
        }

        #[test]
        fn parallel_for_panic_safety_waits_for_workers_and_recovers_pool() {
            let pool = WorkPool::new(4);

            // Worker or caller panic propagates cleanly after all workers finish touching stack state.
            let completed = AtomicUsize::new(0);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.parallel_for(8, 4, |idx| {
                    if idx == 3 {
                        panic!("intentional test panic");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    completed.fetch_add(1, Ordering::SeqCst);
                });
            }));
            assert!(res.is_err());
            // All non-panicking chunks ran and finished before parallel_for unwound.
            let after_unwind = completed.load(Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(15));
            assert_eq!(completed.load(Ordering::SeqCst), after_unwind);

            // Pool remains healthy and multi-threaded after panic recovery.
            let hits: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
            pool.parallel_for(16, 4, |idx| {
                hits[idx].fetch_add(1, Ordering::Relaxed);
            });
            for h in &hits {
                assert_eq!(h.load(Ordering::Relaxed), 1);
            }
        }
    }
}

#[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
mod imp {
    pub struct WorkPool;
    impl WorkPool {
        pub fn global() -> &'static WorkPool {
            static POOL: WorkPool = WorkPool;
            &POOL
        }
        pub fn max_threads(&self) -> usize {
            1
        }
        #[inline]
        pub fn parallel_for<F>(&self, n_chunks: usize, _max_threads: usize, f: F)
        where
            F: Fn(usize) + Sync,
        {
            for i in 0..n_chunks {
                f(i);
            }
        }
    }
}

pub use imp::WorkPool;
