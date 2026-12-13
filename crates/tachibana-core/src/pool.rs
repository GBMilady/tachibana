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
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    const SPIN_ITERS: usize = 4096;

    struct Shared {
        /// Current generation counter; incremented by dispatcher to wake workers.
        gen: AtomicUsize,
        /// Number of chunks remaining to be claimed in the current job.
        next_chunk: AtomicUsize,
        /// Total chunks in the current job.
        total_chunks: AtomicUsize,
        /// Number of workers that have finished the current generation.
        done_workers: AtomicUsize,
        /// Number of active worker threads participating in the current generation.
        active_workers: AtomicUsize,
        /// Function pointer + opaque environment pointer valid strictly for the duration of
        /// the current generation (until all `active_workers` increment `done_workers`).
        job_fn: AtomicUsize,
        job_env: AtomicUsize,
        /// Condvar + mutex used only for cold park/unpark after `SPIN_ITERS`.
        park_mu: Mutex<usize>,
        park_cv: Condvar,
    }

    pub struct WorkPool {
        dispatch_lock: Mutex<()>,
        shared: Arc<Shared>,
        n_workers: usize,
    }

    // Safety: `Shared` holds raw function/env pointers only during active generations where
    // the caller guarantees `F: Fn(usize) + Sync` and blocks until every worker finishes.
    unsafe impl Send for WorkPool {}
    unsafe impl Sync for WorkPool {}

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
            let n_workers = total_threads.saturating_sub(1);
            let shared = Arc::new(Shared {
                gen: AtomicUsize::new(0),
                next_chunk: AtomicUsize::new(0),
                total_chunks: AtomicUsize::new(0),
                done_workers: AtomicUsize::new(0),
                active_workers: AtomicUsize::new(0),
                job_fn: AtomicUsize::new(0),
                job_env: AtomicUsize::new(0),
                park_mu: Mutex::new(0),
                park_cv: Condvar::new(),
            });
            for wid in 0..n_workers {
                let sh = shared.clone();
                let _ = std::thread::Builder::new()
                    .name(format!("tachibana-w{wid}"))
                    .spawn(move || worker_loop(sh, wid));
            }
            Self { dispatch_lock: Mutex::new(()), shared, n_workers }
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
            let Ok(_guard) = self.dispatch_lock.try_lock() else {
                for i in 0..n_chunks {
                    f(i);
                }
                return;
            };

            let want_workers = (max_threads.min(n_chunks) - 1).min(self.n_workers);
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

            self.shared.job_fn.store(fn_ptr, Ordering::Relaxed);
            self.shared.job_env.store(env_ptr, Ordering::Relaxed);
            self.shared.total_chunks.store(n_chunks, Ordering::Relaxed);
            self.shared.next_chunk.store(0, Ordering::Relaxed);
            self.shared.done_workers.store(0, Ordering::Relaxed);
            self.shared.active_workers.store(want_workers, Ordering::Relaxed);

            // Publish generation with Release ordering so all job fields are visible to workers.
            let next_gen = self.shared.gen.load(Ordering::Relaxed).wrapping_add(1);
            {
                let mut pk = self.shared.park_mu.lock().unwrap_or_else(|p| p.into_inner());
                *pk = next_gen;
                self.shared.gen.store(next_gen, Ordering::Release);
                self.shared.park_cv.notify_all();
            }

            // Calling thread dynamically steals chunks alongside workers.
            loop {
                let idx = self.shared.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx >= n_chunks {
                    break;
                }
                f(idx);
            }

            // Spin until all participating workers complete their final chunk.
            while self.shared.done_workers.load(Ordering::Acquire) < want_workers {
                std::hint::spin_loop();
            }
        }
    }

    fn worker_loop(sh: Arc<Shared>, wid: usize) {
        let mut seen_gen = 0usize;
        loop {
            // Fast spin phase for back-to-back projections in an active token step.
            let mut cur_gen = sh.gen.load(Ordering::Acquire);
            if cur_gen == seen_gen {
                for _ in 0..SPIN_ITERS {
                    std::hint::spin_loop();
                    cur_gen = sh.gen.load(Ordering::Acquire);
                    if cur_gen != seen_gen {
                        break;
                    }
                }
            }
            // Park cleanly on condvar if idle so background CPU drops to 0%.
            if cur_gen == seen_gen {
                let mut pk = sh.park_mu.lock().unwrap_or_else(|p| p.into_inner());
                while *pk == seen_gen {
                    pk = sh.park_cv.wait(pk).unwrap_or_else(|p| p.into_inner());
                }
                cur_gen = *pk;
            }
            seen_gen = cur_gen;

            let active = sh.active_workers.load(Ordering::Acquire);
            if wid >= active {
                continue;
            }
            let total = sh.total_chunks.load(Ordering::Relaxed);
            let fn_addr = sh.job_fn.load(Ordering::Relaxed);
            let env_addr = sh.job_env.load(Ordering::Relaxed);
            let func: unsafe fn(*const (), usize) = unsafe { std::mem::transmute(fn_addr) };
            let env = env_addr as *const ();

            loop {
                let idx = sh.next_chunk.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                unsafe { func(env, idx) };
            }
            sh.done_workers.fetch_add(1, Ordering::Release);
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
