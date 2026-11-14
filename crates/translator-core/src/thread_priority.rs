//! Android runs the foreground app's UI and render threads at a raised
//! priority. Inference at background priority lets them preempt it the moment
//! they wake for a frame, while it still gets every cycle they leave idle.

/// Android's `THREAD_PRIORITY_BACKGROUND`.
#[cfg(target_os = "android")]
const BACKGROUND_NICE: libc::c_int = 10;

/// Holds the calling thread at background priority until dropped. Threads
/// created meanwhile, such as MNN's and slimt's worker pools, inherit it for
/// their whole life.
///
/// Only Android lowers the priority: it lets apps raise a thread's priority
/// back, while desktop Linux's default `RLIMIT_NICE` would leave the thread
/// stuck at background priority once the guard drops.
#[must_use]
pub struct BackgroundPriority {
    #[cfg(target_os = "android")]
    previous: libc::c_int,
}

impl BackgroundPriority {
    pub fn enter() -> Self {
        #[cfg(target_os = "android")]
        {
            let previous = current_nice();
            // A thread already below background priority stays there.
            set_nice(previous.max(BACKGROUND_NICE));
            Self { previous }
        }
        #[cfg(not(target_os = "android"))]
        Self {}
    }
}

impl Drop for BackgroundPriority {
    fn drop(&mut self) {
        #[cfg(target_os = "android")]
        set_nice(self.previous);
    }
}

#[cfg(target_os = "android")]
fn current_nice() -> libc::c_int {
    // getpriority returns -1 both for errors and for nice -1, so only errno
    // tells them apart.
    // SAFETY: __errno returns the calling thread's errno slot, and getpriority
    // only reads scheduler state for the calling thread.
    let nice = unsafe {
        *libc::__errno() = 0;
        libc::getpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t)
    };
    let error = std::io::Error::last_os_error();
    if nice == -1 && error.raw_os_error() != Some(0) {
        panic!("reading the thread priority failed: {error}");
    }
    nice
}

#[cfg(target_os = "android")]
fn set_nice(nice: libc::c_int) {
    // SAFETY: setpriority only changes scheduler state for the calling thread.
    let result =
        unsafe { libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, nice) };
    if result != 0 {
        panic!(
            "setting the thread priority to {nice} failed: {}",
            std::io::Error::last_os_error()
        );
    }
}
