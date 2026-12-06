//! Card sends: the asynchronous sender and its admission.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// What a submission does for copies in the card's memory.
/// (`VICTORY_SYNC_JOIN=1`; default off) Appends a `-> COMMON` barrier at the
/// end of `card_sync` and prepends it to the submission's `ExecuteCommandLists`
/// batch (when `VICTORY_RELAY_COPY=1` and `!upcheck::on()`), removing ~16
/// separate `ExecuteCommandLists` calls per frame.
pub(super) fn sync_join_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_JOIN").is_some_and(|v| v == "1"))
}

/// (`VICTORY_ECL_JOIN=1`, default OFF) Merges a `late` submission's joined
/// part `cuts` and trailing `card_check` (`compare`) list into one single
/// `ExecuteCommandLists(&lists)` call instead of issuing a separate WDDM
/// submission packet per cut and for `compare`.
pub(super) fn ecl_join_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ECL_JOIN").is_some_and(|v| v == "1"))
}

/// (`VICTORY_ASYNC_SEND=1`, default OFF) Offloads `late` `ExecuteCommandLists`,
/// `Signal`, `card_sent` and post-submit Class-2 promotion to a dedicated
/// single-thread FIFO sender (`victory-queue-send`) so WDDM submission overhead
/// (~1.8 ms/frame) overlaps with the next submission's CPU preparation.
pub(super) fn async_send_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_SEND").is_some_and(|v| v == "1"))
}

pub(super) struct AsyncSendJob {
    pub(super) lists: Vec<Option<ID3D12CommandList>>,
    pub(super) cuts: Vec<usize>,
    pub(super) compare_at: Option<usize>,
    pub(super) ecl_join: bool,
    pub(super) target: u64,
    pub(super) gpu_owned: Option<(
        Vec<(usize, usize)>,
        Vec<(usize, usize)>,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    )>,
    /// (`VICTORY_CARD_RECORD_SENDER=1`) The sync and compare lists of copies
    /// in the card's memory, to be recorded by the sender into their reserved
    /// slots of `lists` before anything of this job goes to the queue.
    pub(super) card: Option<FrozenCard>,
}

// SAFETY: `ID3D12CommandList` COM interfaces are free-threaded and closed;
// ownership of these refs transfers to the single FIFO `victory-queue-send`
// thread and all underlying allocators/resources stay alive in `Late::Run`
// until after `fence >= target`.
unsafe impl Send for AsyncSendJob {}

pub(super) struct AsyncSendState {
    pub(super) queue: std::collections::VecDeque<AsyncSendJob>,
    pub(super) in_flight: usize,
}

pub(super) static ASYNC_SEND_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static ASYNC_SENDER: OnceLock<std::sync::Arc<(Mutex<AsyncSendState>, std::sync::Condvar)>> = OnceLock::new();

pub(super) fn async_sender() -> &'static std::sync::Arc<(Mutex<AsyncSendState>, std::sync::Condvar)> {
    ASYNC_SENDER.get_or_init(|| {
        let state = std::sync::Arc::new((
            Mutex::new(AsyncSendState {
                queue: std::collections::VecDeque::with_capacity(8),
                in_flight: 0,
            }),
            std::sync::Condvar::new(),
        ));
        let worker_state = state.clone();
        let _ = std::thread::Builder::new().name("victory-queue-send".into()).spawn(move || {
            loop {
                let mut job = {
                    let mut s = worker_state.0.lock().unwrap_or_else(|e| e.into_inner());
                    while s.queue.is_empty() {
                        s = worker_state.1.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                    s.queue.pop_front().unwrap()
                };
                if let Some(host) = host() {
                    // (`VICTORY_CARD_RECORD_SENDER=1`) The card's lists first,
                    // both of them, then the job as it always went: nothing
                    // of it reaches the queue unless both were recorded. The
                    // recording's references go before the signal; the plan
                    // keeps the allocators until the flight has landed.
                    if let Some(card) = job.card.take() {
                        let recording = std::time::Instant::now();
                        if let Err(e) = card.record_into(host, &mut job.lists) {
                            fail(format_args!("{e}"));
                        }
                        drop(card);
                        CARD_SENDER[1].fetch_add(recording.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let (lists, compare) = job.lists.split_at(job.compare_at.unwrap_or(job.lists.len()));
                    // SAFETY: closed lists; single FIFO sender owns `self.queue`
                    // between `flush_async_send()` barriers.
                    let signalled = unsafe {
                        if job.ecl_join {
                            host.queue.ExecuteCommandLists(&job.lists);
                        } else {
                            let mut from = 0;
                            for to in job.cuts.into_iter().chain([lists.len()]) {
                                host.queue.ExecuteCommandLists(&lists[from..to]);
                                from = to;
                            }
                            if !compare.is_empty() {
                                host.queue.ExecuteCommandLists(compare);
                            }
                        }
                        let sig = host.queue.Signal(&host.fence, job.target);
                        if sig.is_ok() {
                            SUBMITTED_FENCE.fetch_max(job.target, Ordering::Release);
                        }
                        sig
                    };
                    awake::sent(&host.device);
                    host.card_sent();
                    if let Err(e) = signalled {
                        fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                    }
                    if let Some((bop_pins, air, back)) = job.gpu_owned {
                        let split = submit_split_on();
                        let t_pin = split.then(std::time::Instant::now);
                        for (at, bytes) in bop_pins {
                            crate::gpu_owned::pin_class4_range(at, bytes, "submit_bop_write");
                        }
                        if let Some(t) = t_pin {
                            CARD_SUB_SPLIT[11].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let t_prom = split.then(std::time::Instant::now);
                        for (shadow, ranges) in &back {
                            if !shadow.carded() || shadow.is_window() {
                                continue;
                            }
                            for &(from, to) in ranges {
                                if !touches(&air, from, to) {
                                    crate::gpu_owned::promote_declared(shadow, from, to);
                                }
                            }
                        }
                        if let Some(t) = t_prom {
                            CARD_SUB_SPLIT[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                }
                let mut s = worker_state.0.lock().unwrap_or_else(|e| e.into_inner());
                s.in_flight -= 1;
                let left = s.in_flight;
                ASYNC_SEND_IN_FLIGHT.store(left, Ordering::Release);
                if left == 0 {
                    worker_state.1.notify_all();
                }
            }
        });
        state
    })
}

pub(super) fn enqueue_async_send(job: AsyncSendJob) {
    let sender = async_sender();
    let mut s = sender.0.lock().unwrap_or_else(|e| e.into_inner());
    s.in_flight += 1;
    ASYNC_SEND_IN_FLIGHT.store(s.in_flight, Ordering::Release);
    s.queue.push_back(job);
    drop(s);
    sender.1.notify_one();
}

/// Waits until any in-flight `VICTORY_ASYNC_SEND=1` submissions have finished
/// calling `ExecuteCommandLists` + `Signal` on `self.queue`. Fast-path atomic
/// load (no lock) when idle or disabled.
pub(super) fn flush_async_send() {
    if ASYNC_SEND_IN_FLIGHT.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(sender) = ASYNC_SENDER.get() else {
        return;
    };
    let mut s = sender.0.lock().unwrap_or_else(|e| e.into_inner());
    while s.in_flight > 0 {
        s = sender.1.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

/// (`VICTORY_CARD_RECORD_SENDER=1`, default off) The sync and compare lists of
/// copies in the card's memory are recorded by the sender
/// (`victory-queue-send`, [`async_send_on`]) just before it sends their
/// submission, not by the submitting thread in `Host::card_before`'s wave.
///
/// Everything up to the reservation of the compare's results stays where it
/// was: what changed, first hashes, the zero flags, the bytes copied into the
/// submission's own memory (final before the job is queued). The sender gets
/// that as owned data ([`FrozenCard`]) and records the two lists into
/// allocators the plan took and keeps until the flight has landed. Any
/// submission that does not meet [`sender_admit`] goes the way it went.
pub(super) fn card_record_sender_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_RECORD_SENDER").is_some_and(|v| v == "1"))
}

/// Why a submission's card lists were recorded on the submitting thread with
/// [`card_record_sender_on`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SenderFallback {
    /// Not sent ahead through the sender (or a diagnostics build).
    NotAsync = 0,
    /// Without `VICTORY_SUBMIT_FAST=1`, whose recording the sender's is.
    NotFast,
    /// `VICTORY_UPCOPY_CHECK=1`: its look is recorded into the sync list.
    Upcheck,
    /// `VICTORY_ASYNC_QUEUE`.
    TwoQueues,
    /// `VICTORY_GPU_PHASE_TIME=1`: its timestamps are in both lists.
    Phase,
    /// A copy with sparse tiles in the submission.
    Sparse,
    /// A sync not joined to the submission's lists (`VICTORY_SYNC_JOIN`,
    /// `VICTORY_RELAY_COPY`, or nothing sent from its own memory): it goes to
    /// the queue at once, from the submitting thread.
    NoJoin,
}

pub(super) const SENDER_FALLBACKS: usize = 7;

impl SenderFallback {
    pub(super) const ALL: [SenderFallback; SENDER_FALLBACKS] = [
        Self::NotAsync,
        Self::NotFast,
        Self::Upcheck,
        Self::TwoQueues,
        Self::Phase,
        Self::Sparse,
        Self::NoJoin,
    ];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::NotAsync => "not sent ahead",
            Self::NotFast => "not fast",
            Self::Upcheck => "upcheck",
            Self::TwoQueues => "two queues",
            Self::Phase => "phase timing",
            Self::Sparse => "sparse",
            Self::NoJoin => "sync not joined",
        }
    }
}

/// What decides whether the sender records a submission's card lists.
#[derive(Clone, Copy, Debug)]
pub(super) struct SenderAdmit {
    /// Sent ahead through the sender: `late && async_send_on()`, not a
    /// diagnostics build (the predicate the enqueue in `Host::submit` uses).
    pub(super) eligible: bool,
    pub(super) fast: bool,
    pub(super) upcheck: bool,
    pub(super) two_queues: bool,
    pub(super) phase: bool,
    pub(super) sparse: bool,
    pub(super) has_sync: bool,
    /// The sync would be joined to the submission's lists.
    pub(super) join_sync: bool,
}

/// Whether the sender may record the card lists of a submission, else the
/// first reason it may not.
pub(super) fn sender_admit(a: &SenderAdmit) -> Result<(), SenderFallback> {
    if !a.eligible {
        Err(SenderFallback::NotAsync)
    } else if !a.fast {
        Err(SenderFallback::NotFast)
    } else if a.upcheck {
        Err(SenderFallback::Upcheck)
    } else if a.two_queues {
        Err(SenderFallback::TwoQueues)
    } else if a.phase {
        Err(SenderFallback::Phase)
    } else if a.sparse {
        Err(SenderFallback::Sparse)
    } else if a.has_sync && !a.join_sync {
        Err(SenderFallback::NoJoin)
    } else {
        Ok(())
    }
}

/// Since the last frame-rate line, with [`card_record_sender_on`]: 0,
/// submissions whose card lists the sender recorded; 1, nanoseconds it spent
/// recording them; then the submissions that fell back, by
/// [`SenderFallback`].
pub(super) static CARD_SENDER: [std::sync::atomic::AtomicU64; 2 + SENDER_FALLBACKS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 + SENDER_FALLBACKS];

pub(super) fn note_sender(admit: Result<(), SenderFallback>) {
    let i = match admit {
        Ok(()) => 0,
        Err(why) => 2 + why as usize,
    };
    CARD_SENDER[i].fetch_add(1, Ordering::Relaxed);
}

/// The frame-rate line's words for [`CARD_SENDER`], which it empties.
pub(super) fn card_sender_line(frames: f64) -> String {
    let taken: [u64; 2 + SENDER_FALLBACKS] = std::array::from_fn(|i| CARD_SENDER[i].swap(0, Ordering::Relaxed));
    let mut text = format!(
        "card lists recorded on the sender per frame (VICTORY_CARD_RECORD_SENDER=1): {:.1} submissions, {:.3} ms recording there | \
         recorded here:",
        taken[0] as f64 / frames,
        taken[1] as f64 / 1e6 / frames
    );
    for why in SenderFallback::ALL {
        text.push_str(&format!(" {} {:.1},", why.name(), taken[2 + why as usize] as f64 / frames));
    }
    text.pop();
    text
}
