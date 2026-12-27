//! How many pictures are analysed at the same time, whose turn is next, and how many may
//! wait.
//!
//! Without a limit, a burst of calls would decode hundreds of pictures at once and take
//! all memory; everyone would then wait longer than if some calls were turned away.
//!
//! Every company has a line of its own, and the lines take turns: a company with one camera
//! waits for one picture of each other company, not for all forty cameras of a big one. When
//! too many wait, the newest picture of the longest line has to go.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use crossbeam_channel::RecvTimeoutError;
use parking_lot::Mutex;
use serde_json::{Value, json};
use tokio::sync::oneshot;

use crate::access::Member;

/// A picture that has waited this long is of no use to a live view any more.
pub const LONGEST_WAIT: Duration = Duration::from_secs(10);

pub struct Load {
    places: Arc<Places>,
    max_queue: usize,
    rejected: AtomicU64,
    avg_ms: Mutex<f32>,
}

/// A picture that has arrived, counted for its company until it is answered.
pub struct Ticket(Option<Share>);

/// The right to analyse one picture; given back when dropped.
pub struct Slot {
    _place: Place,
    _ticket: Option<Ticket>,
}

/// Counts a company's pictures in the building, also when the caller hangs up.
struct Share(Arc<Member>);

impl Share {
    fn take(m: &Arc<Member>, most: usize) -> Option<Self> {
        let share = Share(m.clone());
        let before = m.in_flight.fetch_add(1, Ordering::SeqCst);
        // Over the limit: `share` is dropped here and takes the count back.
        (usize::try_from(before).unwrap_or(usize::MAX) < most).then_some(share)
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

// ---------------------------------------------------------------------------------------
// places and lines

struct Places {
    max: usize,
    lines: Mutex<Lines>,
}

#[derive(Default)]
struct Lines {
    taken: usize,
    /// The next turn is that of the first line. Only while all places are taken.
    lines: VecDeque<Line>,
}

/// Those of one company that wait: its calls, or the cameras the server reads for it.
struct Line {
    owner: String,
    waiting: VecDeque<Waiter>,
}

enum Waiter {
    /// A call; it ends its wait by going away.
    Call(oneshot::Sender<Place>),
    /// The thread of a camera; it waits as long as the camera runs.
    Camera(crossbeam_channel::Sender<Place>),
}

impl Waiter {
    fn is_call(&self) -> bool {
        matches!(self, Self::Call(tx) if !tx.is_closed())
    }

    fn gone(&self) -> bool {
        matches!(self, Self::Call(tx) if tx.is_closed())
    }
}

/// One of the places; whoever is next gets it when it is dropped.
struct Place(Option<Arc<Places>>);

impl Drop for Place {
    fn drop(&mut self) {
        if let Some(places) = self.0.take() {
            places.pass_on();
        }
    }
}

impl Lines {
    fn calls(&self) -> usize {
        self.lines.iter().map(Line::calls).sum()
    }

    /// Whoever has the next turn; the others of that line wait behind all other lines.
    fn next(&mut self) -> Option<Waiter> {
        let mut line = self.lines.pop_front()?;
        let next = line.waiting.pop_front();
        if !line.waiting.is_empty() {
            self.lines.push_back(line);
        }
        next
    }

    fn join(&mut self, owner: &str, call: bool, waiter: Waiter) {
        match self.lines.iter_mut().find(|l| l.owner == owner && l.for_calls() == call) {
            Some(l) => l.waiting.push_back(waiter),
            None => self.lines.push_back(Line { owner: owner.into(), waiting: VecDeque::from([waiter]) }),
        }
    }

    /// Makes room for a call of `owner` by sending away the newest one of the longest line,
    /// unless its own line is (nearly) the longest.
    fn make_room(&mut self, owner: &str) -> bool {
        let own = self.lines.iter().filter(|l| l.owner == owner).map(Line::calls).sum::<usize>();
        let longest = self.lines.iter_mut().max_by_key(|l| l.calls());
        longest.filter(|l| l.calls() > own + 1).is_some_and(|l| l.waiting.pop_back().is_some())
    }
}

impl Line {
    fn calls(&self) -> usize {
        self.waiting.iter().filter(|w| w.is_call()).count()
    }

    fn for_calls(&self) -> bool {
        self.waiting.front().is_some_and(|w| matches!(w, Waiter::Call(_)))
    }
}

impl Places {
    fn new(max: usize) -> Arc<Self> {
        Arc::new(Self { max, lines: Default::default() })
    }

    /// A free place at once, or a place in the line of `owner`. `None`: too many calls wait.
    fn enter<T>(self: &Arc<Self>, owner: &str, max_calls: Option<usize>, waiter: impl FnOnce() -> (Waiter, T)) -> Option<Result<Place, T>> {
        let mut l = self.lines.lock();
        if l.taken < self.max {
            l.taken += 1;
            return Some(Ok(Place(Some(self.clone()))));
        }
        for line in &mut l.lines {
            line.waiting.retain(|w| !w.gone());
        }
        l.lines.retain(|line| !line.waiting.is_empty());
        if max_calls.is_some_and(|max| l.calls() >= max) && !l.make_room(owner) {
            return None;
        }
        let (waiter, turn) = waiter();
        l.join(owner, max_calls.is_some(), waiter);
        Some(Err(turn))
    }

    /// Gives a place that has become free to the next in line.
    fn pass_on(self: &Arc<Self>) {
        loop {
            let next = {
                let mut l = self.lines.lock();
                let Some(next) = l.next() else {
                    l.taken -= 1;
                    return;
                };
                next
            };
            let place = Place(Some(self.clone()));
            let back = match next {
                Waiter::Call(tx) => tx.send(place).err(),
                Waiter::Camera(tx) => tx.try_send(place).err().map(|e| e.into_inner()),
            };
            let Some(mut back) = back else { return };
            // Whoever waited has gone, so the place is still free: now for the next one.
            back.0 = None;
        }
    }
}

impl Load {
    /// `max_parallel == 0`: by the number of CPU cores.
    pub fn new(max_parallel: usize, max_queue: usize) -> Self {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let max_parallel = if max_parallel == 0 { cores.clamp(2, 16) } else { max_parallel.min(256) };
        Self { places: Places::new(max_parallel), max_queue: max_queue.min(10_000), rejected: AtomicU64::new(0), avg_ms: Mutex::new(0.0) }
    }

    fn refuse<T>(&self) -> Option<T> {
        self.rejected.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Lets a picture in before it is read from the connection. `None`: the company
    /// already has half of all places in use; the rest is for the others.
    pub fn ticket(&self, member: Option<&Arc<Member>>) -> Option<Ticket> {
        let Some(m) = member else { return Some(Ticket(None)) };
        match Share::take(m, (self.places.max + self.max_queue).div_ceil(2)) {
            Some(share) => Some(Ticket(Some(share))),
            None => self.refuse(),
        }
    }

    /// Waits for its turn; `None` when too many wait or it takes too long.
    pub async fn slot(&self, ticket: Ticket) -> Option<Slot> {
        let owner = ticket.0.as_ref().map(|s| s.0.id()).unwrap_or_default();
        let place = match self.places.enter(&owner, Some(self.max_queue), || {
            let (tx, rx) = oneshot::channel();
            (Waiter::Call(tx), rx)
        }) {
            Some(Ok(place)) => place,
            Some(Err(turn)) => match tokio::time::timeout(LONGEST_WAIT, turn).await {
                Ok(Ok(place)) => place,
                _ => return self.refuse(),
            },
            None => return self.refuse(),
        };
        Some(Slot { _place: place, _ticket: Some(ticket) })
    }

    /// The same for a camera the server reads itself. Blocking; `None` when `stop` is set.
    pub fn camera_slot(&self, owner: &str, stop: &AtomicBool) -> Option<Slot> {
        let entered = self.places.enter(owner, None, || {
            let (tx, rx) = crossbeam_channel::bounded(1);
            (Waiter::Camera(tx), rx)
        })?;
        let place = match entered {
            Ok(place) => place,
            Err(turn) => loop {
                match turn.recv_timeout(Duration::from_millis(100)) {
                    Ok(place) => break place,
                    Err(RecvTimeoutError::Timeout) if !stop.load(Ordering::SeqCst) => {}
                    Err(_) => return None,
                }
            },
        };
        Some(Slot { _place: place, _ticket: None })
    }

    /// Notes how long a picture took.
    pub fn took(&self, ms: f32) {
        let mut avg = self.avg_ms.lock();
        *avg = if *avg == 0.0 { ms } else { *avg * 0.95 + ms * 0.05 };
    }

    pub fn json(&self) -> Value {
        let (running, waiting) = {
            let l = self.places.lines.lock();
            (l.taken, l.calls())
        };
        json!({
            "running": running,
            "waiting": waiting,
            "max_parallel": self.places.max,
            "max_queue": self.max_queue,
            "rejected": self.rejected.load(Ordering::Relaxed),
            "avg_ms": (*self.avg_ms.lock() * 10.0).round() / 10.0,
        })
    }
}

/// Counts something for as long as it lives (an open stream).
pub struct Counted(Arc<AtomicU32>);

impl Counted {
    pub fn new(n: &Arc<AtomicU32>) -> Self {
        n.fetch_add(1, Ordering::Relaxed);
        Self(n.clone())
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::tests::member;

    async fn enter(load: &Load, member: Option<&Arc<Member>>) -> Option<Slot> {
        load.slot(load.ticket(member)?).await
    }

    /// Waits for a slot in a task, which notes `name` when it gets one and gives it back.
    fn wait(load: &Arc<Load>, who: &Arc<Member>, name: &'static str, order: &Arc<Mutex<Vec<&'static str>>>) -> tokio::task::JoinHandle<()> {
        let (load, who, order) = (load.clone(), who.clone(), order.clone());
        tokio::spawn(async move {
            let slot = enter(&load, Some(&who)).await;
            order.lock().push(if slot.is_some() { name } else { "refused" });
        })
    }

    async fn settle() {
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    #[tokio::test]
    async fn a_full_queue_refuses_and_places_come_back() {
        let load = Arc::new(Load::new(1, 1));
        let first = enter(&load, None).await.expect("free");
        let l2 = load.clone();
        let second = tokio::spawn(async move { enter(&l2, None).await.is_some() });
        settle().await;
        assert!(enter(&load, None).await.is_none(), "one runs, one waits, the third is refused");
        drop(first);
        assert!(second.await.expect("task"), "the waiting one gets the place");
        assert!(enter(&load, None).await.is_some());
        let v = load.json();
        assert_eq!((v["running"].as_u64(), v["waiting"].as_u64(), v["rejected"].as_u64()), (Some(0), Some(0), Some(1)));
    }

    #[tokio::test]
    async fn a_caller_that_hangs_up_while_waiting_leaves_no_trace() {
        let load = Load::new(1, 1);
        let first = enter(&load, None).await.expect("free");
        for _ in 0..3 {
            assert!(tokio::time::timeout(Duration::from_millis(30), enter(&load, None)).await.is_err(), "its place in the line is free again");
            assert_eq!(load.json()["waiting"], 0);
        }
        drop(first);
        assert_eq!(load.json()["running"], 0);
        assert!(enter(&load, None).await.is_some());
    }

    #[tokio::test]
    async fn one_company_gets_at_most_half_of_the_places() {
        let load = Load::new(2, 2);
        let acme = member("acme");
        let held: Vec<_> = (0..2).filter_map(|_| load.ticket(Some(&acme))).collect();
        assert_eq!(held.len(), 2);
        assert!(load.ticket(Some(&acme)).is_none());
        assert!(load.ticket(Some(&member("other"))).is_some() && load.ticket(None).is_some());
        drop(held);
        assert!(load.ticket(Some(&acme)).is_some());
        assert_eq!(acme.in_flight.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn companies_take_turns() {
        let load = Arc::new(Load::new(1, 20));
        let (big, small) = (member("big"), member("small"));
        let running = enter(&load, None).await.expect("free");
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut tasks: Vec<_> = (0..5).map(|_| wait(&load, &big, "big", &order)).collect();
        settle().await;
        tasks.push(wait(&load, &small, "small", &order));
        tasks.push(wait(&load, &small, "small", &order));
        settle().await;
        assert_eq!(load.json()["waiting"], 7);
        drop(running);
        for t in tasks {
            t.await.expect("task");
        }
        assert_eq!(*order.lock(), ["big", "small", "big", "small", "big", "big", "big"]);
        assert_eq!(load.json()["running"], 0);
    }

    #[tokio::test]
    async fn whoever_sends_the_most_is_refused_first() {
        let load = Arc::new(Load::new(1, 4));
        let companies = ["a", "b", "c"].map(member);
        let running = enter(&load, None).await.expect("free");
        let (order, many) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
        // Two of `a` and two of `b` fill the queue; `c` still gets in, a third of `a` does not.
        let mut tasks: Vec<_> = (0..4).map(|n| wait(&load, &companies[n % 2], "in", &many)).collect();
        settle().await;
        tasks.push(wait(&load, &companies[2], "c", &order));
        settle().await;
        assert_eq!(*many.lock(), ["refused"], "the newest of a longest line made room");
        assert!(enter(&load, Some(&companies[0])).await.is_none(), "nobody waits with more than `a` itself");
        drop(running);
        for t in tasks {
            t.await.expect("task");
        }
        assert_eq!((order.lock().clone(), many.lock().iter().filter(|n| **n == "in").count()), (vec!["c"], 3));
    }

    #[tokio::test]
    async fn cameras_of_the_server_wait_like_everyone() {
        let load = Arc::new(Load::new(1, 1));
        let running = enter(&load, None).await.expect("free");
        let stop = Arc::new(AtomicBool::new(false));
        let camera = |name: &'static str| {
            let (load, stop) = (load.clone(), stop.clone());
            std::thread::spawn(move || load.camera_slot(name, &stop).is_some())
        };
        let (first, second) = (camera("acme"), camera(""));
        settle().await;
        let l2 = load.clone();
        let call = tokio::spawn(async move { enter(&l2, None).await.is_some() });
        settle().await;
        assert_eq!(load.json()["waiting"], 1, "cameras do not fill the queue for calls");
        assert!(!first.is_finished() && !second.is_finished());
        drop(running);
        assert!(first.join().expect("thread") && second.join().expect("thread") && call.await.expect("task"));

        let running = enter(&load, None).await.expect("free again");
        let stopped = camera("acme");
        settle().await;
        stop.store(true, Ordering::SeqCst);
        assert!(!stopped.join().expect("thread"), "a camera that is stopped does not wait on");
        drop(running);
        assert_eq!(load.json()["running"], 0, "nobody took the place of the stopped camera");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn no_place_is_ever_lost_or_given_twice() {
        let load = Arc::new(Load::new(3, 1_000));
        let now = Arc::new(AtomicU32::new(0));
        let companies = ["a", "b", "c", "d"].map(member);
        let tasks: Vec<_> = (0..400u64)
            .map(|n| {
                let (load, now, who) = (load.clone(), now.clone(), companies[(n % 4) as usize].clone());
                tokio::spawn(async move {
                    // Every third one hangs up early.
                    let patience = Duration::from_millis(if n % 3 == 0 { n % 7 } else { 5_000 });
                    let Ok(Some(slot)) = tokio::time::timeout(patience, enter(&load, Some(&who))).await else { return 0 };
                    assert!(now.fetch_add(1, Ordering::SeqCst) < 3, "at most three at the same time");
                    tokio::time::sleep(Duration::from_micros(n * 5)).await;
                    now.fetch_sub(1, Ordering::SeqCst);
                    drop(slot);
                    1
                })
            })
            .collect();
        let mut served = 0;
        for t in tasks {
            served += t.await.expect("task");
        }
        assert!(served >= 266, "{served}");
        assert_eq!((load.json()["running"].as_u64(), load.json()["waiting"].as_u64()), (Some(0), Some(0)));
    }
}
