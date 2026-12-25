//! The state machine of conversation-level admission: no I/O, no clock (the
//! caller passes `now`), no lock (the caller holds one).
//!
//! A conversation is named by a key the client sends with every request. A
//! group is the unit the limit counts: a root conversation and every
//! conversation that named it, or one of its members, as its parent. At most
//! `max_active` groups are active; a request of a key nobody knows waits in a
//! FIFO queue for a free slot, while every request of an active group goes
//! through. A group with no request in flight and none parked leaves the
//! active set after `idle_timeout` of silence; its keys are remembered for a
//! while, and a remembered key that comes back is active again at once, past
//! the limit if need be: a turn in the middle of a conversation never waits
//! for a slot. With `overload_hold`, while more than `max_active` groups are
//! active, the new requests of the groups admitted after the first
//! `max_active` (in admission order) are held until the group's rank falls
//! within the limit; a request already running is never touched, and a new
//! request of a group with a request running is not held either (it may be
//! what the running one waits on): a group whose request starts running by
//! any path has its held requests run at once, in arrival order.
//!
//! A held request that reaches its hold limit does not run at once: it
//! stays held and enters the forced FIFO, which lets its requests through
//! in arrival order while fewer than the forced cap of them run (a forced
//! turn runs until its turn ends, by any path). Requests held over the same
//! stretch reach the limit together; let through all at once, they would
//! overload the engine the hold protects. A request in the forced FIFO
//! leaves it as any hold leaves: released when its group ranks within the
//! limit or has a request running (not counted against the cap; a hold of
//! its group running over the body budget is one such case, while its own
//! body is complete before it enters the FIFO), cancelled, or let through
//! past the cap once the caller says its request timeout passed (see
//! [`Core::deadline`]). A held request whose body is still being read at
//! its hold limit does not enter the forced FIFO: it runs at once as a
//! forced turn, taking a place under the forced cap even when the cap is
//! full (see [`Core::hold_limit_mid_body`]).
//!
//! A group has at most `max_group_members` members: a child past that is a
//! conversation of its own (it takes a slot, or waits for one). A group that
//! never served a turn leaves at once when its only request is abandoned or
//! fails (see [`Core::fail_turn`]), so a refused first request does not keep
//! a slot for the idle timeout.
//!
//! A parked request (queued or held) carries a notification handle `T`. Every
//! operation that admits parked requests pushes `(T, Grant)` onto a ready
//! list the caller drains with [`Core::take_ready`].

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, VecDeque},
    ops::Bound,
};

use tokio::time::{Duration, Instant};

/// A group's id: the order of its admission (a reactivated group gets a new
/// one, so it ranks last).
pub(crate) type GroupId = u64;

/// The knobs the state machine reads.
#[derive(Clone, Debug)]
pub(crate) struct CoreConfig {
    /// Most active groups before a new conversation waits (at least 1).
    pub max_active: usize,
    /// Silence after which a group with nothing in flight leaves the active set.
    pub idle_timeout: Duration,
    /// Most new conversations waiting at once; one more is refused.
    pub queue_size: usize,
    /// Hold the new requests of the groups ranked past `max_active`.
    pub overload_hold: bool,
    /// How many expired keys are remembered for reactivation.
    pub expired_memory: usize,
    /// Most members (conversations) in one group (at least 2); a child past
    /// it is handled as a new conversation.
    pub max_group_members: usize,
    /// Most turns let through from the forced FIFO running at once (at
    /// least 1); `None` follows the limit: `max(1, ceil(max_active / 10))`.
    pub max_forced_running: Option<usize>,
}

/// Cumulative counts since start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counters {
    /// New conversations given a slot of their own, at once or from the queue.
    pub admitted: u64,
    /// Conversations attached to the group of an active parent.
    pub attached: u64,
    /// Conversations (keys) that left the active set by inactivity.
    pub expired: u64,
    /// Expired conversations that came back and were active again at once.
    pub reactivated: u64,
    /// New conversations refused because the queue was full.
    pub rejected_queue_full: u64,
    /// New conversations refused after waiting the queue timeout.
    pub rejected_queue_timeout: u64,
    /// New conversations refused because the bodies buffered by the parked
    /// requests reached their budget.
    pub rejected_buffer_full: u64,
    /// Requests held under overload.
    pub held: u64,
    /// Held requests let through from the forced FIFO, which they entered
    /// at the hold limit (with a queued request that turns into a hold past
    /// it), under the forced cap; and held requests let through at once at
    /// the hold limit with their body still being read, taking a place under
    /// the cap even when it is full.
    pub hold_forced: u64,
    /// Held requests let through past the forced cap because their request
    /// timeout passed while they waited (a hold is never a refusal).
    pub hold_timeout_forced: u64,
    /// Held requests let through at once because the bodies buffered by the
    /// parked requests reached their budget (a hold is never a refusal).
    pub hold_buffer_forced: u64,
}

/// The state at one instant, for the admin view and the gauges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Snapshot {
    pub max_active: usize,
    pub active_groups: usize,
    pub active_sessions: usize,
    pub waiting: usize,
    /// Held requests, those in the forced FIFO included.
    pub held: usize,
    /// Held requests past their hold limit, waiting in the forced FIFO.
    pub forced_waiting: usize,
    /// Forced turns not ended yet: let through from the forced FIFO, or at
    /// the hold limit with their body still being read (which may take it
    /// past the cap for a while).
    pub forced_running: usize,
    /// The forced cap now.
    pub max_forced_running: usize,
}

/// What became of an arriving request.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Arrival {
    /// No key: not this gate's request (the layer counts and passes such a
    /// request without taking the lock).
    Keyless,
    /// Runs now; its turn counts against the group until [`Core::end_turn`].
    Enter(GroupId),
    /// A new conversation, parked in the FIFO queue under this id.
    Queued(u64),
    /// A request of a group ranked past the limit, held under this id.
    Held(u64),
    /// A new conversation refused: the queue is full.
    QueueFull,
}

/// A parked request admitted: the group its turn counts against, whether it
/// was held when admitted (a queued request may turn into a hold), and
/// whether it was let through from the forced FIFO (its turn holds a place
/// under the forced cap until [`Core::end_forced`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Grant {
    pub group: GroupId,
    pub held: bool,
    pub forced: bool,
}

/// What a parked request's deadline found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Deadline {
    /// It was queued past its queue timeout: removed and refused.
    Rejected,
    /// It is queued and the queue timeout has not passed: keep waiting.
    StillQueued,
    /// It is held, its hold limit not passed or its place in the forced
    /// FIFO not reached: keep waiting.
    StillHeld,
    /// It was held and is let through now, its turn counted, outside the
    /// forced cap: past its request timeout in the forced FIFO, or over the
    /// body budget.
    Forced(GroupId),
    /// It was admitted before the deadline: its notification is on its way.
    Granted,
}

/// What a parked request's cancellation found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Cancel {
    /// Still parked: removed, nothing else to undo.
    Removed,
    /// Already admitted: the caller holds a turn it must give back with
    /// [`Core::abandon`].
    Granted,
}

struct Group {
    members: Vec<String>,
    /// Requests running (their response not finished).
    inflight: u32,
    /// Requests of this group held under overload.
    holds: u32,
    last_activity: Instant,
    /// A turn of this group has ended without failing at least once.
    served: bool,
    /// Opened by a remembered expired key coming back: if it leaves unserved,
    /// its key is remembered again.
    reactivated: bool,
}

enum ParkedState {
    Queued { key: String, parent: Option<String> },
    Held { group: GroupId },
}

/// Which of a queued request's bounds, both counted from its arrival, had
/// passed by its last deadline: should it turn into a hold, it enters the
/// forced FIFO at once past its hold limit (once the layer has read the
/// request's body and waits on this state machine, a hold never waits for
/// its rank past the hold limit from the arrival; it then waits in the
/// forced FIFO, at most until the request timeout), and runs at once past
/// its request timeout.
#[derive(Clone, Copy, Debug, Default)]
struct Passed {
    hold_limit: bool,
    request_timeout: bool,
}

struct Parked<T> {
    notify: T,
    state: ParkedState,
    /// For a queued request: the bounds that passed while it was queued.
    passed: Passed,
}

pub(crate) struct Core<T> {
    config: CoreConfig,
    next_group: GroupId,
    next_parked: u64,
    /// Every active key and its group.
    sessions: HashMap<String, GroupId>,
    groups: HashMap<GroupId, Group>,
    /// The active groups in admission order.
    order: BTreeSet<GroupId>,
    /// The ids of queued requests, oldest first; an id whose entry is gone or
    /// no longer queued is skipped.
    queue: VecDeque<u64>,
    parked: HashMap<u64, Parked<T>>,
    /// The queued requests by the names they wait on (their own key and
    /// their parent's), so a key made active finds its riders without a scan
    /// of the queue.
    waiting_on: HashMap<String, BTreeSet<u64>>,
    queued_count: usize,
    held_count: usize,
    /// The held requests by group, in rank order: a release visits only the
    /// groups within the limit.
    holds_by_group: BTreeMap<GroupId, BTreeSet<u64>>,
    /// The forced FIFO: held requests past their hold limit, in arrival
    /// order (their ids). Each is still a hold of its group.
    forced_waiting: BTreeSet<u64>,
    /// Forced turns that have not ended: let through from the forced FIFO,
    /// or at the hold limit with their body still being read
    /// ([`Core::hold_limit_mid_body`], which may take it past the cap).
    forced_running: usize,
    /// Remembered expired keys with the generation of their entry in
    /// `expired_order`, so a key forgotten and remembered again is not
    /// forgotten by its older entry.
    expired: HashMap<String, u64>,
    expired_order: VecDeque<(String, u64)>,
    expired_generation: u64,
    ready: Vec<(T, Grant)>,
    counters: Counters,
    /// Ids put on a pass by [`Core::push_waiters`], so a test can pin that
    /// work.
    #[cfg(test)]
    waiter_pushes: std::cell::Cell<usize>,
}

impl<T> Core<T> {
    pub(crate) fn new(mut config: CoreConfig) -> Self {
        config.max_active = config.max_active.max(1);
        config.max_group_members = config.max_group_members.max(2);
        Self {
            config,
            next_group: 1,
            next_parked: 1,
            sessions: HashMap::new(),
            groups: HashMap::new(),
            order: BTreeSet::new(),
            queue: VecDeque::new(),
            parked: HashMap::new(),
            waiting_on: HashMap::new(),
            queued_count: 0,
            held_count: 0,
            holds_by_group: BTreeMap::new(),
            forced_waiting: BTreeSet::new(),
            forced_running: 0,
            expired: HashMap::new(),
            expired_order: VecDeque::new(),
            expired_generation: 0,
            ready: Vec::new(),
            counters: Counters::default(),
            #[cfg(test)]
            waiter_pushes: std::cell::Cell::new(0),
        }
    }

    pub(crate) fn counters(&self) -> Counters {
        self.counters
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            max_active: self.config.max_active,
            active_groups: self.order.len(),
            active_sessions: self.sessions.len(),
            waiting: self.queued_count,
            held: self.held_count,
            forced_waiting: self.forced_waiting.len(),
            forced_running: self.forced_running,
            max_forced_running: self.forced_cap(),
        }
    }

    pub(crate) fn overload_hold(&self) -> bool {
        self.config.overload_hold
    }

    /// Whether `key` is an active conversation.
    #[cfg(test)]
    pub(crate) fn is_active(&self, key: &str) -> bool {
        self.sessions.contains_key(key)
    }

    /// The parked requests admitted since the last call, with their grants.
    pub(crate) fn take_ready(&mut self) -> Vec<(T, Grant)> {
        std::mem::take(&mut self.ready)
    }

    /// A request arrives with its conversation key and its parent's key.
    /// `notify` is called only when the request is parked.
    pub(crate) fn arrive(
        &mut self,
        key: Option<&str>,
        parent: Option<&str>,
        now: Instant,
        notify: impl FnOnce() -> T,
    ) -> Arrival {
        let Some(key) = key else {
            return Arrival::Keyless;
        };
        if let Some(&group) = self.sessions.get(key) {
            return self.enter_or_hold(group, now, notify);
        }
        if let Some(parent) = parent.filter(|parent| *parent != key) {
            if let Some(&group) = self.sessions.get(parent) {
                // A full group takes no more members: the child goes on as a
                // conversation of its own.
                if self.has_room(group) {
                    self.attach(key, group);
                    self.release_riders(&[key], now);
                    return self.enter_or_hold(group, now, notify);
                }
            } else if self.expired.contains_key(parent) {
                // The parent's conversation is back, through its child.
                let group = self.reactivate(parent, now);
                self.attach(key, group);
                self.release_riders(&[parent, key], now);
                return self.enter_or_hold(group, now, notify);
            }
        }
        if self.expired.contains_key(key) {
            let group = self.reactivate(key, now);
            self.release_riders(&[key], now);
            return self.enter_or_hold(group, now, notify);
        }
        // A new conversation: a slot if one is free and nobody waits ahead.
        if self.order.len() < self.config.max_active && self.queued_count == 0 {
            self.counters.admitted += 1;
            let group = self.open_group(key, now);
            return self.enter_or_hold(group, now, notify);
        }
        if self.queued_count >= self.config.queue_size {
            self.counters.rejected_queue_full += 1;
            return Arrival::QueueFull;
        }
        let id = self.park(
            notify(),
            ParkedState::Queued {
                key: key.to_owned(),
                parent: parent.map(str::to_owned),
            },
        );
        self.index_waiter(id, key, parent);
        self.queue.push_back(id);
        self.queued_count += 1;
        Arrival::Queued(id)
    }

    /// A turn of `group` ended (its response finished or was dropped).
    pub(crate) fn end_turn(&mut self, group: GroupId, now: Instant) {
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.inflight = entry.inflight.saturating_sub(1);
            entry.last_activity = now;
            entry.served = true;
        }
    }

    /// A turn of `group` ended with a failure (refused or failed downstream
    /// before it was served). A group that never served a turn and has
    /// nothing else in flight or held leaves at once, as with
    /// [`Core::abandon`]; any other group goes on as after [`Core::end_turn`],
    /// without counting the turn as served.
    pub(crate) fn fail_turn(&mut self, group: GroupId, now: Instant) {
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.inflight = entry.inflight.saturating_sub(1);
            entry.last_activity = now;
            self.drop_if_unserved(group, now);
        }
    }

    /// A forced turn (let through from the forced FIFO, or by
    /// [`Core::hold_limit_mid_body`]) ended by any path, or never ran
    /// (called with [`Core::end_turn`], [`Core::fail_turn`] or
    /// [`Core::abandon`] for its group): its place under the forced cap goes
    /// to the oldest request in the forced FIFO.
    pub(crate) fn end_forced(&mut self, now: Instant) {
        self.forced_running = self.forced_running.saturating_sub(1);
        self.release_forced(now);
    }

    /// Expire the idle groups, then admit what the freed slots allow.
    pub(crate) fn sweep(&mut self, now: Instant) {
        let idle = self.config.idle_timeout;
        let expired: Vec<GroupId> = self
            .groups
            .iter()
            .filter(|(_, group)| {
                group.inflight == 0
                    && group.holds == 0
                    && now.saturating_duration_since(group.last_activity) >= idle
            })
            .map(|(id, _)| *id)
            .collect();
        for id in expired {
            if let Some(group) = self.groups.remove(&id) {
                self.order.remove(&id);
                for member in group.members {
                    self.sessions.remove(&member);
                    self.counters.expired += 1;
                    self.remember_expired(member);
                }
            }
        }
        self.rebalance(now);
    }

    /// Change the limit. Lowering it evicts nobody; raising it admits from the
    /// queue (and releases holds) at once. The forced cap follows it unless
    /// it was set.
    pub(crate) fn set_max_active(&mut self, max_active: usize, now: Instant) {
        self.config.max_active = max_active.max(1);
        self.rebalance(now);
    }

    /// A deadline of parked request `id` passed: `queue_timeout_passed`,
    /// `hold_limit_passed` and `request_timeout_passed` say which of its
    /// bounds, all counted from its arrival, have. A queued request is
    /// refused past the queue timeout. A held one enters the forced FIFO
    /// past the hold limit (and is granted from it at once if the forced cap
    /// has room), and runs past the request timeout even while the FIFO
    /// holds it back (a hold is never a refusal). A queued request is marked
    /// with the bounds that passed, for when it turns into a hold.
    pub(crate) fn deadline(
        &mut self,
        id: u64,
        queue_timeout_passed: bool,
        hold_limit_passed: bool,
        request_timeout_passed: bool,
        now: Instant,
    ) -> Deadline {
        let held_group = match self.parked.get_mut(&id) {
            None => return Deadline::Granted,
            Some(Parked {
                state: ParkedState::Held { group },
                ..
            }) => Some(*group),
            Some(parked) => {
                parked.passed.hold_limit |= hold_limit_passed;
                parked.passed.request_timeout |= request_timeout_passed;
                None
            }
        };
        match held_group {
            None if !queue_timeout_passed => Deadline::StillQueued,
            None => {
                self.unpark(id);
                self.counters.rejected_queue_timeout += 1;
                Deadline::Rejected
            }
            Some(_) if !hold_limit_passed => Deadline::StillHeld,
            Some(group) => {
                if self.forced_waiting.insert(id) {
                    self.release_forced(now);
                    if !self.parked.contains_key(&id) {
                        return Deadline::Granted;
                    }
                }
                if !request_timeout_passed {
                    return Deadline::StillHeld;
                }
                self.unpark(id);
                self.counters.hold_timeout_forced += 1;
                self.start_turn(group, now);
                Deadline::Forced(group)
            }
        }
    }

    /// The bodies buffered by the parked requests reached their budget while
    /// parked request `id` was reading its own. A queued request is refused;
    /// a held one runs now, its turn counted (a hold is never a refusal).
    pub(crate) fn over_budget(&mut self, id: u64, now: Instant) -> Deadline {
        let held_group = match self.parked.get(&id).map(|parked| &parked.state) {
            None => return Deadline::Granted,
            Some(ParkedState::Queued { .. }) => None,
            Some(ParkedState::Held { group }) => Some(*group),
        };
        self.unpark(id);
        match held_group {
            None => {
                self.counters.rejected_buffer_full += 1;
                Deadline::Rejected
            }
            Some(group) => {
                self.counters.hold_buffer_forced += 1;
                self.start_turn(group, now);
                Deadline::Forced(group)
            }
        }
    }

    /// Held request `id` reached its hold limit while the caller was still
    /// reading its body. It does not wait in the forced FIFO: the part read
    /// is held in memory and the rest of the body unread, so the wait would
    /// cost memory and stall its client's upload. It runs now as a forced
    /// turn: counted as let through at the hold limit, and taking a place
    /// under the forced cap even when the cap is full (`forced_running` may
    /// exceed the cap until it ends, and the forced FIFO waits for it), so
    /// the caller ends it with [`Core::end_forced`]. Returns its group, or
    /// `None` when it is no longer held (admitted during the read: its
    /// notification is on its way).
    pub(crate) fn hold_limit_mid_body(&mut self, id: u64, now: Instant) -> Option<GroupId> {
        let group = match self.parked.get(&id).map(|parked| &parked.state) {
            Some(ParkedState::Held { group }) => *group,
            // Only a request held at its arrival reads its body under the
            // hold limit, and a hold never turns back into a queued request.
            Some(ParkedState::Queued { .. }) | None => return None,
        };
        self.unpark(id);
        self.counters.hold_forced += 1;
        self.forced_running += 1;
        self.start_turn(group, now);
        Some(group)
    }

    /// Parked request `id` was cancelled (its client went away). A held
    /// request's group that never served a turn and has nothing else in
    /// flight or held leaves at once, as with [`Core::abandon`].
    pub(crate) fn cancel(&mut self, id: u64, now: Instant) -> Cancel {
        match self.unpark(id) {
            Some(Parked {
                state: ParkedState::Held { group },
                ..
            }) => {
                self.drop_if_unserved(group, now);
                Cancel::Removed
            }
            Some(_) => Cancel::Removed,
            None => Cancel::Granted,
        }
    }

    /// A request admitted from parking never ran: give its turn back. A group
    /// opened for it alone and never served leaves at once and its slot goes
    /// to the next in the queue (a reactivated group's key is remembered
    /// again, so its next turn is active again at once).
    pub(crate) fn abandon(&mut self, group: GroupId, now: Instant) {
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.inflight = entry.inflight.saturating_sub(1);
            self.drop_if_unserved(group, now);
        }
    }

    /// Remove `group` if it is one conversation that never served a turn and
    /// has nothing in flight or held, then hand its slot on. A group opened
    /// by a reactivated key puts that key back among the remembered expired
    /// keys; a new conversation's key is forgotten.
    fn drop_if_unserved(&mut self, group: GroupId, now: Instant) {
        let Some(entry) = self.groups.get(&group) else {
            return;
        };
        if entry.inflight != 0 || entry.holds != 0 || entry.served || entry.members.len() != 1 {
            return;
        }
        if let Some(removed) = self.groups.remove(&group) {
            self.order.remove(&group);
            let reactivated = removed.reactivated;
            for member in removed.members {
                self.sessions.remove(&member);
                if reactivated {
                    self.remember_expired(member);
                }
            }
        }
        self.rebalance(now);
    }

    fn park(&mut self, notify: T, state: ParkedState) -> u64 {
        let id = self.next_parked;
        self.next_parked += 1;
        self.parked.insert(
            id,
            Parked {
                notify,
                state,
                passed: Passed::default(),
            },
        );
        id
    }

    /// Remove parked request `id`, keeping the counts, the waiting index,
    /// the group's hold count and the forced FIFO right; `None` when it is
    /// not parked.
    fn unpark(&mut self, id: u64) -> Option<Parked<T>> {
        let parked = self.parked.remove(&id)?;
        match &parked.state {
            ParkedState::Queued { key, parent } => {
                self.queued_count -= 1;
                self.unindex_waiter(id, key, parent.as_deref());
            }
            ParkedState::Held { group } => {
                self.held_count -= 1;
                self.forced_waiting.remove(&id);
                if let Some(entry) = self.groups.get_mut(group) {
                    entry.holds = entry.holds.saturating_sub(1);
                }
                if let Some(ids) = self.holds_by_group.get_mut(group) {
                    ids.remove(&id);
                    if ids.is_empty() {
                        self.holds_by_group.remove(group);
                    }
                }
            }
        }
        Some(parked)
    }

    /// Park `notify` as a hold of `group` under `id` (a new id, or that of
    /// a queued request just taken out of the queue), keeping the counts and
    /// the group index right.
    fn insert_hold(&mut self, id: u64, notify: T, group: GroupId, now: Instant) {
        self.parked.insert(
            id,
            Parked {
                notify,
                state: ParkedState::Held { group },
                passed: Passed::default(),
            },
        );
        self.holds_by_group.entry(group).or_default().insert(id);
        self.held_count += 1;
        self.counters.held += 1;
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.holds += 1;
            entry.last_activity = now;
        }
    }

    fn open_group(&mut self, key: &str, now: Instant) -> GroupId {
        let id = self.next_group;
        self.next_group += 1;
        self.groups.insert(
            id,
            Group {
                members: vec![key.to_owned()],
                inflight: 0,
                holds: 0,
                last_activity: now,
                served: false,
                reactivated: false,
            },
        );
        self.order.insert(id);
        self.sessions.insert(key.to_owned(), id);
        id
    }

    fn reactivate(&mut self, key: &str, now: Instant) -> GroupId {
        self.expired.remove(key);
        self.counters.reactivated += 1;
        let group = self.open_group(key, now);
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.reactivated = true;
        }
        group
    }

    /// Whether `group` takes one more member.
    fn has_room(&self, group: GroupId) -> bool {
        self.groups
            .get(&group)
            .is_some_and(|entry| entry.members.len() < self.config.max_group_members)
    }

    /// Where a queued request goes now: the group of its own key, or that of
    /// its parent (to attach to, if the group has room); `None` while neither
    /// is active.
    fn rider_group(&self, key: &str, parent: Option<&str>) -> Option<(GroupId, bool)> {
        if let Some(&group) = self.sessions.get(key) {
            return Some((group, false));
        }
        parent
            .and_then(|parent| self.sessions.get(parent).copied())
            .filter(|&group| self.has_room(group))
            .map(|group| (group, true))
    }

    /// Index queued request `id` under its key and its parent's key.
    fn index_waiter(&mut self, id: u64, key: &str, parent: Option<&str>) {
        for name in std::iter::once(key).chain(parent.filter(|parent| *parent != key)) {
            match self.waiting_on.get_mut(name) {
                Some(ids) => {
                    ids.insert(id);
                }
                None => {
                    self.waiting_on
                        .insert(name.to_owned(), BTreeSet::from([id]));
                }
            }
        }
    }

    fn unindex_waiter(&mut self, id: u64, key: &str, parent: Option<&str>) {
        for name in std::iter::once(key).chain(parent.filter(|parent| *parent != key)) {
            if let Some(ids) = self.waiting_on.get_mut(name) {
                ids.remove(&id);
                if ids.is_empty() {
                    self.waiting_on.remove(name);
                }
            }
        }
    }

    fn attach(&mut self, key: &str, group: GroupId) {
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.members.push(key.to_owned());
            self.sessions.insert(key.to_owned(), group);
            self.expired.remove(key);
            self.counters.attached += 1;
        }
    }

    fn remember_expired(&mut self, key: String) {
        if self.config.expired_memory == 0 {
            return;
        }
        self.expired_generation += 1;
        let generation = self.expired_generation;
        self.expired.insert(key.clone(), generation);
        self.expired_order.push_back((key, generation));
        while self.expired_order.len() > self.config.expired_memory {
            if let Some((old, old_generation)) = self.expired_order.pop_front() {
                if self.expired.get(&old) == Some(&old_generation) {
                    self.expired.remove(&old);
                }
            }
        }
    }

    /// The id of the last group within the limit, when more groups than the
    /// limit are active. This walks `max_active` entries of `order` under the
    /// lock, once per keyed arrival while overload hold is on and the groups
    /// outnumber the limit: cheap for a limit in the hundreds; if it grows to
    /// thousands, caching the cutoff at each rebalance is the option.
    fn hold_cutoff(&self) -> Option<GroupId> {
        if self.order.len() <= self.config.max_active {
            return None;
        }
        self.order.iter().nth(self.config.max_active - 1).copied()
    }

    /// Whether a new request of `group` is held: under overload hold, while
    /// the group ranks past the limit and has no request running. A request
    /// of a group with a turn running (one started before the limit fell, or
    /// let through at the hold limit) is likely what that turn waits on (a
    /// subagent's call): holding it frees no engine capacity and stacks one
    /// hold on another, so it runs. The holds a group already has when its
    /// request starts running are released then ([`Core::start_turn`]).
    fn is_held(&self, group: GroupId) -> bool {
        self.config.overload_hold
            && self.hold_cutoff().is_some_and(|cutoff| group > cutoff)
            && self
                .groups
                .get(&group)
                .is_none_or(|entry| entry.inflight == 0)
    }

    /// A request of `group` starts running. If it is the group's only one
    /// (nothing ran before), the group's held requests run too, in arrival
    /// order: a group with a request running is not held (see
    /// [`Core::is_held`]), whatever path started that request (an entry, a
    /// queued request admitted, one let through at the hold limit or over
    /// the body budget), and an earlier hold may be the very request it
    /// waits on.
    fn start_turn(&mut self, group: GroupId, now: Instant) {
        let Some(entry) = self.groups.get_mut(&group) else {
            return;
        };
        entry.inflight += 1;
        entry.last_activity = now;
        if entry.inflight != 1 || entry.holds == 0 {
            return;
        }
        let held: Vec<u64> = self
            .holds_by_group
            .get(&group)
            .map(|ids| ids.iter().copied().collect())
            .unwrap_or_default();
        for id in held {
            self.grant_held(id, group, now);
        }
    }

    /// Count a running request of `group`, without the release of
    /// [`Core::start_turn`]: for a hold whose caller grants every other hold
    /// of the group as well.
    fn count_turn(&mut self, group: GroupId, now: Instant) {
        if let Some(entry) = self.groups.get_mut(&group) {
            entry.inflight += 1;
            entry.last_activity = now;
        }
    }

    fn enter_or_hold(
        &mut self,
        group: GroupId,
        now: Instant,
        notify: impl FnOnce() -> T,
    ) -> Arrival {
        if self.is_held(group) {
            let id = self.next_parked;
            self.next_parked += 1;
            self.insert_hold(id, notify(), group, now);
            return Arrival::Held(id);
        }
        self.start_turn(group, now);
        Arrival::Enter(group)
    }

    /// Admit from the queue while slots are free, then release the holds the
    /// current ranks allow and the forced turns the forced cap allows.
    fn rebalance(&mut self, now: Instant) {
        while self.order.len() < self.config.max_active && self.queued_count > 0 {
            let Some(id) = self.queue.pop_front() else {
                break;
            };
            if !self.is_queued(id) {
                continue;
            }
            let Some(Parked {
                notify,
                state: ParkedState::Queued { key, parent },
                passed,
            }) = self.unpark(id)
            else {
                continue;
            };
            match self.rider_group(&key, parent.as_deref()) {
                // Not reached in practice: a key made active releases its
                // riders at once (`release_riders`), and a full group never
                // regains room. Should it be reached, the request goes in as
                // a rider does, held if its group ranks past the limit.
                Some(place) => {
                    self.admit_rider(id, notify, &key, place, passed, now);
                }
                None => {
                    // A new group within the limit: never held.
                    self.counters.admitted += 1;
                    let group = self.open_group(&key, now);
                    self.start_turn(group, now);
                    self.ready.push((
                        notify,
                        Grant {
                            group,
                            held: false,
                            forced: false,
                        },
                    ));
                }
            }
            self.release_riders(&[&key], now);
        }
        self.compact_queue();
        self.release_holds(now);
        // The forced cap may have grown with the limit.
        self.release_forced(now);
    }

    /// Admit held request `id` into `group`: its turn starts and its
    /// notification goes on the ready list. Every caller grants all the
    /// holds of the group, in arrival order.
    fn grant_held(&mut self, id: u64, group: GroupId, now: Instant) {
        if let Some(parked) = self.unpark(id) {
            self.count_turn(group, now);
            self.ready.push((
                parked.notify,
                Grant {
                    group,
                    held: true,
                    forced: false,
                },
            ));
        }
    }

    fn is_queued(&self, id: u64) -> bool {
        matches!(
            self.parked.get(&id),
            Some(Parked {
                state: ParkedState::Queued { .. },
                ..
            })
        )
    }

    /// Queued requests whose own key or parent became active ride along into
    /// that group, without a slot of their own (held instead if the group is
    /// past the limit under overload). `names` are the keys just made active.
    ///
    /// The riders go in the order passes over the queue would take them (a
    /// rider whose name became active ahead of it in this pass rides in the
    /// same pass, one behind it in the next), but only the entries waiting
    /// on a name made active are visited, through the waiting index.
    fn release_riders(&mut self, names: &[&str], now: Instant) {
        if self.queued_count == 0 {
            return;
        }
        let mut pass = BinaryHeap::new();
        let mut next = BinaryHeap::new();
        for name in names {
            self.push_waiters(name, 0, &mut pass, &mut next);
        }
        loop {
            let Some(Reverse(id)) = pass.pop() else {
                if next.is_empty() {
                    break;
                }
                std::mem::swap(&mut pass, &mut next);
                continue;
            };
            // An id indexed under both its names may come twice.
            let Some(Parked {
                state: ParkedState::Queued { key, parent },
                ..
            }) = self.parked.get(&id)
            else {
                continue;
            };
            let Some((group, attach)) = self.rider_group(key, parent.as_deref()) else {
                continue;
            };
            let Some(Parked {
                notify,
                state: ParkedState::Queued { key, .. },
                passed,
            }) = self.unpark(id)
            else {
                continue;
            };
            self.admit_rider(id, notify, &key, (group, attach), passed, now);
            // The rider's key just became active: whoever waits on it rides
            // too. A key active already had its waiters pushed when it became
            // active (in this call, or a rider of it would not be left), so
            // pushing them again per rider would only repeat that work, n²
            // for n queued requests of one key.
            if attach {
                self.push_waiters(&key, id, &mut pass, &mut next);
            }
        }
        self.compact_queue();
    }

    /// Admit queued request `id`, just unparked, into `group` (where
    /// [`Core::rider_group`] sends it), attaching its `key` first if
    /// `attach`: it runs, or is held if the group ranks past the limit under
    /// overload hold. A hold whose hold limit passed while it was queued
    /// enters the forced FIFO at once; one whose request timeout passed
    /// runs at once.
    fn admit_rider(
        &mut self,
        id: u64,
        notify: T,
        key: &str,
        (group, attach): (GroupId, bool),
        passed: Passed,
        now: Instant,
    ) {
        if attach {
            self.attach(key, group);
        }
        let held = self.is_held(group);
        if held && passed.request_timeout {
            // A hold of no time, past its request timeout: it runs at once,
            // outside the forced cap.
            self.counters.held += 1;
            self.counters.hold_timeout_forced += 1;
            self.start_turn(group, now);
            self.ready.push((
                notify,
                Grant {
                    group,
                    held: true,
                    forced: false,
                },
            ));
        } else if held {
            self.insert_hold(id, notify, group, now);
            if passed.hold_limit {
                // Its hold limit passed while it was queued.
                self.forced_waiting.insert(id);
                self.release_forced(now);
            }
        } else {
            self.start_turn(group, now);
            self.ready.push((
                notify,
                Grant {
                    group,
                    held: false,
                    forced: false,
                },
            ));
        }
    }

    /// Put the queued ids waiting on `name` into this pass (those behind
    /// `position` in the queue) or the next (those ahead of it).
    fn push_waiters(
        &self,
        name: &str,
        position: u64,
        pass: &mut BinaryHeap<Reverse<u64>>,
        next: &mut BinaryHeap<Reverse<u64>>,
    ) {
        if let Some(ids) = self.waiting_on.get(name) {
            #[cfg(test)]
            self.waiter_pushes.set(self.waiter_pushes.get() + ids.len());
            for &id in ids {
                if id > position {
                    pass.push(Reverse(id));
                } else {
                    next.push(Reverse(id));
                }
            }
        }
    }

    fn release_holds(&mut self, now: Instant) {
        if self.held_count == 0 {
            return;
        }
        let cutoff = if self.config.overload_hold {
            self.hold_cutoff()
        } else {
            None
        };
        // Only the groups ranked up to the cutoff, through the group index.
        let upper = cutoff.map_or(Bound::Unbounded, Bound::Included);
        let mut releasable: Vec<(u64, GroupId)> = self
            .holds_by_group
            .range((Bound::Unbounded, upper))
            .flat_map(|(&group, ids)| ids.iter().map(move |&id| (id, group)))
            .collect();
        // In arrival order, as they were parked.
        releasable.sort_unstable();
        for (id, group) in releasable {
            self.grant_held(id, group, now);
        }
    }

    /// The most turns let through from the forced FIFO that run at once.
    fn forced_cap(&self) -> usize {
        self.config
            .max_forced_running
            .unwrap_or_else(|| self.config.max_active.div_ceil(10))
            .max(1)
    }

    /// Let the oldest requests of the forced FIFO through while fewer than
    /// the forced cap of its turns run. Each runs as a turn of its group,
    /// so the group's other holds run with it ([`Core::start_turn`]): they
    /// are requests of a group with a turn running, not counted against the
    /// cap.
    fn release_forced(&mut self, now: Instant) {
        while self.forced_running < self.forced_cap() {
            let Some(id) = self.forced_waiting.pop_first() else {
                break;
            };
            let Some(Parked {
                notify,
                state: ParkedState::Held { group },
                ..
            }) = self.unpark(id)
            else {
                // Only holds enter the forced FIFO, and every exit leaves it.
                continue;
            };
            self.counters.hold_forced += 1;
            self.forced_running += 1;
            self.start_turn(group, now);
            self.ready.push((
                notify,
                Grant {
                    group,
                    held: true,
                    forced: true,
                },
            ));
        }
    }

    /// Drop the queue's stale ids once they outnumber the live ones.
    fn compact_queue(&mut self) {
        if self.queue.len() > 2 * self.queued_count + 64 {
            let mut queue = std::mem::take(&mut self.queue);
            queue.retain(|&id| self.is_queued(id));
            self.queue = queue;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(max_active: usize) -> CoreConfig {
        CoreConfig {
            max_active,
            idle_timeout: Duration::from_secs(300),
            queue_size: 4,
            overload_hold: false,
            expired_memory: 1024,
            max_group_members: 4096,
            max_forced_running: None,
        }
    }

    fn core(max_active: usize) -> Core<&'static str> {
        Core::new(config(max_active))
    }

    fn ready_labels(core: &mut Core<&'static str>) -> Vec<&'static str> {
        core.take_ready()
            .into_iter()
            .map(|(label, _)| label)
            .collect()
    }

    fn enter(arrival: Arrival) -> GroupId {
        match arrival {
            Arrival::Enter(group) => group,
            other => panic!("expected Enter, got {other:?}"),
        }
    }

    fn held(arrival: Arrival) -> u64 {
        match arrival {
            Arrival::Held(id) => id,
            other => panic!("expected Held, got {other:?}"),
        }
    }

    #[test]
    fn keyless_requests_pass() {
        let mut core = core(1);
        let now = Instant::now();
        assert_eq!(core.arrive(None, None, now, || "x"), Arrival::Keyless);
        assert_eq!(core.counters(), Counters::default());
        assert_eq!(core.snapshot().active_groups, 0);
    }

    #[test]
    fn within_the_limit_conversations_enter_and_their_turns_pass() {
        let mut core = core(2);
        let now = Instant::now();
        let a = enter(core.arrive(Some("a"), None, now, || "a1"));
        let b = enter(core.arrive(Some("b"), None, now, || "b1"));
        assert_ne!(a, b);
        // A second turn of an active conversation never waits.
        assert_eq!(enter(core.arrive(Some("a"), None, now, || "a2")), a);
        let snapshot = core.snapshot();
        assert_eq!(snapshot.active_groups, 2);
        assert_eq!(snapshot.active_sessions, 2);
        assert_eq!(core.counters().admitted, 2);
    }

    #[test]
    fn past_the_limit_new_conversations_wait_in_fifo_order() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b"),
            Arrival::Queued(_)
        ));
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c"),
            Arrival::Queued(_)
        ));
        assert_eq!(core.snapshot().waiting, 2);
        // An active conversation's turn still passes.
        enter(core.arrive(Some("a"), None, t0, || "a2"));
        core.end_turn(a, t0);
        core.end_turn(a, t0);
        // Not idle long enough: nothing moves.
        core.sweep(t0 + Duration::from_secs(299));
        assert!(core.take_ready().is_empty());
        // "a" expires: "b", the first in line, takes the slot; "c" keeps waiting.
        core.sweep(t0 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["b"]);
        let snapshot = core.snapshot();
        assert_eq!(snapshot.waiting, 1);
        assert_eq!(snapshot.active_groups, 1);
        assert_eq!(core.counters().expired, 1);
    }

    #[test]
    fn a_new_conversation_waits_behind_the_queue_even_with_a_free_slot() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b"),
            Arrival::Queued(_)
        ));
        core.end_turn(a, t0);
        // A defensive check, not a real race: every path that frees a slot
        // rebalances under the same lock, so a free slot with requests in
        // the queue never meets an arrival in practice. The state is built
        // by hand here (the slot freed without the rebalance), and a
        // newcomer still queues behind "b" instead of taking it.
        core.groups.clear();
        core.order.clear();
        core.sessions.clear();
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c"),
            Arrival::Queued(_)
        ));
        core.sweep(t0);
        assert_eq!(ready_labels(&mut core), vec!["b"]);
    }

    #[test]
    fn a_full_queue_refuses_at_once() {
        let mut core = core(1);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        for key in ["b", "c", "d", "e"] {
            assert!(matches!(
                core.arrive(Some(key), None, now, || "w"),
                Arrival::Queued(_)
            ));
        }
        assert_eq!(
            core.arrive(Some("f"), None, now, || "f"),
            Arrival::QueueFull
        );
        assert_eq!(core.counters().rejected_queue_full, 1);
    }

    #[test]
    fn a_queued_request_past_its_deadline_is_refused() {
        let mut core = core(1);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        let Arrival::Queued(id) = core.arrive(Some("b"), None, now, || "b") else {
            panic!("expected Queued");
        };
        assert_eq!(
            core.deadline(id, false, true, false, now),
            Deadline::StillQueued
        );
        assert_eq!(
            core.deadline(id, true, true, false, now),
            Deadline::Rejected
        );
        assert_eq!(core.counters().rejected_queue_timeout, 1);
        assert_eq!(core.snapshot().waiting, 0);
        // Its slot in line is gone: the next sweep admits nobody for it.
        core.set_max_active(2, now);
        assert!(core.take_ready().is_empty());
    }

    #[test]
    fn a_cancelled_waiter_leaves_the_queue() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let Arrival::Queued(b) = core.arrive(Some("b"), None, t0, || "b") else {
            panic!("expected Queued");
        };
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c"),
            Arrival::Queued(_)
        ));
        assert_eq!(core.cancel(b, t0), Cancel::Removed);
        assert_eq!(core.snapshot().waiting, 1);
        core.end_turn(a, t0);
        core.sweep(t0 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["c"]);
        // "b" never got a group.
        assert!(!core.sessions.contains_key("b"));
    }

    #[test]
    fn a_waiter_cancelled_after_its_grant_gives_the_slot_back() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let Arrival::Queued(b) = core.arrive(Some("b"), None, t0, || "b") else {
            panic!("expected Queued");
        };
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c"),
            Arrival::Queued(_)
        ));
        core.end_turn(a, t0);
        let t1 = t0 + Duration::from_secs(300);
        core.sweep(t1);
        let ready = core.take_ready();
        assert_eq!(ready.len(), 1);
        let group_b = ready[0].1.group;
        assert_eq!(core.cancel(b, t1), Cancel::Granted);
        core.abandon(group_b, t1);
        // "b" never ran: its group is gone at once and "c" takes the slot.
        assert!(!core.sessions.contains_key("b"));
        assert_eq!(ready_labels(&mut core), vec!["c"]);
    }

    #[test]
    fn children_and_grandchildren_join_the_root_group() {
        let mut core = core(1);
        let now = Instant::now();
        let root = enter(core.arrive(Some("root"), None, now, || "r"));
        // The limit is reached, yet the child and the grandchild pass.
        assert_eq!(
            enter(core.arrive(Some("child"), Some("root"), now, || "c")),
            root
        );
        assert_eq!(
            enter(core.arrive(Some("grand"), Some("child"), now, || "g")),
            root
        );
        let snapshot = core.snapshot();
        assert_eq!(snapshot.active_groups, 1);
        assert_eq!(snapshot.active_sessions, 3);
        assert_eq!(core.counters().attached, 2);
        // A stranger waits.
        assert!(matches!(
            core.arrive(Some("x"), None, now, || "x"),
            Arrival::Queued(_)
        ));
    }

    #[test]
    fn a_group_stays_active_while_any_member_is_busy() {
        let mut core = core(1);
        let t0 = Instant::now();
        let root = enter(core.arrive(Some("root"), None, t0, || "r"));
        core.end_turn(root, t0);
        let t1 = t0 + Duration::from_secs(200);
        enter(core.arrive(Some("child"), Some("root"), t1, || "c"));
        // The root has been quiet for 300 s but its child is running.
        core.sweep(t0 + Duration::from_secs(400));
        assert_eq!(core.snapshot().active_groups, 1);
        core.end_turn(root, t1 + Duration::from_secs(250));
        core.sweep(t1 + Duration::from_secs(549));
        assert_eq!(core.snapshot().active_groups, 1);
        core.sweep(t1 + Duration::from_secs(550));
        assert_eq!(core.snapshot().active_groups, 0);
        assert_eq!(core.counters().expired, 2);
    }

    #[test]
    fn an_expired_conversation_returns_at_once_past_the_limit() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        core.end_turn(a, t0);
        let t1 = t0 + Duration::from_secs(300);
        core.sweep(t1);
        enter(core.arrive(Some("b"), None, t1, || "b"));
        // "a" comes back while "b" holds the only slot: active again at once.
        let a2 = enter(core.arrive(Some("a"), None, t1, || "a"));
        assert_ne!(a2, a);
        assert_eq!(core.snapshot().active_groups, 2);
        assert_eq!(core.counters().reactivated, 1);
        // A stranger still waits.
        assert!(matches!(
            core.arrive(Some("c"), None, t1, || "c"),
            Arrival::Queued(_)
        ));
    }

    #[test]
    fn a_child_of_an_expired_parent_brings_the_parent_back() {
        let mut core = core(1);
        let t0 = Instant::now();
        let p = enter(core.arrive(Some("p"), None, t0, || "p"));
        core.end_turn(p, t0);
        let t1 = t0 + Duration::from_secs(300);
        core.sweep(t1);
        enter(core.arrive(Some("b"), None, t1, || "b"));
        let group = enter(core.arrive(Some("child"), Some("p"), t1, || "c"));
        assert_eq!(core.sessions.get("p"), Some(&group));
        assert_eq!(core.counters().reactivated, 1);
        assert_eq!(core.counters().attached, 1);
    }

    #[test]
    fn the_expired_memory_is_bounded() {
        let mut config = config(1);
        config.expired_memory = 2;
        let mut core: Core<&'static str> = Core::new(config);
        let mut now = Instant::now();
        for key in ["a", "b", "c"] {
            let group = enter(core.arrive(Some(key), None, now, || "k"));
            core.end_turn(group, now);
            now += Duration::from_secs(300);
            core.sweep(now);
        }
        // "a" was forgotten: it is a new conversation again.
        assert!(!core.expired.contains_key("a"));
        assert!(core.expired.contains_key("b"));
        assert!(core.expired.contains_key("c"));
    }

    #[test]
    fn duplicate_first_requests_ride_along_with_the_first() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b1"),
            Arrival::Queued(_)
        ));
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b2"),
            Arrival::Queued(_)
        ));
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c"),
            Arrival::Queued(_)
        ));
        core.end_turn(a, t0);
        core.sweep(t0 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["b1", "b2"]);
        assert_eq!(core.snapshot().waiting, 1);
        assert_eq!(core.counters().admitted, 2);
    }

    /// Many queued first requests of one conversation ride in arrival order
    /// once it is admitted, and its waiters are put on a pass once, as the
    /// key becomes active: a rider whose key was active already adds none,
    /// so the work stays linear in the riders.
    #[test]
    fn many_first_requests_of_one_conversation_ride_in_arrival_order() {
        const RIDERS: usize = 256;
        let mut config = config(1);
        config.queue_size = RIDERS;
        let mut core: Core<usize> = Core::new(config);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || 0));
        for label in 1..=RIDERS {
            assert!(matches!(
                core.arrive(Some("b"), None, t0, || label),
                Arrival::Queued(_)
            ));
        }
        core.end_turn(a, t0);
        core.sweep(t0 + Duration::from_secs(300));
        let labels: Vec<usize> = core
            .take_ready()
            .into_iter()
            .map(|(label, _)| label)
            .collect();
        assert_eq!(labels, (1..=RIDERS).collect::<Vec<_>>());
        assert_eq!(core.snapshot().waiting, 0);
        assert_eq!(core.snapshot().active_groups, 1);
        assert!(core.waiting_on.is_empty());
        // The first takes the slot; the other riders are pushed once.
        assert_eq!(core.waiter_pushes.get(), RIDERS - 1);
    }

    #[test]
    fn a_queued_child_rides_along_when_its_parent_is_admitted_elsewhere() {
        let mut core = core(1);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        // "x" queued with an unknown parent "p".
        assert!(matches!(
            core.arrive(Some("x"), Some("p"), now, || "x"),
            Arrival::Queued(_)
        ));
        // "p" comes back from expiry through another request: "x" follows it.
        core.remember_expired("p".to_owned());
        enter(core.arrive(Some("p"), None, now, || "p"));
        assert_eq!(ready_labels(&mut core), vec!["x"]);
        assert_eq!(core.sessions.get("x"), core.sessions.get("p"));
    }

    #[test]
    fn raising_the_limit_admits_from_the_queue_at_once() {
        let mut core = core(1);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        for key in ["b", "c", "d"] {
            assert!(matches!(
                core.arrive(Some(key), None, now, || key),
                Arrival::Queued(_)
            ));
        }
        core.set_max_active(3, now);
        assert_eq!(ready_labels(&mut core), vec!["b", "c"]);
        assert_eq!(core.snapshot().waiting, 1);
        assert_eq!(core.snapshot().max_active, 3);
    }

    #[test]
    fn lowering_the_limit_evicts_nobody_and_blocks_newcomers() {
        let mut core = core(3);
        let now = Instant::now();
        let a = enter(core.arrive(Some("a"), None, now, || "a"));
        enter(core.arrive(Some("b"), None, now, || "b"));
        enter(core.arrive(Some("c"), None, now, || "c"));
        core.set_max_active(1, now);
        assert_eq!(core.snapshot().active_groups, 3);
        // Their turns pass (no overload hold here).
        assert_eq!(enter(core.arrive(Some("a"), None, now, || "a")), a);
        enter(core.arrive(Some("c"), None, now, || "c"));
        assert!(matches!(
            core.arrive(Some("d"), None, now, || "d"),
            Arrival::Queued(_)
        ));
    }

    #[test]
    fn overload_hold_holds_the_late_groups_and_releases_them_in_rank() {
        let mut config = config(3);
        config.overload_hold = true;
        let mut core: Core<&'static str> = Core::new(config);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        let c = enter(core.arrive(Some("c"), None, t0, || "c"));
        for group in [a, b, c] {
            core.end_turn(group, t0);
        }
        core.set_max_active(1, t0);
        // Over the limit: the first-admitted group passes, the others hold.
        enter(core.arrive(Some("a"), None, t0, || "a2"));
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b2"),
            Arrival::Held(_)
        ));
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c2"),
            Arrival::Held(_)
        ));
        // A child of a held group is held too.
        assert!(matches!(
            core.arrive(Some("c-child"), Some("c"), t0, || "cc"),
            Arrival::Held(_)
        ));
        assert_eq!(core.snapshot().held, 3);
        assert_eq!(core.counters().held, 3);
        // Held groups do not expire while they wait.
        core.sweep(t0 + Duration::from_secs(1000));
        assert_eq!(core.snapshot().active_groups, 3);
        assert!(core.take_ready().is_empty());
        // "a" finishes and expires: "b" ranks first now and is released.
        core.end_turn(a, t0 + Duration::from_secs(1000));
        core.sweep(t0 + Duration::from_secs(1300));
        assert_eq!(ready_labels(&mut core), vec!["b2"]);
        assert_eq!(core.snapshot().held, 2);
        // Raising the limit releases the rest.
        core.set_max_active(2, t0 + Duration::from_secs(1300));
        assert_eq!(ready_labels(&mut core), vec!["c2", "cc"]);
        assert_eq!(core.snapshot().held, 0);
    }

    #[test]
    fn overload_hold_puts_a_reactivated_conversation_last() {
        let mut config = config(1);
        config.overload_hold = true;
        let mut core: Core<&'static str> = Core::new(config);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        core.end_turn(a, t0);
        let t1 = t0 + Duration::from_secs(300);
        core.sweep(t1);
        enter(core.arrive(Some("b"), None, t1, || "b"));
        // "a" is active again at once, ranked after "b": its request is held.
        assert!(matches!(
            core.arrive(Some("a"), None, t1, || "a2"),
            Arrival::Held(_)
        ));
        assert_eq!(core.counters().reactivated, 1);
        assert_eq!(core.snapshot().active_groups, 2);
    }

    #[test]
    fn a_held_request_is_forced_through_after_the_hold_limit() {
        let mut config = config(1);
        config.overload_hold = true;
        let mut core: Core<&'static str> = Core::new(config);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        core.set_max_active(2, now);
        let b = enter(core.arrive(Some("b"), None, now, || "b"));
        core.end_turn(b, now);
        core.set_max_active(1, now);
        let Arrival::Held(id) = core.arrive(Some("b"), None, now, || "b2") else {
            panic!("expected Held");
        };
        // The queue timeout does not apply to a hold.
        assert_eq!(
            core.deadline(id, true, false, false, now),
            Deadline::StillHeld
        );
        // At the hold limit it enters the forced FIFO, and the forced cap
        // has room: it is granted at once, as a forced turn.
        assert_eq!(core.deadline(id, true, true, false, now), Deadline::Granted);
        assert_eq!(
            core.take_ready(),
            vec![(
                "b2",
                Grant {
                    group: b,
                    held: true,
                    forced: true
                }
            )]
        );
        assert_eq!(core.counters().hold_forced, 1);
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.held,
                snapshot.forced_waiting,
                snapshot.forced_running
            ),
            (0, 0, 1)
        );
    }

    #[test]
    fn without_overload_hold_turns_pass_past_the_limit() {
        let mut core = core(2);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        enter(core.arrive(Some("b"), None, now, || "b"));
        core.set_max_active(1, now);
        enter(core.arrive(Some("b"), None, now, || "b"));
        assert_eq!(core.snapshot().held, 0);
    }

    #[test]
    fn a_cancelled_hold_does_not_pin_its_group() {
        let mut config = config(1);
        config.overload_hold = true;
        let mut core: Core<&'static str> = Core::new(config);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        core.set_max_active(2, t0);
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.end_turn(b, t0);
        core.set_max_active(1, t0);
        let Arrival::Held(id) = core.arrive(Some("b"), None, t0, || "b2") else {
            panic!("expected Held");
        };
        assert_eq!(core.cancel(id, t0), Cancel::Removed);
        assert_eq!(core.snapshot().held, 0);
        // With no hold left, "b" can expire like any idle group.
        core.sweep(t0 + Duration::from_secs(300));
        assert_eq!(core.snapshot().active_groups, 1);
        assert!(core.sessions.contains_key("a"));
    }

    fn overload_core(max_active: usize) -> Core<&'static str> {
        let mut config = config(max_active);
        config.overload_hold = true;
        Core::new(config)
    }

    /// Four groups admitted, the bound lowered to two: the holds of the late
    /// groups are released one by one, in admission order, as earlier groups
    /// finish and expire.
    #[test]
    fn overload_hold_releases_late_groups_in_admission_order() {
        let mut core = overload_core(4);
        let t0 = Instant::now();
        let mut groups = Vec::new();
        for key in ["a", "b", "c", "d"] {
            let group = enter(core.arrive(Some(key), None, t0, || "x"));
            core.end_turn(group, t0);
            groups.push(group);
        }
        core.set_max_active(2, t0);
        // "a" and "b" rank within the bound and run; "c" and "d" are held.
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        assert!(matches!(
            core.arrive(Some("c"), None, t0, || "c"),
            Arrival::Held(_)
        ));
        assert!(matches!(
            core.arrive(Some("d"), None, t0, || "d"),
            Arrival::Held(_)
        ));
        // A new conversation queues: the active count is past the bound.
        assert!(matches!(
            core.arrive(Some("e"), None, t0, || "e"),
            Arrival::Queued(_)
        ));
        assert_eq!(core.snapshot().held, 2);
        assert_eq!(core.snapshot().waiting, 1);

        let t1 = t0 + Duration::from_secs(10);
        core.end_turn(a, t1);
        core.sweep(t1 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["c"]);
        assert_eq!(core.snapshot().held, 1);
        assert_eq!(
            core.snapshot().waiting,
            1,
            "three active, bound two: e still waits"
        );

        core.end_turn(b, t1);
        core.sweep(t1 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["d"]);
        assert_eq!(core.snapshot().held, 0);
        assert_eq!(core.snapshot().active_groups, 2);
        assert_eq!(core.snapshot().waiting, 1);
        let _ = groups;
    }

    /// An idle late group expires like any other, and its expiry does not
    /// promote anybody past an earlier group.
    #[test]
    fn overload_hold_lets_an_idle_late_group_expire() {
        let mut core = overload_core(3);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        let c = enter(core.arrive(Some("c"), None, t0, || "c"));
        core.end_turn(b, t0);
        core.end_turn(c, t0);
        core.set_max_active(1, t0);
        // "c" goes quiet and expires; "b" is still past the bound.
        let t1 = t0 + Duration::from_secs(100);
        enter(core.arrive(Some("a"), None, t1, || "a"));
        let Arrival::Held(_) = core.arrive(Some("b"), None, t1, || "b") else {
            panic!("expected Held");
        };
        core.sweep(t0 + Duration::from_secs(300));
        assert!(!core.sessions.contains_key("c"));
        assert!(
            core.take_ready().is_empty(),
            "b ranks second of two, bound one"
        );
        assert_eq!(core.snapshot().held, 1);
        // "a" finishes both turns and expires: "b" is first now.
        core.end_turn(a, t1);
        core.end_turn(a, t1);
        core.sweep(t1 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["b"]);
    }

    /// A running turn of a group that falls past the bound is never touched:
    /// it ends normally and only the group's next request is held.
    #[test]
    fn overload_hold_never_touches_a_running_turn() {
        let mut core = overload_core(2);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.set_max_active(1, t0);
        assert_eq!(core.groups[&b].inflight, 1);
        core.end_turn(b, t0);
        assert_eq!(core.groups[&b].inflight, 0);
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b2"),
            Arrival::Held(_)
        ));
    }

    /// Holds do not count against the queue's size.
    #[test]
    fn holds_do_not_fill_the_queue() {
        let mut config = config(2);
        config.overload_hold = true;
        config.queue_size = 1;
        let mut core: Core<&'static str> = Core::new(config);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.end_turn(b, t0);
        core.set_max_active(1, t0);
        for _ in 0..3 {
            assert!(matches!(
                core.arrive(Some("b"), None, t0, || "b"),
                Arrival::Held(_)
            ));
        }
        assert!(matches!(
            core.arrive(Some("n1"), None, t0, || "n1"),
            Arrival::Queued(_)
        ));
        assert_eq!(
            core.arrive(Some("n2"), None, t0, || "n2"),
            Arrival::QueueFull
        );
    }

    /// A new conversation whose only turn failed leaves at once and its slot
    /// goes to the next in line; a served group keeps its slot.
    #[test]
    fn a_failed_first_turn_gives_the_slot_back() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        assert!(matches!(
            core.arrive(Some("b"), None, t0, || "b"),
            Arrival::Queued(_)
        ));
        core.fail_turn(a, t0);
        assert!(!core.sessions.contains_key("a"));
        assert!(
            !core.expired.contains_key("a"),
            "a new key is not remembered"
        );
        assert_eq!(ready_labels(&mut core), vec!["b"]);
        let b = *core.sessions.get("b").unwrap();
        core.end_turn(b, t0);
        // "b" was served: a failed turn later keeps its group.
        enter(core.arrive(Some("b"), None, t0, || "b2"));
        core.fail_turn(b, t0);
        assert_eq!(core.snapshot().active_groups, 1);
        assert!(core.sessions.contains_key("b"));
    }

    /// A failed turn leaves the group while another turn runs, and a group
    /// with two members is never dropped by it.
    #[test]
    fn a_failed_turn_keeps_a_busy_or_shared_group() {
        let mut core = core(2);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        enter(core.arrive(Some("a"), None, t0, || "a2"));
        core.fail_turn(a, t0);
        assert!(core.sessions.contains_key("a"), "a second turn still runs");
        core.fail_turn(a, t0);
        assert!(
            !core.sessions.contains_key("a"),
            "no turn of it ever served"
        );
        let r = enter(core.arrive(Some("r"), None, t0, || "r"));
        enter(core.arrive(Some("r-child"), Some("r"), t0, || "c"));
        core.fail_turn(r, t0);
        core.fail_turn(r, t0);
        assert!(core.sessions.contains_key("r"));
    }

    /// A reactivated conversation whose turn fails, or whose request is
    /// abandoned, is remembered again: its next turn does not wait.
    #[test]
    fn a_reactivated_group_dropped_unserved_is_remembered_again() {
        let mut config = config(1);
        config.overload_hold = true;
        let mut core: Core<&'static str> = Core::new(config);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        core.end_turn(a, t0);
        let t1 = t0 + Duration::from_secs(300);
        core.sweep(t1);
        let b = enter(core.arrive(Some("b"), None, t1, || "b"));
        // "a" comes back past the limit and is held; its hold is released
        // and the request then abandoned.
        let Arrival::Held(_) = core.arrive(Some("a"), None, t1, || "a2") else {
            panic!("expected Held");
        };
        core.set_max_active(2, t1);
        let ready = core.take_ready();
        assert_eq!(ready.len(), 1);
        let a2 = ready[0].1.group;
        core.abandon(a2, t1);
        assert!(!core.sessions.contains_key("a"));
        assert!(
            core.expired.contains_key("a"),
            "abandoned: remembered again"
        );
        core.set_max_active(1, t1);
        // Back once more, at the limit: active again at once, past it.
        let a3 = match core.arrive(Some("a"), None, t1, || "a3") {
            Arrival::Held(_) => *core.sessions.get("a").unwrap(),
            Arrival::Enter(group) => group,
            other => panic!("expected the key to be active again, got {other:?}"),
        };
        assert_eq!(core.counters().reactivated, 2);
        // Without overload hold, a failed turn does the same.
        let mut core = self::core(1);
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        core.end_turn(a, t0);
        core.sweep(t1);
        enter(core.arrive(Some("b"), None, t1, || "b"));
        let a2 = enter(core.arrive(Some("a"), None, t1, || "a2"));
        core.fail_turn(a2, t1);
        assert!(!core.sessions.contains_key("a"));
        assert!(core.expired.contains_key("a"), "failed: remembered again");
        assert!(matches!(
            core.arrive(Some("a"), None, t1, || "a3"),
            Arrival::Enter(_)
        ));
        let _ = (b, a3);
    }

    /// A group takes at most `max_group_members`; a child past it is a new
    /// conversation, which waits for a slot like any other.
    #[test]
    fn a_full_group_takes_no_more_children() {
        let mut config = config(1);
        config.max_group_members = 2;
        let mut core: Core<&'static str> = Core::new(config);
        let now = Instant::now();
        let root = enter(core.arrive(Some("root"), None, now, || "r"));
        assert_eq!(
            enter(core.arrive(Some("c1"), Some("root"), now, || "c1")),
            root
        );
        assert!(matches!(
            core.arrive(Some("c2"), Some("root"), now, || "c2"),
            Arrival::Queued(_)
        ));
        // A member's next turn still passes.
        assert_eq!(enter(core.arrive(Some("c1"), None, now, || "c1")), root);
        // Admitted later, "c2" opens a group of its own.
        core.set_max_active(2, now);
        let ready = core.take_ready();
        assert_eq!(ready.len(), 1);
        assert_ne!(ready[0].1.group, root);
        assert_eq!(core.groups[&root].members.len(), 2);
    }

    #[test]
    fn over_the_body_budget_a_queued_request_is_refused_and_a_hold_runs() {
        let mut core = overload_core(2);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.end_turn(b, t0);
        core.set_max_active(1, t0);
        let Arrival::Queued(queued) = core.arrive(Some("n"), None, t0, || "n") else {
            panic!("expected Queued");
        };
        let Arrival::Held(held) = core.arrive(Some("b"), None, t0, || "b2") else {
            panic!("expected Held");
        };
        assert_eq!(core.over_budget(queued, t0), Deadline::Rejected);
        assert_eq!(core.over_budget(held, t0), Deadline::Forced(b));
        assert_eq!(core.over_budget(held, t0), Deadline::Granted);
        let counters = core.counters();
        assert_eq!(counters.rejected_buffer_full, 1);
        assert_eq!(counters.hold_buffer_forced, 1);
        assert_eq!(counters.hold_forced, 0);
        let snapshot = core.snapshot();
        assert_eq!((snapshot.waiting, snapshot.held), (0, 0));
        assert_eq!(core.groups[&b].inflight, 1);
        assert!(core.waiting_on.is_empty());
    }

    /// Riders go in the order passes over the queue take them: a rider made
    /// eligible by one ahead of it in the queue rides in the same pass, one
    /// made eligible by one behind it in the next.
    #[test]
    fn riders_ride_in_queue_pass_order() {
        let mut config = config(1);
        config.queue_size = 8;
        let mut core: Core<&'static str> = Core::new(config);
        let now = Instant::now();
        enter(core.arrive(Some("a"), None, now, || "a"));
        for (key, parent, label) in [
            ("x", "p", "x"),
            ("y", "x", "y"),
            ("v", "p", "v"),
            ("w", "z", "w"),
            ("z", "y", "z"),
        ] {
            assert!(matches!(
                core.arrive(Some(key), Some(parent), now, || label),
                Arrival::Queued(_)
            ));
        }
        core.remember_expired("p".to_owned());
        enter(core.arrive(Some("p"), None, now, || "p"));
        // Pass one: x (p), y (x, ahead of it), v (p), z (y, ahead of it);
        // pass two: w, whose parent z rode behind it.
        assert_eq!(ready_labels(&mut core), vec!["x", "y", "v", "z", "w"]);
        assert_eq!(core.snapshot().waiting, 0);
        assert!(core.waiting_on.is_empty());
    }

    /// The waiting index follows every way out of the queue.
    #[test]
    fn the_waiting_index_is_emptied_as_the_queue_empties() {
        let mut core = core(1);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let Arrival::Queued(cancelled) = core.arrive(Some("b"), Some("q"), t0, || "b") else {
            panic!("expected Queued");
        };
        let Arrival::Queued(timed_out) = core.arrive(Some("c"), None, t0, || "c") else {
            panic!("expected Queued");
        };
        assert!(matches!(
            core.arrive(Some("d"), Some("d-parent"), t0, || "d"),
            Arrival::Queued(_)
        ));
        assert_eq!(core.waiting_on.len(), 5);
        assert_eq!(core.cancel(cancelled, t0), Cancel::Removed);
        assert_eq!(
            core.deadline(timed_out, true, false, false, t0),
            Deadline::Rejected
        );
        core.end_turn(a, t0);
        core.sweep(t0 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["d"]);
        assert!(core.waiting_on.is_empty());
    }

    /// A queued request that turns into a hold (its parent joins a group
    /// past the bound) is a hold: its grant says so.
    #[test]
    fn a_queued_request_turned_into_a_hold_is_granted_as_held() {
        let mut core = overload_core(2);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.end_turn(b, t0);
        core.set_max_active(1, t0);
        assert!(matches!(
            core.arrive(Some("x"), Some("p"), t0, || "x"),
            Arrival::Queued(_)
        ));
        let Arrival::Held(_) = core.arrive(Some("p"), Some("b"), t0, || "p") else {
            panic!("expected Held");
        };
        assert_eq!((core.snapshot().waiting, core.snapshot().held), (0, 2));
        core.set_max_active(2, t0);
        let ready = core.take_ready();
        assert_eq!(ready.len(), 2);
        for (_, grant) in ready {
            assert_eq!(
                grant,
                Grant {
                    group: b,
                    held: true,
                    forced: false
                }
            );
        }
    }

    /// A queued request whose hold limit passed while it waited enters the
    /// forced FIFO when it turns into a hold, and runs at once when the
    /// forced cap has room, counted as forced.
    #[test]
    fn a_queued_request_past_its_hold_limit_enters_the_forced_fifo_when_it_turns_into_a_hold() {
        let mut core = overload_core(2);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.end_turn(b, t0);
        core.set_max_active(1, t0);
        let Arrival::Queued(x) = core.arrive(Some("x"), Some("p"), t0, || "x") else {
            panic!("expected Queued");
        };
        // Its hold limit passes, its queue timeout not yet: it keeps waiting.
        assert_eq!(
            core.deadline(x, false, true, false, t0),
            Deadline::StillQueued
        );
        // "p" joins "b"'s group, past the bound: "x" rides along and, past
        // its hold limit, enters the forced FIFO and runs at once (the cap
        // has room); "b" then has a request running, so "p" runs too.
        assert_eq!(enter(core.arrive(Some("p"), Some("b"), t0, || "p")), b);
        let ready = core.take_ready();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0, "x");
        assert_eq!(
            ready[0].1,
            Grant {
                group: b,
                held: true,
                forced: true
            }
        );
        assert_eq!((core.snapshot().waiting, core.snapshot().held), (0, 0));
        let counters = core.counters();
        assert_eq!((counters.held, counters.hold_forced), (1, 1));
        assert_eq!(core.groups[&b].inflight, 2);
    }

    /// The same request, the forced cap full when it turns into a hold: it
    /// stays in the forced FIFO, a later hold-limit deadline leaves it held,
    /// and at its request timeout it runs past the cap, taking no place
    /// under it; its group then has a request running, so the group's other
    /// hold runs too.
    #[test]
    fn a_queued_request_past_its_hold_limit_waits_in_a_full_forced_fifo() {
        let mut core = overload_core(3);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.end_turn(b, t0);
        let c = enter(core.arrive(Some("c"), None, t0, || "c"));
        core.end_turn(c, t0);
        core.set_max_active(1, t0);
        assert_eq!(core.snapshot().max_forced_running, 1);
        // A hold of "c" reaches its hold limit and fills the forced cap.
        let y = held(core.arrive(Some("c"), None, t0, || "y"));
        assert_eq!(core.deadline(y, false, true, false, t0), Deadline::Granted);
        assert_eq!(ready_labels(&mut core), vec!["y"]);
        assert_eq!(core.snapshot().forced_running, 1);
        let Arrival::Queued(x) = core.arrive(Some("x"), Some("p"), t0, || "x") else {
            panic!("expected Queued");
        };
        assert_eq!(
            core.deadline(x, false, true, false, t0),
            Deadline::StillQueued
        );
        // "p" joins "b"'s group, past the bound and with nothing running: it
        // is held, and "x" rides along into the forced FIFO, where it waits.
        let p = held(core.arrive(Some("p"), Some("b"), t0, || "p"));
        assert!(core.take_ready().is_empty());
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.waiting,
                snapshot.held,
                snapshot.forced_waiting,
                snapshot.forced_running
            ),
            (0, 2, 1, 1)
        );
        assert_hold_index(&core);
        assert_eq!(
            core.deadline(x, false, true, false, t0),
            Deadline::StillHeld
        );
        assert_eq!(
            core.deadline(p, false, false, false, t0),
            Deadline::StillHeld
        );
        assert_eq!(core.deadline(x, false, true, true, t0), Deadline::Forced(b));
        assert_eq!(ready_labels(&mut core), vec!["p"]);
        let counters = core.counters();
        assert_eq!((counters.hold_forced, counters.hold_timeout_forced), (1, 1));
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.held,
                snapshot.forced_waiting,
                snapshot.forced_running
            ),
            (0, 0, 1)
        );
        assert_eq!(core.groups[&b].inflight, 2);
        assert_hold_index(&core);
    }

    /// A held request whose client leaves takes a group that never served a
    /// turn out at once: its key is remembered again and its place is free
    /// for the queue. Only a reactivated group can be held unserved (a new
    /// conversation's group has its first turn running until that turn ends
    /// or fails, and a group with a request running is not held).
    #[test]
    fn a_cancelled_hold_of_a_never_served_group_drops_the_group() {
        let mut core = overload_core(2);
        let t0 = Instant::now();
        let a = enter(core.arrive(Some("a"), None, t0, || "a"));
        let c = enter(core.arrive(Some("c"), None, t0, || "c"));
        core.end_turn(a, t0);
        core.end_turn(c, t0);
        // "a" talks again later, so only "c" expires.
        let t1 = t0 + Duration::from_secs(200);
        enter(core.arrive(Some("a"), None, t1, || "a2"));
        core.end_turn(a, t1);
        let t2 = t0 + Duration::from_secs(300);
        core.sweep(t2);
        assert!(!core.is_active("c"));
        enter(core.arrive(Some("b"), None, t2, || "b"));
        // "c" comes back past the bound: active again, ranked last, held.
        let Arrival::Held(held) = core.arrive(Some("c"), None, t2, || "c2") else {
            panic!("expected Held");
        };
        assert!(matches!(
            core.arrive(Some("n"), None, t2, || "n"),
            Arrival::Queued(_)
        ));
        assert_eq!(core.cancel(held, t2), Cancel::Removed);
        assert!(!core.is_active("c"));
        assert!(core.expired.contains_key("c"));
        assert_eq!(core.snapshot().active_groups, 2);
        // "a" expires: "n" takes the place at once, which "c" no longer holds.
        core.sweep(t1 + Duration::from_secs(300));
        assert_eq!(ready_labels(&mut core), vec!["n"]);
    }

    /// A group ranked past the bound with a request running has its new
    /// requests run, not held: a subagent's call its running turn may wait
    /// on, a turn started before the bound fell or one let through at the
    /// hold limit. Once nothing of it runs, its next request is held again.
    #[test]
    fn overload_hold_does_not_hold_a_group_with_a_request_running() {
        let mut core = overload_core(2);
        let t0 = Instant::now();
        enter(core.arrive(Some("a"), None, t0, || "a"));
        // "b" runs a turn when the bound falls to one: past the bound.
        let b = enter(core.arrive(Some("b"), None, t0, || "b"));
        core.set_max_active(1, t0);
        assert_eq!(enter(core.arrive(Some("b-sub"), Some("b"), t0, || "bs")), b);
        assert_eq!(enter(core.arrive(Some("b"), None, t0, || "b2")), b);
        assert_eq!(core.counters().held, 0);
        for _ in 0..3 {
            core.end_turn(b, t0);
        }
        // Nothing of "b" runs now: its next request is held.
        let Arrival::Held(id) = core.arrive(Some("b"), None, t0, || "b3") else {
            panic!("expected Held");
        };
        // Let through at the hold limit, it runs: its subagent's call runs too.
        assert_eq!(core.deadline(id, true, true, false, t0), Deadline::Granted);
        assert_eq!(ready_labels(&mut core), vec!["b3"]);
        assert_eq!(
            enter(core.arrive(Some("b-sub2"), Some("b"), t0, || "bs2")),
            b
        );
        // A queued request that rides into "b" while it runs is not held.
        core.end_turn(b, t0);
        let Arrival::Queued(_) = core.arrive(Some("x"), Some("p"), t0, || "x") else {
            panic!("expected Queued");
        };
        assert_eq!(enter(core.arrive(Some("p"), Some("b"), t0, || "p")), b);
        assert_eq!(ready_labels(&mut core), vec!["x"]);
        assert_eq!(core.snapshot().held, 0);
        assert_eq!(core.counters().held, 1);
        assert_hold_index(&core);
    }

    /// The held requests by group agree with the parked requests, the held
    /// count and each group's hold count.
    fn assert_hold_index(core: &Core<&'static str>) {
        let mut parked: Vec<(GroupId, u64)> = core
            .parked
            .iter()
            .filter_map(|(id, parked)| match parked.state {
                ParkedState::Held { group } => Some((group, *id)),
                ParkedState::Queued { .. } => None,
            })
            .collect();
        parked.sort_unstable();
        let indexed: Vec<(GroupId, u64)> = core
            .holds_by_group
            .iter()
            .flat_map(|(&group, ids)| ids.iter().map(move |&id| (group, id)))
            .collect();
        assert_eq!(indexed, parked);
        assert_eq!(core.held_count, parked.len());
        assert!(core.holds_by_group.values().all(|ids| !ids.is_empty()));
        // The forced FIFO holds only holds.
        assert!(core
            .forced_waiting
            .iter()
            .all(|id| parked.iter().any(|&(_, held)| held == *id)));
        for (group, entry) in &core.groups {
            let indexed = core.holds_by_group.get(group).map_or(0, BTreeSet::len);
            assert_eq!(entry.holds as usize, indexed, "group {group}");
        }
    }

    /// The group index of the holds stays in step through every way a hold
    /// starts (an arrival, a queued request turning into one) and ends (a
    /// release by rank, the hold limit, the body budget, a cancellation).
    #[test]
    fn the_hold_index_follows_every_hold() {
        let mut core = overload_core(4);
        let t0 = Instant::now();
        let mut groups = Vec::new();
        for key in ["a", "b", "c", "d"] {
            let group = enter(core.arrive(Some(key), None, t0, || "x"));
            core.end_turn(group, t0);
            groups.push(group);
        }
        core.set_max_active(1, t0);
        let mut holds = Vec::new();
        for key in ["b", "c", "c", "d", "d"] {
            let Arrival::Held(id) = core.arrive(Some(key), None, t0, || "h") else {
                panic!("expected Held");
            };
            holds.push(id);
        }
        // A queued request turns into a hold of "d" as its parent joins it.
        let Arrival::Queued(_) = core.arrive(Some("x"), Some("p"), t0, || "x") else {
            panic!("expected Queued");
        };
        let Arrival::Held(p) = core.arrive(Some("p"), Some("d"), t0, || "p") else {
            panic!("expected Held");
        };
        assert_eq!(core.snapshot().held, 7);
        assert_hold_index(&core);
        // The body budget lets one "c" hold run, and the other "c" hold runs
        // with it (its group has a request running now); a cancellation
        // drops a "d".
        assert_eq!(core.over_budget(holds[1], t0), Deadline::Forced(groups[2]));
        assert_eq!(ready_labels(&mut core), vec!["h"]);
        assert_eq!(core.cancel(holds[3], t0), Cancel::Removed);
        assert_hold_index(&core);
        // The hold limit lets "p" run (from the forced FIFO, which has room),
        // and the other "d" holds with it.
        assert_eq!(core.deadline(p, true, true, false, t0), Deadline::Granted);
        assert_eq!(ready_labels(&mut core), vec!["h", "x", "p"]);
        assert_hold_index(&core);
        assert_eq!(core.holds_by_group.len(), 1);
        // The bound rises to two: "b" is released, the index empties.
        core.set_max_active(2, t0);
        assert_eq!(ready_labels(&mut core), vec!["h"]);
        assert!(core.holds_by_group.is_empty());
        assert_hold_index(&core);
    }

    /// A group past the bound whose request starts running has its earlier
    /// holds run at once, in arrival order, whatever path started that
    /// request: one let through at the hold limit, one let through over the
    /// body budget, or a queued request riding in past its hold limit. A
    /// later request of the group then runs at once as well, so no hold is
    /// overtaken by a later request of its own group.
    #[test]
    fn a_group_whose_request_starts_running_runs_its_holds() {
        let mut core = overload_core(4);
        let t0 = Instant::now();
        let mut groups = Vec::new();
        for key in ["a", "b", "c", "d"] {
            let group = enter(core.arrive(Some(key), None, t0, || "x"));
            core.end_turn(group, t0);
            groups.push(group);
        }
        core.set_max_active(1, t0);
        let b1 = held(core.arrive(Some("b"), None, t0, || "b1"));
        held(core.arrive(Some("b"), None, t0, || "b2"));
        let c1 = held(core.arrive(Some("c"), None, t0, || "c1"));
        held(core.arrive(Some("c"), None, t0, || "c2"));
        held(core.arrive(Some("d"), None, t0, || "d1"));
        assert_hold_index(&core);

        // The hold limit lets "b1" run (from the forced FIFO, which has
        // room): "b2" runs with it, and a later request of "b" runs at once.
        assert_eq!(core.deadline(b1, true, true, false, t0), Deadline::Granted);
        assert_eq!(ready_labels(&mut core), vec!["b2", "b1"]);
        assert_eq!(enter(core.arrive(Some("b"), None, t0, || "b3")), groups[1]);
        assert_eq!(core.groups[&groups[1]].inflight, 3);
        assert_hold_index(&core);

        // The body budget lets "c1" run: "c2" runs with it.
        assert_eq!(core.over_budget(c1, t0), Deadline::Forced(groups[2]));
        assert_eq!(ready_labels(&mut core), vec!["c2"]);
        assert_eq!(core.groups[&groups[2]].inflight, 2);
        assert_hold_index(&core);

        // A queued request past its hold limit rides into "d" as its parent
        // joins it, and runs at once from the forced FIFO ("b1"'s forced
        // turn ended first, so the cap of one has room): "d1", held before
        // it, runs too, and so does the parent's own request.
        core.end_turn(groups[1], t0);
        core.end_forced(t0);
        let Arrival::Queued(x) = core.arrive(Some("x"), Some("p"), t0, || "x") else {
            panic!("expected Queued");
        };
        assert_eq!(
            core.deadline(x, false, true, false, t0),
            Deadline::StillQueued
        );
        assert_eq!(
            enter(core.arrive(Some("p"), Some("d"), t0, || "p")),
            groups[3]
        );
        let ready = core.take_ready();
        let grant = |forced| Grant {
            group: groups[3],
            held: true,
            forced,
        };
        assert_eq!(ready, vec![("d1", grant(false)), ("x", grant(true))]);
        assert_eq!(core.groups[&groups[3]].inflight, 3);
        assert_eq!(core.snapshot().held, 0);
        assert_hold_index(&core);
        let counters = core.counters();
        assert_eq!(
            (
                counters.held,
                counters.hold_forced,
                counters.hold_buffer_forced
            ),
            (6, 2, 1)
        );
    }

    /// `count` groups admitted with nothing running, then the bound lowered
    /// to `max_active`, under overload hold with the forced cap `cap`.
    fn forced_core(
        count: usize,
        max_active: usize,
        cap: Option<usize>,
        t0: Instant,
    ) -> (Core<&'static str>, Vec<GroupId>) {
        let mut config = config(count);
        config.overload_hold = true;
        config.max_forced_running = cap;
        let mut core = Core::new(config);
        let groups = (0..count)
            .map(|i| {
                let key = format!("g{i}");
                let group = enter(core.arrive(Some(&key), None, t0, || "x"));
                core.end_turn(group, t0);
                group
            })
            .collect();
        core.set_max_active(max_active, t0);
        (core, groups)
    }

    /// Holds that reach the hold limit together do not all run: the forced
    /// cap lets that many through, and each forced turn that ends lets the
    /// next through, in arrival order.
    #[test]
    fn holds_reaching_the_hold_limit_together_run_under_the_forced_cap() {
        use Deadline::{Granted, StillHeld};
        let t0 = Instant::now();
        let (mut core, groups) = forced_core(6, 1, Some(2), t0);
        let labels = ["h1", "h2", "h3", "h4", "h5"];
        let ids: Vec<u64> = labels
            .iter()
            .enumerate()
            .map(|(i, label)| held(core.arrive(Some(&format!("g{}", i + 1)), None, t0, || *label)))
            .collect();
        let outcomes: Vec<Deadline> = ids
            .iter()
            .map(|&id| core.deadline(id, true, true, false, t0))
            .collect();
        assert_eq!(
            outcomes,
            vec![Granted, Granted, StillHeld, StillHeld, StillHeld]
        );
        assert_eq!(ready_labels(&mut core), vec!["h1", "h2"]);
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.held,
                snapshot.forced_waiting,
                snapshot.forced_running,
                snapshot.max_forced_running
            ),
            (3, 3, 2, 2)
        );
        // A deadline of a request already in the forced FIFO changes nothing.
        assert_eq!(core.deadline(ids[2], true, true, false, t0), StillHeld);
        assert!(core.take_ready().is_empty());
        // Each forced turn that ends lets the oldest waiting one through.
        core.end_turn(groups[2], t0);
        core.end_forced(t0);
        assert_eq!(ready_labels(&mut core), vec!["h3"]);
        core.fail_turn(groups[1], t0);
        core.end_forced(t0);
        assert_eq!(ready_labels(&mut core), vec!["h4"]);
        core.abandon(groups[3], t0);
        core.end_forced(t0);
        assert_eq!(ready_labels(&mut core), vec!["h5"]);
        assert_eq!(core.counters().hold_forced, 5);
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.held,
                snapshot.forced_waiting,
                snapshot.forced_running
            ),
            (0, 0, 2)
        );
        assert_hold_index(&core);
        // The last two end: nothing waits, nothing runs.
        core.end_forced(t0);
        core.end_forced(t0);
        assert_eq!(core.snapshot().forced_running, 0);
    }

    /// A request in the forced FIFO leaves it as any hold leaves: released
    /// at once, outside the cap, when its group ranks within the bound or
    /// has a request running; removed when cancelled; let through past the
    /// cap at its request timeout.
    #[test]
    fn a_request_in_the_forced_fifo_leaves_as_a_hold_leaves() {
        let t0 = Instant::now();
        let (mut core, groups) = forced_core(5, 1, Some(1), t0);
        let b1 = held(core.arrive(Some("g1"), None, t0, || "b1"));
        let c1 = held(core.arrive(Some("g2"), None, t0, || "c1"));
        let d1 = held(core.arrive(Some("g3"), None, t0, || "d1"));
        let d2 = held(core.arrive(Some("g3"), None, t0, || "d2"));
        let e1 = held(core.arrive(Some("g4"), None, t0, || "e1"));
        for id in [b1, c1, d1, e1] {
            core.deadline(id, true, true, false, t0);
        }
        assert_eq!(ready_labels(&mut core), vec!["b1"]);
        assert_eq!(core.snapshot().forced_waiting, 3);

        // The bound rises to three: "c1"'s group ranks within it, so "c1"
        // runs at once, as a hold released by rank, outside the cap.
        core.set_max_active(3, t0);
        assert_eq!(
            core.take_ready(),
            vec![(
                "c1",
                Grant {
                    group: groups[2],
                    held: true,
                    forced: false
                }
            )]
        );
        let snapshot = core.snapshot();
        assert_eq!((snapshot.forced_waiting, snapshot.forced_running), (2, 1));
        assert_hold_index(&core);

        // "d2" (not past its hold limit) runs over the body budget: its group
        // has a request running, so "d1" leaves the forced FIFO with it.
        assert_eq!(core.over_budget(d2, t0), Deadline::Forced(groups[3]));
        assert_eq!(
            core.take_ready(),
            vec![(
                "d1",
                Grant {
                    group: groups[3],
                    held: true,
                    forced: false
                }
            )]
        );
        let snapshot = core.snapshot();
        assert_eq!((snapshot.forced_waiting, snapshot.forced_running), (1, 1));
        assert_hold_index(&core);

        // "e1" is cancelled: every index lets it go, and the next forced
        // turn that ends lets nothing through.
        assert_eq!(core.cancel(e1, t0), Cancel::Removed);
        let snapshot = core.snapshot();
        assert_eq!((snapshot.held, snapshot.forced_waiting), (0, 0));
        assert!(core.forced_waiting.is_empty());
        assert_eq!(core.groups[&groups[4]].holds, 0);
        assert_hold_index(&core);
        core.end_turn(groups[1], t0);
        core.end_forced(t0);
        assert!(core.take_ready().is_empty());
        assert_eq!(core.snapshot().forced_running, 0);
        assert_eq!(core.counters().hold_forced, 1);

        // A request past its request timeout in the forced FIFO runs at once,
        // past the cap, and takes no place under it.
        let (mut core, groups) = forced_core(3, 1, Some(1), t0);
        let x = held(core.arrive(Some("g1"), None, t0, || "x"));
        let y = held(core.arrive(Some("g2"), None, t0, || "y"));
        core.deadline(x, true, true, false, t0);
        assert_eq!(core.deadline(y, true, true, false, t0), Deadline::StillHeld);
        assert_eq!(ready_labels(&mut core), vec!["x"]);
        assert_eq!(
            core.deadline(y, true, true, true, t0),
            Deadline::Forced(groups[2])
        );
        let counters = core.counters();
        assert_eq!((counters.hold_forced, counters.hold_timeout_forced), (1, 1));
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.held,
                snapshot.forced_waiting,
                snapshot.forced_running
            ),
            (0, 0, 1)
        );
        assert_hold_index(&core);
    }

    /// Unset, the forced cap follows the bound, `max(1, ceil(max_active /
    /// 10))`, also when the bound changes at run time.
    #[test]
    fn the_default_forced_cap_follows_the_bound() {
        let t0 = Instant::now();
        let (mut core, groups) = forced_core(25, 10, None, t0);
        assert_eq!(core.snapshot().max_forced_running, 1);
        let ids: Vec<u64> = (21..24)
            .map(|i| held(core.arrive(Some(&format!("g{i}")), None, t0, || "h")))
            .collect();
        for &id in &ids {
            core.deadline(id, true, true, false, t0);
        }
        assert_eq!(core.take_ready().len(), 1);
        assert_eq!(core.snapshot().forced_waiting, 2);
        // Groups 21 to 23 still rank past a bound of 20, whose cap is two:
        // one more forced turn runs.
        core.set_max_active(20, t0);
        let ready = core.take_ready();
        assert_eq!(ready.len(), 1);
        assert_eq!(
            ready[0].1,
            Grant {
                group: groups[22],
                held: true,
                forced: true
            }
        );
        let snapshot = core.snapshot();
        assert_eq!(
            (
                snapshot.max_forced_running,
                snapshot.forced_waiting,
                snapshot.forced_running
            ),
            (2, 1, 2)
        );
        // A bound of one keeps a cap of one; lowering it stops nothing that runs.
        core.set_max_active(1, t0);
        assert_eq!(core.snapshot().max_forced_running, 1);
        assert_eq!(core.snapshot().forced_running, 2);
        core.end_forced(t0);
        assert!(core.take_ready().is_empty());
        core.end_forced(t0);
        assert_eq!(core.take_ready().len(), 1);
        // A cap that was set does not follow the bound.
        let (mut core, _) = forced_core(3, 1, Some(4), t0);
        assert_eq!(core.snapshot().max_forced_running, 4);
        core.set_max_active(100, t0);
        assert_eq!(core.snapshot().max_forced_running, 4);
    }
}
