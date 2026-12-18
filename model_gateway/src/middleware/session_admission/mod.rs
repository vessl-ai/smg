//! Conversation-level admission: a bound on the conversations in progress,
//! not on the requests.
//!
//! An agentic client runs many turns per conversation; when too many
//! conversations are in progress at once every turn waits longer, and past a
//! point the engine's timeouts or its cache retention give way. The standard
//! answer is to bound the conversations admitted, park only the new ones, and
//! never block the next turn of a conversation already admitted. This layer
//! does that from two request headers: the conversation's key and,
//! optionally, its parent's key (a subagent joins its parent's group instead
//! of taking a slot of its own, so a parent admitted never waits on its own
//! subagent for a slot; and under overload hold, a request of a group with a
//! request running is never held, so a parent running past the bound does
//! not wait on its subagent's hold either). The body of a request that runs
//! at once is never read here. A parked request's body is read into memory
//! before it waits, so the client's socket drains: left unread, a body
//! larger than the server's receive buffer holds the TCP window at zero, and
//! a client that set TCP_USER_TIMEOUT drops the connection once the wait
//! outlasts it, failing the turn when it is finally admitted. That read is
//! bounded as the body watchdog bounds a buffered read
//! (`RequestBodyTimeouts`): one wait on the client by the stall timeout (a
//! 408), and the whole read by the request timeout for a queued new
//! conversation (a 408, as if it had entered at once; a short hold limit
//! does not cut a slow upload). The queue timeout does not bound that read,
//! so a slow upload is not refused with a 408 merely because it had to
//! queue. The price: an upload slower than the queue timeout keeps its place
//! in the queue (and counts against `queue_size`) until its body is in, up
//! to the request timeout, and then gets the 429
//! `session_admission_queue_timeout` if no slot came meanwhile. The clients
//! are behind the trusted front proxy (below), so a client that trickles its
//! body to hold a queue place is outside what this layer defends against. A
//! request held at its arrival whose read reaches the hold limit below is not
//! refused: it runs at once (as a forced turn, below) with what was read
//! followed by the rest of its body, unread, which the route's own body
//! watchdog then bounds. The bodies of all parked requests together are
//! bounded by `max_buffered_body_bytes`: past
//! it, a new conversation gets a 429 `session_admission_buffer_full` and a
//! held request runs at once (a hold is never a refusal). Each chunk kept is
//! charged its data plus a fixed overhead ([`PARKED_CHUNK_OVERHEAD`]), so a
//! body sent in tiny chunks cannot hold many times the budget. A body at the
//! payload limit fits a budget that exceeds the limit by its chunks' overhead
//! (the default budget is four times the default limit); one sent in chunks
//! so small that the overhead crosses the budget is over the budget like any
//! other body, which is the bound intended. A body leaves the budget when its
//! wait ends, but it may still sit in memory in the request-level admission's
//! queue behind this gate; the bodies the router holds are bounded by the
//! budget plus that queue's size times the payload limit.
//!
//! A held request waits for its rank at most the hold limit, the smaller of
//! `hold_timeout_secs` and the request timeout; then it is forced through
//! even though its group still ranks past the bound (a hold is never a
//! refusal, and ranks are never reordered: aging a late group forward would
//! push the groups ahead of it, the ones the hold keeps warm in the device
//! cache, out). Forced through does not mean at once: the request enters
//! the forced FIFO, which lets its requests through in arrival order while
//! fewer than `max_forced_running` of them run (by default `max(1,
//! ceil(max_active / 10))`, following the bound as it changes); each forced
//! turn that ends, by any path, lets the next through. The holds of one
//! stretch of overload reach the limit together, and let through all at
//! once they would overload again the saturated engine the hold protects;
//! the cap bounds that, while the hold limit still bounds starvation. A
//! request in the forced FIFO is still a hold: it is released at once,
//! outside the cap, when its group ranks within the bound or has a request
//! running (for example when another hold of its group runs over the body
//! budget: its own body is complete by then, so the budget never lets it
//! through by itself), and it leaves when its client goes away. Its wait
//! in the FIFO is bounded by the request timeout from its arrival: past
//! it, it runs even if the cap is full (a hold is never a refusal;
//! counted apart, as `request_timeout`). So a held request waits at
//! most the request timeout from its arrival in all, and the cap only
//! holds back what reaches the hold limit before the request timeout
//! (a hold timeout at or past the request timeout leaves no time for
//! the cap). So a held turn outlives a client whose own timeout is
//! below the request timeout whenever the forced FIFO is long: for a hold
//! never to become a failure, keep the request timeout below the clients'
//! own timeout, or the forced cap large enough for the forced turns to
//! drain in time (a hold timeout below the clients' timeout is not enough
//! by itself). The queue timeout, the hold limit and the request timeout
//! count from the request's arrival, so the time its body took to arrive
//! is part of its wait. A queued request that turns into a hold (its key or
//! parent joins a group past the bound) is bounded by the same hold limit
//! from its arrival once its body is in: past it, it enters the forced FIFO
//! at once. While its body is still being read, the read keeps the bounds
//! it started with as a queued request (the stall timeout and the request
//! timeout, a 408 past either), not the hold limit, so a slow upload of
//! such a request can outlast its hold limit and then enters the forced
//! FIFO as soon as the read ends. A request held at its arrival whose read
//! reaches the hold limit does not enter the forced FIFO: it runs at once,
//! as the body budget lets a hold run, and for the same reason (what was
//! read would wait in memory and the rest unread, stalling the client's
//! upload). It still counts as let through at the hold limit, and its turn
//! takes a place under the forced cap while it runs, so later turns of the
//! forced FIFO wait for it; `forced_running` may then exceed the cap for a
//! while. The chunks it read stay charged to the body budget until it
//! runs. The number of held requests has no bound of its own (holds are
//! not queued; only their bodies are bounded, by the budget): each is a
//! turn of an admitted conversation, and the conversations come from the
//! trusted front proxy (below).
//!
//! Only a turn is gated: a POST to one of [`TURN_PATHS`]. Every other
//! request on the stack (reads, cancels and deletes of stored responses,
//! the conversations API, token counting, embeddings, rerank, ...) passes
//! untouched and is not counted.
//!
//! Trust boundary: the conversation key and the parent key are taken as
//! given. They are meant to come from a trusted front proxy, not from end
//! users; keeping one tenant's keys apart from another's (namespacing them)
//! is that proxy's job. A group takes at most [`MAX_GROUP_MEMBERS`]
//! members, so a parent header cannot grow one group without bound; a child
//! past it is handled as a new conversation.
//!
//! A turn ends when its response body ends or is dropped. A WASM
//! `OnResponse` hook reads the whole response and rebuilds it with the
//! original parts, so behind such a hook the turn rides on the rebuilt body
//! and ends with it (as the request-level admission permit does). A turn
//! whose response is not a success (a refusal by the request-level
//! admission, a handler error, or a success that a layer outside the gate, a
//! WASM `OnResponse` module, refused or rewrote: a turn serves only when
//! both the handler's status and the head the client gets are a success), or
//! that ends before its response head reaches the client (the client went
//! away while the request waited in the request-level admission's queue,
//! before the engine answered or while a WASM hook read the body, or the
//! hook answered a 500 of its own for a body it could not read), does not
//! count as serving its group: a group that never served a turn leaves at
//! once when it has a single member and nothing in flight or held, so a
//! refused or abandoned new conversation does not keep its slot for the idle
//! timeout (a group already shared by a parent and a child stays until the
//! idle timeout). A success head alone does not serve either: a turn serves
//! once the handler's first data frame went out (a keep-alive frame is not
//! one), or its body reached its end, and then even if the client leaves
//! mid-body. A turn whose body ends before that frame does not count as
//! serving: the request-level permit refused it (the priority scheduler
//! preempted the request after its head, a refusal), the body failed (a
//! success head, then an error and no answer), or the client dropped the
//! body (its own timeout before the first token under overload, say).
//!
//! A `/v1/responses` request with `background: true` is answered as soon as
//! the work is queued (the gRPC router's background mode), so its turn ends
//! there while the engine works on behind the response id, outside the
//! gate's count. Bodies are not parsed here to tell such a request apart.
//!
//! The rules live in [`core`], a state machine with no clock and no lock;
//! this module holds it behind a mutex, parks the requests it queues or
//! holds on a oneshot each, carries each running turn on the response body
//! (released when the body ends or is dropped, as the request permit is),
//! runs the once-a-second sweep that expires idle groups, and publishes the
//! metrics: the gauges from the sweep alone (one writer, at most a second
//! old), the counters also as they change (cumulative values, which a late
//! write cannot lower). It sits in the protected stack between tenant
//! resolution and the request-level admission, so a parked new conversation
//! holds no request permit while it waits.

pub(crate) mod core;

use std::{
    collections::VecDeque,
    convert::Infallible,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
    task::{ready, Context, Poll},
};

use axum::{
    body::Body,
    extract::Request,
    http::{header::RETRY_AFTER, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::{
    future::BoxFuture,
    stream::{self, StreamExt},
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use http_body_util::BodyExt;
use parking_lot::Mutex;
use pin_project_lite::pin_project;
use serde::Serialize;
use tokio::{
    runtime::Handle,
    sync::oneshot,
    time::{Duration, Instant, MissedTickBehavior},
};
use tower::{Layer, Service};
use tracing::{debug, warn};

use self::core::{Arrival, Cancel, Core, CoreConfig, Counters, Deadline, Grant, GroupId};
use super::{
    body_timeout::{
        body_stalled_response, body_timed_out_response, crossed_payload_limit,
        request_body_too_large_response, RequestBodyTimeouts,
    },
    edge_body::{BodyDuties, Permit},
    tenant_resolution::restamp_accepted_at,
};
use crate::{
    config::SessionAdmissionConfig,
    observability::metrics::{Metrics, SessionAdmissionTotals},
    routers::error::create_error,
};

/// Keys longer than this are not conversation keys: the request passes as
/// one without a key, counted apart (see [`KeyHeader::Unusable`]).
const MAX_KEY_BYTES: usize = 512;

/// How many expired keys are remembered, so a conversation that comes back
/// after its idle timeout is active again at once instead of waiting.
const EXPIRED_MEMORY: usize = 65_536;

/// How often idle groups are expired and freed slots handed to the queue.
const SWEEP_INTERVAL: Duration = Duration::from_secs(1);

/// Most conversations in one group: a child past it takes a slot of its own.
const MAX_GROUP_MEMBERS: usize = 4096;

/// A deadline past any real wait, for a timeout too large to add to a clock.
const FAR_FUTURE: Duration = Duration::from_secs(86_400 * 365 * 30);

/// What each chunk of a parked body costs against `max_buffered_body_bytes`
/// beyond its data: the `Bytes` handle kept for it (32 bytes) and the slack
/// of the `Vec` that holds the handles as it grows. Without it, a body sent
/// as many tiny chunks (one-byte HTTP/1 chunks, tiny h2 DATA frames) would
/// hold many times the budget in memory before it crossed the budget.
const PARKED_CHUNK_OVERHEAD: usize = 64;

/// The routes whose POST carries a conversation turn: the only requests the
/// gate sees.
const TURN_PATHS: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/interactions",
    "/generate",
];

/// The state shared by the layer, the sweep and the admin routes.
pub struct SessionAdmission {
    core: Mutex<Core<oneshot::Sender<Grant>>>,
    key_header: HeaderName,
    parent_header: HeaderName,
    queue_timeout: Duration,
    hold_limit: Duration,
    /// Bounds a held request's whole wait, the forced FIFO included.
    request_timeout: Duration,
    retry_after: HeaderValue,
    /// The clocks of a queued new conversation's body read: the stall
    /// timeout and the request timeout, as for a request that enters at once.
    queued_body_timeouts: RequestBodyTimeouts,
    /// The clocks of a held request's body read: the stall timeout and the
    /// hold limit (where the request runs at once, as a forced turn, with
    /// the rest of its body unread).
    held_body_timeouts: RequestBodyTimeouts,
    /// Most bytes the parked requests' bodies hold in memory together, each
    /// chunk charged its data plus [`PARKED_CHUNK_OVERHEAD`].
    max_buffered_body_bytes: usize,
    /// Bytes the parked requests' bodies are charged now.
    buffered_body_bytes: AtomicUsize,
    /// Requests past the gate whose response has sent no body byte yet,
    /// keyless ones included: the load signal ahead of a collapse.
    pre_first_byte: AtomicUsize,
    /// Requests without a key, passed through untouched. Counted here,
    /// outside the lock, and published with the other counters.
    keyless: AtomicU64,
    /// Requests whose key header is present but unusable, passed through as
    /// keyless (not counted in `keyless`). Counted as `keyless` is.
    invalid_key: AtomicU64,
    /// Requests with a usable key whose parent header is present but
    /// unusable, taken as having no parent. Counted as `keyless` is.
    invalid_parent: AtomicU64,
}

/// The admin view of the gate.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct SessionAdmissionStatus {
    pub enabled: bool,
    /// The bound on active groups.
    pub max_active: usize,
    /// Active groups (a root conversation with its subagents): what the bound counts.
    pub active_groups: usize,
    /// Active conversations (keys), every member of every group.
    pub active_sessions: usize,
    /// New conversations waiting for a slot.
    pub waiting: usize,
    /// Requests held under overload, those in the forced FIFO included.
    pub held: usize,
    /// Held requests past their hold limit, waiting in the forced FIFO.
    pub forced_waiting: usize,
    /// Forced turns not ended yet: let through from the forced FIFO, or at
    /// the hold limit with their body still being read (which may take it
    /// past the cap for a while).
    pub forced_running: usize,
    /// The forced cap now: most turns from the forced FIFO running at once.
    pub max_forced_running: usize,
    /// Bytes of request bodies the parked requests (waiting or held) hold
    /// in memory, each chunk charged its data plus a fixed overhead.
    pub buffered_body_bytes: usize,
    /// Requests past the gate (keyless ones included) whose response has
    /// sent no body byte yet.
    pub pre_first_byte_requests: usize,
    pub overload_hold: bool,
}

impl SessionAdmission {
    /// The gate for `config`, or `None` when it is off (`max_active` 0).
    /// A held request waits for its rank at most the hold limit, the smaller
    /// of `config.hold_timeout_secs` and `request_timeout_secs`, then in the
    /// forced FIFO at most until `request_timeout_secs` from its arrival. A
    /// parked request's body read is bounded by
    /// `stream_body_stall_timeout_secs` per wait on the client and, overall,
    /// by `request_timeout_secs` for a queued new conversation; a held
    /// request's read ends at the hold limit, where it runs at once, as a
    /// forced turn past the forced cap if need be, with the rest of its body
    /// unread.
    pub fn from_config(
        config: &SessionAdmissionConfig,
        request_timeout_secs: u64,
        stream_body_stall_timeout_secs: u64,
    ) -> Result<Option<Arc<Self>>, String> {
        if !config.enabled() {
            return Ok(None);
        }
        let header = |name: &str, field: &str| {
            HeaderName::try_from(name.trim().to_ascii_lowercase())
                .map_err(|error| format!("session_admission.{field} '{name}': {error}"))
        };
        let core = Core::new(CoreConfig {
            max_active: config.max_active,
            idle_timeout: Duration::from_secs(config.idle_timeout_secs),
            queue_size: config.queue_size,
            overload_hold: config.overload_hold,
            expired_memory: EXPIRED_MEMORY,
            max_group_members: MAX_GROUP_MEMBERS,
            max_forced_running: config.max_forced_running,
        });
        let hold_limit_secs = config.hold_timeout_secs.min(request_timeout_secs);
        let admission = Arc::new(Self {
            core: Mutex::new(core),
            key_header: header(&config.key_header, "key_header")?,
            parent_header: header(&config.parent_header, "parent_header")?,
            queue_timeout: Duration::from_secs(config.queue_timeout_secs),
            hold_limit: Duration::from_secs(hold_limit_secs),
            request_timeout: Duration::from_secs(request_timeout_secs),
            retry_after: HeaderValue::from(config.retry_after_secs),
            queued_body_timeouts: RequestBodyTimeouts::new(
                stream_body_stall_timeout_secs,
                request_timeout_secs,
            ),
            held_body_timeouts: RequestBodyTimeouts::new(
                stream_body_stall_timeout_secs,
                hold_limit_secs,
            ),
            max_buffered_body_bytes: config.max_buffered_body_bytes,
            buffered_body_bytes: AtomicUsize::new(0),
            pre_first_byte: AtomicUsize::new(0),
            keyless: AtomicU64::new(0),
            invalid_key: AtomicU64::new(0),
            invalid_parent: AtomicU64::new(0),
        });
        admission.publish_now();
        Ok(Some(admission))
    }

    /// Start the once-a-second sweep on the current runtime. It ends when
    /// the gate is dropped.
    pub fn start_sweeper(self: &Arc<Self>) -> Result<(), String> {
        let runtime = Handle::try_current()
            .map_err(|error| format!("Session admission requires a Tokio runtime: {error}"))?;
        let admission: Weak<Self> = Arc::downgrade(self);
        runtime.spawn(async move {
            let mut ticks = tokio::time::interval(SWEEP_INTERVAL);
            ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
            loop {
                ticks.tick().await;
                let Some(admission) = admission.upgrade() else {
                    break;
                };
                admission.sweep(Instant::now());
            }
        });
        Ok(())
    }

    pub fn status(&self) -> SessionAdmissionStatus {
        let core = self.core.lock();
        let snapshot = core.snapshot();
        SessionAdmissionStatus {
            enabled: true,
            max_active: snapshot.max_active,
            active_groups: snapshot.active_groups,
            active_sessions: snapshot.active_sessions,
            waiting: snapshot.waiting,
            held: snapshot.held,
            forced_waiting: snapshot.forced_waiting,
            forced_running: snapshot.forced_running,
            max_forced_running: snapshot.max_forced_running,
            buffered_body_bytes: self.buffered_body_bytes.load(Ordering::Relaxed),
            pre_first_byte_requests: self.pre_first_byte.load(Ordering::Relaxed),
            overload_hold: core.overload_hold(),
        }
    }

    /// Change the bound at run time (at least 1). Lowering it evicts no
    /// conversation; raising it admits from the queue at once.
    pub fn set_max_active(&self, max_active: usize) {
        self.with_core(|core| core.set_max_active(max_active, Instant::now()));
    }

    /// Expire the idle groups and hand their slots on, then publish every
    /// metric. The sweep is the gauges' only writer, so they are never
    /// overwritten by an older value, and at most a sweep behind.
    pub(crate) fn sweep(&self, now: Instant) {
        self.with_core(|core| core.sweep(now));
        self.publish_now();
    }

    /// Run `op` on the state machine and notify every parked request it
    /// admitted (under the lock, so a cancellation that takes the lock after
    /// finds its notification already sent). The counters are published
    /// when `op` changed them; the gauges wait for the sweep.
    fn with_core<R>(&self, op: impl FnOnce(&mut Core<oneshot::Sender<Grant>>) -> R) -> R {
        let (result, changed) = {
            let mut core = self.core.lock();
            let before = core.counters();
            let result = op(&mut core);
            loop {
                let ready = core.take_ready();
                if ready.is_empty() {
                    break;
                }
                for (notify, grant) in ready {
                    // A receiver gone without cancelling should not happen
                    // (the waiter cancels under this lock before dropping
                    // it). If it does, nobody will run the turn just counted:
                    // give it back now, which may admit the next in line.
                    if notify.send(grant).is_err() {
                        give_back(&mut core, grant);
                    }
                }
            }
            let after = core.counters();
            (result, (after != before).then_some(after))
        };
        // Cumulative values: a write that lands after a newer one cannot
        // lower a counter.
        if let Some(counters) = changed {
            self.publish_totals(&counters);
        }
        result
    }

    /// Publish every gauge and counter: at start and from the sweep.
    fn publish_now(&self) {
        let (snapshot, counters) = {
            let core = self.core.lock();
            (core.snapshot(), core.counters())
        };
        Metrics::set_session_admission_gauges(
            snapshot.max_active,
            snapshot.active_groups,
            snapshot.active_sessions,
            snapshot.waiting,
            snapshot.held,
            snapshot.forced_waiting,
            snapshot.forced_running,
            snapshot.max_forced_running,
        );
        Metrics::set_session_admission_pre_first_byte(self.pre_first_byte.load(Ordering::Relaxed));
        Metrics::set_session_admission_buffered_body_bytes(
            self.buffered_body_bytes.load(Ordering::Relaxed),
        );
        self.publish_totals(&counters);
    }

    fn publish_totals(&self, counters: &Counters) {
        Metrics::set_session_admission_totals(&SessionAdmissionTotals {
            admitted: counters.admitted,
            attached: counters.attached,
            reactivated: counters.reactivated,
            expired: counters.expired,
            rejected_queue_full: counters.rejected_queue_full,
            rejected_queue_timeout: counters.rejected_queue_timeout,
            rejected_buffer_full: counters.rejected_buffer_full,
            keyless: self.keyless.load(Ordering::Relaxed),
            invalid_key: self.invalid_key.load(Ordering::Relaxed),
            invalid_parent: self.invalid_parent.load(Ordering::Relaxed),
            held: counters.held,
            hold_forced: counters.hold_forced,
            hold_timeout_forced: counters.hold_timeout_forced,
            hold_buffer_forced: counters.hold_buffer_forced,
        });
    }

    /// A request goes past the gate: its turn (of `group`, or of none for a
    /// request without a key) counts as before its first byte until the
    /// response's first body frame, and as failed until its response head
    /// is handed on ([`hand_turn`]). A `forced` turn (let through from the
    /// forced FIFO, or at the hold limit with its body still being read)
    /// holds its place under the forced cap until it ends.
    fn start_request(self: &Arc<Self>, group: Option<GroupId>, forced: bool) -> Turn {
        self.pre_first_byte.fetch_add(1, Ordering::Relaxed);
        Turn {
            admission: Arc::clone(self),
            group,
            forced,
            before_first_byte: true,
            failed: true,
        }
    }

    fn first_byte_out(&self) {
        self.pre_first_byte.fetch_sub(1, Ordering::Relaxed);
    }

    /// The parent key of a request. An unusable parent header is taken as
    /// no parent (not refused, as an unusable key is not), but counted
    /// outside the lock and logged: a child taken so runs as a new
    /// conversation, and its parent's turn may wait on it.
    fn parent<'h>(&self, headers: &'h HeaderMap) -> Option<&'h str> {
        match read_key_header(headers, &self.parent_header) {
            KeyHeader::Usable(parent) => Some(parent),
            KeyHeader::Absent => None,
            KeyHeader::Unusable => {
                self.invalid_parent.fetch_add(1, Ordering::Relaxed);
                debug!(
                    header = %self.parent_header,
                    "Session admission ignores an unusable parent key header"
                );
                None
            }
        }
    }

    /// Decide on an arriving request. One without a usable key passes at
    /// once, counted outside the lock.
    fn arrive(self: &Arc<Self>, headers: &HeaderMap) -> Gate {
        let key = match read_key_header(headers, &self.key_header) {
            KeyHeader::Usable(key) => Some(key),
            KeyHeader::Absent => {
                self.keyless.fetch_add(1, Ordering::Relaxed);
                return Gate::Enter(self.start_request(None, false));
            }
            // Passed through as keyless (the header comes from the trusted
            // front proxy, so it is not refused), but counted apart: a proxy
            // sending such keys bypasses the gate.
            KeyHeader::Unusable => {
                self.invalid_key.fetch_add(1, Ordering::Relaxed);
                debug!(
                    header = %self.key_header,
                    "Session admission passes a request with an unusable key header as keyless"
                );
                return Gate::Enter(self.start_request(None, false));
            }
        };
        let parent = self.parent(headers);
        let mut receiver = None;
        let arrival = self.with_core(|core| {
            core.arrive(key, parent, Instant::now(), || {
                let (sender, rx) = oneshot::channel();
                receiver = Some(rx);
                sender
            })
        });
        match (arrival, receiver) {
            (Arrival::Keyless, _) => Gate::Enter(self.start_request(None, false)),
            (Arrival::Enter(group), _) => Gate::Enter(self.start_request(Some(group), false)),
            (Arrival::QueueFull, _) => {
                debug!("Session admission queue is full, returning 429");
                Gate::Shed(self.shed(
                    "session_admission_queue_full",
                    "too many new conversations are waiting for admission",
                ))
            }
            (Arrival::Queued(id), Some(receiver)) => Gate::Park(Parked {
                admission: Arc::clone(self),
                id,
                receiver: Some(receiver),
                held: false,
                done: false,
                since: Instant::now(),
            }),
            (Arrival::Held(id), Some(receiver)) => Gate::Park(Parked {
                admission: Arc::clone(self),
                id,
                receiver: Some(receiver),
                held: true,
                done: false,
                since: Instant::now(),
            }),
            // A parked arrival always made its channel.
            (Arrival::Queued(_) | Arrival::Held(_), None) => {
                Gate::Enter(self.start_request(None, false))
            }
        }
    }

    fn shed(&self, code: &'static str, message: &'static str) -> Response {
        let mut response = create_error(StatusCode::TOO_MANY_REQUESTS, code, message);
        response
            .headers_mut()
            .insert(RETRY_AFTER, self.retry_after.clone());
        response
    }
}

/// A key header as read: a usable key, absent (or empty), or present but
/// unusable (longer than [`MAX_KEY_BYTES`], or not visible ASCII).
#[derive(Debug, PartialEq, Eq)]
enum KeyHeader<'h> {
    Usable(&'h str),
    Absent,
    Unusable,
}

fn read_key_header<'h>(headers: &'h HeaderMap, name: &HeaderName) -> KeyHeader<'h> {
    let Some(value) = headers.get(name) else {
        return KeyHeader::Absent;
    };
    match value.to_str().map(str::trim) {
        Ok("") => KeyHeader::Absent,
        Ok(key) if key.len() <= MAX_KEY_BYTES => KeyHeader::Usable(key),
        _ => KeyHeader::Unusable,
    }
}

/// What the layer does with a request.
enum Gate {
    /// Runs now (a keyless request too, for the pre-first-byte count), its
    /// turn counted until the response body ends.
    Enter(Turn),
    /// Parked: wait, then run (or be refused).
    Park(Parked),
    /// Refused at once.
    Shed(Response),
}

/// A request past the gate: its group's running turn (none for a keyless
/// request) and its place in the pre-first-byte count. The count is left at
/// the response's first body frame; the turn is given back when the body
/// ends or is dropped, or with the request's future if it is cancelled first.
pub(crate) struct Turn {
    admission: Arc<SessionAdmission>,
    group: Option<GroupId>,
    /// A forced turn (let through from the forced FIFO, or at the hold
    /// limit with its body still being read): its end frees a place under
    /// the forced cap.
    forced: bool,
    before_first_byte: bool,
    /// The turn did not serve its group: set until the response head is
    /// handed on (a turn dropped before it, by a client that went away,
    /// never ran), then kept only if the response is not a success; set
    /// again if the head the client gets is not a success, if no edge took
    /// the turn, or if the body ends before its first byte because the
    /// request-level permit refused that byte, the body failed or the
    /// client dropped it.
    failed: bool,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.before_first_byte {
            self.admission.first_byte_out();
        }
        if let Some(group) = self.group {
            let (failed, forced) = (self.failed, self.forced);
            self.admission.with_core(|core| {
                let now = Instant::now();
                if failed {
                    core.fail_turn(group, now);
                } else {
                    core.end_turn(group, now);
                }
                if forced {
                    core.end_forced(now);
                }
            });
        }
    }
}

/// On the response body: every frame passes; the first one leaves the
/// pre-first-byte count, the drop ends the turn.
impl Permit for Turn {
    fn first_data_frame(&mut self) -> bool {
        if self.before_first_byte {
            self.before_first_byte = false;
            self.admission.first_byte_out();
        }
        true
    }

    /// The request-level permit refused the first frame (the priority
    /// scheduler preempted the request), the placed request was put out
    /// ahead of it, or the body failed or was dropped by the client before
    /// it; or the head the client gets is not a success, or never reached
    /// the client: the client got no answer, so the turn did not serve its
    /// group.
    fn ended_before_first_byte(&mut self) {
        self.failed = true;
    }
}

/// A parked request: its place in the queue or among the holds. Dropped
/// before it is admitted (the client went away), it leaves; dropped after
/// its admission but before the request ran, it gives the turn back.
struct Parked {
    admission: Arc<SessionAdmission>,
    id: u64,
    receiver: Option<oneshot::Receiver<Grant>>,
    /// Held: at its arrival, or since (a queued request that turned into a
    /// hold). Its wait is recorded as a hold.
    held: bool,
    done: bool,
    /// When it arrived and was parked: its queue timeout, its hold limit
    /// and its body read count from here.
    since: Instant,
}

/// How a parked request's wait ended.
enum Waited {
    Admitted(Turn),
    QueueTimeout,
    /// A new conversation refused: the parked bodies reached their budget.
    /// A 429 like the queue's refusals (not a 503 or 507), so a client
    /// handles every admission refusal the same way.
    BufferFull,
}

impl Parked {
    async fn wait(mut self) -> Waited {
        // The deadlines count from the arrival, so the body read before the
        // wait is part of it.
        let started = self.since;
        let admission = Arc::clone(&self.admission);
        let id = self.id;
        let queue_deadline = deadline_after(started, admission.queue_timeout);
        let hold_deadline = deadline_after(started, admission.hold_limit);
        let request_deadline = deadline_after(started, admission.request_timeout);
        // A queued request may turn into a hold with no notification (its
        // key or parent joins a group past the bound), and a hold may enter
        // the forced FIFO with none: it wakes at the earliest of its bounds
        // not yet reported to the state machine (the queue timeout only
        // while it is not known to be held; a bound already past wakes it at
        // once), and the state machine says which one applies. `reported`
        // is the queue timeout, the hold limit and the request timeout.
        let next_deadline = |held: bool, reported: [bool; 3]| {
            [
                (!held && !reported[0]).then_some(queue_deadline),
                (!reported[1]).then_some(hold_deadline),
                (!reported[2]).then_some(request_deadline),
            ]
            .into_iter()
            .flatten()
            .min()
            // Every bound reported: the state machine has ended the wait by
            // now (a refusal or a pass), so this only guards a spin.
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(1))
        };
        let mut reported = [false; 3];
        let mut deadline = next_deadline(self.held, reported);
        // The receiver stays in `self` while the wait runs: a wait dropped
        // half-way (the client went away) leaves it to `Drop`, which reads
        // a notification that raced the cancellation and gives the turn back.
        let outcome = loop {
            let Some(receiver) = self.receiver.as_mut() else {
                break None;
            };
            match tokio::time::timeout_at(deadline, receiver).await {
                Ok(Ok(grant)) => {
                    self.held |= grant.held;
                    break Some(grant);
                }
                // The state machine dropped the notification unsent: only at
                // shutdown. Let the request through.
                Ok(Err(_)) => break None,
                Err(_) => {
                    let now = Instant::now();
                    let queue_timeout_passed = now >= queue_deadline;
                    let hold_limit_passed = now >= hold_deadline;
                    let request_timeout_passed = now >= request_deadline;
                    reported = [
                        queue_timeout_passed,
                        hold_limit_passed,
                        request_timeout_passed,
                    ];
                    match admission.with_core(|core| {
                        core.deadline(
                            id,
                            queue_timeout_passed,
                            hold_limit_passed,
                            request_timeout_passed,
                            now,
                        )
                    }) {
                        Deadline::Rejected => {
                            self.done = true;
                            return Waited::QueueTimeout;
                        }
                        // Still queued: on to its next bound (should it turn
                        // into a hold past its hold limit, it enters the
                        // forced FIFO at once).
                        Deadline::StillQueued => {
                            deadline = next_deadline(false, reported);
                        }
                        Deadline::StillHeld => {
                            // Held (perhaps a queued request turned into a
                            // hold): on to its hold limit, or, in the forced
                            // FIFO, to its request timeout.
                            self.held = true;
                            deadline = next_deadline(true, reported);
                        }
                        // Past its request timeout in the forced FIFO: it
                        // runs outside the forced cap.
                        Deadline::Forced(group) => {
                            self.held = true;
                            break Some(Grant {
                                group,
                                held: true,
                                forced: false,
                            });
                        }
                        // Admitted just now: the notification is already sent.
                        Deadline::Granted => {
                            deadline = Instant::now() + Duration::from_secs(1);
                        }
                    }
                }
            }
        };
        self.done = true;
        let waited = started.elapsed();
        if self.held {
            Metrics::record_session_admission_hold_wait(waited);
        } else {
            Metrics::record_session_admission_queue_wait(waited);
        }
        if outcome.is_none() {
            warn!("Session admission lost a parked request's notification; letting it through");
        }
        // Without a group the request runs outside the gate's count.
        Waited::Admitted(admission.start_request(
            outcome.map(|grant| grant.group),
            outcome.is_some_and(|grant| grant.forced),
        ))
    }

    /// The parked bodies reached their budget while this request read its
    /// own ([`Core::over_budget`]): a new conversation is refused, a held
    /// request runs now, one admitted meanwhile runs as admitted.
    async fn over_budget(mut self) -> Waited {
        let id = self.id;
        match self
            .admission
            .with_core(|core| core.over_budget(id, Instant::now()))
        {
            Deadline::Rejected => {
                self.done = true;
                Waited::BufferFull
            }
            Deadline::Forced(group) => {
                self.done = true;
                Metrics::record_session_admission_hold_wait(self.since.elapsed());
                Waited::Admitted(self.admission.start_request(Some(group), false))
            }
            // Admitted already: its notification is in the channel.
            Deadline::Granted | Deadline::StillQueued | Deadline::StillHeld => self.wait().await,
        }
    }

    /// A held request's hold limit passed while it read its own body
    /// ([`Core::hold_limit_mid_body`]): it runs now as a forced turn, past
    /// the forced cap if need be; one admitted meanwhile runs as admitted.
    async fn hold_limit_mid_body(mut self) -> Waited {
        let id = self.id;
        match self
            .admission
            .with_core(|core| core.hold_limit_mid_body(id, Instant::now()))
        {
            Some(group) => {
                self.done = true;
                Metrics::record_session_admission_hold_wait(self.since.elapsed());
                Waited::Admitted(self.admission.start_request(Some(group), true))
            }
            // Admitted already: its notification is in the channel.
            None => self.wait().await,
        }
    }
}

/// The bytes of one parked request's body held in memory, counted against
/// `max_buffered_body_bytes` until dropped (each chunk's data plus
/// [`PARKED_CHUNK_OVERHEAD`]: what is added is what the drop releases).
struct Buffered {
    admission: Arc<SessionAdmission>,
    bytes: usize,
}

impl Buffered {
    /// Count `len` more bytes; `false`, with nothing counted, when they
    /// would cross the budget.
    fn add(&mut self, len: usize) -> bool {
        let budget = self.admission.max_buffered_body_bytes;
        let counted = self.admission.buffered_body_bytes.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |held| held.checked_add(len).filter(|total| *total <= budget),
        );
        match counted {
            Ok(_) => {
                self.bytes += len;
                true
            }
            Err(_) => false,
        }
    }
}

impl Drop for Buffered {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.admission
                .buffered_body_bytes
                .fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

/// A parked request's body, read before it waits.
enum ParkedBody {
    /// Read whole; its bytes count against the budget until the wait ends.
    Complete(Body, Buffered),
    /// The budget ran out: the chunks read, and the rest of the body unread.
    OverBudget(Vec<Bytes>, Body),
    /// A held request's read reached its hold limit: the chunks read (their
    /// bytes count against the budget until the request runs), and the rest
    /// of the body unread.
    HoldLimit(Vec<Bytes>, Body, Buffered),
    /// The read failed: the answer to send.
    Failed(Response),
}

/// Give back the turn of a grant that never ran: its group's turn and, for
/// a forced turn, its place under the forced cap.
fn give_back(core: &mut Core<oneshot::Sender<Grant>>, grant: Grant) {
    let now = Instant::now();
    core.abandon(grant.group, now);
    if grant.forced {
        core.end_forced(now);
    }
}

/// `since + after`, or a deadline past any real wait when the sum does not
/// fit the clock (a timeout set too large to matter).
fn deadline_after(since: Instant, after: Duration) -> Instant {
    since
        .checked_add(after)
        .unwrap_or_else(|| since + FAR_FUTURE)
}

/// What was read of a body, followed by the rest of it, unread.
fn read_then_rest(read: Vec<Bytes>, rest: Body) -> Body {
    Body::from_stream(
        stream::iter(read.into_iter().map(Ok::<_, axum::Error>)).chain(rest.into_data_stream()),
    )
}

/// Read a parked request's body into memory, under the body watchdog's two
/// clocks (one wait on the client at most the stall timeout, the whole read,
/// counted from `since`, at most `timeouts.total()`) and the parked bodies'
/// budget. A `held` request's read that reaches the whole-read clock (its
/// hold limit) is not refused: it ends there, the rest of the body unread.
async fn read_parked_body(
    admission: &Arc<SessionAdmission>,
    mut body: Body,
    timeouts: RequestBodyTimeouts,
    since: Instant,
    held: bool,
) -> ParkedBody {
    let deadline = deadline_after(since, timeouts.total());
    let mut buffered = Buffered {
        admission: Arc::clone(admission),
        bytes: 0,
    };
    let mut chunks = Vec::new();
    loop {
        let wait_until = match timeouts.stall() {
            Some(stall) => deadline.min(deadline_after(Instant::now(), stall)),
            None => deadline,
        };
        let frame = match tokio::time::timeout_at(wait_until, body.frame()).await {
            Ok(frame) => frame,
            Err(_) if Instant::now() >= deadline && held => {
                return ParkedBody::HoldLimit(chunks, body, buffered);
            }
            Err(_) if Instant::now() >= deadline => {
                return ParkedBody::Failed(body_timed_out_response(timeouts));
            }
            Err(_) => return ParkedBody::Failed(body_stalled_response(timeouts)),
        };
        match frame {
            None => break,
            Some(Ok(frame)) => {
                // Trailers are dropped, as a buffered read drops them.
                let Ok(data) = frame.into_data() else {
                    continue;
                };
                let counted = buffered.add(data.len().saturating_add(PARKED_CHUNK_OVERHEAD));
                chunks.push(data);
                if !counted {
                    return ParkedBody::OverBudget(chunks, body);
                }
            }
            Some(Err(error)) if crossed_payload_limit(&error) => {
                return ParkedBody::Failed(request_body_too_large_response());
            }
            Some(Err(error)) => {
                warn!(%error, "Parked request's body could not be read; ending the request");
                return ParkedBody::Failed(create_error(
                    StatusCode::BAD_REQUEST,
                    "request_body_read_failed",
                    "The request body could not be read",
                ));
            }
        }
    }
    let body = match chunks.len() {
        1 => Body::from(chunks.pop().unwrap_or_default()),
        _ => Body::new(ReadBody::new(chunks)),
    };
    ParkedBody::Complete(body, buffered)
}

/// A body read whole in several chunks, handed on as those chunks rather
/// than copied into one buffer, with its exact length as the size hint (as
/// a body made of one buffer has).
struct ReadBody {
    chunks: VecDeque<Bytes>,
    remaining: u64,
}

impl ReadBody {
    fn new(chunks: Vec<Bytes>) -> Self {
        let remaining = chunks.iter().map(|chunk| chunk.len() as u64).sum();
        Self {
            chunks: chunks.into(),
            remaining,
        }
    }
}

impl HttpBody for ReadBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        // Every field is `Unpin`.
        let this = self.get_mut();
        let chunk = this.chunks.pop_front();
        if let Some(chunk) = &chunk {
            this.remaining -= chunk.len() as u64;
        }
        Poll::Ready(chunk.map(|chunk| Ok(Frame::data(chunk))))
    }

    fn is_end_stream(&self) -> bool {
        self.chunks.is_empty()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.remaining)
    }
}

impl Drop for Parked {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let id = self.id;
        let receiver = self.receiver.take();
        self.admission
            .with_core(|core| match core.cancel(id, Instant::now()) {
                Cancel::Removed => {}
                Cancel::Granted => {
                    // Admitted after all: the notification is in the channel
                    // (sent under the lock this closure holds).
                    if let Some(grant) = receiver.and_then(|mut receiver| receiver.try_recv().ok())
                    {
                        give_back(core, grant);
                    }
                }
            });
    }
}

/// The gate as a route layer.
#[derive(Clone)]
pub struct SessionAdmissionLayer {
    admission: Arc<SessionAdmission>,
}

impl SessionAdmissionLayer {
    pub fn new(admission: Arc<SessionAdmission>) -> Self {
        Self { admission }
    }
}

impl<S> Layer<S> for SessionAdmissionLayer {
    type Service = SessionAdmissionService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        SessionAdmissionService {
            inner,
            admission: Arc::clone(&self.admission),
        }
    }
}

/// The service [`SessionAdmissionLayer`] wraps a route in.
#[derive(Clone)]
pub struct SessionAdmissionService<S> {
    inner: S,
    admission: Arc<SessionAdmission>,
}

impl<S> Service<Request<Body>> for SessionAdmissionService<S>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible> + Clone + Send + 'static,
    S::Future: Send + 'static,
{
    type Response = Response;
    type Error = Infallible;
    type Future = SessionAdmissionFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request<Body>) -> Self::Future {
        if !is_turn(&request) {
            return SessionAdmissionFuture::Bypass {
                inner: self.inner.call(request),
            };
        }
        match self.admission.arrive(request.headers()) {
            Gate::Enter(turn) => SessionAdmissionFuture::Admitted {
                inner: self.inner.call(request),
                turn: Some(turn),
            },
            Gate::Shed(response) => SessionAdmissionFuture::Shed {
                response: Some(response),
            },
            Gate::Park(parked) => {
                debug!("Session admission parks a request");
                // The route service a parked request is handed to is the one
                // that reported ready; the clone stays here.
                let clone = self.inner.clone();
                let route = std::mem::replace(&mut self.inner, clone);
                SessionAdmissionFuture::Parked {
                    inner: Box::pin(run_after_wait(route, request, parked)),
                }
            }
        }
    }
}

/// Whether `request` carries a conversation turn: a POST to one of
/// [`TURN_PATHS`].
fn is_turn(request: &Request<Body>) -> bool {
    request.method() == Method::POST && TURN_PATHS.contains(&request.uri().path())
}

/// The wait of a parked request, then the route, or the refusal.
async fn run_after_wait<S>(
    mut route: S,
    request: Request<Body>,
    parked: Parked,
) -> Result<Response, Infallible>
where
    S: Service<Request<Body>, Response = Response, Error = Infallible>,
{
    let admission = Arc::clone(&parked.admission);
    // Read the body before the wait (see the module docs). The edge's
    // payload limit still bounds its size. An early return drops `parked`,
    // which takes it out of the queue or the holds. A queued new
    // conversation's read is bounded as if it had entered at once (the
    // request timeout), a request held at its arrival by its hold limit,
    // where it runs at once. A queued request that turns into a hold during
    // the read keeps the queued bound until the read ends; its hold limit,
    // still counted from its arrival, applies once the wait starts (see the
    // module docs).
    let (parts, body) = request.into_parts();
    let held = parked.held;
    let timeouts = if held {
        admission.held_body_timeouts
    } else {
        admission.queued_body_timeouts
    };
    let (body, waited) =
        match read_parked_body(&admission, body, timeouts, parked.since, held).await {
            ParkedBody::Complete(body, buffered) => {
                let waited = parked.wait().await;
                // The body leaves the budget as the wait ends.
                drop(buffered);
                (body, waited)
            }
            // What was read goes on ahead of the rest, still unread.
            ParkedBody::OverBudget(read, rest) => {
                (read_then_rest(read, rest), parked.over_budget().await)
            }
            // Its hold limit has passed with its body still arriving: it runs
            // at once as a forced turn (or as admitted if a grant came during
            // the read), not in the forced FIFO; what was read leaves the
            // budget as it runs.
            ParkedBody::HoldLimit(read, rest, buffered) => {
                let waited = parked.hold_limit_mid_body().await;
                drop(buffered);
                (read_then_rest(read, rest), waited)
            }
            ParkedBody::Failed(response) => return Ok(response),
        };
    match waited {
        Waited::Admitted(turn) => {
            let mut request = Request::from_parts(parts, body);
            // The bound ahead of worker selection counts from here.
            restamp_accepted_at(request.extensions_mut());
            let Ok(mut response) = route.call(request).await;
            hand_turn(&mut response, turn);
            Ok(response)
        }
        Waited::QueueTimeout => {
            debug!("New conversation timed out waiting for session admission, returning 429");
            Ok(admission.shed(
                "session_admission_queue_timeout",
                "timed out waiting for a conversation slot",
            ))
        }
        Waited::BufferFull => {
            debug!(
                "Request bodies buffered at session admission reached their budget, returning 429"
            );
            Ok(admission.shed(
                "session_admission_buffer_full",
                "too many request bodies are buffered by requests waiting for admission",
            ))
        }
    }
}

/// The turn on the response: held until the body ends or is dropped. The
/// head is out: the turn serves its group unless the response is not a
/// success (here, or as the client gets it at the edge) or its body ends
/// before its first data frame (see the module docs).
fn hand_turn(response: &mut Response, mut turn: Turn) {
    turn.failed = !response.status().is_success();
    BodyDuties::hand(response, |duties| {
        duties.session = Some(Box::new(turn));
    });
}

pin_project! {
    /// The gate's future: the route's own future when the request is not a
    /// turn (untouched) or runs at once (keyless included), the boxed wait
    /// when it is parked, the refusal when it is shed.
    #[project = SessionAdmissionProj]
    pub enum SessionAdmissionFuture<F> {
        Bypass { #[pin] inner: F },
        Admitted { #[pin] inner: F, turn: Option<Turn> },
        Parked { #[pin] inner: BoxFuture<'static, Result<Response, Infallible>> },
        Shed { response: Option<Response> },
    }
}

impl<F> Future for SessionAdmissionFuture<F>
where
    F: Future<Output = Result<Response, Infallible>>,
{
    type Output = Result<Response, Infallible>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.project() {
            SessionAdmissionProj::Bypass { inner } => inner.poll(cx),
            SessionAdmissionProj::Admitted { inner, turn } => {
                let Ok(mut response) = ready!(inner.poll(cx));
                if let Some(turn) = turn.take() {
                    hand_turn(&mut response, turn);
                }
                Poll::Ready(Ok(response))
            }
            SessionAdmissionProj::Parked { inner } => inner.poll(cx),
            SessionAdmissionProj::Shed { response } => Poll::Ready(Ok(response
                .take()
                .unwrap_or_else(|| Response::new(Body::empty())))),
        }
    }
}

#[cfg(test)]
mod tests;
