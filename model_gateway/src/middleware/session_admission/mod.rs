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
//! of taking a slot of its own, so a parent admitted can never wait on its
//! own subagent). The body of a request that runs at once is never read
//! here. A parked request's body is read into memory before it waits, so
//! the client's socket drains: left unread, a body larger than the server's
//! receive buffer holds the TCP window at zero, and a client that set
//! TCP_USER_TIMEOUT drops the connection once the wait outlasts it, failing
//! the turn when it is finally admitted.
//!
//! The rules live in [`core`], a state machine with no clock and no lock;
//! this module holds it behind a mutex, parks the requests it queues or
//! holds on a oneshot each, carries each running turn on the response body
//! (released when the body ends or is dropped, as the request permit is),
//! runs the once-a-second sweep that expires idle groups, and publishes the
//! metrics. It sits in the protected stack between tenant resolution and the
//! request-level admission, so a parked new conversation holds no request
//! permit while it waits.

pub(crate) mod core;

use std::{
    convert::Infallible,
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Weak,
    },
    task::{ready, Context, Poll},
};

use axum::{
    body::Body,
    extract::Request,
    http::{header::RETRY_AFTER, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::Response,
};
use futures_util::future::BoxFuture;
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

use self::core::{Arrival, Cancel, Core, CoreConfig, Counters, Deadline, GroupId, Snapshot};
use super::{
    body_timeout::{crossed_payload_limit, request_body_too_large_response, REQUEST_BODY_TIMEOUT},
    edge_body::{BodyDuties, Permit},
    tenant_resolution::restamp_accepted_at,
};
use crate::{
    config::SessionAdmissionConfig,
    observability::metrics::{Metrics, SessionAdmissionTotals},
    routers::error::create_error,
};

/// Keys longer than this are not conversation keys: the request passes as
/// one without a key.
const MAX_KEY_BYTES: usize = 512;

/// How many expired keys are remembered, so a conversation that comes back
/// after its idle timeout is active again at once instead of waiting.
const EXPIRED_MEMORY: usize = 65_536;

/// How often idle groups are expired and freed slots handed to the queue.
const SWEEP_INTERVAL: Duration = Duration::from_secs(1);

/// The state shared by the layer, the sweep and the admin routes.
pub struct SessionAdmission {
    core: Mutex<Core<oneshot::Sender<GroupId>>>,
    key_header: HeaderName,
    parent_header: HeaderName,
    queue_timeout: Duration,
    hold_limit: Duration,
    retry_after: HeaderValue,
    /// Requests past the gate whose response has sent no body byte yet,
    /// keyless ones included: the load signal ahead of a collapse.
    pre_first_byte: AtomicUsize,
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
    /// Requests held under overload.
    pub held: usize,
    /// Requests past the gate (keyless ones included) whose response has
    /// sent no body byte yet.
    pub pre_first_byte_requests: usize,
    pub overload_hold: bool,
}

impl SessionAdmission {
    /// The gate for `config`, or `None` when it is off (`max_active` 0).
    /// `request_timeout_secs` bounds how long a held request waits.
    pub fn from_config(
        config: &SessionAdmissionConfig,
        request_timeout_secs: u64,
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
        });
        let admission = Arc::new(Self {
            core: Mutex::new(core),
            key_header: header(&config.key_header, "key_header")?,
            parent_header: header(&config.parent_header, "parent_header")?,
            queue_timeout: Duration::from_secs(config.queue_timeout_secs),
            hold_limit: Duration::from_secs(request_timeout_secs),
            retry_after: HeaderValue::from(config.retry_after_secs),
            pre_first_byte: AtomicUsize::new(0),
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
            pre_first_byte_requests: self.pre_first_byte.load(Ordering::Relaxed),
            overload_hold: core.overload_hold(),
        }
    }

    /// Change the bound at run time (at least 1). Lowering it evicts no
    /// conversation; raising it admits from the queue at once.
    pub fn set_max_active(&self, max_active: usize) {
        self.with_core(|core| core.set_max_active(max_active, Instant::now()));
    }

    /// Expire the idle groups and hand their slots on.
    pub(crate) fn sweep(&self, now: Instant) {
        self.with_core(|core| core.sweep(now));
    }

    /// Run `op` on the state machine, notify every parked request it
    /// admitted (under the lock, so a cancellation that takes the lock after
    /// finds its notification already sent), then publish the metrics.
    fn with_core<R>(&self, op: impl FnOnce(&mut Core<oneshot::Sender<GroupId>>) -> R) -> R {
        let (result, snapshot, counters) = {
            let mut core = self.core.lock();
            let result = op(&mut core);
            for (notify, group) in core.take_ready() {
                // A receiver gone without cancelling cannot happen (the
                // waiter cancels under this lock before dropping it); if it
                // did, its turn would be released by the idle timeout.
                let _ = notify.send(group);
            }
            (result, core.snapshot(), core.counters())
        };
        publish(&snapshot, &counters);
        result
    }

    fn publish_now(&self) {
        let (snapshot, counters) = {
            let core = self.core.lock();
            (core.snapshot(), core.counters())
        };
        publish(&snapshot, &counters);
        Metrics::set_session_admission_pre_first_byte(self.pre_first_byte.load(Ordering::Relaxed));
    }

    /// A request goes past the gate: its turn (of `group`, or of none for a
    /// request without a key) counts as before its first byte until the
    /// response's first body frame.
    fn start_request(self: &Arc<Self>, group: Option<GroupId>) -> Turn {
        let count = self.pre_first_byte.fetch_add(1, Ordering::Relaxed) + 1;
        Metrics::set_session_admission_pre_first_byte(count);
        Turn {
            admission: Arc::clone(self),
            group,
            before_first_byte: true,
        }
    }

    fn first_byte_out(&self) {
        let count = self.pre_first_byte.fetch_sub(1, Ordering::Relaxed) - 1;
        Metrics::set_session_admission_pre_first_byte(count);
    }

    /// The conversation key and parent key of a request.
    fn keys<'h>(&self, headers: &'h HeaderMap) -> (Option<&'h str>, Option<&'h str>) {
        let read = |name: &HeaderName| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|value| !value.is_empty() && value.len() <= MAX_KEY_BYTES)
        };
        (read(&self.key_header), read(&self.parent_header))
    }

    /// Decide on an arriving request.
    fn arrive(self: &Arc<Self>, headers: &HeaderMap) -> Gate {
        let (key, parent) = self.keys(headers);
        let mut receiver = None;
        let arrival = self.with_core(|core| {
            core.arrive(key, parent, Instant::now(), || {
                let (sender, rx) = oneshot::channel();
                receiver = Some(rx);
                sender
            })
        });
        match (arrival, receiver) {
            (Arrival::Keyless, _) => Gate::Enter(self.start_request(None)),
            (Arrival::Enter(group), _) => Gate::Enter(self.start_request(Some(group))),
            (Arrival::QueueFull, _) => {
                warn!("Session admission queue is full, returning 429");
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
            }),
            (Arrival::Held(id), Some(receiver)) => Gate::Park(Parked {
                admission: Arc::clone(self),
                id,
                receiver: Some(receiver),
                held: true,
                done: false,
            }),
            // A parked arrival always made its channel.
            (Arrival::Queued(_) | Arrival::Held(_), None) => Gate::Enter(self.start_request(None)),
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

fn publish(snapshot: &Snapshot, counters: &Counters) {
    Metrics::set_session_admission_gauges(
        snapshot.max_active,
        snapshot.active_groups,
        snapshot.active_sessions,
        snapshot.waiting,
        snapshot.held,
    );
    Metrics::set_session_admission_totals(&SessionAdmissionTotals {
        admitted: counters.admitted,
        attached: counters.attached,
        reactivated: counters.reactivated,
        expired: counters.expired,
        rejected_queue_full: counters.rejected_queue_full,
        rejected_queue_timeout: counters.rejected_queue_timeout,
        keyless: counters.keyless,
        held: counters.held,
        hold_forced: counters.hold_forced,
    });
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
    before_first_byte: bool,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.before_first_byte {
            self.admission.first_byte_out();
        }
        if let Some(group) = self.group {
            self.admission
                .with_core(|core| core.end_turn(group, Instant::now()));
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
}

/// A parked request: its place in the queue or among the holds. Dropped
/// before it is admitted (the client went away), it leaves; dropped after
/// its admission but before the request ran, it gives the turn back.
struct Parked {
    admission: Arc<SessionAdmission>,
    id: u64,
    receiver: Option<oneshot::Receiver<GroupId>>,
    held: bool,
    done: bool,
}

/// How a parked request's wait ended.
enum Waited {
    Admitted(Turn),
    QueueTimeout,
}

impl Parked {
    async fn wait(mut self) -> Waited {
        let started = Instant::now();
        let admission = Arc::clone(&self.admission);
        let id = self.id;
        let mut deadline = started
            + if self.held {
                admission.hold_limit
            } else {
                admission.queue_timeout
            };
        // The receiver stays in `self` while the wait runs: a wait dropped
        // half-way (the client went away) leaves it to `Drop`, which reads
        // a notification that raced the cancellation and gives the turn back.
        let outcome = loop {
            let Some(receiver) = self.receiver.as_mut() else {
                break None;
            };
            match tokio::time::timeout_at(deadline, receiver).await {
                Ok(Ok(group)) => break Some(group),
                // The state machine dropped the notification unsent: only at
                // shutdown. Let the request through.
                Ok(Err(_)) => break None,
                Err(_) => {
                    let now = Instant::now();
                    let hold_limit_passed = now >= started + admission.hold_limit;
                    match admission.with_core(|core| core.deadline(id, hold_limit_passed, now)) {
                        Deadline::Rejected => {
                            self.done = true;
                            return Waited::QueueTimeout;
                        }
                        Deadline::StillHeld => {
                            // A queued request turned into a hold (its parent's
                            // group is past the limit): its bound is the hold limit.
                            self.held = true;
                            deadline = started + admission.hold_limit;
                        }
                        Deadline::Forced(group) => break Some(group),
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
        Waited::Admitted(admission.start_request(outcome))
    }
}

impl Drop for Parked {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let id = self.id;
        let receiver = self.receiver.take();
        self.admission.with_core(|core| match core.cancel(id) {
            Cancel::Removed => {}
            Cancel::Granted => {
                // Admitted after all: the notification is in the channel
                // (sent under the lock this closure holds).
                if let Some(group) = receiver.and_then(|mut receiver| receiver.try_recv().ok()) {
                    core.abandon(group, Instant::now());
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
    // payload limit still bounds its size, and the hold limit (the request
    // timeout) bounds the read, as the body watchdog bounds a buffered read.
    // An early return drops `parked`, which takes it out of the queue or the
    // holds.
    let (parts, body) = request.into_parts();
    let read = tokio::time::timeout(admission.hold_limit, axum::body::to_bytes(body, usize::MAX));
    let bytes = match read.await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) if crossed_payload_limit(&error) => {
            return Ok(request_body_too_large_response());
        }
        Ok(Err(error)) => {
            warn!(%error, "Parked request's body could not be read; ending the request");
            return Ok(create_error(
                StatusCode::BAD_REQUEST,
                "request_body_read_failed",
                "The request body could not be read",
            ));
        }
        Err(_) => {
            let timeout_secs = admission.hold_limit.as_secs();
            warn!(
                timeout_secs,
                "Parked request's body still incomplete at the request timeout; ending the request"
            );
            return Ok(create_error(
                StatusCode::REQUEST_TIMEOUT,
                REQUEST_BODY_TIMEOUT,
                format!("Request body was not complete after {timeout_secs} seconds"),
            ));
        }
    };
    let mut request = Request::from_parts(parts, Body::from(bytes));
    match parked.wait().await {
        Waited::Admitted(turn) => {
            // The bound ahead of worker selection counts from here.
            restamp_accepted_at(request.extensions_mut());
            let Ok(mut response) = route.call(request).await;
            hand_turn(&mut response, turn);
            Ok(response)
        }
        Waited::QueueTimeout => {
            warn!("New conversation timed out waiting for session admission, returning 429");
            Ok(admission.shed(
                "session_admission_queue_timeout",
                "timed out waiting for a conversation slot",
            ))
        }
    }
}

/// The turn on the response: held until the body ends or is dropped.
fn hand_turn(response: &mut Response, turn: Turn) {
    BodyDuties::hand(response, |duties| {
        duties.session = Some(Box::new(turn));
    });
}

pin_project! {
    /// The gate's future: the route's own future when the request runs at
    /// once (keyless included), the boxed wait when it is parked, the
    /// refusal when it is shed.
    #[project = SessionAdmissionProj]
    pub enum SessionAdmissionFuture<F> {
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
