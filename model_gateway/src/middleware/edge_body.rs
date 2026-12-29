//! The one body wrapper of the HTTP edge; inner layers hand it their duties through the response's
//! extensions (`BodyDuties`). A layer that rebuilds a response without its extensions drops them:
//! the permit and keep-alive end with the head, the span closes unpolled, and the conversation
//! gate's turn is told that the client got no answer.

use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{ready, Context, Poll},
    time::Instant,
};

use axum::{
    body::{Body, Bytes},
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};

use super::{
    logging::SpanDuty,
    metrics::{BodyProgress, ResponseOutcome},
    sse_keepalive::KeepAlive,
};
use crate::observability::{
    inflight_tracker::{InFlightGuard, InFlightRequestTracker},
    metrics::Metrics,
};

pub(crate) trait Permit: Send {
    /// `false` ends the body here without the frame: the priority scheduler preempted the request
    /// before its first byte. Not asked for an empty data frame, which carries no byte.
    fn first_data_frame(&mut self) -> bool {
        true
    }

    /// The client got no answer (see `BodyDuties::session`). Called before the permit is released.
    fn ended_before_first_byte(&mut self) {}
}

#[derive(Default)]
pub(crate) struct BodyDuties {
    pub(crate) permit: Option<Box<dyn Permit>>,
    /// The conversation gate's running turn (`session_admission`), released with the body. Told
    /// once of the handler's first non-empty data frame (a keep-alive is not one), or that the
    /// client got no answer: a head that is not a success, a refused first frame, a body that
    /// failed or was dropped before that frame, or duties no edge took.
    pub(crate) session: Option<Box<dyn Permit>>,
    pub(crate) keep_alive: Option<KeepAlive>,
    pub(crate) head_at: Option<Instant>,
    pub(crate) span: Option<SpanDuty>,
    /// Private: a failure handed through `hand` would be overwritten by `take`, and a carried cell
    /// handed too would sit inside its own mutex, a cycle only `take` breaks.
    failure: Option<BodyFailure>,
}

#[cfg(test)]
impl BodyDuties {
    pub(crate) fn take_failure(&mut self) -> Option<BodyFailure> {
        self.failure.take()
    }
}

/// `http::Extensions` holds `Clone` values only, so the duties travel behind a lock; the metrics
/// layer takes them out before the response reaches the server.
#[derive(Default)]
struct DutyCell {
    duties: Mutex<BodyDuties>,
    failed: AtomicBool,
}

#[derive(Clone, Default)]
struct DutySlot(Arc<DutyCell>);

impl BodyDuties {
    pub(crate) fn hand(response: &mut Response, fill: impl FnOnce(&mut Self)) {
        let slot = response
            .extensions_mut()
            .get_or_insert_default::<DutySlot>();
        fill(&mut slot.0.duties.lock().unwrap_or_else(PoisonError::into_inner));
    }

    pub(crate) fn take(response: &mut Response) -> Self {
        let Some(DutySlot(cell)) = response.extensions_mut().remove::<DutySlot>() else {
            return Self::default();
        };
        match Arc::try_unwrap(cell) {
            Ok(cell) => {
                let failed = cell.failed.load(Ordering::Acquire);
                let mut duties = cell
                    .duties
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner);
                if failed {
                    let word = BodyFailure::default();
                    word.tell();
                    duties.failure = Some(word);
                }
                duties
            }
            Err(shared) => {
                let mut duties = std::mem::take(
                    &mut *shared.duties.lock().unwrap_or_else(PoisonError::into_inner),
                );
                duties.failure = Some(BodyFailure(shared));
                duties
            }
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct BodyFailure(Arc<DutyCell>);

impl BodyFailure {
    pub(crate) fn carry(&self, response: &mut Response) {
        let inside = response
            .extensions_mut()
            .insert(DutySlot(Arc::clone(&self.0)));
        if let Some(DutySlot(inside)) = inside {
            let handed =
                std::mem::take(&mut *inside.duties.lock().unwrap_or_else(PoisonError::into_inner));
            *self.0.duties.lock().unwrap_or_else(PoisonError::into_inner) = handed;
        }
    }

    pub(crate) fn tell(&self) {
        self.0.failed.store(true, Ordering::Release);
    }

    pub(crate) fn told(&self) -> bool {
        self.0.failed.load(Ordering::Acquire)
    }
}

impl Drop for BodyDuties {
    fn drop(&mut self) {
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
        if let Some(session) = &mut self.session {
            session.ended_before_first_byte();
        }
    }
}

pub(crate) struct EdgeBody {
    inner: Body,
    guard: Option<InFlightGuard>,
    tracker: Arc<InFlightRequestTracker>,
    outcome: ResponseOutcome,
    progress: BodyProgress,
    span: Option<SpanDuty>,
    permit: Option<Box<dyn Permit>>,
    session: Option<Box<dyn Permit>>,
    keep_alive: Option<KeepAlive>,
    failure: Option<BodyFailure>,
    /// Whether a frame was ever asked for. A body dropped before any poll was never meant to
    /// be sent (the answer to a HEAD request), not cut short by the client.
    polled: bool,
    first_data_out: bool,
    /// The handler's first non-empty data frame went out (a keep-alive is not one).
    handler_data_out: bool,
    /// The session was told that the client got no answer from the handler.
    session_told: bool,
    ended: bool,
}

impl EdgeBody {
    pub(super) fn new(
        inner: Body,
        guard: InFlightGuard,
        tracker: Arc<InFlightRequestTracker>,
        outcome: ResponseOutcome,
        progress: BodyProgress,
        mut duties: BodyDuties,
    ) -> Self {
        let mut body = Self {
            inner,
            guard: Some(guard),
            tracker,
            outcome,
            progress,
            span: duties.span.take(),
            permit: duties.permit.take(),
            session: duties.session.take(),
            keep_alive: duties.keep_alive.take(),
            failure: duties.failure.take(),
            polled: false,
            first_data_out: false,
            handler_data_out: false,
            session_told: false,
            ended: false,
        };
        // A layer between the gate and the edge (a WASM `OnResponse` module) may have refused or
        // rewritten a success: the head the client gets decides.
        if !body.outcome.head_succeeded() {
            body.no_answer();
        }
        // An already-complete body (an empty unary response) may never be polled: finish it now.
        if body.inner.is_end_stream() {
            body.finished_unpolled();
        }
        body
    }

    fn release(&mut self) {
        if let Some(guard) = self.guard.take() {
            // Drop before reading len() so the gauge reflects the decrement.
            drop(guard);
            Metrics::set_http_connections_active(self.tracker.len());
        }
    }

    fn finished(&mut self) {
        self.release();
        if self.failure.as_ref().is_some_and(BodyFailure::told) {
            self.outcome.body_failed();
        } else {
            self.outcome.completed();
        }
        if let Some(span) = &mut self.span {
            span.ended(self.progress.sent());
        }
        self.permit = None;
        self.session = None;
        self.keep_alive = None;
    }

    fn finished_unpolled(&mut self) {
        self.release();
        if self.failure.as_ref().is_some_and(BodyFailure::told) {
            self.outcome.body_failed();
        } else {
            self.outcome.completed();
        }
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
        self.permit = None;
        self.session = None;
        self.keep_alive = None;
    }

    fn failed(&mut self, error: &axum::Error) {
        self.no_answer();
        self.release();
        self.outcome.body_failed();
        if let Some(span) = &mut self.span {
            span.failed(error, self.progress.sent());
        }
        self.permit = None;
        self.session = None;
        self.keep_alive = None;
    }

    /// The client got no answer from the handler: the session is told, once, unless the handler's
    /// first data frame already went out.
    fn no_answer(&mut self) {
        if self.handler_data_out || self.session_told {
            return;
        }
        self.session_told = true;
        if let Some(session) = &mut self.session {
            session.ended_before_first_byte();
        }
    }

    fn data_frame_allowed(&mut self) -> bool {
        if self.first_data_out {
            return true;
        }
        self.first_data_out = true;
        self.permit
            .as_mut()
            .is_none_or(|permit| permit.first_data_frame())
    }

    fn end_before_first_byte(&mut self) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        self.ended = true;
        if let Some(permit) = &mut self.permit {
            permit.ended_before_first_byte();
        }
        self.no_answer();
        self.finished();
        Poll::Ready(None)
    }
}

impl HttpBody for EdgeBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        // `Body` is `Unpin` (it is `UnsyncBoxBody`), and so is everything else held here, so
        // `get_mut` is sound.
        let this = self.get_mut();
        this.polled = true;
        if this.ended {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    // An empty data frame (a flush) is the first byte of neither duty.
                    if !data.is_empty() {
                        if !this.data_frame_allowed() {
                            return this.end_before_first_byte();
                        }
                        // The preemption watch may have put a keep-alive ahead of the body
                        // (`placement::await_first_frame`): it is no answer of the handler.
                        let ping = |keep_alive: &KeepAlive| keep_alive.is_ping(data);
                        if !this.handler_data_out && !this.keep_alive.as_ref().is_some_and(ping) {
                            this.handler_data_out = true;
                            if let Some(session) = &mut this.session {
                                session.first_data_frame();
                            }
                        }
                    }
                    if let Some(keep_alive) = &mut this.keep_alive {
                        keep_alive.frame_out(data);
                    }
                }
                // At its end a consumer may stop polling and never ask for the None, under the
                // http_body contract (an HTTP/1.1 server stops at the declared length).
                if this.progress.frame_out(&frame, this.inner.is_end_stream()) {
                    this.finished();
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(None) => {
                this.finished();
                Poll::Ready(None)
            }
            Poll::Ready(Some(Err(error))) => {
                this.failed(&error);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Pending => {
                let Some(keep_alive) = &mut this.keep_alive else {
                    return Poll::Pending;
                };
                let frame = ready!(keep_alive.poll_silence(cx));
                if !this.data_frame_allowed() {
                    return this.end_before_first_byte();
                }
                let frame = Frame::data(frame);
                if this.progress.frame_out(&frame, false) {
                    this.finished();
                }
                Poll::Ready(Some(Ok(frame)))
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.ended || self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for EdgeBody {
    fn drop(&mut self) {
        self.release();
        if self.polled {
            self.no_answer();
            self.outcome.client_closed();
            if let Some(span) = &mut self.span {
                span.client_closed(self.progress.sent());
            }
        } else {
            self.outcome.completed();
            if let Some(span) = &mut self.span {
                span.unpolled();
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn at_the_edge(mut response: Response) -> Response {
    let tracker = InFlightRequestTracker::new();
    let guard = tracker.track();
    let mut outcome = ResponseOutcome::pending(super::metrics::PathLabel::Static("/test"));
    outcome.head(&mut response);
    let progress = BodyProgress::new(&response);
    let duties = BodyDuties::take(&mut response);
    response.map(|body| {
        Body::new(EdgeBody::new(
            body, guard, tracker, outcome, progress, duties,
        ))
    })
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/edge_body/tests.rs"]
mod tests;
