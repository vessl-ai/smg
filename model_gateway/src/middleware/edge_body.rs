//! The one body wrapper of the HTTP edge.
//!
//! Four layers of the server's stack have a duty that outlives the handler
//! and ends with the response body: the HTTP metrics layer (the in-flight
//! guard, the response counted once its outcome is known), the request-span
//! layer (the span kept open until the body ends, the client-close line of
//! the access log), the admission layer (the permit held until the body
//! ends) and the SSE keep-alive (a frame after an interval of silence). Each
//! used to wrap the body in a boxed `Body` type of its own, so a streamed
//! frame crossed four boxed `poll_frame`s, and two of them evaluated the
//! "has the body ended" rule. The body is wrapped once instead: `EdgeBody`,
//! built by the metrics layer, the outermost of the four, which wraps every
//! response. The layers inside hand it what they used to keep in their own
//! wrappers through the response's extensions (`BodyDuties`) and wrap
//! nothing themselves.
//!
//! The hand-over rides on the response's extensions, so it holds across the
//! layers that keep them. A layer between a producer and the edge that
//! builds the response again from scratch (the WASM middleware's reject and
//! modify phases do, with `Response::builder()`) drops the duties handed so
//! far with the old response: the permit, the conversation gate's turn and
//! the keep-alive end there, as their in-body wrappers did when such a layer
//! drained the old body, and the span closes with the head (`BodyDuties`'
//! drop). Behind a WASM `OnResponse` module that rebuilds the response, the
//! request-level permit and the conversation turn are therefore released at
//! the response head, not at the body's end. A layer that
//! replaces the body but keeps the parts (the Messages error envelope) keeps
//! them.
//!
//! The duties end as they did. At the body's end (its last frame, the length
//! the response declared, or an error of the body) the response is counted,
//! the in-flight guard and the permit are released and the span closes; a
//! body dropped before that is a client that closed the connection, counted
//! and logged as such; a body already complete when it reaches the edge is
//! finished at once, as it may never be polled.

use std::{
    pin::Pin,
    sync::{Arc, Mutex, PoisonError},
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

/// An admission permit the body carries: released, by its drop, when the
/// body ends or is dropped, and told of the body's first data frame.
pub(crate) trait Permit: Send {
    /// The body's first data frame (a keep-alive frame counts; an empty one,
    /// which carries no byte, passes without this) is about to go out.
    /// `false` ends the body here instead, without the frame: the priority
    /// scheduler preempted the request before its first byte. The default
    /// lets the frame pass.
    fn first_data_frame(&mut self) -> bool {
        true
    }

    /// The body ended before its first data frame went out, because a
    /// permit refused that frame: the client got the response head and no
    /// body. The session (not the request-level permit) is also told when
    /// the body fails, or the client drops it, before the handler's first
    /// data frame. Called before the permit is released. The default does
    /// nothing.
    fn ended_before_first_byte(&mut self) {}
}

/// What the layers inside the edge hand the edge's one body wrapper.
#[derive(Default)]
pub(crate) struct BodyDuties {
    /// The admission permit: the token bucket's or the priority scheduler's.
    pub(crate) permit: Option<Box<dyn Permit>>,
    /// The conversation gate's running turn (`session_admission`): released
    /// with the body, as the permit is (at the response head behind a layer
    /// that rebuilds the response, see the module docs); told of the
    /// handler's first data frame (a keep-alive frame or an empty frame does
    /// not count) once the permit has let it pass, and never refuses it;
    /// told when the permit refused the first frame instead, or the body
    /// failed or was dropped by the client before the handler's first data
    /// frame, so the body ended without one.
    pub(crate) session: Option<Box<dyn Permit>>,
    /// The SSE keep-alive: a frame after an interval of silence.
    pub(crate) keep_alive: Option<KeepAlive>,
    /// When the response head left the handler: the access-log layer's
    /// stamp, which the metrics layer's duration reads instead of the clock.
    pub(crate) head_at: Option<Instant>,
    /// The request span, open until the body ends, with the client-close
    /// line the access log owes if the body is dropped first.
    pub(crate) span: Option<SpanDuty>,
}

/// The response extension that carries [`BodyDuties`] out to the metrics
/// layer. `http::Extensions` holds `Clone` values only, so the duties, none
/// of them clonable, travel in a shared cell; the metrics layer takes them
/// out before the response reaches the server.
#[derive(Clone, Default)]
struct DutySlot(Arc<Mutex<BodyDuties>>);

impl BodyDuties {
    /// Hands the edge's body wrapper a duty through `response`'s extensions:
    /// `fill` sets it on the duties handed over so far.
    pub(crate) fn hand(response: &mut Response, fill: impl FnOnce(&mut Self)) {
        let slot = response
            .extensions_mut()
            .get_or_insert_default::<DutySlot>();
        fill(&mut slot.0.lock().unwrap_or_else(PoisonError::into_inner));
    }

    /// Takes the duties handed over for `response`; none when no layer
    /// inside had one.
    pub(crate) fn take(response: &mut Response) -> Self {
        let Some(DutySlot(cell)) = response.extensions_mut().remove::<DutySlot>() else {
            return Self::default();
        };
        match Arc::try_unwrap(cell) {
            Ok(duties) => duties.into_inner().unwrap_or_else(PoisonError::into_inner),
            Err(shared) => {
                std::mem::take(&mut *shared.lock().unwrap_or_else(PoisonError::into_inner))
            }
        }
    }
}

impl Drop for BodyDuties {
    fn drop(&mut self) {
        // Duties still here were taken by no edge body: the response left a
        // stack with no metrics layer outside, or a layer between the
        // producer and the edge built the response again without its
        // extensions (see the module doc). The span then closes with the
        // response head, and its close line stays unwritten rather than
        // claiming a client that closed.
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
    }
}

/// The edge's response body: the handler's body and every duty that ends
/// with it, under one `poll_frame`.
pub(crate) struct EdgeBody {
    inner: Body,
    /// The in-flight guard, until the body ends.
    guard: Option<InFlightGuard>,
    tracker: Arc<InFlightRequestTracker>,
    /// The response's count in `smg_http_responses_total`, recorded once.
    outcome: ResponseOutcome,
    /// The declared length and the bytes out: the end-of-body rule.
    progress: BodyProgress,
    span: Option<SpanDuty>,
    permit: Option<Box<dyn Permit>>,
    session: Option<Box<dyn Permit>>,
    keep_alive: Option<KeepAlive>,
    /// Whether a frame was ever asked for. A body dropped before any poll is
    /// one the server never meant to send (the answer to a HEAD request), not
    /// one the client cut short.
    polled: bool,
    /// The first data frame went out: the permit's one-time hook is done.
    first_data_out: bool,
    /// The handler's first data frame went out (a keep-alive frame or an
    /// empty frame is not one): the session was told.
    handler_data_out: bool,
    /// Ended by the wrapper itself, on a permit that refused the first frame:
    /// stays ended, the inner body is not polled again.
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
            polled: false,
            first_data_out: false,
            handler_data_out: false,
            ended: false,
        };
        // An already-complete body (an empty unary response) may never be
        // polled at all: it is finished now, and counted.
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

    /// The body reached its end: the response is out and counts as its
    /// head's status; everything held for the body goes.
    fn finished(&mut self) {
        self.release();
        self.outcome.completed();
        if let Some(span) = &mut self.span {
            span.ended(self.progress.sent());
        }
        self.permit = None;
        self.session = None;
        self.keep_alive = None;
    }

    /// A body complete before anyone polled it: counted as the response it
    /// was, the span closed with the head, no end line (nothing streamed).
    fn finished_unpolled(&mut self) {
        self.release();
        self.outcome.completed();
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
        self.permit = None;
        self.session = None;
        self.keep_alive = None;
    }

    /// The body failed after its head: the response ends here, truncated,
    /// counted as its head's status with the failure named, and logged. A
    /// failure before the handler's first data frame is a head with no
    /// answer: the session is told, as for a refused first frame.
    fn failed(&mut self, error: &axum::Error) {
        if !self.handler_data_out {
            if let Some(session) = &mut self.session {
                session.ended_before_first_byte();
            }
        }
        self.release();
        self.outcome.body_failed();
        if let Some(span) = &mut self.span {
            span.failed(error, self.progress.sent());
        }
        self.permit = None;
        self.session = None;
        self.keep_alive = None;
    }

    /// A non-empty data frame is about to go out: whether the permit lets
    /// it. Only the first one is asked about.
    fn data_frame_allowed(&mut self) -> bool {
        if self.first_data_out {
            return true;
        }
        self.first_data_out = true;
        self.permit
            .as_mut()
            .is_none_or(|permit| permit.first_data_frame())
    }

    /// Preempted before its first byte: the body ends here, without the
    /// frame, and stays ended. The permit and the session are told before
    /// they are released.
    fn end_before_first_byte(&mut self) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        self.ended = true;
        if let Some(permit) = &mut self.permit {
            permit.ended_before_first_byte();
        }
        if let Some(session) = &mut self.session {
            session.ended_before_first_byte();
        }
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
        // `Body` is `Unpin` (it is `UnsyncBoxBody`), and so is everything
        // else held here, so `get_mut` is sound.
        let this = self.get_mut();
        this.polled = true;
        if this.ended {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    // An empty data frame (a flush) carries no byte: it
                    // passes as it is, the first byte of neither the permit
                    // nor the session.
                    if !data.is_empty() {
                        if !this.data_frame_allowed() {
                            return this.end_before_first_byte();
                        }
                        // The first byte of the handler's own body, let
                        // through: the gate's pre-first-byte count leaves
                        // here (a keep-alive frame, written by this wrapper,
                        // is no answer yet).
                        if !this.handler_data_out {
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
                // At its end: the last frame, or the declared length out.
                // Under the http_body contract a consumer may stop polling
                // there and never ask for the None (an HTTP/1.1 server stops
                // at the declared length).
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
                // The body is quiet: the keep-alive's turn, when there is one.
                let Some(keep_alive) = &mut this.keep_alive else {
                    return Poll::Pending;
                };
                let frame = ready!(keep_alive.poll_silence(cx));
                if !this.data_frame_allowed() {
                    return this.end_before_first_byte();
                }
                // The keep-alive's bytes reach the client like any frame's:
                // counted in the access log's bytes, as they were. A
                // keep-alive rides only a body with no declared length, so
                // this is never the body's end.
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
            // Dropped before its end: the server stopped writing the body
            // because the client closed the connection. Before the handler's
            // first data frame, the client got a head and no answer: the
            // session is told, as for a body that failed there (a session
            // still held means the body did not end some other way first).
            if !self.handler_data_out {
                if let Some(session) = &mut self.session {
                    session.ended_before_first_byte();
                }
            }
            self.outcome.client_closed();
            if let Some(span) = &mut self.span {
                span.client_closed(self.progress.sent());
            }
        } else {
            // A body that was never polled was not cut short; it counts as
            // the response it was.
            self.outcome.completed();
            if let Some(span) = &mut self.span {
                span.unpolled();
            }
        }
        // The permit, held this long, goes with the fields.
    }
}

/// What the metrics layer does to a response, for the tests of the layers
/// that hand it a duty: the duties taken out and the body wrapped once.
#[cfg(test)]
pub(crate) fn at_the_edge(mut response: Response) -> Response {
    let tracker = InFlightRequestTracker::new();
    let guard = tracker.track();
    let mut outcome = ResponseOutcome::pending(super::metrics::PathLabel::Static("/test"));
    outcome.head(&response);
    let progress = BodyProgress::new(&response);
    let duties = BodyDuties::take(&mut response);
    response.map(|body| {
        Body::new(EdgeBody::new(
            body, guard, tracker, outcome, progress, duties,
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::{
        convert::Infallible,
        io,
        sync::{Arc, Mutex},
        time::Duration,
    };

    use axum::{
        http::{header::CONTENT_TYPE, Request, StatusCode},
        routing::get,
        Router,
    };
    use futures_util::FutureExt;
    use http_body_util::BodyExt;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;
    use tower::ServiceExt;
    use tracing::Level;

    use super::*;
    use crate::{
        middleware::{
            create_logging_layer, sse_keepalive_middleware, AccessLogFields, HttpMetricsLayer,
            SseKeepAlive,
        },
        observability::logging::test_support::{test_subscriber, ResponseLines},
    };

    /// A permit that records its release and refuses the first frame when
    /// told to.
    struct TestPermit {
        released: Arc<Mutex<bool>>,
        lets_first_frame_pass: bool,
    }

    impl Permit for TestPermit {
        fn first_data_frame(&mut self) -> bool {
            self.lets_first_frame_pass
        }
    }

    impl Drop for TestPermit {
        fn drop(&mut self) {
            *self.released.lock().expect("released") = true;
        }
    }

    /// A conversation turn as the gate hands it: what it was told.
    #[derive(Clone, Default)]
    struct SessionProbe {
        first_data_frames: Arc<Mutex<usize>>,
        ended_before_first_byte: Arc<Mutex<bool>>,
    }

    impl Permit for SessionProbe {
        fn first_data_frame(&mut self) -> bool {
            *self.first_data_frames.lock().expect("first frames") += 1;
            true
        }

        fn ended_before_first_byte(&mut self) {
            *self.ended_before_first_byte.lock().expect("ended early") = true;
        }
    }

    /// The server's edge over `/stream`, which hands out `body` once as an
    /// SSE response with a permit: the admission and keep-alive layers inside,
    /// the request span and the metrics layer outside, in the server's order.
    fn app(body: Body, permit: TestPermit, tracker: Arc<InFlightRequestTracker>) -> Router {
        app_with_session(body, permit, None, tracker)
    }

    /// [`app`], with a conversation turn handed beside the permit.
    fn app_with_session(
        body: Body,
        permit: TestPermit,
        session: Option<SessionProbe>,
        tracker: Arc<InFlightRequestTracker>,
    ) -> Router {
        let slot = Arc::new(Mutex::new(Some((body, permit, session))));
        Router::new()
            .route(
                "/v1/chat/completions",
                get(move || {
                    let (body, permit, session) = slot
                        .lock()
                        .expect("slot")
                        .take()
                        .expect("handler called once");
                    async move {
                        let mut response = Response::builder()
                            .header(CONTENT_TYPE, "text/event-stream")
                            .body(body)
                            .expect("response");
                        BodyDuties::hand(&mut response, |duties| {
                            duties.permit = Some(Box::new(permit));
                            if let Some(session) = session {
                                duties.session = Some(Box::new(session));
                            }
                        });
                        response
                    }
                }),
            )
            .route_layer(axum::middleware::from_fn_with_state(
                SseKeepAlive::every_secs(15),
                sse_keepalive_middleware,
            ))
            .layer(create_logging_layer(AccessLogFields::NONE))
            .layer(HttpMetricsLayer::new(tracker))
    }

    fn request() -> Request<Body> {
        Request::builder()
            .uri("/v1/chat/completions")
            .body(Body::empty())
            .expect("request")
    }

    fn permit(released: &Arc<Mutex<bool>>, lets_first_frame_pass: bool) -> TestPermit {
        TestPermit {
            released: released.clone(),
            lets_first_frame_pass,
        }
    }

    fn line(level: Level, message: &str) -> (Level, String) {
        (level, message.to_owned())
    }

    #[tokio::test(start_paused = true)]
    async fn every_duty_ends_with_the_body() {
        let sink = ResponseLines::default();
        let _subscriber = test_subscriber(sink.clone());
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
        let response = app(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();

        // The handler has answered, the body is open: in flight, the permit
        // held, the access log at its response line.
        assert_eq!(tracker.len(), 1);
        assert!(!*released.lock().expect("released"));
        tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
            .await
            .expect("send");
        let frame = body.frame().await.expect("a frame").expect("frame ok");
        assert_eq!(
            frame.data_ref().map(|data| &data[..]),
            Some(&b"data: x\n\n"[..])
        );
        assert_eq!(tracker.len(), 1);
        assert!(!*released.lock().expect("released"));

        // Silence: the keep-alive comment comes through the one wrapper.
        let next = tokio::time::timeout(Duration::from_secs(16), body.frame())
            .await
            .expect("a keep-alive within the interval")
            .expect("a frame")
            .expect("frame ok");
        assert_eq!(
            next.data_ref().map(|data| &data[..]),
            Some(&b": ping\n\n"[..])
        );

        // The end of the stream: everything goes, the response is complete.
        drop(tx);
        assert!(body.frame().await.is_none());
        assert_eq!(tracker.len(), 0);
        assert!(*released.lock().expect("released"));
        assert_eq!(
            sink.lines(),
            vec![line(Level::INFO, "finished processing request")]
        );
    }

    #[tokio::test]
    async fn a_body_the_client_dropped_mid_stream_releases_every_duty_and_logs_the_close_once() {
        let sink = ResponseLines::default();
        let _subscriber = test_subscriber(sink.clone());
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
        let response = app(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
            .await
            .expect("send");
        let mut body = response.into_body();
        body.frame().await.expect("a frame").expect("frame ok");
        drop(body);
        assert_eq!(tracker.len(), 0);
        assert!(*released.lock().expect("released"));
        assert_eq!(
            sink.lines(),
            vec![
                line(Level::INFO, "finished processing request"),
                line(
                    Level::INFO,
                    "client closed the connection before the response stream ended"
                ),
            ]
        );
    }

    #[tokio::test]
    async fn a_permit_that_refuses_the_first_frame_ends_the_body_without_it() {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let response = app(
            Body::from("data: never\n\n"),
            permit(&released, false),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        assert!(!body.is_end_stream());
        assert!(
            body.frame().await.is_none(),
            "the refused frame is not sent"
        );
        assert!(body.is_end_stream(), "the body stays ended");
        assert!(body.frame().await.is_none());
        assert_eq!(tracker.len(), 0);
        assert!(*released.lock().expect("released"));
    }

    /// A first frame the permit refuses never reaches the turn as an answer:
    /// the turn is told the body ended before its first byte instead, and
    /// is released with the body.
    #[tokio::test]
    async fn a_refused_first_frame_tells_the_turn_it_ended_before_its_first_byte() {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let response = app_with_session(
            Body::from("data: never\n\n"),
            permit(&released, false),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        assert!(body.frame().await.is_none());
        assert_eq!(
            *session.first_data_frames.lock().expect("first frames"),
            0,
            "the refused frame is no first byte"
        );
        assert!(*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));

        // A first frame the permit lets pass is the turn's first byte.
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let response = app_with_session(
            Body::from("data: x\n\n"),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        body.frame().await.expect("a frame").expect("frame ok");
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 1);
        assert!(!*session.ended_before_first_byte.lock().expect("ended early"));
    }

    /// A body that fails before the handler's first data frame tells the
    /// turn it ended before its first byte (the client got a success head
    /// and no answer); one that fails after that frame does not.
    #[tokio::test]
    async fn a_body_failing_before_its_first_frame_tells_the_turn() {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
        tx.send(Err(io::Error::other("engine gone")))
            .await
            .expect("send");
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        assert!(body.frame().await.expect("a frame").is_err());
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 0);
        assert!(*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));
        assert_eq!(tracker.len(), 0);

        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
        tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
            .await
            .expect("send");
        tx.send(Err(io::Error::other("engine gone")))
            .await
            .expect("send");
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        body.frame().await.expect("a frame").expect("frame ok");
        assert!(body.frame().await.expect("a frame").is_err());
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 1);
        assert!(!*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));
    }

    /// An empty data frame (a flush) carries no byte: it passes, but it is
    /// the first byte of neither the turn nor the permit. A body failing
    /// after one tells the turn it ended before its first byte; a permit
    /// that refuses the first frame is asked at the first non-empty one; and
    /// the turn is told of the first non-empty frame once.
    #[tokio::test]
    async fn an_empty_data_frame_is_no_first_byte() {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
        tx.send(Ok(Bytes::new())).await.expect("send");
        tx.send(Err(io::Error::other("engine gone")))
            .await
            .expect("send");
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        let frame = body.frame().await.expect("a frame").expect("frame ok");
        assert_eq!(frame.data_ref().map(Bytes::len), Some(0));
        assert!(body.frame().await.expect("a frame").is_err());
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 0);
        assert!(*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));
        assert_eq!(tracker.len(), 0);

        // A permit that refuses the first frame lets the empty one pass and
        // refuses the first non-empty one.
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
        tx.send(Ok(Bytes::new())).await.expect("send");
        tx.send(Ok(Bytes::from_static(b"data: never\n\n")))
            .await
            .expect("send");
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, false),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        let frame = body.frame().await.expect("a frame").expect("frame ok");
        assert_eq!(frame.data_ref().map(Bytes::len), Some(0));
        assert!(!*released.lock().expect("released"));
        assert!(
            body.frame().await.is_none(),
            "the refused frame is not sent"
        );
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 0);
        assert!(*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));

        // The turn is told of the first non-empty frame, once.
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
        tx.send(Ok(Bytes::new())).await.expect("send");
        tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
            .await
            .expect("send");
        tx.send(Ok(Bytes::from_static(b"data: y\n\n")))
            .await
            .expect("send");
        drop(tx);
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes();
        assert_eq!(&bytes[..], b"data: x\n\ndata: y\n\n");
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 1);
        assert!(!*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));
    }

    /// A body the client drops before the handler's first data frame (say,
    /// its own timeout before the first token) tells the turn it ended
    /// before its first byte (the client got a success head and no answer);
    /// one dropped after that frame does not.
    #[tokio::test]
    async fn a_body_dropped_before_its_first_frame_tells_the_turn() {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (_quiet_tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        // The server polls the body; the handler has nothing to send yet.
        assert!(body.frame().now_or_never().is_none());
        drop(body);
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 0);
        assert!(*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));
        assert_eq!(tracker.len(), 0);

        let released = Arc::new(Mutex::new(false));
        let session = SessionProbe::default();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
        tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
            .await
            .expect("send");
        let response = app_with_session(
            Body::from_stream(ReceiverStream::new(rx)),
            permit(&released, true),
            Some(session.clone()),
            tracker.clone(),
        )
        .oneshot(request())
        .await
        .expect("response");
        let mut body = response.into_body();
        body.frame().await.expect("a frame").expect("frame ok");
        drop(body);
        assert_eq!(*session.first_data_frames.lock().expect("first frames"), 1);
        assert!(!*session.ended_before_first_byte.lock().expect("ended early"));
        assert!(*released.lock().expect("released"));
    }

    #[tokio::test]
    async fn an_already_complete_body_is_finished_at_the_edge() {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let response = app(Body::empty(), permit(&released, true), tracker.clone())
            .oneshot(request())
            .await
            .expect("response");
        assert_eq!(tracker.len(), 0);
        assert!(*released.lock().expect("released"));
        drop(response);
    }

    /// A stack with no metrics layer outside takes no duties: the span ends
    /// with the response head, without a client-close line for a stream
    /// nobody cut.
    #[tokio::test]
    async fn duties_nobody_took_keep_the_access_log_quiet() {
        let sink = ResponseLines::default();
        let _subscriber = test_subscriber(sink.clone());
        let (_tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
        let slot = Arc::new(Mutex::new(Some(Body::from_stream(ReceiverStream::new(rx)))));
        let app = Router::new()
            .route(
                "/stream",
                get(move || {
                    let body = slot.lock().expect("slot").take().expect("once");
                    async move { Response::new(body) }
                }),
            )
            .layer(create_logging_layer(AccessLogFields::NONE));
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/stream")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        let (parts, body) = response.into_parts();
        drop(parts);
        assert_eq!(
            sink.lines(),
            vec![line(Level::INFO, "finished processing request")]
        );
        drop(body);
    }
}
