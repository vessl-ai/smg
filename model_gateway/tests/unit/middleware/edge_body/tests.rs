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
    middleware::{create_logging_layer, AccessLogFields, HttpMetricsLayer, SseKeepAlive},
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

/// A conversation turn as the gate hands it: what it was told, how often.
#[derive(Clone, Default)]
struct SessionProbe {
    first_data_frames: Arc<Mutex<usize>>,
    ended_before_first_byte: Arc<Mutex<usize>>,
}

impl SessionProbe {
    /// How often it was told that the client got no answer.
    fn ended_early(&self) -> usize {
        *self.ended_before_first_byte.lock().expect("ended early")
    }
}

impl Permit for SessionProbe {
    fn first_data_frame(&mut self) -> bool {
        *self.first_data_frames.lock().expect("first frames") += 1;
        true
    }

    fn ended_before_first_byte(&mut self) {
        *self.ended_before_first_byte.lock().expect("ended early") += 1;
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
        .route_layer(SseKeepAlive::every_secs(15).layer())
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
    assert_eq!(session.ended_early(), 1);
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
    assert_eq!(session.ended_early(), 0);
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
    assert_eq!(session.ended_early(), 1);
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
    assert_eq!(session.ended_early(), 0);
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
    assert_eq!(session.ended_early(), 1);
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
    assert_eq!(session.ended_early(), 1);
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
    assert_eq!(session.ended_early(), 0);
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
    assert_eq!(session.ended_early(), 1);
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
    assert_eq!(session.ended_early(), 0);
    assert!(*released.lock().expect("released"));
}

/// A head that is not a success (the handler's, or a layer's inside the
/// edge that refused a success) is no answer: the turn is told once, at the
/// edge, and not again when the body then fails before its first byte; it
/// still hears of the first data frame when one goes out.
#[tokio::test]
async fn a_head_that_is_not_a_success_tells_the_turn_once() {
    let tracker = InFlightRequestTracker::new();
    let session = SessionProbe::default();
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
    let response = refused(
        Body::from_stream(ReceiverStream::new(rx)),
        session.clone(),
        tracker.clone(),
    )
    .oneshot(request())
    .await
    .expect("response");
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert_eq!(session.ended_early(), 1);
    let mut body = response.into_body();
    tx.send(Err(io::Error::other("engine gone")))
        .await
        .expect("send");
    assert!(body.frame().await.expect("a frame").is_err());
    assert_eq!(*session.first_data_frames.lock().expect("first frames"), 0);
    assert_eq!(session.ended_early(), 1);
    assert_eq!(tracker.len(), 0);

    let session = SessionProbe::default();
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
    tx.send(Ok(Bytes::from_static(b"refused")))
        .await
        .expect("send");
    drop(tx);
    let response = refused(
        Body::from_stream(ReceiverStream::new(rx)),
        session.clone(),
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
    assert_eq!(&bytes[..], b"refused");
    assert_eq!(*session.first_data_frames.lock().expect("first frames"), 1);
    assert_eq!(session.ended_early(), 1);
}

/// The edge over `/v1/chat/completions`, which hands out `body` once under
/// a 403 head with a conversation turn.
fn refused(body: Body, session: SessionProbe, tracker: Arc<InFlightRequestTracker>) -> Router {
    let slot = Arc::new(Mutex::new(Some((body, session))));
    Router::new()
        .route(
            "/v1/chat/completions",
            get(move || {
                let (body, session) = slot
                    .lock()
                    .expect("slot")
                    .take()
                    .expect("handler called once");
                async move {
                    let mut response = Response::new(body);
                    *response.status_mut() = StatusCode::FORBIDDEN;
                    BodyDuties::hand(&mut response, |duties| {
                        duties.session = Some(Box::new(session));
                    });
                    response
                }
            }),
        )
        .layer(HttpMetricsLayer::new(tracker))
}

/// Duties no edge took (the response was built again from scratch, or
/// dropped with the request): the client never got this head, so the turn
/// is told it got no answer, once.
#[test]
fn duties_no_edge_took_tell_the_turn() {
    let session = SessionProbe::default();
    let mut response = Response::new(Body::from("never sent"));
    BodyDuties::hand(&mut response, |duties| {
        duties.session = Some(Box::new(session.clone()));
    });
    drop(response);
    assert_eq!(session.ended_early(), 1);
    assert_eq!(*session.first_data_frames.lock().expect("first frames"), 0);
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

/// The producer's word and the duties share the response's one cell,
/// whichever reached the response first: the duties come out at the
/// edge with the word's cell, and the word the body tells is the word
/// the edge reads.
#[test]
fn the_producers_word_and_the_duties_share_one_cell() {
    for duty_first in [true, false] {
        let mut response = Response::new(Body::empty());
        let head_at = Instant::now();
        let word = BodyFailure::default();
        if duty_first {
            BodyDuties::hand(&mut response, |duties| duties.head_at = Some(head_at));
            word.carry(&mut response);
        } else {
            word.carry(&mut response);
            BodyDuties::hand(&mut response, |duties| duties.head_at = Some(head_at));
        }
        let mut duties = BodyDuties::take(&mut response);
        assert_eq!(duties.head_at, Some(head_at), "duty first: {duty_first}");
        let edge = duties.failure.take().expect("the cell comes along");
        assert!(!edge.told(), "duty first: {duty_first}");
        word.tell();
        assert!(edge.told(), "duty first: {duty_first}");
    }
}

/// A response whose producer gave no word hands the edge its duties
/// alone: nothing to read at the body's end.
#[test]
fn a_response_without_a_producers_word_hands_the_edge_no_cell() {
    let mut response = Response::new(Body::empty());
    let head_at = Instant::now();
    BodyDuties::hand(&mut response, |duties| duties.head_at = Some(head_at));
    let duties = BodyDuties::take(&mut response);
    assert_eq!(duties.head_at, Some(head_at));
    assert!(duties.failure.is_none());
}
