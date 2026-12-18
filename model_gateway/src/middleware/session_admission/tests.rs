//! The gate as a layer under the server's edge (the metrics layer, whose one
//! body wrapper carries the turn): what a client sees.

#![expect(
    clippy::disallowed_methods,
    reason = "test infrastructure: every spawned task is awaited or dropped before the test ends"
)]

use std::{io, sync::Mutex as StdMutex};

use axum::{
    middleware::{from_fn, Next},
    routing::post,
    Router,
};
use bytes::Bytes;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;

use super::*;
use crate::{
    config::SessionAdmissionConfig,
    middleware::{
        body_timeout::{REQUEST_BODY_STALLED, REQUEST_BODY_TOO_LARGE},
        test_support::{echo_route, json_of, ECHO_PATH},
        HttpMetricsLayer, RequestBodyLimitLayer,
    },
    observability::inflight_tracker::InFlightRequestTracker,
};

const IDLE: Duration = Duration::from_secs(330);

/// A turn route (the gate sees it): the echo handler is mounted here.
const CHAT: &str = "/v1/chat/completions";
/// A turn route answering a stream the test feeds.
const STREAM: &str = "/generate";
/// A turn route whose handler refuses every request with 503.
const REFUSING: &str = "/v1/completions";
/// A turn route whose handler never answers: a request that waits, say, in
/// the request-level admission's queue behind the gate.
const HANGING: &str = "/v1/messages";
/// A turn route on which a test mounts a handler that answers.
const ANSWERING: &str = "/v1/responses";

fn config(max_active: usize) -> SessionAdmissionConfig {
    SessionAdmissionConfig {
        max_active,
        ..SessionAdmissionConfig::default()
    }
}

fn gate(config: &SessionAdmissionConfig) -> Arc<SessionAdmission> {
    SessionAdmission::from_config(config, 1800, 300)
        .expect("valid config")
        .expect("enabled")
}

/// Under the gate and the edge: the echo route on a turn path (and a GET on
/// the same path), a one-shot streaming turn route, a turn route that
/// refuses with 503, a turn route that never answers, and the echo route on
/// a path that carries no turn.
fn app(admission: &Arc<SessionAdmission>) -> (Router, mpsc::Sender<Result<Bytes, Infallible>>) {
    let (frame_tx, frame_rx) = mpsc::channel(4);
    let frame_rx = Arc::new(StdMutex::new(Some(frame_rx)));
    let stream = move || {
        let rx = frame_rx
            .lock()
            .unwrap()
            .take()
            .expect("stream route is one-shot");
        async move { Body::from_stream(ReceiverStream::new(rx)) }
    };
    let router = Router::new()
        .route(CHAT, echo_route().get(|| async { "polled" }))
        .route(ECHO_PATH, echo_route())
        .route(STREAM, post(stream))
        .route(
            REFUSING,
            post(|| async { (StatusCode::SERVICE_UNAVAILABLE, "refused") }),
        )
        .route(HANGING, post(std::future::pending::<&'static str>))
        .layer(SessionAdmissionLayer::new(Arc::clone(admission)))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    (router, frame_tx)
}

fn request(path: &str, key: Option<&str>, parent: Option<&str>) -> Request<Body> {
    let mut builder = Request::builder().method("POST").uri(path);
    if let Some(key) = key {
        builder = builder.header("x-session-id", key);
    }
    if let Some(parent) = parent {
        builder = builder.header("x-parent-session-id", parent);
    }
    builder.body(Body::from("x")).unwrap()
}

/// Send and read the whole body, so the turn ends before this returns.
async fn send(app: &Router, key: Option<&str>, parent: Option<&str>) -> StatusCode {
    let response = app
        .clone()
        .oneshot(request(CHAT, key, parent))
        .await
        .unwrap();
    let status = response.status();
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    status
}

async fn wait_until(admission: &SessionAdmission, check: impl Fn(&SessionAdmissionStatus) -> bool) {
    for _ in 0..10_000 {
        if check(&admission.status()) {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("state never reached: {:?}", admission.status());
}

#[tokio::test]
async fn the_gate_is_off_without_a_bound() {
    assert!(SessionAdmission::from_config(&config(0), 1800, 300)
        .unwrap()
        .is_none());
}

#[tokio::test]
#[expect(
    clippy::await_holding_lock,
    reason = "the test holds the lock to show that a keyless request never takes it"
)]
async fn a_request_without_a_key_passes_untouched() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // The bound is reached, yet keyless requests pass.
    assert_eq!(send(&app, None, None).await, StatusCode::OK);
    // A keyless request never takes the state machine's lock.
    {
        let _locked = admission.core.lock();
        assert_eq!(send(&app, None, None).await, StatusCode::OK);
    }
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(admission.keyless.load(Ordering::Relaxed), 2);
}

/// A key header present but unusable (too long, or not visible ASCII) is
/// not refused: the request passes as keyless, counted apart from the
/// requests with no key; an empty key is no key.
#[tokio::test]
async fn a_request_with_an_unusable_key_passes_and_is_counted_apart() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // The bound is reached: a usable new key would wait.
    let too_long = "k".repeat(MAX_KEY_BYTES + 1);
    assert_eq!(send(&app, Some(&too_long), None).await, StatusCode::OK);
    let mut not_ascii = request(CHAT, None, None);
    not_ascii.headers_mut().insert(
        "x-session-id",
        HeaderValue::from_bytes(b"caf\xc3\xa9").unwrap(),
    );
    let response = app.clone().oneshot(not_ascii).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    assert_eq!(send(&app, Some(" "), None).await, StatusCode::OK);
    assert_eq!(admission.invalid_key.load(Ordering::Relaxed), 2);
    assert_eq!(admission.keyless.load(Ordering::Relaxed), 1);
    let status = admission.status();
    assert_eq!((status.active_groups, status.active_sessions), (1, 1));
    assert_eq!(status.waiting, 0);
    // A request without a usable key never reads its parent header.
    let both_unusable = request(CHAT, Some(&too_long), Some(&too_long));
    let response = app.clone().oneshot(both_unusable).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    assert_eq!(admission.invalid_key.load(Ordering::Relaxed), 3);
    assert_eq!(admission.invalid_parent.load(Ordering::Relaxed), 0);
}

/// A parent header present but unusable (too long, or not visible ASCII)
/// under a usable key is not refused: the request is taken as having no
/// parent (a new conversation of its own), counted apart; an empty parent
/// is no parent.
#[tokio::test]
async fn a_request_with_an_unusable_parent_runs_as_its_own_conversation_and_is_counted() {
    let admission = gate(&config(4));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let too_long = "p".repeat(MAX_KEY_BYTES + 1);
    assert_eq!(send(&app, Some("b"), Some(&too_long)).await, StatusCode::OK);
    let mut not_ascii = request(CHAT, Some("c"), None);
    not_ascii.headers_mut().insert(
        "x-parent-session-id",
        HeaderValue::from_bytes(b"caf\xc3\xa9").unwrap(),
    );
    let response = app.clone().oneshot(not_ascii).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    assert_eq!(send(&app, Some("d"), Some(" ")).await, StatusCode::OK);
    assert_eq!(admission.invalid_parent.load(Ordering::Relaxed), 2);
    assert_eq!(admission.invalid_key.load(Ordering::Relaxed), 0);
    assert_eq!(admission.keyless.load(Ordering::Relaxed), 0);
    // Each took a slot of its own: none joined a group.
    let status = admission.status();
    assert_eq!((status.active_groups, status.active_sessions), (4, 4));
    // A usable parent still joins its group.
    assert_eq!(send(&app, Some("e"), Some("a")).await, StatusCode::OK);
    let status = admission.status();
    assert_eq!((status.active_groups, status.active_sessions), (4, 5));
    assert_eq!(admission.invalid_parent.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn turns_and_subagents_of_an_admitted_conversation_pass_at_the_bound() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("a-sub"), Some("a")).await, StatusCode::OK);
    assert_eq!(
        send(&app, Some("a-sub-sub"), Some("a-sub")).await,
        StatusCode::OK
    );
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(status.active_sessions, 3);
    assert_eq!(status.waiting, 0);
}

#[tokio::test]
async fn a_new_conversation_waits_until_a_slot_frees() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let waiting = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    assert!(!waiting.is_finished());
    // "a" goes idle past the timeout: its slot goes to "b".
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(waiting.await.unwrap(), StatusCode::OK);
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(status.waiting, 0);
}

#[tokio::test]
async fn a_full_queue_answers_429_with_retry_after() {
    let mut config = config(1);
    config.queue_size = 1;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let _waiting = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    let response = app
        .clone()
        .oneshot(request(CHAT, Some("c"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers().get(RETRY_AFTER).unwrap(), "2");
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], "session_admission_queue_full");
}

#[tokio::test(start_paused = true)]
async fn a_queue_timeout_answers_429_with_its_own_code() {
    let mut config = config(1);
    config.queue_timeout_secs = 5;
    config.retry_after_secs = 7;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // Paused time runs ahead to the queue timeout while "b" waits.
    let response = app
        .clone()
        .oneshot(request(CHAT, Some("b"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers().get(RETRY_AFTER).unwrap(), "7");
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], "session_admission_queue_timeout");
    assert_eq!(admission.status().waiting, 0);
    assert_eq!(admission.core.lock().counters().rejected_queue_timeout, 1);
}

#[tokio::test]
async fn a_client_that_leaves_the_queue_gives_up_its_place() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let waiting = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    waiting.abort();
    let _ = waiting.await;
    wait_until(&admission, |status| status.waiting == 0).await;
    admission.sweep(Instant::now() + IDLE);
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "nobody took the freed slot");
    assert_eq!(send(&app, Some("c"), None).await, StatusCode::OK);
}

#[tokio::test]
async fn a_streaming_turn_keeps_its_group_active_until_the_body_ends() {
    let admission = gate(&config(1));
    let (app, frame_tx) = app(&admission);
    let response = app
        .clone()
        .oneshot(request(STREAM, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    // The stream is open: idle time does not expire the group.
    admission.sweep(Instant::now() + IDLE * 10);
    assert_eq!(admission.status().active_groups, 1);
    drop(frame_tx);
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(admission.status().active_groups, 0);
}

/// A client that drops a streaming response before its first data frame
/// (its own timeout before the first token, say) got a success head and no
/// answer: the new conversation never served a turn and leaves at once.
/// Dropped after its first data frame, the turn served its group, which
/// keeps its slot until the idle timeout.
#[tokio::test]
async fn a_dropped_stream_ends_the_turn() {
    let admission = gate(&config(1));
    let (quiet, _quiet_tx) = app(&admission);
    let response = quiet
        .oneshot(request(STREAM, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    // The server polls the body; the engine has sent nothing yet.
    assert!(futures_util::FutureExt::now_or_never(BodyExt::frame(&mut body)).is_none());
    drop(body);
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "a never served: {status:?}");
    assert_eq!(status.pre_first_byte_requests, 0);
    assert!(!admission.core.lock().is_active("a"));

    let (answering, frame_tx) = app(&admission);
    let response = answering
        .oneshot(request(STREAM, Some("b"), None))
        .await
        .unwrap();
    frame_tx
        .send(Ok(Bytes::from_static(b"data")))
        .await
        .unwrap();
    let mut body = response.into_body();
    let _ = BodyExt::frame(&mut body).await;
    drop(body);
    assert_eq!(admission.status().active_groups, 1);
    assert!(admission.core.lock().is_active("b"));
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(admission.status().active_groups, 0);
}

#[tokio::test]
async fn raising_the_bound_admits_waiters_at_once() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let waiting = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    admission.set_max_active(2);
    assert_eq!(waiting.await.unwrap(), StatusCode::OK);
    assert_eq!(admission.status().active_groups, 2);
    assert_eq!(admission.status().max_active, 2);
}

#[tokio::test]
async fn overload_hold_parks_the_late_group_until_its_rank_is_within_the_bound() {
    let mut config = config(2);
    config.overload_hold = true;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    // Nobody is evicted; "b", admitted second, has its next turn held.
    assert_eq!(admission.status().active_groups, 2);
    let held = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.held == 1).await;
    // "a", first in rank, passes.
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert!(!held.is_finished());
    admission.set_max_active(2);
    assert_eq!(held.await.unwrap(), StatusCode::OK);
    assert_eq!(admission.status().held, 0);
}

/// A group past the bound whose turn is still running has its subagent's
/// request run at once, not held while the parent waits on it; once nothing
/// of the group runs, its next turn is held.
#[tokio::test]
async fn overload_hold_runs_the_subagent_of_a_running_turn_past_the_bound() {
    let mut config = config(2);
    config.overload_hold = true;
    let admission = gate(&config);
    let (app, frame_tx) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // "b"'s turn streams on while the bound falls: "b" ranks past it.
    let running = app
        .clone()
        .oneshot(request(STREAM, Some("b"), None))
        .await
        .unwrap();
    admission.set_max_active(1);
    let subagent = tokio::time::timeout(
        Duration::from_secs(10),
        send(&app, Some("b-sub"), Some("b")),
    )
    .await
    .expect("the subagent's request is not held");
    assert_eq!(subagent, StatusCode::OK);
    assert_eq!(admission.core.lock().counters().held, 0);
    drop(frame_tx);
    let _ = axum::body::to_bytes(running.into_body(), usize::MAX).await;
    let held = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.held == 1).await;
    admission.set_max_active(2);
    assert_eq!(held.await.unwrap(), StatusCode::OK);
}

/// A request timeout below the hold timeout is the hold limit: the held
/// turn reaches it, enters the forced FIFO and runs there as a forced turn
/// (the cap has room), not through the request-timeout pass past the cap.
#[tokio::test(start_paused = true)]
async fn a_held_request_runs_as_a_forced_turn_at_a_hold_limit_equal_to_the_request_timeout() {
    let mut config = config(2);
    config.overload_hold = true;
    // The hold limit is the request timeout: 3 s here.
    let admission = SessionAdmission::from_config(&config, 3, 300)
        .unwrap()
        .unwrap();
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    // Paused time runs ahead to the hold limit; the turn is let through.
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    assert_eq!(admission.status().held, 0);
    let counters = admission.core.lock().counters();
    assert_eq!((counters.hold_forced, counters.hold_timeout_forced), (1, 0));
}

#[tokio::test]
async fn a_held_request_whose_client_leaves_is_dropped_from_the_holds() {
    let mut config = config(2);
    config.overload_hold = true;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let held = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.held == 1).await;
    held.abort();
    let _ = held.await;
    wait_until(&admission, |status| status.held == 0).await;
    // Nothing pins "b" now: it expires like any idle group.
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(admission.status().active_groups, 0);
}

#[tokio::test]
async fn overload_hold_releases_held_turns_as_earlier_groups_expire() {
    let mut config = config(3);
    config.overload_hold = true;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    for key in ["a", "b", "c"] {
        assert_eq!(send(&app, Some(key), None).await, StatusCode::OK);
    }
    admission.set_max_active(1);
    let held_b = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    let held_c = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("c"), None).await }
    });
    wait_until(&admission, |status| status.held == 2).await;
    // A new conversation waits in the queue meanwhile.
    let newcomer = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("n"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    // "a" expires: "b" is first in rank and runs; "c" stays held.
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(held_b.await.unwrap(), StatusCode::OK);
    wait_until(&admission, |status| status.held == 1).await;
    assert!(!held_c.is_finished());
    // "b" expires as well: "c" ranks first now and runs.
    admission.sweep(Instant::now() + IDLE * 2);
    assert_eq!(held_c.await.unwrap(), StatusCode::OK);
    assert!(!newcomer.is_finished(), "the bound is still full");
    admission.sweep(Instant::now() + IDLE * 3);
    assert_eq!(newcomer.await.unwrap(), StatusCode::OK);
}

#[tokio::test]
async fn requests_count_as_before_their_first_byte_until_the_first_body_frame() {
    let admission = gate(&config(1));
    let (app, frame_tx) = app(&admission);
    // A keyless streaming request counts too.
    let response = app
        .clone()
        .oneshot(request(STREAM, None, None))
        .await
        .unwrap();
    assert_eq!(admission.status().pre_first_byte_requests, 1);
    frame_tx
        .send(Ok(Bytes::from_static(b"data")))
        .await
        .unwrap();
    let mut body = response.into_body();
    let _ = BodyExt::frame(&mut body).await;
    assert_eq!(admission.status().pre_first_byte_requests, 0);
    drop(frame_tx);
    drop(body);
    assert_eq!(admission.status().pre_first_byte_requests, 0);
}

#[tokio::test]
async fn a_response_dropped_before_its_first_byte_leaves_the_count() {
    let admission = gate(&config(1));
    let (app, _frame_tx) = app(&admission);
    let response = app
        .clone()
        .oneshot(request(STREAM, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(admission.status().pre_first_byte_requests, 1);
    drop(response);
    assert_eq!(admission.status().pre_first_byte_requests, 0);
}

#[tokio::test]
async fn a_parked_request_is_not_counted_before_it_is_admitted() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let waiting = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    assert_eq!(admission.status().pre_first_byte_requests, 0);
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(waiting.await.unwrap(), StatusCode::OK);
    assert_eq!(admission.status().pre_first_byte_requests, 0);
}

const CHUNK: usize = 1024;
const CHUNKS: usize = 8;

/// A keyed request to the echo route whose body is fed through a one-slot
/// channel: past the first chunk, a send waits until the reader takes one.
fn channel_request(key: &str) -> (mpsc::Sender<Result<Bytes, Infallible>>, Request<Body>) {
    let (body_tx, body_rx) = mpsc::channel(1);
    let request = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("x-session-id", key)
        .body(Body::from_stream(ReceiverStream::new(body_rx)))
        .unwrap();
    (body_tx, request)
}

/// Sends every chunk of a parked request's body; it fails the test when the
/// gate leaves the body unread while the request waits.
async fn feed_while_parked(body_tx: mpsc::Sender<Result<Bytes, Infallible>>) {
    let chunk = Bytes::from(vec![b'x'; CHUNK]);
    let feed = async {
        for _ in 0..CHUNKS {
            body_tx.send(Ok(chunk.clone())).await.unwrap();
        }
    };
    tokio::time::timeout(Duration::from_secs(5), feed)
        .await
        .expect("the parked request's body is read while it waits");
}

/// The response's status and body length, read to the end.
async fn status_and_length(response: Response) -> (StatusCode, usize) {
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, body.len())
}

#[tokio::test]
async fn a_queued_request_has_its_body_read_while_it_waits() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let (body_tx, request) = channel_request("b");
    let waiting = tokio::spawn(app.clone().oneshot(request));
    wait_until(&admission, |status| status.waiting == 1).await;
    feed_while_parked(body_tx).await;
    assert!(!waiting.is_finished());
    assert_eq!(admission.status().waiting, 1);
    // The whole body is held, and counted, while the request waits.
    wait_until(&admission, |status| {
        status.buffered_body_bytes == (CHUNK + PARKED_CHUNK_OVERHEAD) * CHUNKS
    })
    .await;
    admission.sweep(Instant::now() + IDLE);
    let response = waiting.await.unwrap().unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * CHUNKS)
    );
    assert_eq!(admission.status().waiting, 0);
    assert_eq!(admission.status().buffered_body_bytes, 0);
}

#[tokio::test]
async fn a_held_request_has_its_body_read_while_it_waits() {
    let mut config = config(2);
    config.overload_hold = true;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let (body_tx, request) = channel_request("b");
    let held = tokio::spawn(app.clone().oneshot(request));
    wait_until(&admission, |status| status.held == 1).await;
    feed_while_parked(body_tx).await;
    assert!(!held.is_finished());
    assert_eq!(admission.status().held, 1);
    admission.set_max_active(2);
    let response = held.await.unwrap().unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * CHUNKS)
    );
    assert_eq!(admission.status().held, 0);
}

#[tokio::test]
async fn a_parked_body_over_the_payload_limit_answers_413_and_leaves_the_queue() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    let app = app.layer(RequestBodyLimitLayer::new(CHUNK));
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // No declared length: the limit cuts the read, not the edge's check.
    let request = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("x-session-id", "b")
        .body(Body::from(vec![b'x'; CHUNK * 2]))
        .unwrap();
    let response = tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(request))
        .await
        .expect("the parked request is refused without waiting for a slot")
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], REQUEST_BODY_TOO_LARGE);
    let status = admission.status();
    assert_eq!(status.waiting, 0);
    assert_eq!(status.active_groups, 1);
}

#[tokio::test]
async fn only_a_post_to_a_turn_route_is_gated() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // The bound is full, yet a GET of a turn path and a POST to a path that
    // carries no turn pass at once, with a new key, and are not counted.
    let poll = Request::builder()
        .method("GET")
        .uri(CHAT)
        .header("x-session-id", "b")
        .body(Body::empty())
        .unwrap();
    let response = tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(poll))
        .await
        .expect("a GET is not gated")
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        app.clone().oneshot(request(ECHO_PATH, Some("c"), None)),
    )
    .await
    .expect("a POST to a route without a turn is not gated")
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(status.active_sessions, 1);
    assert_eq!(status.waiting, 0);
    assert_eq!(status.pre_first_byte_requests, 0);
    assert_eq!(admission.keyless.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_new_conversation_refused_downstream_gives_its_slot_back_at_once() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    let response = app
        .clone()
        .oneshot(request(REFUSING, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(response);
    // "a" never served a turn: its group is gone without the idle timeout.
    let status = admission.status();
    assert_eq!(status.active_groups, 0);
    assert_eq!(status.active_sessions, 0);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    // A served conversation keeps its slot through a refused turn.
    let response = app
        .clone()
        .oneshot(request(REFUSING, Some("b"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(response);
    assert_eq!(admission.status().active_groups, 1);
}

/// The receiver of a granted request gone without a cancellation: the turn
/// the grant counted is given back at once and the slot goes on.
#[tokio::test]
async fn a_grant_nobody_receives_is_given_back() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let mut headers = HeaderMap::new();
    headers.insert("x-session-id", HeaderValue::from_static("b"));
    let Gate::Park(mut parked) = admission.arrive(&headers) else {
        panic!("expected the request to park");
    };
    // Lose the receiver without cancelling.
    drop(parked.receiver.take());
    parked.done = true;
    drop(parked);
    assert_eq!(admission.status().waiting, 1);
    let next = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("c"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 2).await;
    admission.sweep(Instant::now() + IDLE);
    // "b" got the slot, nobody took the grant: "c" runs in its place.
    assert_eq!(next.await.unwrap(), StatusCode::OK);
    let core = admission.core.lock();
    assert!(!core.is_active("b"));
    assert!(core.is_active("c"));
}

/// The race: a request granted while its body is still being read, whose
/// client then leaves, gives the slot to the next in line.
#[tokio::test]
async fn a_request_granted_during_its_body_read_and_then_cancelled_gives_the_slot_back() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let (body_tx, request) = channel_request("b");
    let granted = tokio::spawn(app.clone().oneshot(request));
    wait_until(&admission, |status| status.waiting == 1).await;
    // Part of the body: the read waits for the rest.
    body_tx
        .send(Ok(Bytes::from(vec![b'x'; CHUNK])))
        .await
        .unwrap();
    let next = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("c"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 2).await;
    // "a" expires: "b", first in line, is granted while its body is unread.
    admission.sweep(Instant::now() + IDLE);
    wait_until(&admission, |status| status.waiting == 1).await;
    assert!(admission.core.lock().is_active("b"));
    assert!(!granted.is_finished());
    granted.abort();
    let _ = granted.await;
    // "b" never ran: its group leaves at once and "c" takes the slot.
    assert_eq!(next.await.unwrap(), StatusCode::OK);
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(status.buffered_body_bytes, 0);
    assert!(!admission.core.lock().is_active("b"));
    drop(body_tx);
}

fn budget_config(max_active: usize, budget: usize) -> SessionAdmissionConfig {
    let mut config = config(max_active);
    config.max_buffered_body_bytes = budget;
    config
}

#[tokio::test]
async fn a_new_conversation_over_the_body_budget_answers_429() {
    let admission = gate(&budget_config(1, CHUNK * 4));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let request = Request::builder()
        .method("POST")
        .uri(CHAT)
        .header("x-session-id", "b")
        .body(Body::from(vec![b'x'; CHUNK * 8]))
        .unwrap();
    let response = tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(request))
        .await
        .expect("refused without waiting for a slot")
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers().get(RETRY_AFTER).unwrap(), "2");
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], "session_admission_buffer_full");
    let status = admission.status();
    assert_eq!(status.waiting, 0);
    assert_eq!(status.buffered_body_bytes, 0);
    assert_eq!(admission.core.lock().counters().rejected_buffer_full, 1);
}

#[tokio::test]
async fn a_held_request_over_the_body_budget_runs_at_once_with_its_whole_body() {
    let mut config = budget_config(2, CHUNK * 5 / 2);
    config.overload_hold = true;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let (body_tx, request) = channel_request("b");
    let held = tokio::spawn(app.clone().oneshot(request));
    wait_until(&admission, |status| status.held == 1).await;
    // The third chunk crosses the budget: the request runs, and the rest of
    // its body follows what was read.
    let feed = tokio::spawn(async move {
        for _ in 0..CHUNKS {
            body_tx
                .send(Ok(Bytes::from(vec![b'x'; CHUNK])))
                .await
                .unwrap();
        }
    });
    let response = tokio::time::timeout(Duration::from_secs(5), held)
        .await
        .expect("the hold is released, not refused")
        .unwrap()
        .unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * CHUNKS)
    );
    feed.await.unwrap();
    let status = admission.status();
    assert_eq!(status.held, 0);
    assert_eq!(status.buffered_body_bytes, 0);
    let counters = admission.core.lock().counters();
    assert_eq!(counters.hold_buffer_forced, 1);
    assert_eq!(counters.hold_forced, 0);
}

/// A parked body is charged its data plus a fixed overhead per chunk kept,
/// so a body sent in tiny chunks counts for the handles it holds, and the
/// whole charge is released as its wait ends.
#[tokio::test]
async fn a_parked_body_in_tiny_chunks_is_charged_per_chunk_and_released() {
    const TINY: usize = 1000;
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let (body_tx, request) = channel_request("b");
    let waiting = tokio::spawn(app.clone().oneshot(request));
    wait_until(&admission, |status| status.waiting == 1).await;
    let feed = async {
        for _ in 0..TINY {
            body_tx.send(Ok(Bytes::from_static(b"x"))).await.unwrap();
        }
    };
    tokio::time::timeout(Duration::from_secs(5), feed)
        .await
        .expect("the parked request's body is read while it waits");
    drop(body_tx);
    wait_until(&admission, |status| {
        status.buffered_body_bytes == TINY * (1 + PARKED_CHUNK_OVERHEAD)
    })
    .await;
    admission.sweep(Instant::now() + IDLE);
    let response = waiting.await.unwrap().unwrap();
    assert_eq!(status_and_length(response).await, (StatusCode::OK, TINY));
    assert_eq!(admission.status().buffered_body_bytes, 0);
}

/// A body whose data fits the budget but whose tiny chunks, with their
/// overhead, do not is over the budget like any other.
#[tokio::test]
async fn tiny_chunks_whose_overhead_crosses_the_budget_are_over_it() {
    const TINY: usize = 200;
    // Far above the 200 bytes of data, half of what the chunks are charged.
    let admission = gate(&budget_config(1, TINY * (1 + PARKED_CHUNK_OVERHEAD) / 2));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let (body_tx, request) = channel_request("b");
    let refused = tokio::spawn(app.clone().oneshot(request));
    let feed = tokio::spawn(async move {
        for _ in 0..TINY {
            if body_tx.send(Ok(Bytes::from_static(b"x"))).await.is_err() {
                break;
            }
        }
    });
    let response = tokio::time::timeout(Duration::from_secs(5), refused)
        .await
        .expect("refused without waiting for a slot")
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], "session_admission_buffer_full");
    feed.await.unwrap();
    let status = admission.status();
    assert_eq!(status.waiting, 0);
    assert_eq!(status.buffered_body_bytes, 0);
}

#[tokio::test(start_paused = true)]
async fn a_parked_body_that_stalls_answers_408_and_leaves_the_queue() {
    let admission = SessionAdmission::from_config(&config(1), 1800, 5)
        .unwrap()
        .unwrap();
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let (body_tx, request) = channel_request("b");
    body_tx
        .send(Ok(Bytes::from_static(b"{\"partial\":")))
        .await
        .unwrap();
    let started = Instant::now();
    // Paused time runs ahead to the stall timeout while the body waits.
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(5) && waited < Duration::from_secs(6),
        "ended after {waited:?}, expected the 5 s stall timeout"
    );
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], REQUEST_BODY_STALLED);
    let status = admission.status();
    assert_eq!(status.waiting, 0);
    assert_eq!(status.buffered_body_bytes, 0);
    drop(body_tx);
}

fn hold_config(hold_timeout_secs: u64) -> SessionAdmissionConfig {
    let mut config = config(2);
    config.overload_hold = true;
    config.hold_timeout_secs = hold_timeout_secs;
    config
}

/// The hold timeout, below the request timeout, bounds a hold's wait for its
/// rank: the turn runs once it is reached (the forced cap has room) although
/// its group still ranks past the bound.
#[tokio::test(start_paused = true)]
async fn a_held_turn_runs_at_the_hold_timeout_while_its_group_still_ranks_past_the_bound() {
    let admission = gate(&hold_config(3));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let started = Instant::now();
    // Paused time runs ahead to the hold timeout, not the 1800 s request one.
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(3) && waited < Duration::from_secs(4),
        "ran after {waited:?}, expected the 3 s hold timeout"
    );
    let status = admission.status();
    assert_eq!(
        status.active_groups, 2,
        "nobody expired: b still ranks past"
    );
    assert_eq!(status.held, 0);
    let counters = admission.core.lock().counters();
    assert_eq!(counters.hold_forced, 1);
    assert_eq!(counters.held, 1);
}

/// A hold released by its rank before the hold timeout is not forced.
#[tokio::test(start_paused = true)]
async fn a_hold_released_by_rank_before_the_hold_timeout_is_not_forced() {
    let admission = gate(&hold_config(3));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let held = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.held == 1).await;
    let started = Instant::now();
    admission.set_max_active(2);
    assert_eq!(held.await.unwrap(), StatusCode::OK);
    assert!(started.elapsed() < Duration::from_secs(1));
    let counters = admission.core.lock().counters();
    assert_eq!(counters.hold_forced, 0);
    assert_eq!(counters.held, 1);
    // Past the hold timeout nothing fires for it any more.
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(admission.core.lock().counters().hold_forced, 0);
}

/// A new conversation granted from the queue whose client leaves before the
/// response head (its request never answered) never served a turn: its slot
/// goes to the next in line at once, without the idle timeout.
#[tokio::test]
async fn a_client_leaving_after_its_grant_before_the_response_head_frees_the_slot() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let granted = tokio::spawn(app.clone().oneshot(request(HANGING, Some("b"), None)));
    wait_until(&admission, |status| status.waiting == 1).await;
    // "a" expires: "b" is granted and its request runs, with no answer yet.
    admission.sweep(Instant::now() + IDLE);
    wait_until(&admission, |status| {
        status.waiting == 0 && status.pre_first_byte_requests == 1
    })
    .await;
    assert!(admission.core.lock().is_active("b"));
    let next = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("c"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    granted.abort();
    let _ = granted.await;
    // No sweep: "b" leaves as its request is dropped and "c" takes the slot.
    assert_eq!(next.await.unwrap(), StatusCode::OK);
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(status.pre_first_byte_requests, 0);
    let core = admission.core.lock();
    assert!(!core.is_active("b"));
    assert!(core.is_active("c"));
}

/// A request-level permit that refuses the body's first frame, as the
/// priority scheduler does when it preempts a request after its head.
struct Preempting;

impl Permit for Preempting {
    fn first_data_frame(&mut self) -> bool {
        false
    }
}

/// A new conversation whose request the request-level permit preempts after
/// the response head (a 200 head, no body) never served a turn: it leaves at
/// once, and leaves the pre-first-byte count once.
#[tokio::test]
async fn a_new_conversation_preempted_before_its_first_byte_gives_its_slot_back() {
    let admission = gate(&config(1));
    let app = Router::new()
        .route(
            CHAT,
            post(|| async {
                let mut response = Response::new(Body::from("never sent"));
                BodyDuties::hand(&mut response, |duties| {
                    duties.permit = Some(Box::new(Preempting));
                });
                response
            }),
        )
        .layer(SessionAdmissionLayer::new(Arc::clone(&admission)))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    let response = app
        .clone()
        .oneshot(request(CHAT, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(admission.status().pre_first_byte_requests, 1);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(body.is_empty(), "the refused frame is not sent");
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "a never served: {status:?}");
    assert_eq!(status.pre_first_byte_requests, 0);
    assert!(!admission.core.lock().is_active("a"));
}

/// A new conversation whose response head is a success but whose body fails
/// before its first data frame never served a turn: it leaves at once. A
/// body that fails after its first data frame served the turn.
#[tokio::test]
async fn a_new_conversation_whose_body_fails_before_its_first_byte_gives_its_slot_back() {
    let admission = gate(&config(2));
    let app = Router::new()
        .route(
            CHAT,
            post(|| async {
                Body::from_stream(stream::iter([Err::<Bytes, _>(io::Error::other(
                    "engine gone",
                ))]))
            }),
        )
        .route(
            STREAM,
            post(|| async {
                Body::from_stream(stream::iter([
                    Ok(Bytes::from_static(b"data: x\n\n")),
                    Err(io::Error::other("engine gone")),
                ]))
            }),
        )
        .layer(SessionAdmissionLayer::new(Arc::clone(&admission)))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    let response = app
        .clone()
        .oneshot(request(CHAT, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .is_err());
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "a never served: {status:?}");
    assert_eq!(status.pre_first_byte_requests, 0);
    assert!(!admission.core.lock().is_active("a"));

    let response = app
        .clone()
        .oneshot(request(STREAM, Some("b"), None))
        .await
        .unwrap();
    assert!(axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .is_err());
    assert_eq!(admission.status().active_groups, 1);
    assert!(admission.core.lock().is_active("b"));
}

/// What a WASM `OnResponse` module's reject does to the response, between
/// the gate and the edge: the parts (and the duties in them) kept, the
/// status changed to a refusal.
async fn refuse_outside_the_gate(request: Request<Body>, next: Next) -> Response {
    let mut response = next.run(request).await;
    *response.status_mut() = StatusCode::FORBIDDEN;
    response
}

/// What the WASM `OnResponse` hook does between the gate and the edge: it
/// reads the whole body, then hands it on with the original parts, or, when
/// the body fails, answers a 500 of its own built from scratch, the parts
/// dropped.
async fn read_outside_the_gate(request: Request<Body>, next: Next) -> Response {
    let (parts, body) = next.run(request).await.into_parts();
    match axum::body::to_bytes(body, usize::MAX).await {
        Ok(bytes) => Response::from_parts(parts, Body::from(bytes)),
        Err(_) => {
            drop(parts);
            let mut response = Response::new(Body::from("unreadable"));
            *response.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
            response
        }
    }
}

/// A success that a layer between the gate and the edge refuses is no
/// answer: the head the client gets decides, so the new conversation never
/// served a turn and leaves at once, though its body went out.
#[tokio::test]
async fn a_new_conversation_whose_success_is_refused_outside_the_gate_gives_its_slot_back() {
    let admission = gate(&config(1));
    let app = Router::new()
        .route(CHAT, echo_route())
        .layer(SessionAdmissionLayer::new(Arc::clone(&admission)))
        .layer(from_fn(refuse_outside_the_gate))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));
    let response = app
        .clone()
        .oneshot(request(CHAT, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(!body.is_empty(), "the handler's body rides on the refusal");
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "a never served: {status:?}");
    assert_eq!(status.active_sessions, 0);
    assert_eq!(status.pre_first_byte_requests, 0);
    assert!(!admission.core.lock().is_active("a"));
}

/// A response that a layer between the gate and the edge builds again from
/// scratch (its own 500 for a body that failed before any byte) never
/// reached the client, nor did one whose client left while that layer read
/// the body: neither new conversation served a turn, and both leave at
/// once. A success the layer hands on with its parts serves the turn.
#[tokio::test]
async fn a_new_conversation_whose_response_is_built_again_outside_the_gate_gives_its_slot_back() {
    let admission = gate(&config(3));
    let (quiet_tx, quiet_rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    let quiet_rx = Arc::new(StdMutex::new(Some(quiet_rx)));
    let app = Router::new()
        .route(
            CHAT,
            post(|| async {
                Body::from_stream(stream::iter([Err::<Bytes, _>(io::Error::other(
                    "engine gone",
                ))]))
            }),
        )
        .route(
            STREAM,
            post(move || {
                let rx = quiet_rx.lock().unwrap().take().expect("one-shot");
                async move { Body::from_stream(ReceiverStream::new(rx)) }
            }),
        )
        .route(ANSWERING, echo_route())
        .layer(SessionAdmissionLayer::new(Arc::clone(&admission)))
        .layer(from_fn(read_outside_the_gate))
        .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

    let response = app
        .clone()
        .oneshot(request(CHAT, Some("a"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "a never served: {status:?}");
    assert_eq!(status.pre_first_byte_requests, 0);
    assert!(!admission.core.lock().is_active("a"));

    // The client leaves while the layer still reads a body with no byte yet.
    let left = tokio::time::timeout(
        Duration::from_millis(50),
        app.clone().oneshot(request(STREAM, Some("b"), None)),
    )
    .await;
    assert!(left.is_err(), "the layer still reads the body");
    let status = admission.status();
    assert_eq!(status.active_groups, 0, "b never served: {status:?}");
    assert_eq!(status.pre_first_byte_requests, 0);
    assert!(!admission.core.lock().is_active("b"));
    drop(quiet_tx);

    let response = app
        .clone()
        .oneshot(request(ANSWERING, Some("c"), None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    assert_eq!(admission.status().active_groups, 1);
    assert!(admission.core.lock().is_active("c"));
}

/// Feeds `chunks` chunks of a body, one second apart, then ends it.
async fn feed_slowly(body_tx: mpsc::Sender<Result<Bytes, Infallible>>, chunks: usize) {
    for _ in 0..chunks {
        body_tx
            .send(Ok(Bytes::from(vec![b'x'; CHUNK])))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// The hold limit counts from the arrival: a body that takes 2 s to arrive
/// leaves 1 s of a 3 s hold, not another 3 s (the forced cap has room, so
/// the request runs at its hold limit).
#[tokio::test(start_paused = true)]
async fn a_held_request_with_a_slow_body_reaches_the_hold_limit_from_its_arrival() {
    let admission = gate(&hold_config(3));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let (body_tx, request) = channel_request("b");
    let started = Instant::now();
    let held = tokio::spawn(app.clone().oneshot(request));
    let feed = tokio::spawn(feed_slowly(body_tx, 2));
    let response = held.await.unwrap().unwrap();
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(3) && waited < Duration::from_secs(4),
        "ran after {waited:?}, expected the 3 s hold limit from the arrival"
    );
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * 2)
    );
    feed.await.unwrap();
    assert_eq!(admission.core.lock().counters().hold_forced, 1);
}

/// A queued new conversation's body read is bounded by the request timeout,
/// as if it had entered at once: an upload slower than a short hold limit
/// is read whole and runs when a slot frees.
#[tokio::test(start_paused = true)]
async fn a_queued_body_slower_than_the_hold_limit_is_read_whole() {
    let mut config = config(1);
    config.hold_timeout_secs = 2;
    let admission = gate(&config);
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let (body_tx, request) = channel_request("b");
    let waiting = tokio::spawn(app.clone().oneshot(request));
    feed_slowly(body_tx, 4).await;
    wait_until(&admission, |status| {
        status.waiting == 1 && status.buffered_body_bytes == (CHUNK + PARKED_CHUNK_OVERHEAD) * 4
    })
    .await;
    assert!(!waiting.is_finished());
    admission.sweep(Instant::now() + IDLE);
    let response = waiting.await.unwrap().unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * 4)
    );
}

/// A queued request that turns into a hold (its parent joins a group ranked
/// past the bound) runs at the hold limit from its arrival (the forced cap
/// has room), not at the queue timeout.
#[tokio::test(start_paused = true)]
async fn a_queued_request_turned_into_a_hold_runs_at_the_hold_limit() {
    let admission = gate(&hold_config(3));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let started = Instant::now();
    let rider = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("x"), Some("p")).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    // "p" joins "b"'s group, ranked past the bound: "p" and "x" are held.
    let parent = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("p"), Some("b")).await }
    });
    wait_until(&admission, |status| status.waiting == 0 && status.held == 2).await;
    assert_eq!(rider.await.unwrap(), StatusCode::OK);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(3) && waited < Duration::from_secs(4),
        "ran after {waited:?}, expected the 3 s hold limit, not the 600 s queue timeout"
    );
    // The first of the two let through at the hold limit gives "b" a
    // request running, so the other runs with it, not forced.
    assert_eq!(parent.await.unwrap(), StatusCode::OK);
    assert_eq!(admission.core.lock().counters().hold_forced, 1);
}

/// A held request whose body is still arriving at the hold limit is not
/// refused: it runs with what was read, and the rest of its body follows.
#[tokio::test(start_paused = true)]
async fn a_held_request_whose_body_outlasts_the_hold_limit_runs_with_its_whole_body() {
    let admission = gate(&hold_config(3));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let (body_tx, request) = channel_request("b");
    let held = tokio::spawn(app.clone().oneshot(request));
    let feed = tokio::spawn(feed_slowly(body_tx, 5));
    let response = held.await.unwrap().unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * 5)
    );
    feed.await.unwrap();
    let status = admission.status();
    assert_eq!((status.held, status.buffered_body_bytes), (0, 0));
    assert_eq!(admission.core.lock().counters().hold_forced, 1);
}

/// A hold released while its body is still arriving runs as admitted when
/// the read reaches the hold limit, instead of being refused.
#[tokio::test(start_paused = true)]
async fn a_hold_granted_during_a_body_read_past_the_hold_limit_runs() {
    let admission = gate(&hold_config(3));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    let (body_tx, request) = channel_request("b");
    let held = tokio::spawn(app.clone().oneshot(request));
    let feed = tokio::spawn(feed_slowly(body_tx, 5));
    wait_until(&admission, |status| status.held == 1).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    admission.set_max_active(2);
    assert_eq!(admission.status().held, 0);
    let response = held.await.unwrap().unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * 5)
    );
    feed.await.unwrap();
    assert_eq!(admission.core.lock().counters().hold_forced, 0);
}

/// A body read whole in several chunks is handed on as those chunks, with
/// the exact length a single buffer would announce.
#[tokio::test]
async fn a_body_read_in_chunks_is_handed_on_whole_with_its_exact_length() {
    let mut body = Body::new(ReadBody::new(vec![
        Bytes::from_static(b"ab"),
        Bytes::from_static(b"cde"),
    ]));
    assert_eq!(HttpBody::size_hint(&body).exact(), Some(5));
    assert!(!HttpBody::is_end_stream(&body));
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(&first[..], b"ab");
    assert_eq!(HttpBody::size_hint(&body).exact(), Some(3));
    let second = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(&second[..], b"cde");
    assert!(HttpBody::is_end_stream(&body));
    assert_eq!(HttpBody::size_hint(&body).exact(), Some(0));
    assert!(body.frame().await.is_none());
}

/// Timeouts too large to add to the clock wait as if they never end.
#[tokio::test]
async fn timeouts_too_large_for_the_clock_do_not_overflow() {
    let mut config = config(1);
    config.queue_timeout_secs = u64::MAX;
    config.hold_timeout_secs = u64::MAX;
    let admission = SessionAdmission::from_config(&config, u64::MAX, u64::MAX)
        .unwrap()
        .unwrap();
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    let waiting = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("b"), None).await }
    });
    wait_until(&admission, |status| status.waiting == 1).await;
    // Let the waiter reach its wait before the slot frees.
    for _ in 0..100 {
        tokio::task::yield_now().await;
    }
    admission.sweep(Instant::now() + IDLE);
    assert_eq!(waiting.await.unwrap(), StatusCode::OK);
}

/// Overload hold over `groups` admitted groups, each with a finished turn,
/// the bound then lowered to one: hold limit 3 s, forced cap `cap`.
async fn forced_gate(
    groups: &[&str],
    cap: Option<usize>,
    request_timeout_secs: u64,
) -> (Arc<SessionAdmission>, Router) {
    let mut config = config(groups.len());
    config.overload_hold = true;
    config.hold_timeout_secs = 3;
    config.max_forced_running = cap;
    let admission = SessionAdmission::from_config(&config, request_timeout_secs, 300)
        .unwrap()
        .unwrap();
    let (app, _) = app(&admission);
    for key in groups {
        assert_eq!(send(&app, Some(key), None).await, StatusCode::OK);
    }
    admission.set_max_active(1);
    (admission, app)
}

/// A request that hangs in its route until its client goes away.
fn hanging(app: &Router, key: &'static str) -> tokio::task::JoinHandle<()> {
    let app = app.clone();
    tokio::spawn(async move {
        let _ = app.oneshot(request(HANGING, Some(key), None)).await;
    })
}

/// Holds that reach the hold limit together run under the forced cap, in
/// arrival order: each forced turn that ends (cancelled by its client, or
/// finished) lets the next through, and one cancelled while it waits in the
/// forced FIFO leaves every count.
#[tokio::test(start_paused = true)]
async fn holds_reaching_the_hold_limit_together_run_under_the_forced_cap() {
    let (admission, app) = forced_gate(&["a", "b", "c", "d", "e", "f"], Some(2), 1800).await;
    // The holds arrive 100 ms apart, so they reach the hold limit in order.
    let step = Duration::from_millis(100);
    let b = hanging(&app, "b");
    wait_until(&admission, |status| status.held == 1).await;
    tokio::time::sleep(step).await;
    let c = hanging(&app, "c");
    wait_until(&admission, |status| status.held == 2).await;
    tokio::time::sleep(step).await;
    let d = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("d"), None).await }
    });
    wait_until(&admission, |status| status.held == 3).await;
    tokio::time::sleep(step).await;
    let e = hanging(&app, "e");
    wait_until(&admission, |status| status.held == 4).await;
    tokio::time::sleep(step).await;
    let f = hanging(&app, "f");
    wait_until(&admission, |status| status.held == 5).await;
    // Past the hold limit: "b" and "c" run, "d", "e", "f" wait their turn.
    tokio::time::sleep(Duration::from_secs(4)).await;
    wait_until(&admission, |status| {
        status.forced_running == 2 && status.forced_waiting == 3
    })
    .await;
    assert_eq!(admission.status().held, 3);
    assert!(!d.is_finished());
    // "f" leaves the forced FIFO: every count lets it go.
    f.abort();
    let _ = f.await;
    wait_until(&admission, |status| status.held == 2).await;
    assert_eq!(admission.status().forced_waiting, 2);
    // "b"'s client leaves: "d", first in the forced FIFO, runs and finishes,
    // which lets "e" through.
    b.abort();
    let _ = b.await;
    assert_eq!(d.await.unwrap(), StatusCode::OK);
    wait_until(&admission, |status| {
        status.forced_running == 2 && status.forced_waiting == 0 && status.held == 0
    })
    .await;
    assert_eq!(admission.core.lock().counters().hold_forced, 4);
    c.abort();
    e.abort();
    let _ = (c.await, e.await);
    wait_until(&admission, |status| status.forced_running == 0).await;
    let status = admission.status();
    assert_eq!(
        (status.max_forced_running, status.pre_first_byte_requests),
        (2, 0)
    );
}

/// A request in the forced FIFO waits there at most until its request
/// timeout from its arrival, then runs past the cap, counted apart.
#[tokio::test(start_paused = true)]
async fn a_request_in_the_forced_fifo_runs_past_the_cap_at_its_request_timeout() {
    let (admission, app) = forced_gate(&["a", "b", "c"], Some(1), 6).await;
    let started = Instant::now();
    let b = hanging(&app, "b");
    wait_until(&admission, |status| status.held == 1).await;
    // "c" arrives after "b", so it reaches the hold limit after "b" took the
    // only place under the cap.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let c = tokio::spawn({
        let app = app.clone();
        async move { send(&app, Some("c"), None).await }
    });
    wait_until(&admission, |status| status.held == 2).await;
    tokio::time::sleep(Duration::from_secs(4)).await;
    assert_eq!(admission.status().forced_waiting, 1);
    assert!(!c.is_finished());
    assert_eq!(c.await.unwrap(), StatusCode::OK);
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_secs(6) && waited < Duration::from_secs(7),
        "ran after {waited:?}, expected the 6 s request timeout"
    );
    let counters = admission.core.lock().counters();
    assert_eq!((counters.hold_forced, counters.hold_timeout_forced), (1, 1));
    let status = admission.status();
    assert_eq!(
        (status.held, status.forced_waiting, status.forced_running),
        (0, 0, 1)
    );
    b.abort();
    let _ = b.await;
    wait_until(&admission, |status| status.forced_running == 0).await;
}

/// A forced grant that never runs gives its place under the cap back: one
/// nobody receives, and one whose client leaves right after it.
#[tokio::test]
async fn a_forced_grant_that_never_runs_frees_its_place_under_the_cap() {
    let (admission, _app) = forced_gate(&["a", "b", "c"], Some(1), 1800).await;
    let parked = |key: &'static str| {
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", HeaderValue::from_static(key));
        match admission.arrive(&headers) {
            Gate::Park(parked) => parked,
            _ => panic!("expected the request to park"),
        }
    };
    let mut lost = parked("b");
    let gone = parked("c");
    assert_eq!(admission.status().held, 2);
    // Lose the receiver without cancelling, then reach the hold limit: the
    // grant goes nowhere, and its place under the cap is free again.
    drop(lost.receiver.take());
    lost.done = true;
    let lost_id = lost.id;
    drop(lost);
    let now = Instant::now();
    assert_eq!(
        admission.with_core(|core| core.deadline(lost_id, true, true, false, now)),
        Deadline::Granted
    );
    let status = admission.status();
    assert_eq!(
        (status.held, status.forced_waiting, status.forced_running),
        (1, 0, 0)
    );
    // Granted from the forced FIFO, then dropped before it ran.
    let gone_id = gone.id;
    assert_eq!(
        admission.with_core(|core| core.deadline(gone_id, true, true, false, now)),
        Deadline::Granted
    );
    assert_eq!(admission.status().forced_running, 1);
    drop(gone);
    let status = admission.status();
    assert_eq!(
        (status.held, status.forced_waiting, status.forced_running),
        (0, 0, 0)
    );
}

/// A held request whose body is still arriving at its hold limit does not
/// wait in the forced FIFO with its body half read: it runs at once even
/// with the forced cap full, taking a forced place past the cap, and its
/// chunks stay charged to the body budget until it runs.
#[tokio::test(start_paused = true)]
async fn a_slow_body_at_the_hold_limit_runs_at_once_past_a_full_forced_cap() {
    let (admission, app) = forced_gate(&["a", "b", "c"], Some(1), 1800).await;
    // "b" reaches the hold limit and takes the only place under the cap.
    let b = hanging(&app, "b");
    wait_until(&admission, |status| status.held == 1).await;
    tokio::time::sleep(Duration::from_secs(4)).await;
    wait_until(&admission, |status| {
        status.held == 0 && status.forced_running == 1
    })
    .await;
    // "c" is held, its body arriving over 6 s, past its 3 s hold limit.
    let (body_tx, request) = channel_request("c");
    let c = tokio::spawn(app.clone().oneshot(request));
    let feed = tokio::spawn(feed_slowly(body_tx, 6));
    tokio::time::sleep(Duration::from_millis(2500)).await;
    let status = admission.status();
    assert_eq!((status.held, status.forced_running), (1, 1));
    assert!(
        status.buffered_body_bytes > 0,
        "the chunks read so far are charged to the budget"
    );
    // Past its hold limit it runs, a second forced turn over the cap of 1,
    // while the rest of its body is still arriving; its charge is released.
    tokio::time::sleep(Duration::from_secs(1)).await;
    let status = admission.status();
    assert_eq!(
        (
            status.held,
            status.forced_waiting,
            status.forced_running,
            status.max_forced_running,
            status.buffered_body_bytes
        ),
        (0, 0, 2, 1, 0)
    );
    assert!(!feed.is_finished());
    let response = c.await.unwrap().unwrap();
    assert_eq!(
        status_and_length(response).await,
        (StatusCode::OK, CHUNK * 6)
    );
    feed.await.unwrap();
    let counters = admission.core.lock().counters();
    assert_eq!((counters.hold_forced, counters.hold_timeout_forced), (2, 0));
    // "c"'s turn ended and gave its forced place back; "b"'s still runs.
    wait_until(&admission, |status| status.forced_running == 1).await;
    b.abort();
    let _ = b.await;
    wait_until(&admission, |status| status.forced_running == 0).await;
    assert_eq!(admission.status().buffered_body_bytes, 0);
}
