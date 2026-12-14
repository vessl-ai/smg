//! The gate as a layer under the server's edge (the metrics layer, whose one
//! body wrapper carries the turn): what a client sees.

#![expect(
    clippy::disallowed_methods,
    reason = "test infrastructure: every spawned task is awaited or dropped before the test ends"
)]

use std::sync::Mutex as StdMutex;

use axum::{routing::post, Router};
use bytes::Bytes;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;

use super::*;
use crate::{
    config::SessionAdmissionConfig,
    middleware::{
        test_support::{echo_route, json_of, ECHO_PATH},
        HttpMetricsLayer,
    },
    observability::inflight_tracker::InFlightRequestTracker,
};

const IDLE: Duration = Duration::from_secs(330);

fn config(max_active: usize) -> SessionAdmissionConfig {
    SessionAdmissionConfig {
        max_active,
        ..SessionAdmissionConfig::default()
    }
}

fn gate(config: &SessionAdmissionConfig) -> Arc<SessionAdmission> {
    SessionAdmission::from_config(config, 1800)
        .expect("valid config")
        .expect("enabled")
}

/// The echo route and a one-shot streaming route under the gate and the edge.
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
        .route(ECHO_PATH, echo_route())
        .route("/stream", post(stream))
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
        .oneshot(request(ECHO_PATH, key, parent))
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
    assert!(SessionAdmission::from_config(&config(0), 1800)
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn a_request_without_a_key_passes_untouched() {
    let admission = gate(&config(1));
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    // The bound is reached, yet keyless requests pass.
    assert_eq!(send(&app, None, None).await, StatusCode::OK);
    assert_eq!(send(&app, None, None).await, StatusCode::OK);
    let status = admission.status();
    assert_eq!(status.active_groups, 1);
    assert_eq!(admission.core.lock().counters().keyless, 2);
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
        .oneshot(request(ECHO_PATH, Some("c"), None))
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
        .oneshot(request(ECHO_PATH, Some("b"), None))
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
        .oneshot(request("/stream", Some("a"), None))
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

#[tokio::test]
async fn a_dropped_stream_ends_the_turn() {
    let admission = gate(&config(1));
    let (app, _frame_tx) = app(&admission);
    let response = app
        .clone()
        .oneshot(request("/stream", Some("a"), None))
        .await
        .unwrap();
    drop(response);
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

#[tokio::test(start_paused = true)]
async fn a_held_request_runs_after_the_request_timeout_instead_of_failing() {
    let mut config = config(2);
    config.overload_hold = true;
    // The hold limit is the request timeout: 3 s here.
    let admission = SessionAdmission::from_config(&config, 3).unwrap().unwrap();
    let (app, _) = app(&admission);
    assert_eq!(send(&app, Some("a"), None).await, StatusCode::OK);
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    admission.set_max_active(1);
    // Paused time runs ahead to the hold limit; the turn is let through.
    assert_eq!(send(&app, Some("b"), None).await, StatusCode::OK);
    assert_eq!(admission.status().held, 0);
    assert_eq!(admission.core.lock().counters().hold_forced, 1);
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
        .oneshot(request("/stream", None, None))
        .await
        .unwrap();
    assert_eq!(admission.status().pre_first_byte_requests, 1);
    frame_tx
        .send(Ok(Bytes::from_static(b"data")))
        .await
        .unwrap();
    let mut body = response.into_body();
    let _ = http_body_util::BodyExt::frame(&mut body).await;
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
        .oneshot(request("/stream", Some("a"), None))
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
