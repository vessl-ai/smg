//! Conversation-level admission end to end: the real `build_app` in front of a
//! mock worker, the gate's real once-a-second sweep, and its admin route.
//!
//! With a bound of two conversations and a one-second idle timeout, a third
//! conversation waits while the first two are active, and gets in once the
//! first has been idle past the timeout while the second keeps talking.

use std::time::{Duration, Instant};

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use common::{
    mock_worker::{HealthStatus, MockWorkerConfig, WorkerType},
    AppTestContext,
};
use serde_json::{json, Value};
use smg::config::{RouterConfig, SessionAdmissionConfig};
use tower::ServiceExt;

use crate::common;

fn gated_config() -> RouterConfig {
    let mut config = RouterConfig::builder()
        .regular_mode(vec![])
        .random_policy()
        .host("127.0.0.1")
        .port(3002)
        .request_timeout_secs(600)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        .session_admission(SessionAdmissionConfig {
            max_active: 2,
            idle_timeout_secs: 1,
            queue_timeout_secs: 30,
            ..SessionAdmissionConfig::default()
        })
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config
}

fn mock(port: u16) -> MockWorkerConfig {
    MockWorkerConfig {
        port,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn turn(app: axum::Router, conversation: &str) -> StatusCode {
    let payload = json!({ "text": "hello", "stream": false });
    let request = Request::builder()
        .method("POST")
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .header("x-session-id", conversation)
        .body(Body::from(payload.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    status
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn admin(app: axum::Router, method: &str, body: Option<Value>) -> (StatusCode, Value) {
    let mut request = Request::builder().method(method).uri("/admission/sessions");
    let body = match body {
        Some(body) => {
            request = request.header(CONTENT_TYPE, "application/json");
            Body::from(body.to_string())
        }
        None => Body::empty(),
    };
    let response = app.oneshot(request.body(body).unwrap()).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test infrastructure: every spawned task is awaited or aborted before the test ends"
)]
async fn a_third_conversation_waits_until_the_first_expires() {
    let ctx = AppTestContext::new_with_config(gated_config(), vec![mock(19190)]).await;
    let app = ctx.create_app();

    assert_eq!(turn(app.clone(), "c1").await, StatusCode::OK);
    assert_eq!(turn(app.clone(), "c2").await, StatusCode::OK);

    // The second conversation keeps talking, so only the first can expire.
    let talker = tokio::spawn({
        let app = app.clone();
        async move {
            loop {
                assert_eq!(turn(app.clone(), "c2").await, StatusCode::OK);
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
    });

    let started = Instant::now();
    let third = tokio::spawn({
        let app = app.clone();
        async move { turn(app, "c3").await }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let (status, view) = admin(app.clone(), "GET", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["waiting"], 1, "c3 waits behind the bound: {view}");
    assert_eq!(view["active_groups"], 2);
    assert!(!third.is_finished());

    // c1 has been idle past one second by the next sweep: c3 takes its slot.
    let status = tokio::time::timeout(Duration::from_secs(10), third)
        .await
        .expect("c3 admitted after c1 expired")
        .expect("c3's task");
    assert_eq!(status, StatusCode::OK);
    assert!(
        started.elapsed() >= Duration::from_millis(700),
        "c3 got in before c1 could have expired: {:?}",
        started.elapsed()
    );
    let (_, view) = admin(app.clone(), "GET", None).await;
    assert_eq!(view["waiting"], 0);
    assert_eq!(view["active_groups"], 2, "c2 and c3: {view}");
    talker.abort();

    // The bound changes at run time.
    let (status, view) = admin(app.clone(), "PUT", Some(json!({ "max_active": 5 }))).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["max_active"], 5);
    let (status, _) = admin(app.clone(), "PUT", Some(json!({ "max_active": 0 }))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    ctx.shutdown().await;
}

/// Off (the default), the gate is not in the stack and the admin route says so.
#[tokio::test]
async fn without_a_bound_the_gate_is_off() {
    let mut config = gated_config();
    config.session_admission = SessionAdmissionConfig::default();
    let ctx = AppTestContext::new_with_config(config, vec![mock(19191)]).await;
    let app = ctx.create_app();
    for conversation in ["c1", "c2", "c3"] {
        assert_eq!(turn(app.clone(), conversation).await, StatusCode::OK);
    }
    assert!(ctx.app_context.session_admission.is_none());
    let (status, view) = admin(app.clone(), "GET", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(view["enabled"], false);
    let (status, _) = admin(app, "PUT", Some(json!({ "max_active": 2 }))).await;
    assert_eq!(status, StatusCode::CONFLICT);
    ctx.shutdown().await;
}
