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
use tokio::sync::oneshot;
use tower::ServiceExt;

use crate::common;

fn gated_config() -> RouterConfig {
    let mut config = RouterConfig::builder()
        .regular_mode(vec![])
        .random_policy()
        .host("127.0.0.1")
        // The app is driven in process; nothing binds this port.
        .port(0)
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

/// A mock worker on an ephemeral port (port 0 names none).
fn mock() -> MockWorkerConfig {
    MockWorkerConfig {
        port: 0,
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

/// The admin view once `check` holds, polled every 20 ms for at most 5 s.
async fn admin_view_once(app: &axum::Router, check: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (status, view) = admin(app.clone(), "GET", None).await;
        assert_eq!(status, StatusCode::OK);
        if check(&view) {
            return view;
        }
        assert!(
            Instant::now() < deadline,
            "the admin view never reached the state: {view}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test infrastructure: every spawned task is awaited before the test ends"
)]
async fn a_third_conversation_waits_until_the_first_expires() {
    let ctx = AppTestContext::new_with_config(gated_config(), vec![mock()]).await;
    let app = ctx.create_app();

    // c1's last activity (the end of its turn) is no earlier than this, so
    // c1 cannot expire before a second past it, however slow the machine.
    let c1_started = Instant::now();
    assert_eq!(turn(app.clone(), "c1").await, StatusCode::OK);
    assert_eq!(turn(app.clone(), "c2").await, StatusCode::OK);

    // The second conversation keeps talking, so only the first can expire.
    // It stops when told, and its turns' statuses come back through its
    // handle, so a failed turn fails the test.
    let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
    let talker = tokio::spawn({
        let app = app.clone();
        async move {
            let mut turns = 0_usize;
            loop {
                assert_eq!(turn(app.clone(), "c2").await, StatusCode::OK);
                turns += 1;
                tokio::select! {
                    _ = &mut stop_rx => return turns,
                    () = tokio::time::sleep(Duration::from_millis(200)) => {}
                }
            }
        }
    });

    let third = tokio::spawn({
        let app = app.clone();
        async move { turn(app, "c3").await }
    });
    let view = admin_view_once(&app, |view| view["waiting"] == 1).await;
    assert_eq!(
        view["active_groups"], 2,
        "c3 waits behind the bound: {view}"
    );
    assert!(!third.is_finished());

    // c1 has been idle past one second by the next sweep: c3 takes its slot.
    let status = tokio::time::timeout(Duration::from_secs(10), third)
        .await
        .expect("c3 admitted after c1 expired")
        .expect("c3's task");
    assert_eq!(status, StatusCode::OK);
    assert!(
        c1_started.elapsed() >= Duration::from_secs(1),
        "c3 got in before c1 could have expired: {:?}",
        c1_started.elapsed()
    );
    let (_, view) = admin(app.clone(), "GET", None).await;
    assert_eq!(view["waiting"], 0);
    assert_eq!(view["active_groups"], 2, "c2 and c3: {view}");
    // A talker that already failed has dropped its receiver; its handle
    // reports the failure below.
    let _ = stop_tx.send(());
    let turns = tokio::time::timeout(Duration::from_secs(10), talker)
        .await
        .expect("the talker stops when told")
        .expect("every turn of the talker answered 200");
    assert!(turns >= 2, "c2 kept talking: {turns} turns");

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
    let ctx = AppTestContext::new_with_config(config, vec![mock()]).await;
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
