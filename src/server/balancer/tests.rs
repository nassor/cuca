//! The balancer against in-process mock upstreams over real sockets: routing,
//! passive and active health, retries, streaming passthrough and the stats
//! API. No model is loaded.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::config::{BalancerConfig, Disaggregate};
use super::proxy;
use super::routing::Policy;
use super::state::BalancerState;
use super::upstream::{Upstream, spawn_poller};
use crate::server::stats::{LatencyStats, ModelStats, Quantiles, StatsSnapshot};
use crate::sysmon::SystemSampler;

/// A fake model server.
#[derive(Clone)]
struct Mock {
    name: &'static str,
    models: Vec<String>,
    healthy: Arc<AtomicBool>,
    chat_status: Arc<AtomicU16>,
    hits: Arc<AtomicUsize>,
    auth_seen: Arc<Mutex<Option<String>>>,
    /// The `x-cuca-prefill` value of the last chat request.
    prefill_seen: Arc<Mutex<Option<String>>>,
    stats: Option<Value>,
    /// Set when a streaming response was dropped by the balancer.
    stream_dropped: Arc<AtomicBool>,
}

impl Mock {
    fn new(name: &'static str, models: &[&str]) -> Self {
        Self {
            name,
            models: models.iter().map(|m| (*m).to_string()).collect(),
            healthy: Arc::new(AtomicBool::new(true)),
            chat_status: Arc::new(AtomicU16::new(200)),
            hits: Arc::new(AtomicUsize::new(0)),
            auth_seen: Arc::new(Mutex::new(None)),
            prefill_seen: Arc::new(Mutex::new(None)),
            stats: None,
            stream_dropped: Arc::new(AtomicBool::new(false)),
        }
    }

    async fn spawn(self) -> (String, Self) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new()
            .route("/health", get(mock_health))
            .route("/v1/models", get(mock_models))
            .route("/cuca/v1/stats", get(mock_stats))
            .route("/v1/chat/completions", post(mock_chat))
            .with_state(self.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (url, self)
    }
}

async fn mock_health(State(m): State<Mock>) -> Response {
    if m.healthy.load(Ordering::Relaxed) {
        Json(json!({"status": "ok"})).into_response()
    } else {
        StatusCode::SERVICE_UNAVAILABLE.into_response()
    }
}

async fn mock_models(State(m): State<Mock>) -> Json<Value> {
    let data: Vec<Value> = m
        .models
        .iter()
        .map(|id| json!({"id": id, "object": "model", "created": 7, "max_model_len": 4096}))
        .collect();
    Json(json!({"object": "list", "data": data}))
}

async fn mock_stats(State(m): State<Mock>) -> Response {
    match &m.stats {
        Some(stats) => Json(stats.clone()).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn mock_chat(State(m): State<Mock>, headers: HeaderMap, body: Bytes) -> Response {
    m.hits.fetch_add(1, Ordering::Relaxed);
    *m.auth_seen.lock().unwrap() = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    *m.prefill_seen.lock().unwrap() = headers
        .get("x-cuca-prefill")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let status = m.chat_status.load(Ordering::Relaxed);
    if status != 200 {
        return (
            StatusCode::from_u16(status).unwrap(),
            Json(json!({"error": {"message": "mock failure", "upstream": m.name}})),
        )
            .into_response();
    }
    let text = String::from_utf8_lossy(&body);
    if text.contains("\"stream\":true") {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(4);
        let forever = text.contains("forever");
        let three = text.contains("\"three\":true");
        let dropped = Arc::clone(&m.stream_dropped);
        tokio::spawn(async move {
            if forever {
                loop {
                    if tx.send(Ok(Event::default().data("tick"))).await.is_err() {
                        dropped.store(true, Ordering::Relaxed);
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            }
            let _ = tx.send(Ok(Event::default().data("first"))).await;
            tokio::time::sleep(Duration::from_millis(400)).await;
            let _ = tx.send(Ok(Event::default().data("second"))).await;
            if three {
                tokio::time::sleep(Duration::from_millis(400)).await;
                let _ = tx.send(Ok(Event::default().data("third"))).await;
            }
        });
        return Sse::new(ReceiverStream::new(rx)).into_response();
    }
    ([("x-upstream", m.name)], Json(json!({"upstream": m.name}))).into_response()
}

struct Harness {
    base: String,
    state: Arc<BalancerState>,
    client: reqwest::Client,
}

impl Harness {
    async fn get(&self, path: &str) -> reqwest::Response {
        self.client
            .get(format!("{}{path}", self.base))
            .send()
            .await
            .unwrap()
    }

    async fn chat(&self, body: Value) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/chat/completions", self.base))
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    /// Wait until `ready(state)` holds, at most five seconds.
    async fn until(&self, what: &str, ready: impl Fn(&BalancerState) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ready(&self.state) {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

struct Options {
    policy: Policy,
    api_key: Option<&'static str>,
    upstream_key: Option<&'static str>,
    /// URLs the balancer treats as healthy without polling them.
    forced: Vec<(String, &'static str)>,
    stats_api: bool,
    /// `(prefill URLs, decode URLs)`, each among the upstreams.
    disaggregate: Option<(Vec<String>, Vec<String>)>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            policy: Policy::PrefixAffinity,
            api_key: None,
            upstream_key: None,
            forced: Vec::new(),
            stats_api: true,
            disaggregate: None,
        }
    }
}

/// A balancer in front of `polled` (polled every 100 ms) and the `forced`
/// upstreams.
async fn balancer(polled: &[String], options: Options) -> Harness {
    let mut urls: Vec<String> = polled.to_vec();
    urls.extend(options.forced.iter().map(|(u, _)| u.clone()));
    let mut config = BalancerConfig::new("127.0.0.1:0".parse().unwrap(), urls);
    config.health_interval = Duration::from_millis(100);
    config.policy = options.policy;
    config.api_key = options.api_key.map(str::to_string);
    config.upstream_api_key = options.upstream_key.map(str::to_string);
    config.stats_api = options.stats_api;
    config.disaggregate = options
        .disaggregate
        .map(|(prefill, decode)| Disaggregate { prefill, decode });
    let resolved = config.resolve_upstreams().unwrap();
    let roles = config.resolve_roles().unwrap();
    let client = crate::tls::http_client_builder()
        .connect_timeout(Duration::from_secs(1))
        .build()
        .unwrap();
    let upstreams: Vec<Arc<Upstream>> = resolved
        .into_iter()
        .zip(roles)
        .map(|((id, url), role)| Arc::new(Upstream::new(&id, url, Duration::from_secs(60), role)))
        .collect();
    let key: Option<Arc<str>> = config.upstream_api_key.as_deref().map(Arc::from);
    for (i, u) in upstreams.iter().enumerate() {
        if i < polled.len() {
            spawn_poller(
                Arc::clone(u),
                client.clone(),
                key.clone(),
                config.health_interval,
            );
        } else {
            u.force_healthy(&[options.forced[i - polled.len()].1]);
        }
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(BalancerState::new(
        &config,
        addr,
        upstreams,
        client.clone(),
        SystemSampler::start(Duration::from_secs(1)),
    ));
    let app = proxy::router(Arc::clone(&state));
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Harness {
        base: format!("http://{addr}"),
        state,
        client: crate::tls::http_client(),
    }
}

fn body(model: &str, user: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": user}]})
}

async fn answered_by(r: reqwest::Response) -> String {
    assert_eq!(r.status(), 200);
    r.headers()["x-upstream"].to_str().unwrap().to_string()
}

#[tokio::test]
async fn a_conversation_sticks_to_one_upstream_and_conversations_spread() {
    let (ua, _) = Mock::new("a", &["m"]).spawn().await;
    let (ub, _) = Mock::new("b", &["m"]).spawn().await;
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("both upstreams healthy", |s| s.healthy_count() == 2)
        .await;

    let first = answered_by(h.chat(body("m", "the same conversation")).await).await;
    for _ in 0..5 {
        assert_eq!(
            answered_by(h.chat(body("m", "the same conversation")).await).await,
            first
        );
    }
    let mut seen = std::collections::HashSet::new();
    for i in 0..40 {
        seen.insert(answered_by(h.chat(body("m", &format!("conversation {i}"))).await).await);
    }
    assert_eq!(seen.len(), 2, "distinct conversations use both upstreams");
}

#[tokio::test]
async fn a_dead_upstream_is_ejected_at_once_and_requests_retry_on_the_other() {
    let (live, mock) = Mock::new("live", &["m"]).spawn().await;
    // A port nothing listens on.
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let h = balancer(
        &[live],
        Options {
            forced: vec![(dead, "m")],
            ..Options::default()
        },
    )
    .await;
    h.until("the live upstream healthy", |s| {
        s.upstreams[0].healthy(Instant::now(), s.health_interval)
    })
    .await;

    for i in 0..20 {
        assert_eq!(
            answered_by(h.chat(body("m", &format!("c{i}"))).await).await,
            "live"
        );
    }
    let dead_up = &h.state.upstreams[1];
    assert!(
        dead_up.requests.get(502) >= 1,
        "some request tried the dead upstream first"
    );
    assert!(h.state.metrics.retries.load(Ordering::Relaxed) >= 1);
    assert!(
        !dead_up.healthy(Instant::now(), h.state.health_interval),
        "ejected"
    );
    assert_eq!(mock.hits.load(Ordering::Relaxed), 20);
}

#[tokio::test]
async fn a_503_before_any_body_is_retried_elsewhere() {
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    let (ub, b) = Mock::new("b", &["m"]).spawn().await;
    b.chat_status.store(503, Ordering::Relaxed);
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    for i in 0..20 {
        assert_eq!(
            answered_by(h.chat(body("m", &format!("c{i}"))).await).await,
            "a"
        );
    }
    assert!(b.hits.load(Ordering::Relaxed) >= 1, "b was tried");
    assert_eq!(a.hits.load(Ordering::Relaxed), 20);
    assert!(h.state.metrics.retries.load(Ordering::Relaxed) >= 1);
}

#[tokio::test]
async fn when_every_upstream_answers_503_the_last_answer_passes_through() {
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    a.chat_status.store(503, Ordering::Relaxed);
    let h = balancer(&[ua], Options::default()).await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    let r = h.chat(body("m", "x")).await;
    assert_eq!(r.status(), 503);
    let v: Value = r.json().await.unwrap();
    assert_eq!(
        v["error"]["upstream"], "a",
        "the upstream's own body, not the balancer's"
    );
}

#[tokio::test]
async fn a_4xx_is_passed_through_without_retry_or_ejection() {
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    let (ub, b) = Mock::new("b", &["m"]).spawn().await;
    a.chat_status.store(400, Ordering::Relaxed);
    b.chat_status.store(400, Ordering::Relaxed);
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    assert_eq!(h.chat(body("m", "x")).await.status(), 400);
    assert_eq!(h.state.metrics.retries.load(Ordering::Relaxed), 0);
    assert_eq!(
        a.hits.load(Ordering::Relaxed) + b.hits.load(Ordering::Relaxed),
        1
    );
    assert_eq!(h.state.healthy_count(), 2);
}

#[tokio::test]
async fn health_follows_the_upstreams_and_models_are_the_deduplicated_union() {
    let (ua, a) = Mock::new("a", &["m1", "shared"]).spawn().await;
    let (ub, b) = Mock::new("b", &["shared"]).spawn().await;
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    let health: Value = h.get("/health").await.json().await.unwrap();
    assert_eq!(
        (health["healthy"].as_u64(), health["total"].as_u64()),
        (Some(2), Some(2))
    );

    let models: Value = h.get("/v1/models").await.json().await.unwrap();
    let data = models["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    let shared = data.iter().find(|m| m["id"] == "shared").unwrap();
    assert_eq!(shared["upstreams"].as_array().unwrap().len(), 2);
    assert_eq!(shared["max_model_len"], 4096);

    a.healthy.store(false, Ordering::Relaxed);
    h.until("one healthy", |s| s.healthy_count() == 1).await;
    assert_eq!(h.get("/health").await.status(), 200);
    b.healthy.store(false, Ordering::Relaxed);
    h.until("none healthy", |s| s.healthy_count() == 0).await;
    let down = h.get("/health").await;
    assert_eq!(down.status(), 503);
    let v: Value = down.json().await.unwrap();
    assert_eq!(v["upstreams"].as_array().unwrap().len(), 2);
    assert_eq!(h.chat(body("shared", "x")).await.status(), 503);
    // An upstream that comes back is routed to again.
    a.healthy.store(true, Ordering::Relaxed);
    h.until("recovered", |s| s.healthy_count() == 1).await;
    assert_eq!(answered_by(h.chat(body("shared", "x")).await).await, "a");
}

#[tokio::test]
async fn model_errors_are_openai_errors() {
    let (ua, _) = Mock::new("a", &["m1"]).spawn().await;
    let (ub, _) = Mock::new("b", &["m2"]).spawn().await;
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    let unknown = h.chat(body("zzz", "x")).await;
    assert_eq!(unknown.status(), 404);
    assert_eq!(
        unknown.json::<Value>().await.unwrap()["error"]["code"],
        "model_not_found"
    );
    let missing = h
        .chat(json!({"messages": [{"role": "user", "content": "x"}]}))
        .await;
    assert_eq!(missing.status(), 400);
    let v: Value = missing.json().await.unwrap();
    assert_eq!(v["error"]["param"], "model");
    let bad = h
        .client
        .post(format!("{}/v1/chat/completions", h.base))
        .body("{nope")
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
}

async fn error_of(r: reqwest::Response) -> (u16, Value) {
    let status = r.status().as_u16();
    (status, r.json::<Value>().await.unwrap()["error"].clone())
}

#[tokio::test]
async fn a_chat_before_the_first_poll_is_a_503_like_health() {
    // Accepts connections and never answers: the first poll waits for its
    // one-second timeout.
    let hole = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let h = balancer(
        &[format!("http://{}", hole.local_addr().unwrap())],
        Options::default(),
    )
    .await;
    let (status, error) = error_of(h.chat(body("m", "x")).await).await;
    assert!(!h.state.warmed_up(), "answered before the first poll ended");
    assert_eq!(status, 503);
    assert_eq!(error["code"], "no_healthy_upstream");
    assert_eq!(error["message"], "no healthy upstream");
    assert_eq!(h.get("/health").await.status(), 503);
}

#[tokio::test]
async fn an_unknown_model_is_a_404_only_while_an_upstream_is_healthy() {
    // A server still loading: its first poll fails.
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    a.healthy.store(false, Ordering::Relaxed);
    let h = balancer(&[ua], Options::default()).await;
    h.until("the first poll failed", |s| {
        s.upstreams[0].error().is_some()
    })
    .await;
    for model in ["m", "zzz"] {
        let (status, error) = error_of(h.chat(body(model, "x")).await).await;
        assert_eq!(
            (status, &error["code"]),
            (503, &json!("no_healthy_upstream"))
        );
    }

    // Loaded: the model is routed, another one is not found.
    a.healthy.store(true, Ordering::Relaxed);
    h.until("healthy", |s| s.healthy_count() == 1).await;
    assert_eq!(answered_by(h.chat(body("m", "x")).await).await, "a");
    let (status, error) = error_of(h.chat(body("zzz", "x")).await).await;
    assert_eq!((status, &error["code"]), (404, &json!("model_not_found")));

    // Every upstream down: the balancer cannot tell, so 503 again.
    a.healthy.store(false, Ordering::Relaxed);
    h.until("none healthy", |s| s.healthy_count() == 0).await;
    for model in ["m", "zzz"] {
        let (status, error) = error_of(h.chat(body(model, "x")).await).await;
        assert_eq!(
            (status, &error["code"]),
            (503, &json!("no_healthy_upstream"))
        );
        assert_eq!(error["message"], "no healthy upstream");
    }
    assert_eq!(h.get("/health").await.status(), 503);
}

#[tokio::test]
async fn a_model_unknown_to_the_healthy_upstreams_is_a_503_while_another_never_answered() {
    // `b` is still loading: every poll fails, so its models are not known.
    let (ua, _) = Mock::new("a", &["m1"]).spawn().await;
    let (ub, b) = Mock::new("b", &["m2"]).spawn().await;
    b.healthy.store(false, Ordering::Relaxed);
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("a healthy and b failing", |s| {
        s.healthy_count() == 1 && s.upstreams[1].error().is_some()
    })
    .await;
    assert_eq!(answered_by(h.chat(body("m1", "x")).await).await, "a");
    let (status, error) = error_of(h.chat(body("m2", "x")).await).await;
    assert_eq!(
        (status, &error["code"]),
        (503, &json!("no_healthy_upstream"))
    );
    assert_eq!(
        error["message"],
        "no healthy upstream serves the model `m2`"
    );
}

#[tokio::test]
async fn every_upstream_ejected_after_a_connect_error_is_a_503() {
    let dead = || {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let h = balancer(
        &[],
        Options {
            forced: vec![(dead(), "m"), (dead(), "m")],
            ..Options::default()
        },
    )
    .await;
    // Both are tried and ejected.
    let status = h.chat(body("m", "x")).await.status();
    assert!(status.is_server_error(), "{status}");
    assert_eq!(h.state.healthy_count(), 0);
    for model in ["m", "zzz"] {
        let (status, error) = error_of(h.chat(body(model, "x")).await).await;
        assert_eq!(
            (status, &error["code"]),
            (503, &json!("no_healthy_upstream"))
        );
        assert_eq!(error["message"], "no healthy upstream");
    }
}

#[tokio::test]
async fn a_missing_model_works_when_every_upstream_serves_the_same_single_one() {
    let (ua, _) = Mock::new("a", &["only"]).spawn().await;
    let h = balancer(&[ua], Options::default()).await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    let r = h
        .chat(json!({"messages": [{"role": "user", "content": "x"}]}))
        .await;
    assert_eq!(answered_by(r).await, "a");
}

#[tokio::test]
async fn a_streamed_response_is_forwarded_as_it_arrives() {
    let (ua, _) = Mock::new("a", &["m"]).spawn().await;
    let h = balancer(&[ua], Options::default()).await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    let started = Instant::now();
    let mut r = h
        .chat(json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "x"}]}))
        .await;
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["content-type"], "text/event-stream");
    let first = r.chunk().await.unwrap().unwrap();
    let first_at = started.elapsed();
    assert!(String::from_utf8_lossy(&first).contains("first"));
    assert!(
        first_at < Duration::from_millis(300),
        "the first event waited for the end: {first_at:?}"
    );
    let mut rest = String::new();
    while let Some(c) = r.chunk().await.unwrap() {
        rest.push_str(&String::from_utf8_lossy(&c));
    }
    assert!(rest.contains("second"));
    assert!(started.elapsed() >= Duration::from_millis(400));
    // The request is finished and counted.
    h.until("the request recorded", |s| {
        s.upstreams[0].requests.get(200) == 1
    })
    .await;
    assert_eq!(h.state.upstreams[0].in_flight.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_client_that_disconnects_drops_the_upstream_request() {
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    let h = balancer(&[ua], Options::default()).await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    let mut r = h
        .chat(json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "forever"}]}))
        .await;
    r.chunk().await.unwrap().unwrap();
    assert_eq!(h.state.upstreams[0].in_flight.load(Ordering::Relaxed), 1);
    drop(r);
    h.until("the upstream stream dropped", |_| {
        a.stream_dropped.load(Ordering::Relaxed)
    })
    .await;
    h.until("the request recorded as cancelled", |s| {
        s.upstreams[0].requests.get(499) == 1
    })
    .await;
    assert_eq!(h.state.upstreams[0].in_flight.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn the_upstream_key_is_sent_and_the_client_key_is_required() {
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    let h = balancer(
        &[ua],
        Options {
            api_key: Some("client-key"),
            upstream_key: Some("upstream-key"),
            ..Options::default()
        },
    )
    .await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    assert_eq!(h.get("/health").await.status(), 200, "health needs no key");
    assert_eq!(h.get("/v1/models").await.status(), 401);
    let r = h
        .client
        .post(format!("{}/v1/chat/completions", h.base))
        .bearer_auth("client-key")
        .json(&body("m", "x"))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(
        a.auth_seen.lock().unwrap().as_deref(),
        Some("Bearer upstream-key")
    );
}

#[tokio::test]
async fn round_robin_and_least_loaded_policies_route_without_affinity() {
    let (ua, a) = Mock::new("a", &["m"]).spawn().await;
    let (ub, b) = Mock::new("b", &["m"]).spawn().await;
    let h = balancer(
        &[ua, ub],
        Options {
            policy: Policy::RoundRobin,
            ..Options::default()
        },
    )
    .await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    for _ in 0..10 {
        h.chat(body("m", "the very same prompt")).await;
    }
    assert_eq!(
        (
            a.hits.load(Ordering::Relaxed),
            b.hits.load(Ordering::Relaxed)
        ),
        (5, 5)
    );
}

#[tokio::test]
async fn the_stats_snapshot_is_a_balancer_view_with_nested_upstream_snapshots() {
    let nested = StatsSnapshot {
        models: vec![ModelStats {
            name: "m".into(),
            state: crate::server::stats::ModelState::Ready,
            max_sequences: 4,
            running: 1,
            ..ModelStats::default()
        }],
        ..StatsSnapshot::default()
    };
    let mut with_stats = Mock::new("a", &["m"]);
    with_stats.stats = Some(serde_json::to_value(&nested).unwrap());
    let (ua, _) = with_stats.spawn().await;
    let (ub, _) = Mock::new("b", &["m"]).spawn().await;
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let h = balancer(&[ua, ub, dead], Options::default()).await;
    h.until("two healthy and a snapshot", |s| {
        s.healthy_count() == 2 && s.upstreams[0].snapshot(Duration::from_secs(5)).is_some()
    })
    .await;
    h.until("the dead one failed a poll", |s| {
        s.upstreams[2].error().is_some()
    })
    .await;
    for i in 0..6 {
        h.chat(body("m", &format!("c{i}"))).await;
    }
    let stats: StatsSnapshot = h.get("/cuca/v1/stats").await.json().await.unwrap();
    assert_eq!(stats.node.role, crate::server::stats::NodeRole::Balancer);
    assert_eq!(stats.upstreams.len(), 3);
    assert!(stats.upstreams[0].healthy && !stats.upstreams[2].healthy);
    assert!(
        stats.upstreams[0].snapshot.is_some(),
        "an upstream with the stats API is nested"
    );
    assert!(
        stats.upstreams[1].snapshot.is_none(),
        "one without it (404) is not an error"
    );
    assert_eq!(stats.upstreams[1].error, None);
    assert_eq!(
        stats.upstreams.iter().map(|u| u.routed_total).sum::<u64>(),
        6
    );
    assert_eq!(stats.models.len(), 1);
    assert_eq!(
        stats.models[0].running, 1,
        "the union sums the upstream snapshots"
    );
    assert_eq!(stats.requests.total, 6);
    assert!(stats.latency.e2e.count >= 6);
    let down = stats
        .diagnosis
        .iter()
        .find(|d| d.cause == crate::server::stats::Cause::UpstreamDown)
        .expect("the dead upstream is diagnosed");
    assert_eq!(down.upstream.as_deref(), Some(&*stats.upstreams[2].id));

    let metrics = h.get("/metrics").await.text().await.unwrap();
    assert!(
        metrics.contains("cuca_balancer_routed_total{upstream="),
        "{metrics}"
    );
    assert!(metrics.contains("cuca_balancer_decisions_total{decision=\"affinity\"}"));
    assert!(metrics.contains("cuca_balancer_request_ttft_seconds_count{upstream="));
}

#[tokio::test]
async fn least_loaded_prefers_the_faster_upstream() {
    let with_itl = |name: &'static str, mean: f64| {
        let snapshot = StatsSnapshot {
            models: vec![ModelStats {
                name: "m".into(),
                state: crate::server::stats::ModelState::Ready,
                max_sequences: 4,
                latency: LatencyStats {
                    itl: Quantiles {
                        mean,
                        count: 5,
                        ..Quantiles::default()
                    },
                    ..LatencyStats::default()
                },
                ..ModelStats::default()
            }],
            ..StatsSnapshot::default()
        };
        let mut mock = Mock::new(name, &["m"]);
        mock.stats = Some(serde_json::to_value(&snapshot).unwrap());
        mock
    };
    let (ua, a) = with_itl("a", 0.1).spawn().await;
    let (ub, b) = with_itl("b", 0.01).spawn().await;
    let h = balancer(
        &[ua, ub],
        Options {
            policy: Policy::LeastLoaded,
            ..Options::default()
        },
    )
    .await;
    h.until("both speeds known", |s| {
        s.healthy_count() == 2 && s.upstreams.iter().all(|u| u.speed("m").is_some())
    })
    .await;
    for _ in 0..10 {
        h.chat(body("m", "the very same prompt")).await;
    }
    assert_eq!(
        (
            a.hits.load(Ordering::Relaxed),
            b.hits.load(Ordering::Relaxed)
        ),
        (0, 10)
    );
}

#[tokio::test]
async fn a_down_upstream_keeps_its_stale_snapshot_but_not_its_diagnoses() {
    use crate::server::stats::{Cause, Diagnosis, Severity};
    let nested = StatsSnapshot {
        diagnosis: vec![Diagnosis {
            severity: Severity::Warn,
            cause: Cause::CpuSaturated,
            message: "cpu busy".into(),
            ..Diagnosis::default()
        }],
        ..StatsSnapshot::default()
    };
    let mut mock = Mock::new("a", &["m"]);
    mock.stats = Some(serde_json::to_value(&nested).unwrap());
    let (ua, a) = mock.spawn().await;
    let (ub, _) = Mock::new("b", &["m"]).spawn().await;
    let h = balancer(&[ua, ub], Options::default()).await;
    h.until("both healthy with a snapshot", |s| {
        s.healthy_count() == 2 && s.upstreams[0].snapshot(Duration::from_secs(5)).is_some()
    })
    .await;
    let live: StatsSnapshot = h.get("/cuca/v1/stats").await.json().await.unwrap();
    assert!(
        live.diagnosis
            .iter()
            .any(|d| d.cause == Cause::CpuSaturated && d.upstream.is_some())
    );

    a.healthy.store(false, Ordering::Relaxed);
    h.until("a is down", |s| s.healthy_count() == 1).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    let down: StatsSnapshot = h.get("/cuca/v1/stats").await.json().await.unwrap();
    let u = &down.upstreams[0];
    assert!(
        !u.healthy && u.snapshot.is_some(),
        "the snapshot stays for context"
    );
    assert!(
        u.snapshot_age_s.is_some_and(|age| age > 0.2),
        "{:?}",
        u.snapshot_age_s
    );
    assert_eq!(u.error.as_deref(), Some("HTTP 503"));
    assert!(
        down.diagnosis
            .iter()
            .any(|d| d.cause == Cause::UpstreamDown)
    );
    assert!(
        !down
            .diagnosis
            .iter()
            .any(|d| d.cause == Cause::CpuSaturated),
        "a down upstream's old diagnoses are not reported: {:?}",
        down.diagnosis
    );
}

#[tokio::test]
async fn a_refused_connection_is_reported_as_its_cause_without_the_url() {
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let h = balancer(&[dead], Options::default()).await;
    h.until("a failed poll", |s| s.upstreams[0].error().is_some())
        .await;
    // Windows may take longer than the poll timeout to refuse.
    let error = h.state.upstreams[0].error().unwrap();
    assert!(
        ["connection refused", "timed out"].contains(&error.as_str()),
        "{error}"
    );
    let stats: StatsSnapshot = h.get("/cuca/v1/stats").await.json().await.unwrap();
    assert!(
        !stats.upstreams[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("http")
    );
    assert!(stats.upstreams[0].snapshot_age_s.is_none());
}

#[tokio::test]
async fn the_balancer_measures_inter_event_latency_of_a_streamed_reply() {
    let (ua, _) = Mock::new("a", &["m"]).spawn().await;
    let h = balancer(&[ua], Options::default()).await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    // The mock sends `first` (standing for the role prelude), waits 400 ms,
    // sends `second`, waits 400 ms, sends `third`: one interval counts.
    let r = h
        .chat(json!({"model": "m", "stream": true, "three": true, "messages": [{"role": "user", "content": "x"}]}))
        .await;
    let _ = r.text().await.unwrap();
    h.until("recorded", |s| s.upstreams[0].requests.get(200) == 1)
        .await;
    let summary = h.state.upstreams[0].latency.summary(None, Instant::now());
    let itl = summary.latency.itl;
    assert_eq!(itl.count, 1);
    assert!(
        (0.3..0.6).contains(&itl.p50),
        "two events 400 ms apart: {}",
        itl.p50
    );
    // A plain JSON reply has no events.
    h.chat(body("m", "y")).await;
    h.until("second recorded", |s| s.upstreams[0].requests.get(200) == 2)
        .await;
    assert_eq!(
        h.state.upstreams[0]
            .latency
            .summary(None, Instant::now())
            .latency
            .itl
            .count,
        1
    );
}

fn split(prefill: &str, decode: &str) -> Options {
    Options {
        disaggregate: Some((vec![prefill.to_string()], vec![decode.to_string()])),
        ..Options::default()
    }
}

fn prefill_counter(h: &Harness, which: fn(&BalancerState) -> &std::sync::atomic::AtomicU64) -> u64 {
    which(&h.state).load(Ordering::Relaxed)
}

#[tokio::test]
async fn a_decode_upstream_is_told_its_prefill_node_and_the_prefill_node_gets_no_chat() {
    let (up, p) = Mock::new("p", &["m"]).spawn().await;
    let (ud, d) = Mock::new("d", &["m"]).spawn().await;
    let h = balancer(&[up.clone(), ud.clone()], split(&up, &ud)).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;

    for i in 0..5 {
        assert_eq!(
            answered_by(h.chat(body("m", &format!("c{i}"))).await).await,
            "d"
        );
        assert_eq!(d.prefill_seen.lock().unwrap().as_deref(), Some(up.as_str()));
    }
    assert_eq!(p.hits.load(Ordering::Relaxed), 0);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_assigned), 5);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_unassigned), 0);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_whole), 0);
    let metrics = h.get("/metrics").await.text().await.unwrap();
    assert!(metrics.contains("# TYPE cuca_balancer_prefill_assigned_total counter"));
    assert!(
        metrics.contains("cuca_balancer_prefill_assigned_total 5"),
        "{metrics}"
    );
    assert!(metrics.contains("cuca_balancer_prefill_unassigned_total 0"));
    assert!(metrics.contains("cuca_balancer_prefill_whole_total 0"));
}

#[tokio::test]
async fn a_client_cannot_name_the_prefill_peer() {
    let (up, _) = Mock::new("p", &["m"]).spawn().await;
    let (ud, d) = Mock::new("d", &["m"]).spawn().await;
    let (uw, w) = Mock::new("w", &["m"]).spawn().await;
    let post = |h: &Harness| {
        h.client
            .post(format!("{}/v1/chat/completions", h.base))
            .header("x-cuca-prefill", "http://evil.example:1")
            .json(&body("m", "hello"))
            .send()
    };

    // Without disaggregation no upstream sees the header.
    let h = balancer(std::slice::from_ref(&uw), Options::default()).await;
    h.until("healthy", |s| s.healthy_count() == 1).await;
    assert_eq!(post(&h).await.unwrap().status(), 200);
    assert_eq!(*w.prefill_seen.lock().unwrap(), None);

    // With it, a decode node sees the balancer's choice, not the client's.
    let h = balancer(&[up.clone(), ud.clone()], split(&up, &ud)).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    assert_eq!(post(&h).await.unwrap().status(), 200);
    assert_eq!(d.prefill_seen.lock().unwrap().as_deref(), Some(up.as_str()));
}

#[tokio::test]
async fn prefill_nodes_serve_whole_requests_when_no_other_upstream_has_the_model() {
    let (up, p) = Mock::new("p", &["m"]).spawn().await;
    let (ud, d) = Mock::new("d", &["m"]).spawn().await;
    let h = balancer(&[up.clone(), ud.clone()], split(&up, &ud)).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    d.healthy.store(false, Ordering::Relaxed);
    h.until("the decode node ejected", |s| s.healthy_count() == 1)
        .await;

    assert_eq!(answered_by(h.chat(body("m", "alone")).await).await, "p");
    assert_eq!(*p.prefill_seen.lock().unwrap(), None);
    assert_eq!(d.hits.load(Ordering::Relaxed), 0);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_whole), 1);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_assigned), 0);
}

#[tokio::test]
async fn a_decode_node_prefills_itself_when_no_prefill_node_is_healthy() {
    let (up, p) = Mock::new("p", &["m"]).spawn().await;
    let (ud, d) = Mock::new("d", &["m"]).spawn().await;
    let h = balancer(&[up.clone(), ud.clone()], split(&up, &ud)).await;
    h.until("both healthy", |s| s.healthy_count() == 2).await;
    p.healthy.store(false, Ordering::Relaxed);
    h.until("the prefill node ejected", |s| s.healthy_count() == 1)
        .await;

    assert_eq!(answered_by(h.chat(body("m", "alone")).await).await, "d");
    assert_eq!(*d.prefill_seen.lock().unwrap(), None);
    assert_eq!(p.hits.load(Ordering::Relaxed), 0);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_unassigned), 1);
    assert_eq!(prefill_counter(&h, |s| &s.metrics.prefill_assigned), 0);
}

#[tokio::test]
async fn a_retry_off_a_decode_node_sends_no_prefill_header() {
    let (up, _) = Mock::new("p", &["m"]).spawn().await;
    let (uw, w) = Mock::new("w", &["m"]).spawn().await;
    // A decode node nothing listens on.
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", l.local_addr().unwrap())
    };
    let h = balancer(
        &[up.clone(), uw.clone()],
        Options {
            forced: vec![(dead.clone(), "m")],
            ..split(&up, &dead)
        },
    )
    .await;
    h.until("every upstream healthy", |s| s.healthy_count() == 3)
        .await;

    for i in 0..20 {
        assert_eq!(
            answered_by(h.chat(body("m", &format!("c{i}"))).await).await,
            "w"
        );
        assert_eq!(*w.prefill_seen.lock().unwrap(), None);
    }
    assert!(h.state.metrics.retries.load(Ordering::Relaxed) >= 1);
    assert!(prefill_counter(&h, |s| &s.metrics.prefill_assigned) >= 1);
}
