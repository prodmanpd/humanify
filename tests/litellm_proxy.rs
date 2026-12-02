//! `humanify litellm` against a stand-in LiteLLM proxy on localhost: model
//! discovery and the ladder skipping JSON strategies the proxy reports as
//! unsupported.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

use assert_cmd::Command;
use serde_json::{json, Value};

struct Request {
    path: String,
    authorization: Option<String>,
    body: Value,
}

struct FakeProxy {
    base_url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl FakeProxy {
    /// Answers `/model/info` with `model_info` (or 403 when `None`), `/v1/models`
    /// with the same aliases, and chat completions with the name `total`, as a
    /// tool call when the request forces one.
    fn start(model_info: Option<Value>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&requests);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                let mut length = 0;
                let mut authorization = None;
                loop {
                    let mut header = String::new();
                    reader.read_line(&mut header).unwrap();
                    let header = header.trim_end();
                    if header.is_empty() {
                        break;
                    }
                    let (name, value) = header.split_once(':').unwrap();
                    match name.to_ascii_lowercase().as_str() {
                        "content-length" => length = value.trim().parse().unwrap(),
                        "authorization" => authorization = Some(value.trim().to_string()),
                        _ => {}
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);

                let (status, answer) = match path.as_str() {
                    "/model/info" => match &model_info {
                        Some(info) => (200, info.clone()),
                        None => (403, json!({ "error": { "message": "not allowed" } })),
                    },
                    "/v1/models" => (200, json!({ "data": [{ "id": "only-alias" }] })),
                    "/v1/chat/completions" if body.get("tools").is_some() => (
                        200,
                        json!({ "choices": [{ "message": { "role": "assistant", "content": null,
                            "tool_calls": [{ "id": "c", "type": "function", "function": {
                                "name": "humanify_response", "arguments": "{\"name\":\"total\"}" } }] } }] }),
                    ),
                    "/v1/chat/completions" => (
                        200,
                        json!({ "choices": [{ "message": { "role": "assistant", "content": "{\"name\":\"total\"}" } }] }),
                    ),
                    _ => (404, json!({ "error": { "message": "not found" } })),
                };
                log.lock().unwrap().push(Request {
                    path,
                    authorization,
                    body,
                });
                let text = answer.to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        Self { base_url, requests }
    }

    fn chat_bodies(&self) -> Vec<Value> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.path == "/v1/chat/completions")
            .map(|r| r.body.clone())
            .collect()
    }
}

fn humanify(proxy: &FakeProxy, extra: &[&str]) -> assert_cmd::assert::Assert {
    Command::cargo_bin("humanify")
        .unwrap()
        .env_remove("LITELLM_API_KEY")
        .args(["litellm", "-", "--base-url", &proxy.base_url, "--verbose"])
        .args(extra)
        .write_stdin("const x = 1;")
        .assert()
}

fn stderr(assert: &assert_cmd::assert::Assert) -> String {
    String::from_utf8_lossy(&assert.get_output().stderr).into_owned()
}

#[test]
fn uses_the_only_chat_model_and_skips_json_schema_it_does_not_support() {
    let proxy = FakeProxy::start(Some(json!({ "data": [
        { "model_name": "local-llama", "model_info": { "mode": "chat", "supports_response_schema": false, "supports_function_calling": true } },
        { "model_name": "emb-small", "model_info": { "mode": "embedding" } }
    ] })));

    let assert = humanify(&proxy, &["--api-key", "sk-proxy"]).success();
    let out = String::from_utf8_lossy(&assert.get_output().stdout).into_owned();
    assert_eq!(out.trim(), "const total = 1;");

    let err = stderr(&assert);
    assert!(
        err.contains("* model: local-llama (discovered)"),
        "stderr:\n{err}"
    );
    assert!(
        err.contains("* skipping openai-json-schema"),
        "stderr:\n{err}"
    );

    let chats = proxy.chat_bodies();
    assert!(!chats.is_empty());
    for body in &chats {
        assert_eq!(body["model"], "local-llama");
        assert!(body.get("response_format").is_none(), "body: {body}");
        assert!(body.get("tools").is_some(), "body: {body}");
    }
    let requests = proxy.requests.lock().unwrap();
    assert!(requests
        .iter()
        .all(|r| r.authorization.as_deref() == Some("Bearer sk-proxy")));
}

#[test]
fn several_models_without_model_flag_is_a_usage_error() {
    let proxy = FakeProxy::start(Some(json!({ "data": [
        { "model_name": "gpt-4.1-mini" },
        { "model_name": "claude-sonnet" }
    ] })));

    let assert = humanify(&proxy, &[]).code(64);
    let err = stderr(&assert);
    assert!(
        err.contains("pass --model; the LiteLLM proxy at"),
        "stderr:\n{err}"
    );
    assert!(
        err.contains("claude-sonnet, gpt-4.1-mini"),
        "stderr:\n{err}"
    );
    assert!(proxy.chat_bodies().is_empty());
}

#[test]
fn virtual_key_without_model_info_access_lists_models_instead() {
    let proxy = FakeProxy::start(None);

    let assert = humanify(&proxy, &[]).success();
    let err = stderr(&assert);
    assert!(
        err.contains("* model: only-alias (discovered)"),
        "stderr:\n{err}"
    );
    // Features are unknown, so the ladder starts from the top as usual.
    assert!(proxy.chat_bodies()[0].get("response_format").is_some());
}
