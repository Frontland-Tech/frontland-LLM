//! Whole requests, on a model that recites. Its state is every token it has read, so a reply is right only if the
//! cache gave it back exactly the state that the prompt asks for.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use async_compression::tokio::write::{GzipEncoder, ZlibEncoder, ZstdEncoder};
use axum::Router;
use axum::body::Body;
use axum::http::Request;
use fl_chat::Style;
use fl_gguf::Gguf;
use fl_server::{Backend, Options, Sampling, router, work};
use fl_tokenizer::{Markers, Tokenizer};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;
use tower::ServiceExt;

/// For each last message, the assistant's turn. Anything else is answered with `ok`.
const TURNS: &[(&str, &str)] = &[
    ("pense", "<think>\nHum… \n</think>\n\nOlá, você! \n"),
    (
        "some",
        "<think></think>Vou somar.<tool_call>\n<function=soma>\n<parameter=a>\n2\n</parameter>\n<parameter=nome>\n3\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "force",
        "<think>Sim</think><tool_call>\n<function=soma>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>",
    ),
    (
        "duas",
        "<think></think><tool_call>\n<function=soma>\n</function>\n</tool_call><tool_call>\n<function=soma>\n</function>\n</tool_call>",
    ),
    (
        "obrigue",
        "<think>\nSim\n</think>\n\n<tool_call>\n<function=soma>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>",
    ),
    ("devaneie", "<think>\na b c d e f g h"),
    ("errada", "<think></think><tool_call>\n<function=apaga>\n</function>\n</tool_call>"),
    ("conte", "<think></think>um dois três quatro"),
    ("divague", "<think>a b c d e f g h"),
];

struct Reciter {
    tokenizer: Arc<Tokenizer>,
    read: Arc<AtomicUsize>,
    /// Lets the test hold the model before each read.
    gate: Arc<Mutex<()>>,
}

impl Backend for Reciter {
    type State = Vec<u32>;
    type Checkpoint = Vec<u32>;

    fn start(&self) -> Vec<u32> {
        Vec::new()
    }

    fn read(&self, state: &mut Vec<u32>, tokens: &[u32]) -> Result<Vec<f32>, String> {
        drop(self.gate.blocking_lock());
        self.read.fetch_add(tokens.len(), Ordering::SeqCst);
        state.extend(tokens);
        let t = &self.tokenizer;
        let header = t.encode("<|im_start|>assistant\n", Markers::Parse);
        let end = t.encode("<|im_end|>", Markers::Parse)[0];
        let mut next = end;
        if let Some(at) = state.windows(header.len()).rposition(|w| w == header) {
            let (before, turn) = (t.decode(&state[..at]), &state[at + header.len()..]);
            let asked = before.rsplit("<|im_start|>").next().unwrap();
            if asked.contains("quebre") {
                return Err("broken".into());
            }
            let known = TURNS.iter().find(|(q, _)| asked.contains(q)).map(|(_, a)| t.encode(a, Markers::Parse));
            let after = |text: &str| t.encode(text, Markers::Parse);
            let answers = known.into_iter().chain([after("<think></think>ok"), after("<think>x</think>ok")]);
            next = answers.filter_map(|a| a.strip_prefix(turn)?.first().copied()).next().unwrap_or(end);
        } else if t.decode(state) == "1 2" {
            next = t.encode(" ", Markers::Parse)[0];
        }
        let mut logits = vec![0.0; t.vocab_len()];
        logits[next as usize] = 1.0;
        Ok(logits)
    }

    fn checkpoint(&self, state: &Vec<u32>) -> Vec<u32> {
        state.clone()
    }

    fn rewind(&self, state: &mut Vec<u32>, to: &Vec<u32>) {
        assert!(state.starts_with(to));
        state.clone_from(to);
    }

    fn branch(&self, state: &Vec<u32>, at: &Vec<u32>) -> Vec<u32> {
        assert!(state.starts_with(at));
        at.clone()
    }

    fn state_bytes(state: &Vec<u32>) -> usize {
        state.len()
    }

    fn checkpoint_bytes(_: &Vec<u32>) -> usize {
        0
    }
}

struct Server {
    router: Router,
    read: Arc<AtomicUsize>,
    gate: Arc<Mutex<()>>,
}

fn server_with(style: Style, cache: usize, api_key: Option<&str>) -> Server {
    let g = Gguf::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../fl-tokenizer/tests/data/golden.gguf")).unwrap();
    let tokenizer = Arc::new(Tokenizer::read(|k| g.get(k)).unwrap());
    let options = Options {
        model: "tiny".into(),
        style,
        context: 1000,
        sampling: Sampling::default(),
        api_key: api_key.map(String::from),
    };
    let (router, jobs) = router(tokenizer.clone(), options);
    let (read, gate) = (Arc::new(AtomicUsize::new(0)), Arc::new(Mutex::new(())));
    let backend = Reciter { tokenizer: tokenizer.clone(), read: read.clone(), gate: gate.clone() };
    thread::spawn(move || work(&backend, &tokenizer, cache, jobs));
    Server { router, read, gate }
}

fn server() -> Server {
    server_with(Style::Qwen4, 1 << 20, None)
}

impl Server {
    async fn send(&self, request: Request<Body>) -> (u16, String) {
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status().as_u16();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }

    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let (status, text) = self.send(post(path, &body)).await;
        (status, serde_json::from_str(&text).unwrap())
    }

    /// The data of each event.
    async fn stream(&self, path: &str, mut body: Value) -> Vec<Value> {
        body["stream"] = true.into();
        let (status, text) = self.send(post(path, &body)).await;
        assert_eq!(status, 200, "{text}");
        text.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|d| serde_json::from_str(d).unwrap_or_else(|_| d.into()))
            .collect()
    }

    fn take_read(&self) -> usize {
        self.read.swap(0, Ordering::SeqCst)
    }
}

fn post(path: &str, body: &Value) -> Request<Body> {
    Request::post(path).header("content-type", "application/json").body(body.to_string().into()).unwrap()
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

fn openai_tools() -> Value {
    let properties = json!({"a": {"type": "integer"}, "nome": {"type": "string"}});
    json!([{"type": "function", "function": {"name": "soma", "parameters": {"type": "object", "properties": properties}}}])
}

fn anthropic_tools() -> Value {
    let f = &openai_tools()[0]["function"];
    json!([{"name": "soma", "description": "Soma.", "input_schema": f["parameters"]}])
}

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";

#[tokio::test]
async fn openai_whole_and_streamed() {
    let s = server();
    let (status, r) = s.post(CHAT, json!({"messages": user("pense")})).await;
    assert_eq!(status, 200);
    let choice = &r["choices"][0];
    assert_eq!(choice["message"]["reasoning_content"], "Hum…");
    assert_eq!(choice["message"]["content"], "Olá, você!");
    assert_eq!(choice["finish_reason"], "stop");
    assert_eq!(r["object"], "chat.completion");
    let prompt = r["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(prompt > 5 && r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

    let events = s.stream(CHAT, json!({"messages": user("pense"), "stream_options": {"include_usage": true}})).await;
    let joined = |key: &str| events.iter().filter_map(|e| e["choices"][0]["delta"][key].as_str()).collect::<String>();
    assert_eq!((joined("reasoning_content").as_str(), joined("content").as_str()), ("Hum…", "Olá, você!"));
    assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
    let n = events.len();
    assert_eq!(events[n - 1], "[DONE]");
    assert_eq!(events[n - 2]["usage"]["prompt_tokens_details"]["cached_tokens"], prompt - 1);
    assert_eq!(events[n - 3]["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn openai_calls() {
    let s = server();
    let ask = |text: &str| json!({"messages": user(text), "tools": openai_tools(), "reasoning_effort": "none"});
    let (_, r) = s.post(CHAT, ask("some")).await;
    let choice = &r["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], "Vou somar.");
    let call = &choice["message"]["tool_calls"][0];
    // The same text is a number for one parameter and a string for the other.
    assert_eq!(call["function"], json!({"name": "soma", "arguments": r#"{"a":2,"nome":"3"}"#}));
    assert!(call["id"].as_str().unwrap().starts_with("call_"));

    let events = s.stream(CHAT, ask("duas")).await;
    let calls: Vec<&Value> =
        events.iter().flat_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array()).flatten().collect();
    assert_eq!(calls.iter().map(|c| &c["index"]).collect::<Vec<_>>(), [0, 1]);
    assert_ne!(calls[0]["id"], calls[1]["id"]);

    let mut one = ask("duas");
    one["parallel_tool_calls"] = false.into();
    assert_eq!(s.post(CHAT, one).await.1["choices"][0]["message"]["tool_calls"].as_array().unwrap().len(), 1);

    // A tool that was not offered is not called.
    let (_, r) = s.post(CHAT, ask("errada")).await;
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    assert!(r["choices"][0]["message"]["content"].as_str().unwrap().contains("<function=apaga>"));

    let forced = json!({"messages": user("force"), "tools": openai_tools(),
                        "tool_choice": {"type": "function", "function": {"name": "soma"}}});
    let (_, r) = s.post(CHAT, forced).await;
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], "Sim");
    assert_eq!(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], r#"{"a":7}"#);
}

/// What the server writes for the model must be cut into tokens as the model cuts it, or the reciter loses its place.
#[tokio::test]
async fn flash_next_forced_turns() {
    let s = server_with(Style::FlashNext, 1 << 20, None);
    let forced = json!({"messages": user("obrigue"), "tools": openai_tools(), "tool_choice": "required"});
    let (_, r) = s.post(CHAT, forced).await;
    assert_eq!(r["choices"][0]["message"]["reasoning_content"], "Sim");
    assert_eq!(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], r#"{"a":7}"#);

    let budget = json!({"messages": user("devaneie"), "max_tokens": 50,
                        "thinking": {"type": "enabled", "budget_tokens": 3}});
    let (_, r) = s.post(MESSAGES, budget).await;
    assert_eq!(r["content"][0]["thinking"], "a b", "{r}");
    assert_eq!(r["stop_reason"], "end_turn");
}

#[tokio::test]
async fn openai_limits() {
    let s = server();
    let ask = |more: Value| {
        let mut body = json!({"messages": user("conte"), "enable_thinking": false});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body
    };
    let (_, r) = s.post(CHAT, ask(json!({"stop": ["trinta", "rês"]}))).await;
    assert_eq!(r["choices"][0]["message"]["content"], "um dois t");
    assert_eq!(r["choices"][0]["finish_reason"], "stop");
    let (_, r) = s.post(CHAT, ask(json!({"max_tokens": 2}))).await;
    assert_eq!((&r["choices"][0]["finish_reason"], &r["usage"]["completion_tokens"]), (&json!("length"), &json!(2)));
    let (_, r) = s.post("/v1/completions", json!({"prompt": "1 2"})).await;
    assert_eq!(r["choices"][0]["text"], " ");

    for (wrong, words) in [
        (json!({"n": 2}), "n must be 1"),
        (json!({"temperature": "hot"}), "temperature"),
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"tool_choice": "required"}), "no tools"),
        (json!({"messages": []}), "messages"),
        (json!({"messages": user(&"palavra ".repeat(1000))}), "prompt is too long"),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
            "image_url",
        ),
    ] {
        let (status, r) = s.post(CHAT, ask(wrong)).await;
        assert!(status == 400 && r["error"]["message"].as_str().unwrap().contains(words), "{r}");
    }
    let (status, r) = s.post(CHAT, json!({"messages": user("quebre")})).await;
    assert_eq!((status, &r["error"]["message"]), (500, &json!("broken")));
    assert_eq!(s.post(CHAT, ask(json!({}))).await.0, 200, "it goes on after a failure");
}

#[tokio::test]
async fn anthropic_whole_and_streamed() {
    let s = server();
    let think = json!({"messages": user("pense"), "max_tokens": 50, "thinking": {"type": "adaptive"}});
    let (_, r) = s.post(MESSAGES, think.clone()).await;
    assert_eq!(r["content"][0]["thinking"], "Hum…");
    assert_eq!(r["content"][1], json!({"type": "text", "text": "Olá, você!"}));
    assert_eq!((&r["stop_reason"], &r["role"]), (&json!("end_turn"), &json!("assistant")));

    let events = s.stream(MESSAGES, think).await;
    let mut kinds: Vec<&str> = events.iter().map(|e| e["type"].as_str().unwrap()).collect();
    kinds.dedup();
    let block = ["content_block_start", "content_block_delta", "content_block_stop"];
    assert_eq!(kinds, [&["message_start"][..], &block, &block, &["message_delta", "message_stop"]].concat());
    let usage = &events[0]["message"]["usage"];
    assert_eq!(usage["input_tokens"], 1);
    assert!(usage["cache_read_input_tokens"].as_u64().unwrap() > 5);
    assert!(events.iter().any(|e| e["delta"]["signature"].is_string()));

    let ask = json!({"messages": user("some"), "max_tokens": 200, "tools": anthropic_tools()});
    let events = s.stream(MESSAGES, ask).await;
    let start = events.iter().find(|e| e["content_block"]["type"] == "tool_use").unwrap();
    assert_eq!((&start["index"], &start["content_block"]["input"]), (&json!(1), &json!({})));
    let input = events.iter().find_map(|e| e["delta"]["partial_json"].as_str()).unwrap();
    assert_eq!(input, r#"{"a":2,"nome":"3"}"#);
    assert_eq!(events[events.len() - 2]["delta"]["stop_reason"], "tool_use");

    let budget = json!({"messages": user("divague"), "thinking": {"type": "enabled", "budget_tokens": 3}});
    let (_, r) = s.post(MESSAGES, budget).await;
    assert!(r["content"][0]["thinking"].as_str().unwrap().len() < 8 && r["stop_reason"] == "end_turn", "{r}");

    let (_, r) = s.post(MESSAGES, json!({"messages": user("conte"), "stop_sequences": [" três"]})).await;
    assert_eq!((&r["stop_reason"], &r["stop_sequence"]), (&json!("stop_sequence"), &json!(" três")));
    assert_eq!(r["content"][0]["text"], "um dois");

    let begun = json!([{"role": "user", "content": "conte"}, {"role": "assistant", "content": "um dois"}]);
    let (_, r) = s.post(MESSAGES, json!({"messages": begun})).await;
    assert_eq!(r["content"][0]["text"], "três quatro");

    let (status, r) = s.post(MESSAGES, json!({"messages": user(&"palavra ".repeat(1000))})).await;
    assert!(status == 400 && r["error"]["message"].as_str().unwrap().starts_with("prompt is too long: "));
    assert_eq!((&r["type"], &r["error"]["type"]), (&json!("error"), &json!("invalid_request_error")));
    assert_eq!(
        s.stream(MESSAGES, json!({"messages": user("quebre")})).await.last().unwrap()["error"]["message"],
        "broken"
    );
}

#[tokio::test]
async fn a_conversation_reads_only_what_is_new() {
    let s = server();
    let system = "Você é um assistente. ".repeat(8);
    let header = |n: u32| format!("x-anthropic-billing-header: cc_version=2.1; cch={n};");
    let ask = |n: u32, messages: Value| {
        let system = json!([{"type": "text", "text": header(n)}, {"type": "text", "text": system}]);
        json!({"system": system, "messages": messages, "tools": anthropic_tools()})
    };
    let mut messages = user("some");
    let (_, r) = s.post(MESSAGES, ask(1, messages.clone())).await;
    let count = |r: &Value| {
        (r["usage"]["cache_read_input_tokens"].as_u64().unwrap(), r["usage"]["input_tokens"].as_u64().unwrap())
    };
    let first = count(&r);
    assert_eq!(first.0, 0);
    let (_, counted) = s.post("/v1/messages/count_tokens", ask(9, messages.clone())).await;
    assert_eq!(counted["input_tokens"], first.1);

    // The result of the call: the reply itself is not read again either.
    let id = &r["content"][1]["id"];
    let result = json!([{"type": "tool_result", "tool_use_id": id, "content": [{"type": "text", "text": "5"}]}]);
    messages
        .as_array_mut()
        .unwrap()
        .extend([json!({"role": "assistant", "content": r["content"]}), json!({"role": "user", "content": result})]);
    let written = r["usage"]["output_tokens"].as_u64().unwrap();
    s.take_read();
    let (_, r) = s.post(MESSAGES, ask(2, messages)).await;
    assert_eq!(r["content"][0]["text"], "ok");
    let second = count(&r);
    assert_eq!(second.0, first.1 + written);
    let written = r["usage"]["output_tokens"].as_u64().unwrap();
    assert_eq!(s.take_read() as u64, second.1 + written);

    // Another conversation with the same instructions shares them, and the first one is still whole after it.
    let (_, r) = s.post(MESSAGES, ask(3, user("conte"))).await;
    assert_eq!(r["content"][0]["text"], "um dois três quatro");
    assert!(count(&r).0 > 100 && count(&r).0 < first.1);
}

#[tokio::test]
async fn a_long_conversation_survives_a_short_one() {
    let s = server();
    let ask = |messages: &Value| json!({"messages": messages, "system": "Seja breve."});
    let mut long = user(&"palavra ".repeat(100));
    let (_, r) = s.post(MESSAGES, ask(&long)).await;
    let read = r["usage"]["input_tokens"].as_u64().unwrap();
    s.post(MESSAGES, ask(&user("conte"))).await;
    long.as_array_mut().unwrap().extend([
        json!({"role": "assistant", "content": r["content"]}),
        json!({"role": "user", "content": "e agora?"}),
    ]);
    let (_, r) = s.post(MESSAGES, ask(&long)).await;
    assert!(r["usage"]["cache_read_input_tokens"].as_u64().unwrap() >= read);

    // With no memory to spare only the last conversation stays, of which this one shares the instructions.
    let s = server_with(Style::Qwen4, 0, None);
    s.post(MESSAGES, ask(&user(&"palavra ".repeat(100)))).await;
    s.post(MESSAGES, ask(&user("conte"))).await;
    let (_, r) = s.post(MESSAGES, ask(&user(&"palavra ".repeat(100)))).await;
    assert!(r["usage"]["cache_read_input_tokens"].as_u64().unwrap() < 60);
}

#[tokio::test]
async fn stops_when_the_client_leaves() {
    let s = server();
    let held = s.gate.lock().await;
    let body = json!({"messages": user("conte"), "stream": true});
    let response = s.router.clone().oneshot(post(CHAT, &body)).await.unwrap();
    drop(response);
    drop(held);
    // The next request is answered, and at most one step was wasted on the first.
    let (_, r) = s.post(CHAT, json!({"messages": user("conte"), "reasoning_effort": "off"})).await;
    assert_eq!(r["choices"][0]["message"]["content"], "um dois três quatro");
    let usage = &r["usage"];
    let expected = usage["prompt_tokens"].as_u64().unwrap() + usage["completion_tokens"].as_u64().unwrap();
    assert!((s.take_read() as u64) < 2 * expected);
}

#[tokio::test]
async fn asks_for_the_key() {
    let s = server_with(Style::Qwen4, 1 << 20, Some("segredo"));
    let get = |name: &str, value: &str| Request::get("/v1/models").header(name, value).body(Body::empty()).unwrap();
    assert_eq!(s.send(get("x-api-key", "segredo")).await.0, 200);
    assert_eq!(s.send(get("authorization", "Bearer segredo")).await.0, 200);
    assert_eq!(s.send(get("authorization", "Bearer segred0")).await.0, 401);
    assert_eq!(s.send(get("authorization", "segredo")).await.0, 401);
    let (status, r) = s.post(MESSAGES, json!({"messages": user("conte")})).await;
    assert_eq!((status, &r["error"]["type"]), (401, &json!("authentication_error")));
    assert_eq!(s.send(Request::get("/health").body(Body::empty()).unwrap()).await.0, 200);
}

#[tokio::test]
async fn takes_only_json() {
    // A web page can send a form to this computer without asking, but not JSON.
    let request = Request::post(CHAT).header("content-type", "text/plain");
    let body = json!({"messages": user("conte")}).to_string();
    let (status, _) = server().send(request.body(body.into()).unwrap()).await;
    assert_eq!(status, 400);
}

#[tokio::test]
async fn takes_compressed_requests() {
    macro_rules! compress {
        ($encoder:ident, $text:expr) => {{
            let mut encoder = $encoder::new(Vec::new());
            encoder.write_all($text.as_bytes()).await.unwrap();
            encoder.shutdown().await.unwrap();
            encoder.into_inner()
        }};
    }
    let s = server();
    let send = async |path: &str, encoding: &str, body: Vec<u8>| {
        let request =
            Request::post(path).header("content-type", "application/json").header("content-encoding", encoding);
        s.send(request.body(body.into()).unwrap()).await
    };
    let body = json!({"messages": user("conte"), "max_tokens": 50}).to_string();
    for path in [CHAT, MESSAGES] {
        for (encoding, body) in [
            ("gzip", compress!(GzipEncoder, body)),
            ("deflate", compress!(ZlibEncoder, body)),
            ("zstd", compress!(ZstdEncoder, body)),
        ] {
            let (status, text) = send(path, encoding, body).await;
            assert!(status == 200 && text.contains("um dois três quatro"), "{encoding}: {text}");
        }
        let (status, text) = send(path, "gzip", body.clone().into()).await;
        assert!(status == 400 && text.contains("error"), "{text}");
    }
    assert_eq!(send(CHAT, "br", body.into()).await.0, 415);

    // A small request may not become a huge one.
    let huge = compress!(ZstdEncoder, " ".repeat((64 << 20) + 1));
    assert!(huge.len() < 1 << 20);
    let (status, text) = send(CHAT, "zstd", huge).await;
    assert!((400..500).contains(&status) && text.contains("limit"), "{status} {text}");
}
