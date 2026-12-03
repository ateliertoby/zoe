//! Read-only `Web` tool: search (Brave / Tavily / Gemini grounding) and page fetch (Jina Reader).
//!
//! Runs in the main process so API keys never enter the Bash sandbox. Keys are resolved live
//! from the secrets vault with an env-var fallback and are never echoed in output or errors.

use crate::config::WebConfig;
use serde_json::{Value, json};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;
const AUTO_ORDER: [Provider; 3] = [Provider::Brave, Provider::Tavily, Provider::Gemini];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Brave,
    Tavily,
    Gemini,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Provider::Brave => "brave",
            Provider::Tavily => "tavily",
            Provider::Gemini => "gemini",
        }
    }

    fn env_var(self) -> &'static str {
        match self {
            Provider::Brave => "BRAVE_API_KEY",
            Provider::Tavily => "TAVILY_API_KEY",
            Provider::Gemini => "GEMINI_API_KEY",
        }
    }
}

/// Vault secret first, then env var. Empty values count as unset.
fn lookup_key(secret: &str, env: &str) -> Option<String> {
    crate::secrets::get_secret(secret)
        .or_else(|| std::env::var(env).ok().map(|v| v.trim().to_string()))
        .filter(|k| !k.is_empty())
}

fn provider_key(p: Provider) -> Option<String> {
    lookup_key(p.name(), p.env_var())
}

/// Ordered list of providers to try. `requested` is `auto` or a single provider name.
pub fn select_providers(
    requested: &str,
    has_key: impl Fn(Provider) -> bool,
) -> Result<Vec<Provider>, String> {
    let wanted: Vec<Provider> = match requested {
        "auto" => AUTO_ORDER.to_vec(),
        name => match AUTO_ORDER.iter().find(|p| p.name() == name) {
            Some(p) => vec![*p],
            None => {
                return Err(format!(
                    "unknown provider `{name}` (use auto, brave, tavily, or gemini)"
                ));
            }
        },
    };
    let usable: Vec<Provider> = wanted.iter().copied().filter(|p| has_key(*p)).collect();
    if !usable.is_empty() {
        return Ok(usable);
    }
    Err(match wanted.as_slice() {
        [p] => format!(
            "no `{0}` key configured. Ask the operator to run `zoe auth set {0}` (or set {1}).",
            p.name(),
            p.env_var()
        ),
        _ => "no web search key configured. Ask the operator to run `zoe auth set brave`, \
              `zoe auth set tavily`, or `zoe auth set gemini`."
            .to_string(),
    })
}

/// Entry point for the `Web` tool. `Ok` is tool output; `Err` is a model-facing error.
pub async fn execute(input: &Value, cfg: &WebConfig) -> Result<String, String> {
    let s = |k: &str| {
        input
            .get(k)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|v| !v.is_empty())
    };
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(cfg.timeout_secs.max(1)))
        .user_agent(concat!("zoe/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("cannot build HTTP client: {e}"))?;
    match (s("query"), s("url")) {
        (Some(_), Some(_)) => Err("pass either `query` (search) or `url` (fetch), not both".into()),
        (None, None) => {
            Err("missing input: pass `query` to search the web or `url` to read a page".into())
        }
        (None, Some(url)) => fetch(&client, url, cfg.fetch_cap).await,
        (Some(query), None) => {
            let count = input
                .get("count")
                .and_then(|v| v.as_u64())
                .unwrap_or(5)
                .clamp(1, 10) as usize;
            let requested = s("provider").unwrap_or("auto").to_ascii_lowercase();
            let order = select_providers(&requested, |p| provider_key(p).is_some())?;
            let mut failures = Vec::new();
            for p in order {
                let Some(key) = provider_key(p) else { continue };
                match search(&client, p, &key, query, count, cfg).await {
                    Ok(body) => {
                        return Ok(format!("[web search via {}] {query}\n\n{body}", p.name()));
                    }
                    Err(e) => failures.push(format!("{}: {}", p.name(), e.replace(&key, "***"))),
                }
            }
            Err(format!("web search failed:\n- {}", failures.join("\n- ")))
        }
    }
}

async fn search(
    client: &reqwest::Client,
    p: Provider,
    key: &str,
    query: &str,
    count: usize,
    cfg: &WebConfig,
) -> Result<String, String> {
    let req = match p {
        Provider::Brave => client
            .get("https://api.search.brave.com/res/v1/web/search")
            .query(&[("q", query), ("count", &count.to_string())])
            .header("Accept", "application/json")
            .header("X-Subscription-Token", key),
        Provider::Tavily => client.post("https://api.tavily.com/search").json(&json!({
            "api_key": key, "query": query, "max_results": count,
            "search_depth": "basic", "include_answer": true
        })),
        Provider::Gemini => client
            .post(format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
                cfg.gemini_model
            ))
            .header("x-goog-api-key", key)
            .json(&json!({
                "contents": [{ "parts": [{ "text": query }] }],
                "tools": [{ "google_search": {} }]
            })),
    };
    let body = send(req).await?;
    let v: Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid JSON response: {e}"))?;
    match p {
        Provider::Brave => format_brave(&v),
        Provider::Tavily => format_tavily(&v),
        Provider::Gemini => format_gemini(&v),
    }
}

/// Send a request, enforce 2xx, and read at most `MAX_BODY_BYTES` of the body.
async fn send(req: reqwest::RequestBuilder) -> Result<String, String> {
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("request failed: {}", e.without_url()))?;
    let status = resp.status();
    let mut buf = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("read failed: {}", e.without_url()))?
    {
        let room = MAX_BODY_BYTES - buf.len();
        buf.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if buf.len() >= MAX_BODY_BYTES {
            break;
        }
    }
    let text = String::from_utf8_lossy(&buf).into_owned();
    if !status.is_success() {
        let snippet = crate::brief::truncate_chars(text.trim(), 300);
        return Err(format!("HTTP {status}: {snippet}"));
    }
    Ok(text)
}

async fn fetch(client: &reqwest::Client, url: &str, cap: usize) -> Result<String, String> {
    validate_url(url)?;
    let mut req = client
        .get(format!("https://r.jina.ai/{url}"))
        .header("Accept", "text/markdown");
    let jina = lookup_key("jina", "JINA_API_KEY");
    if let Some(k) = &jina {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let body = send(req).await.map_err(|e| match &jina {
        Some(k) => format!("fetch {url} failed: {}", e.replace(k.as_str(), "***")),
        None => format!("fetch {url} failed: {e}"),
    })?;
    let body = body.trim();
    let cut = crate::brief::truncate_chars(body, cap);
    let mut out = format!("[fetched {url}]\n\n{cut}");
    if cut.len() < body.len() {
        out.push_str(&format!("\n\n[… truncated at {cap} chars …]"));
    }
    Ok(out)
}

/// SSRF guard: only public http(s) hosts. Runs before any network call.
pub fn validate_url(url: &str) -> Result<(), String> {
    let lower = url.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("https://")
        .or_else(|| lower.strip_prefix("http://"))
        .ok_or_else(|| format!("refused: `{url}` must start with http:// or https://"))?;
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("refused: URL contains whitespace or control characters".into());
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority.rsplit('@').next().unwrap_or("");
    let host = if let Some(v6) = hostport.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    let host = host.trim_end_matches('.');
    let deny = |why: &str| Err(format!("refused: `{url}` targets a {why} host"));
    if host.is_empty() {
        return Err(format!("refused: `{url}` has no host"));
    }
    if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return deny("local");
    }
    let numeric = host.split('.').all(|l| {
        let hex = l
            .strip_prefix("0x")
            .is_some_and(|h| h.chars().all(|c| c.is_ascii_hexdigit()));
        !l.is_empty() && (hex || l.chars().all(|c| c.is_ascii_digit()))
    });
    if numeric && host.parse::<Ipv4Addr>().is_err() {
        return deny("numeric-encoded");
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) if !is_public_v4(ip) => deny("private/loopback"),
        Ok(IpAddr::V6(ip)) if !is_public_v6(ip) => deny("private/loopback"),
        _ => Ok(()),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    !(ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || a == 0
        || (a == 100 && (64..128).contains(&b)))
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    let seg0 = ip.segments()[0];
    !(ip.is_loopback()
        || ip.is_unspecified()
        || (seg0 & 0xfe00) == 0xfc00
        || (seg0 & 0xffc0) == 0xfe80)
}

fn str_at<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or("").trim()
}

/// Strip inline HTML tags and common entities (Brave wraps matches in `<strong>`).
fn strip_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    [
        ("&quot;", "\""),
        ("&#39;", "'"),
        ("&#x27;", "'"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&amp;", "&"),
    ]
    .iter()
    .fold(out, |acc, (from, to)| acc.replace(from, to))
}

/// Numbered `Title\nURL\nBody` list from a JSON results array.
fn list_results(results: Option<&Value>, body_key: &str, html: bool) -> String {
    let clean = |s: &str| if html { strip_html(s) } else { s.to_string() };
    let items: Vec<String> = results
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, r)| {
            let (title, url) = (clean(str_at(r, "title")), str_at(r, "url"));
            let item = format!("{}. {title}\n{url}\n{}", i + 1, clean(str_at(r, body_key)));
            item.trim_end().to_string()
        })
        .collect();
    if items.is_empty() {
        "No results.".into()
    } else {
        items.join("\n\n")
    }
}

pub fn format_brave(v: &Value) -> Result<String, String> {
    Ok(list_results(v.pointer("/web/results"), "description", true))
}

pub fn format_tavily(v: &Value) -> Result<String, String> {
    let list = list_results(v.get("results"), "content", false);
    Ok(match str_at(v, "answer") {
        "" => list,
        answer => format!("Answer: {answer}\n\n{list}"),
    })
}

pub fn format_gemini(v: &Value) -> Result<String, String> {
    let cand = v
        .pointer("/candidates/0")
        .ok_or("no candidates in Gemini response")?;
    let text: String = cand
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect()
        })
        .unwrap_or_default();
    let text = text.trim();
    if text.is_empty() {
        return Err("empty Gemini response".into());
    }
    let mut seen = Vec::new();
    let mut sources = String::new();
    let chunks = cand
        .pointer("/groundingMetadata/groundingChunks")
        .and_then(Value::as_array);
    for web in chunks.into_iter().flatten().filter_map(|c| c.get("web")) {
        let uri = str_at(web, "uri");
        if uri.is_empty() || seen.contains(&uri) {
            continue;
        }
        seen.push(uri);
        sources.push_str(&format!(
            "\n{}. {}\n{uri}",
            seen.len(),
            str_at(web, "title")
        ));
    }
    Ok(if sources.is_empty() {
        text.to_string()
    } else {
        format!("{text}\n\nSources:{sources}")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_validation_blocks_ssrf_targets() {
        assert!(validate_url("https://example.com").is_ok());
        assert!(validate_url("http://example.com:8080/a?b=c").is_ok());
        assert!(validate_url("https://8.8.8.8/").is_ok());
        assert!(validate_url("https://0xford.com/").is_ok());
        for bad in [
            "file:///etc/passwd",
            "ftp://example.com",
            "http://localhost",
            "http://LOCALHOST:3000/x",
            "http://127.0.0.1",
            "http://192.168.1.1",
            "http://10.0.0.5/",
            "http://169.254.169.254/latest",
            "http://[::1]",
            "http://[::ffff:127.0.0.1]/",
            "http://foo.local",
            "http://user@127.0.0.1/",
            "http://2130706433/",
            "http://0x7f.0.0.1/",
            "http://0177.0.0.1/",
            "https://",
        ] {
            assert!(validate_url(bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn auto_selection_order_and_missing_keys() {
        let all = select_providers("auto", |_| true).unwrap();
        assert_eq!(
            all,
            vec![Provider::Brave, Provider::Tavily, Provider::Gemini]
        );
        let some = select_providers("auto", |p| p != Provider::Brave).unwrap();
        assert_eq!(some, vec![Provider::Tavily, Provider::Gemini]);
        assert_eq!(
            select_providers("gemini", |_| true).unwrap(),
            vec![Provider::Gemini]
        );

        let none = select_providers("auto", |_| false).unwrap_err();
        for p in ["brave", "tavily", "gemini"] {
            assert!(none.contains(&format!("zoe auth set {p}")), "{none}");
        }
        assert!(
            select_providers("tavily", |_| false)
                .unwrap_err()
                .contains("zoe auth set tavily")
        );
        assert!(select_providers("bing", |_| true).is_err());
    }

    #[test]
    fn parses_brave_tavily_and_gemini() {
        let brave = json!({"web": {"results": [
            {"title": "Rust <strong>Lang</strong>", "url": "https://rust-lang.org", "description": "A <strong>fast</strong> &amp; safe language"}
        ]}});
        assert_eq!(
            format_brave(&brave).unwrap(),
            "1. Rust Lang\nhttps://rust-lang.org\nA fast & safe language"
        );
        assert_eq!(format_brave(&json!({})).unwrap(), "No results.");

        let tavily = json!({"answer": "42", "results": [
            {"title": "A", "url": "https://a.com", "content": "alpha"},
            {"title": "B", "url": "https://b.com", "content": "beta"}
        ]});
        let t = format_tavily(&tavily).unwrap();
        assert!(t.starts_with("Answer: 42\n\n1. A\nhttps://a.com\nalpha\n\n2. B"));

        let gemini = json!({"candidates": [{
            "content": {"parts": [{"text": "Hello "}, {"text": "world"}]},
            "groundingMetadata": {"groundingChunks": [
                {"web": {"uri": "https://x.com", "title": "x.com"}},
                {"web": {"uri": "https://x.com", "title": "x.com"}},
                {"web": {"uri": "https://y.com", "title": "y.com"}}
            ]}
        }]});
        assert_eq!(
            format_gemini(&gemini).unwrap(),
            "Hello world\n\nSources:\n1. x.com\nhttps://x.com\n2. y.com\nhttps://y.com"
        );
        assert!(format_gemini(&json!({"candidates": []})).is_err());
    }

    #[tokio::test]
    async fn rejects_bad_input_without_network() {
        let cfg = WebConfig::default();
        assert!(
            execute(&json!({}), &cfg)
                .await
                .unwrap_err()
                .contains("pass `query`")
        );
        let both = json!({"query": "q", "url": "https://example.com"});
        assert!(execute(&both, &cfg).await.unwrap_err().contains("not both"));
        let local = json!({"url": "http://127.0.0.1:8080"});
        assert!(
            execute(&local, &cfg)
                .await
                .unwrap_err()
                .starts_with("refused")
        );
    }
}
