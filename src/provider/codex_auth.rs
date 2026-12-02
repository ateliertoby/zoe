use crate::secrets;
use anyhow::{Context, Result, bail};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const USERCODE_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/usercode";
const DEVICE_TOKEN_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/token";
const OAUTH_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
const DEVICE_PAGE_URL: &str = "https://auth.openai.com/codex/device";
const REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";
const OPENAI_CLAIMS_NS: &str = "https://api.openai.com/auth";
const DEVICE_TIMEOUT: Duration = Duration::from_secs(900);

#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct StoredCredentials {
    access_token: String,
    refresh_token: String,
    id_token: String,
    account_id: String,
    expires_at: i64,
}

impl std::fmt::Debug for StoredCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StoredCredentials { [redacted] }")
    }
}

pub struct CodexAuth {
    client: reqwest::Client,
    credentials: Option<StoredCredentials>,
    auth_path: PathBuf,
}

impl CodexAuth {
    pub fn load_default(client: reqwest::Client) -> Result<Self> {
        let path = secrets::codex_auth_path()?;
        Self::load_from(client, path)
    }

    pub fn load_from(client: reqwest::Client, auth_path: PathBuf) -> Result<Self> {
        let credentials = if auth_path.exists() {
            let data = std::fs::read_to_string(&auth_path)
                .with_context(|| format!("read {}", auth_path.display()))?;
            serde_json::from_str::<StoredCredentials>(&data).ok()
        } else {
            None
        };
        Ok(Self {
            client,
            credentials,
            auth_path,
        })
    }

    pub fn auth_path(&self) -> &Path {
        &self.auth_path
    }

    pub fn has_credentials(&self) -> bool {
        self.credentials.is_some()
    }

    pub fn access_token(&self) -> Option<&str> {
        self.credentials.as_ref().map(|c| c.access_token.as_str())
    }

    pub fn account_id(&self) -> Option<&str> {
        self.credentials.as_ref().map(|c| c.account_id.as_str())
    }

    /// Ensure we have a non-expired access token, refreshing automatically if needed.
    pub async fn ensure_valid(&mut self) -> Result<(String, String)> {
        let Some(creds) = &self.credentials else {
            bail!(
                "Codex is not logged in ({} missing). Run `zoe login codex` first.",
                self.auth_path.display()
            );
        };
        if creds.expires_at - now_unix() < 60 {
            self.refresh().await?;
        }
        let creds = self.credentials.as_ref().unwrap();
        Ok((creds.access_token.clone(), creds.account_id.clone()))
    }

    /// Force a token refresh after an HTTP 401.
    pub async fn force_refresh(&mut self) -> Result<(String, String)> {
        if self.credentials.is_none() {
            bail!("Codex is not logged in. Run `zoe login codex`.");
        }
        self.refresh().await?;
        let creds = self.credentials.as_ref().unwrap();
        Ok((creds.access_token.clone(), creds.account_id.clone()))
    }

    /// Interactive OpenAI device-code OAuth login saved into `~/.config/zoe/secrets/codex_auth.json`.
    pub async fn login_interactive(&mut self) -> Result<()> {
        let resp = self
            .client
            .post(USERCODE_URL)
            .header("content-type", "application/json")
            .body(serde_json::json!({ "client_id": CLIENT_ID }).to_string())
            .send()
            .await
            .context("request OpenAI device usercode")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            bail!("device usercode error ({status}): {text}");
        }

        let uc: serde_json::Value = resp.json().await.context("parse usercode response")?;
        let device_auth_id = uc["device_auth_id"]
            .as_str()
            .context("missing device_auth_id")?
            .to_string();
        let user_code = uc["user_code"].as_str().context("missing user_code")?;
        let interval = uc["interval"]
            .as_u64()
            .or_else(|| uc["interval"].as_str().and_then(|s| s.parse().ok()))
            .unwrap_or(5);

        eprintln!("Open this URL in your browser and enter the code:");
        eprintln!("  URL : {DEVICE_PAGE_URL}");
        eprintln!("  Code: {user_code}");
        eprintln!("Waiting for authorization...");

        let deadline = tokio::time::Instant::now() + DEVICE_TIMEOUT;
        let poll_interval = Duration::from_secs(interval.max(1));

        let (authorization_code, code_verifier) = loop {
            tokio::time::sleep(poll_interval).await;
            if tokio::time::Instant::now() >= deadline {
                bail!("device code login timed out after 15 minutes");
            }

            let poll_resp = self
                .client
                .post(DEVICE_TOKEN_URL)
                .header("content-type", "application/json")
                .body(
                    serde_json::json!({
                        "client_id": CLIENT_ID,
                        "device_auth_id": &device_auth_id,
                        "user_code": user_code,
                    })
                    .to_string(),
                )
                .send()
                .await
                .context("poll OpenAI device token")?;

            let status = poll_resp.status();
            let body: serde_json::Value = poll_resp
                .json()
                .await
                .unwrap_or_else(|_| serde_json::json!({}));

            if status == reqwest::StatusCode::FORBIDDEN || status == reqwest::StatusCode::NOT_FOUND
            {
                continue;
            }
            if let Some(code) = body["error"]["code"].as_str() {
                if code.contains("pending") {
                    continue;
                }
            }
            if let Some(msg) = body["error"]["message"].as_str() {
                if msg.contains("pending") {
                    continue;
                }
                bail!("device token error: {msg}");
            }

            if let (Some(code), Some(verifier)) = (
                body["authorization_code"].as_str(),
                body["code_verifier"].as_str(),
            ) {
                break (code.to_string(), verifier.to_string());
            }
        };

        let exchange_body = format!(
            "grant_type=authorization_code\
             &client_id={CLIENT_ID}\
             &code={authorization_code}\
             &code_verifier={code_verifier}\
             &redirect_uri={REDIRECT_URI}"
        );

        let exchange_resp = self
            .client
            .post(OAUTH_TOKEN_URL)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(exchange_body)
            .send()
            .await
            .context("exchange Codex authorization code")?;

        if !exchange_resp.status().is_success() {
            let status = exchange_resp.status();
            let text = exchange_resp.text().await.unwrap_or_default();
            bail!("token exchange error ({status}): {text}");
        }

        let tokens: serde_json::Value = exchange_resp
            .json()
            .await
            .context("parse Codex token exchange response")?;
        self.apply_token_response(&tokens, None)?;
        self.save()?;
        Ok(())
    }

    async fn refresh(&mut self) -> Result<()> {
        let current_refresh = self
            .credentials
            .as_ref()
            .map(|c| c.refresh_token.clone())
            .context("no credentials to refresh")?;
        if current_refresh.is_empty() {
            bail!("no refresh token stored — run `zoe login codex`");
        }

        let resp = self
            .client
            .post(OAUTH_TOKEN_URL)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(format!(
                "grant_type=refresh_token&client_id={CLIENT_ID}&refresh_token={current_refresh}"
            ))
            .send()
            .await
            .context("refresh Codex token")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if text.contains("refresh_token_reused") {
                bail!(
                    "Codex refresh token was reused (possibly by another client) — run `zoe login codex` again"
                );
            }
            bail!("Codex token refresh error ({status}): {text}");
        }

        let body: serde_json::Value = resp
            .json()
            .await
            .context("parse Codex refresh response")?;
        if let Some(err) = body["error"].as_str() {
            if err.contains("refresh_token_reused") {
                bail!("Codex refresh token was reused — run `zoe login codex` again");
            }
            bail!("Codex token refresh error: {err}");
        }

        self.apply_token_response(&body, Some(&current_refresh))?;
        self.save()?;
        Ok(())
    }

    fn apply_token_response(
        &mut self,
        tokens: &serde_json::Value,
        fallback_refresh: Option<&str>,
    ) -> Result<()> {
        let access_token = tokens["access_token"]
            .as_str()
            .context("missing access_token in OAuth response")?
            .to_string();
        let refresh_token = tokens["refresh_token"]
            .as_str()
            .or(fallback_refresh)
            .context("missing refresh_token in OAuth response")?
            .to_string();
        let id_token = tokens["id_token"]
            .as_str()
            .or_else(|| self.credentials.as_ref().map(|c| c.id_token.as_str()))
            .unwrap_or_default()
            .to_string();
        let expires_in = tokens["expires_in"].as_i64().unwrap_or(3600);
        let account_id = decode_account_id(&access_token)?;

        self.credentials = Some(StoredCredentials {
            access_token,
            refresh_token,
            id_token,
            account_id,
            expires_at: now_unix() + expires_in,
        });
        Ok(())
    }

    fn save(&self) -> Result<()> {
        let creds = self.credentials.as_ref().context("no credentials to save")?;
        let json = serde_json::to_string_pretty(creds)?;
        secrets::write_private_file(&self.auth_path, json.as_bytes())
    }
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

pub(crate) fn decode_account_id(access_token: &str) -> Result<String> {
    let parts: Vec<&str> = access_token.split('.').collect();
    if parts.len() < 2 {
        bail!("Codex access_token is not a valid JWT");
    }
    let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(parts[1])
        .context("base64-decode JWT payload")?;
    let claims: serde_json::Value =
        serde_json::from_slice(&decoded).context("parse JWT payload JSON")?;

    if let Some(id) = claims[OPENAI_CLAIMS_NS]["chatgpt_account_id"].as_str() {
        return Ok(id.to_string());
    }
    if let Some(id) = claims["chatgpt_account_id"].as_str() {
        return Ok(id.to_string());
    }
    bail!("chatgpt_account_id not found in Codex JWT claims")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_tokens_and_decodes_jwt_account_id() {
        let creds = StoredCredentials {
            access_token: "secret-access".into(),
            refresh_token: "secret-refresh".into(),
            id_token: "secret-id".into(),
            account_id: "acct_123".into(),
            expires_at: 9999,
        };
        assert!(!format!("{creds:?}").contains("secret-"));

        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(
            r#"{"https://api.openai.com/auth":{"chatgpt_account_id":"acct_abc"}}"#,
        );
        let jwt = format!("eyJhbGciOiJub25lIn0.{payload}.sig");
        assert_eq!(decode_account_id(&jwt).unwrap(), "acct_abc");
    }
}
