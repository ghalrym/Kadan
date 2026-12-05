use crate::computer_config::{ComputerConfig, DeviceCredential};
use crate::config::RunMode;
use crate::work_sidecar::{
    WorkHealth, WorkSidecar, WorkUpstream, APP_VERSION, OWNER_SESSION_COOKIE,
};
use axum::http::header::{COOKIE, ORIGIN};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const WORK_DEVICE_TOKEN_PATH: &str = "/kadan/api/auth/work-device-token";
pub const LOGOUT_PATH: &str = "/kadan/api/auth/logout";

#[derive(Clone, PartialEq, Eq)]
pub struct WorkTarget {
    pub active_host: String,
    pub mode: RunMode,
}

#[derive(Serialize)]
pub struct WorkComputerStatus {
    pub machine_id: String,
    pub role: &'static str,
    pub keep_available_in_background: bool,
    pub auth_revoked: bool,
}

pub struct WorkComputer {
    config: Arc<ComputerConfig>,
    sidecar: WorkSidecar,
    local_auth_token: String,
    local_api_url: Option<String>,
    target: Option<WorkTarget>,
    credential: Option<DeviceCredential>,
    session_cookie: Option<String>,
    mint_retry: Option<(String, Instant)>,
    host_auth_revoked: bool,
    shutting_down: bool,
}

impl WorkComputer {
    pub fn new(
        config: Arc<ComputerConfig>,
        sidecar: WorkSidecar,
        local_auth_token: String,
        local_api_url: Option<String>,
    ) -> Self {
        Self {
            config,
            sidecar,
            local_auth_token,
            local_api_url,
            target: None,
            credential: None,
            session_cookie: None,
            mint_retry: None,
            host_auth_revoked: false,
            shutting_down: false,
        }
    }

    pub async fn retarget(
        &mut self,
        client: &reqwest::Client,
        target: &WorkTarget,
    ) -> Result<(), String> {
        if self.shutting_down {
            return Err("Kadan is closing.".to_string());
        }
        if self.target.as_ref() == Some(target) {
            return Ok(());
        }
        self.disconnect(client).await;
        self.target = None;
        self.credential = None;
        self.session_cookie = None;
        self.mint_retry = None;
        self.host_auth_revoked = false;
        let credential = if target.mode == RunMode::Connect && !target.active_host.is_empty() {
            self.config
                .device_credential(&target.active_host)
                .map_err(|_| "Could not read this computer's Work sign-in.".to_string())?
        } else {
            None
        };
        self.target = Some(target.clone());
        self.credential = credential;
        Ok(())
    }

    pub async fn ensure_running(&self, client: &reqwest::Client) -> Result<String, String> {
        let upstream = self
            .upstream()
            .ok_or("Choose a Kadan Server in Settings.")?;
        self.sidecar.ensure_running(client, upstream).await
    }

    /// Starts or attaches the local Work sidecar for offline/ADE usage even when
    /// Kadan Server is unreachable or not signed in.
    pub async fn ensure_local_running(&self, client: &reqwest::Client) -> Result<String, String> {
        let upstream = self.upstream().unwrap_or_else(|| WorkUpstream {
            active_host: "http://127.0.0.1:8000".to_string(),
            machine_id: self.config.machine_id.clone(),
            machine_role: self
                .target
                .as_ref()
                .map(|t| t.mode.work_role())
                .unwrap_or("remote"),
            app_version: APP_VERSION,
            local_auth_token: None,
            local_api_url: self.local_api_url.clone(),
            local_host_auth_token: self
                .local_api_url
                .as_ref()
                .map(|_| self.local_auth_token.clone()),
            device_token: None,
            session_cookie: None,
        });
        self.sidecar.ensure_running(client, upstream).await
    }

    pub async fn sidecar_health(&self, client: &reqwest::Client) -> Option<WorkHealth> {
        self.sidecar.current_health(client).await
    }

    pub async fn maintain(&mut self, client: &reqwest::Client) -> Result<(), String> {
        // Keep the local Work sidecar and sign-in helpers ready even when the
        // window is hidden or Kadan Server is offline, and clear revoked credentials.
        self.refresh_auth(client).await?;
        if self.upstream().is_some() && !self.auth_revoked() {
            self.ensure_running(client).await?;
            if let Some(cookie) = self.session_cookie.clone() {
                self.observe_session(client, cookie, false).await?;
            }
        } else {
            self.ensure_local_running(client).await?;
        }
        Ok(())
    }

    pub async fn refresh_auth(&mut self, client: &reqwest::Client) -> Result<(), String> {
        let Some(upstream) = self.upstream().filter(WorkUpstream::has_auth) else {
            return Ok(());
        };
        let Some(health) = self.sidecar.health(client, &upstream).await else {
            return Ok(());
        };
        if upstream.local_auth_token.is_some() {
            self.host_auth_revoked = health.auth_revoked;
            return Ok(());
        }
        if !health.auth_revoked {
            return Ok(());
        }
        let session_hash = match &self.credential {
            Some(DeviceCredential::Active { session_hash, .. }) => session_hash.clone(),
            _ => match &self.session_cookie {
                Some(cookie) => session_fingerprint(cookie),
                None => return Ok(()),
            },
        };
        let credential = DeviceCredential::Revoked { session_hash };
        self.config
            .set_device_credential(&upstream.active_host, Some(credential.clone()))
            .map_err(|_| "Could not clear this computer's expired Work sign-in.".to_string())?;
        self.credential = Some(credential);
        self.session_cookie = None;
        self.mint_retry = None;
        Ok(())
    }

    pub fn status(&self, mode: RunMode) -> WorkComputerStatus {
        WorkComputerStatus {
            machine_id: self.config.machine_id.clone(),
            role: mode.work_role(),
            keep_available_in_background: self.config.keep_available_in_background(),
            auth_revoked: self.host_auth_revoked || self.auth_revoked(),
        }
    }

    pub fn is_signed_in(&self) -> bool {
        self.upstream().is_some_and(|upstream| upstream.has_auth())
    }

    pub fn active_device_token(&self) -> Option<String> {
        match &self.credential {
            Some(DeviceCredential::Active { token, .. }) => Some(token.clone()),
            _ => None,
        }
    }

    fn auth_revoked(&self) -> bool {
        matches!(self.credential, Some(DeviceCredential::Revoked { .. }))
            && self.session_cookie.is_none()
    }

    pub async fn observe_session(
        &mut self,
        client: &reqwest::Client,
        cookie: String,
        new_login: bool,
    ) -> Result<(), String> {
        if new_login {
            self.refresh_auth(client).await?;
        }
        let fingerprint = session_fingerprint(&cookie);
        let previous_token = match &self.credential {
            Some(DeviceCredential::Active {
                token,
                session_hash,
            }) if new_login && session_hash != &fingerprint => Some(token.clone()),
            Some(DeviceCredential::Active { .. }) => return Ok(()),
            _ => None,
        };
        if !new_login {
            if matches!(
                &self.credential,
                Some(DeviceCredential::Revoked { session_hash }) if session_hash == &fingerprint
            ) {
                return Ok(());
            }
            if self
                .mint_retry
                .as_ref()
                .is_some_and(|(session, time)| session == &fingerprint && *time > Instant::now())
            {
                return Ok(());
            }
        }

        self.mint_retry = Some((
            fingerprint.clone(),
            Instant::now() + Duration::from_secs(10),
        ));
        if new_login {
            self.session_cookie = Some(cookie.clone());
        }
        let upstream = self
            .upstream()
            .ok_or("Choose a Kadan Server in Settings.")?;
        let hostname = sysinfo::System::host_name()
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| "This computer".to_string());
        let cookie_header = format!("{OWNER_SESSION_COOKIE}={cookie}");
        let origin = url::Url::parse(&upstream.active_host)
            .map_err(|_| "Choose a valid Kadan Server address in Settings.".to_string())?
            .origin()
            .ascii_serialization();
        let post = |path: &str| {
            client
                .post(format!("{}{path}", upstream.active_host))
                .header(COOKIE, &cookie_header)
                .header(ORIGIN, &origin)
                .timeout(Duration::from_secs(3))
        };
        let registration = post("/kadan/api/work/machines")
            .json(&serde_json::json!({
                "id": upstream.machine_id,
                "role": upstream.machine_role,
                "os": std::env::consts::OS,
                "hostname": hostname,
                "app_version": upstream.app_version,
            }))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|error| format!("Could not register this Work computer: {error}"))?;
        if !registration.status().is_success() {
            return Err(format!(
                "Could not register this Work computer: {}",
                registration.status()
            ));
        }

        self.session_cookie = Some(cookie);
        let minted = post(WORK_DEVICE_TOKEN_PATH)
            .json(&serde_json::json!({
                "machine_id": upstream.machine_id,
                "label": hostname,
            }))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status);
        let result = match minted {
            Ok(response) if response.status().is_success() => {
                match response.json::<MintedDeviceToken>().await {
                    Ok(minted) if !minted.token.is_empty() => {
                        let credential = DeviceCredential::Active {
                            token: minted.token,
                            session_hash: fingerprint,
                        };
                        match self
                            .config
                            .set_device_credential(&upstream.active_host, Some(credential.clone()))
                        {
                            Ok(()) => {
                                self.credential = Some(credential);
                                self.session_cookie = None;
                                Ok(())
                            }
                            Err(_) => {
                                Err("Could not save this computer's Work sign-in.".to_string())
                            }
                        }
                    }
                    _ => Err("Kadan Server returned an invalid Work sign-in.".to_string()),
                }
            }
            _ => Err("Could not save this computer's Work sign-in on Kadan Server.".to_string()),
        };
        if previous_token.is_some() {
            self.session_cookie = None;
        }
        if result.is_ok() {
            if let Some(token) = previous_token {
                // Kadan Server marks the machine offline when a device token is
                // revoked. Retire it before the new sidecar presence registers.
                Self::retire_token(client, &upstream.active_host, token).await;
            }
        }
        let handoff = self.ensure_running(client).await;
        result.and(handoff.map(|_| ()))
    }

    pub async fn sign_out(&mut self, client: &reqwest::Client) -> Result<(), String> {
        self.disconnect(client).await;
        self.session_cookie = None;
        self.mint_retry = None;
        let credential = self.credential.take();
        if let Some(target) = &self.target {
            let cleared = self
                .config
                .set_device_credential(&target.active_host, None)
                .map_err(|_| "Could not remove this computer's Work sign-in.".to_string());
            if let Some(DeviceCredential::Active { token, .. }) = credential {
                Self::retire_token(client, &target.active_host, token).await;
            }
            cleared?;
        }
        Ok(())
    }

    async fn retire_token(client: &reqwest::Client, active_host: &str, token: String) {
        let revoked = client
            .post(format!("{active_host}{LOGOUT_PATH}"))
            .bearer_auth(token)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status);
        if let Err(error) = revoked {
            eprintln!("Could not sign this Work computer out of Kadan Server: {error}");
        }
    }

    pub async fn shutdown(&mut self, client: &reqwest::Client) {
        self.shutting_down = true;
        self.disconnect(client).await;
    }

    async fn disconnect(&self, client: &reqwest::Client) {
        let stopped = self.sidecar.shutdown(client).await;
        if !stopped {
            // Registration can succeed before the local runner is ready.
            if let Some(upstream) = self.upstream() {
                if let Err(error) = upstream.mark_offline(client).await {
                    eprintln!("Could not mark this Work computer offline: {error}");
                }
            }
        }
    }

    fn upstream(&self) -> Option<WorkUpstream> {
        let target = self
            .target
            .as_ref()
            .filter(|target| !target.active_host.is_empty())?;
        let device_token = match &self.credential {
            Some(DeviceCredential::Active { token, .. }) => Some(token.clone()),
            _ => None,
        };
        let session_cookie = if device_token.is_none() {
            self.session_cookie.clone()
        } else {
            None
        };
        Some(WorkUpstream {
            active_host: target.active_host.clone(),
            machine_id: self.config.machine_id.clone(),
            machine_role: target.mode.work_role(),
            app_version: APP_VERSION,
            local_auth_token: (target.mode == RunMode::Host).then(|| self.local_auth_token.clone()),
            local_api_url: self.local_api_url.clone(),
            local_host_auth_token: self
                .local_api_url
                .as_ref()
                .map(|_| self.local_auth_token.clone()),
            device_token,
            session_cookie,
        })
    }
}

fn session_fingerprint(cookie: &str) -> String {
    hex::encode(Sha256::digest(cookie.as_bytes()))
}

#[derive(Deserialize)]
struct MintedDeviceToken {
    token: String,
}
