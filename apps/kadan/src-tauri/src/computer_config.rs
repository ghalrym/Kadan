use crate::config::normalize_host;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use uuid::Uuid;

#[derive(Deserialize, Serialize)]
struct ComputerPreferences {
    machine_id: String,
    keep_available_in_background: bool,
    #[serde(default)]
    local_agent_enabled: Option<bool>,
}

#[derive(Clone, Deserialize, Serialize)]
pub enum DeviceCredential {
    Active { token: String, session_hash: String },
    Revoked { session_hash: String },
}

pub struct ComputerConfig {
    directory: PathBuf,
    pub machine_id: String,
    keep_available_in_background: AtomicBool,
    local_agent_enabled: std::sync::RwLock<Option<bool>>,
}

impl ComputerConfig {
    pub fn load(directory: &Path) -> io::Result<Self> {
        fs::create_dir_all(directory)?;
        let _lock = lock_store(directory)?;
        let path = directory.join("work-computer.json");
        let preferences = match read_private_file(&path)? {
            Some(bytes) => {
                let preferences: ComputerPreferences = serde_json::from_slice(&bytes)?;
                Uuid::parse_str(&preferences.machine_id).map_err(io::Error::other)?;
                preferences
            }
            None => {
                let preferences = ComputerPreferences {
                    machine_id: Uuid::new_v4().to_string(),
                    keep_available_in_background: true,
                    local_agent_enabled: None,
                };
                write_private_file(&path, &serde_json::to_vec(&preferences)?)?;
                preferences
            }
        };
        Ok(Self {
            directory: directory.to_path_buf(),
            machine_id: preferences.machine_id,
            keep_available_in_background: AtomicBool::new(preferences.keep_available_in_background),
            local_agent_enabled: std::sync::RwLock::new(preferences.local_agent_enabled),
        })
    }

    pub fn keep_available_in_background(&self) -> bool {
        self.keep_available_in_background.load(Ordering::Relaxed)
    }

    pub fn local_agent_preference(&self) -> Option<bool> {
        *self.local_agent_enabled.read().unwrap()
    }

    /// Resolve whether this computer should run a local Kadan agent:
    /// - Explicit user preference always wins.
    /// - Otherwise, Host mode defaults to `true`, and Connect mode defaults to `true`
    ///   only when this machine already has an existing local Tsuchi store so standalone
    ///   users connecting to a server never lose their existing local agent.
    pub fn local_agent_enabled(
        &self,
        mode: crate::config::RunMode,
        has_existing_local_data: bool,
    ) -> bool {
        match self.local_agent_preference() {
            Some(explicit) => explicit,
            None => mode == crate::config::RunMode::Host || has_existing_local_data,
        }
    }

    pub fn set_local_agent_enabled(&self, enabled: bool) -> io::Result<()> {
        let _lock = lock_store(&self.directory)?;
        let preferences = ComputerPreferences {
            machine_id: self.machine_id.clone(),
            keep_available_in_background: self.keep_available_in_background(),
            local_agent_enabled: Some(enabled),
        };
        write_private_file(
            &self.directory.join("work-computer.json"),
            &serde_json::to_vec(&preferences)?,
        )?;
        *self.local_agent_enabled.write().unwrap() = Some(enabled);
        Ok(())
    }

    pub fn desktop_config_path(&self) -> PathBuf {
        self.directory.join("servers.json")
    }

    pub fn set_keep_available_in_background(&self, keep_available: bool) -> io::Result<()> {
        let _lock = lock_store(&self.directory)?;
        let preferences = ComputerPreferences {
            machine_id: self.machine_id.clone(),
            keep_available_in_background: keep_available,
            local_agent_enabled: self.local_agent_preference(),
        };
        write_private_file(
            &self.directory.join("work-computer.json"),
            &serde_json::to_vec(&preferences)?,
        )?;
        self.keep_available_in_background
            .store(keep_available, Ordering::Relaxed);
        Ok(())
    }

    fn credentials_path(&self) -> PathBuf {
        self.directory.join("work-device-tokens.dat")
    }

    fn credentials(&self) -> io::Result<HashMap<String, DeviceCredential>> {
        let Some(bytes) = read_private_file(&self.credentials_path())? else {
            return Ok(HashMap::new());
        };
        let json = protect_device_tokens(bytes, false)?;
        Ok(serde_json::from_slice(&json)?)
    }

    pub fn device_credential(&self, host: &str) -> io::Result<Option<DeviceCredential>> {
        let host = normalize_host(host).map_err(io::Error::other)?;
        Ok(self.credentials()?.remove(&host))
    }

    pub fn set_device_credential(
        &self,
        host: &str,
        credential: Option<DeviceCredential>,
    ) -> io::Result<()> {
        let host = normalize_host(host).map_err(io::Error::other)?;
        let _lock = lock_store(&self.directory)?;
        let mut credentials = self.credentials()?;
        if let Some(credential) = credential {
            credentials.insert(host, credential);
        } else {
            credentials.remove(&host);
        }
        let bytes = protect_device_tokens(serde_json::to_vec(&credentials)?, true)?;
        write_private_file(&self.credentials_path(), &bytes)
    }
}

fn lock_store(directory: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(directory.join("work-computer.lock"))?;
    file.lock()?;
    Ok(file)
}

fn read_private_file(path: &Path) -> io::Result<Option<Vec<u8>>> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let permissions = file.metadata()?.permissions();
        if permissions.mode() & 0o777 != 0o600 {
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(Some(bytes))
}

fn write_private_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temporary = path.with_extension(Uuid::new_v4().to_string());
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary)?;
    let result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = result.and_then(|()| fs::rename(&temporary, path)) {
        if let Err(cleanup_error) = fs::remove_file(&temporary) {
            eprintln!("Could not remove temporary Work settings: {cleanup_error}");
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(not(windows))]
fn protect_device_tokens(bytes: Vec<u8>, _encrypt: bool) -> io::Result<Vec<u8>> {
    // The desktop writes these credentials with owner-only permissions.
    Ok(bytes)
}

#[cfg(windows)]
fn protect_device_tokens(mut bytes: Vec<u8>, encrypt: bool) -> io::Result<Vec<u8>> {
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };

    // DPAPI binds the credentials to this Windows user.
    let input = CRYPT_INTEGER_BLOB {
        cbData: u32::try_from(bytes.len()).map_err(io::Error::other)?,
        pbData: bytes.as_mut_ptr(),
    };
    let mut output = CRYPT_INTEGER_BLOB::default();
    // Both calls borrow the input and allocate output for the caller to free with LocalFree.
    unsafe {
        let success = if encrypt {
            CryptProtectData(
                &input,
                null(),
                null(),
                null(),
                null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut output,
            )
        } else {
            CryptUnprotectData(
                &input,
                null_mut(),
                null(),
                null(),
                null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut output,
            )
        };
        if success == 0 {
            return Err(io::Error::last_os_error());
        }
        let result = if output.cbData == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(output.pbData, output.cbData as usize).to_vec()
        };
        if !LocalFree(output.pbData.cast()).is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(result)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub struct TestDirectory(pub PathBuf);

    impl TestDirectory {
        pub fn new() -> Self {
            let path = std::env::temp_dir().join(format!("kadan-work-test-{}", Uuid::new_v4()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn installation_identity_and_preferences_survive_reload() {
        let directory = TestDirectory::new();
        let initial = ComputerConfig::load(&directory.0).unwrap();
        assert_eq!(
            Uuid::parse_str(&initial.machine_id)
                .unwrap()
                .get_version_num(),
            4
        );
        assert!(initial.keep_available_in_background());
        initial.set_keep_available_in_background(false).unwrap();
        let reloaded = ComputerConfig::load(&directory.0).unwrap();
        assert_eq!(initial.machine_id, reloaded.machine_id);
        assert!(!reloaded.keep_available_in_background());
        assert_eq!(reloaded.local_agent_preference(), None);
        assert!(reloaded.local_agent_enabled(crate::config::RunMode::Host, false));
        assert!(!reloaded.local_agent_enabled(crate::config::RunMode::Connect, false));
        assert!(reloaded.local_agent_enabled(crate::config::RunMode::Connect, true));
        reloaded.set_local_agent_enabled(false).unwrap();
        let reloaded_again = ComputerConfig::load(&directory.0).unwrap();
        assert_eq!(reloaded_again.local_agent_preference(), Some(false));
        assert!(!reloaded_again.local_agent_enabled(crate::config::RunMode::Host, true));
        assert!(!reloaded_again.keep_available_in_background());

        let other = TestDirectory::new();
        assert_ne!(
            ComputerConfig::load(&other.0).unwrap().machine_id,
            initial.machine_id
        );
    }

    #[test]
    fn credentials_are_private_and_separate_for_each_normalized_server() {
        let directory = TestDirectory::new();
        let store = ComputerConfig::load(&directory.0).unwrap();
        let host = "https://kadan.example";
        store
            .set_device_credential(
                "https://Kadan.Example:443/",
                Some(DeviceCredential::Active {
                    token: "private-token".into(),
                    session_hash: "session-hash".into(),
                }),
            )
            .unwrap();

        let reloaded = ComputerConfig::load(&directory.0).unwrap();
        assert!(matches!(
            reloaded.device_credential(host).unwrap(),
            Some(DeviceCredential::Active { token, .. }) if token == "private-token"
        ));
        assert!(reloaded
            .device_credential("http://kadan.example")
            .unwrap()
            .is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let permissions = fs::metadata(store.credentials_path())
                .unwrap()
                .permissions();
            assert_eq!(permissions.mode() & 0o777, 0o600);
        }
        #[cfg(windows)]
        {
            let protected = fs::read(store.credentials_path()).unwrap();
            assert!(!protected
                .windows(b"private-token".len())
                .any(|b| b == b"private-token"));
        }

        reloaded.set_device_credential(host, None).unwrap();
        assert!(store.device_credential(host).unwrap().is_none());
    }
}
