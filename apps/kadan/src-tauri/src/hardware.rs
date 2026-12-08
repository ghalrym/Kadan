use serde::Serialize;
use std::net::UdpSocket;
use std::process::Command;
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HardwareSummary {
    pub hostname: String,
    pub lan_ip: Option<String>,
    pub cpu_cores: usize,
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub gpus: Vec<GpuInfo>,
}

pub fn detect_lan_ip() -> Option<String> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    let ip = socket.local_addr().ok()?.ip();
    if ip.is_loopback() || ip.is_unspecified() {
        return None;
    }
    Some(ip.to_string())
}

#[cfg(not(target_os = "macos"))]
fn detect_nvidia_gpus() -> Vec<GpuInfo> {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
            if parts.len() < 3 {
                return None;
            }
            Some(GpuInfo {
                name: parts[0].to_string(),
                total_vram_mb: parts[1].parse().ok()?,
                free_vram_mb: parts[2].parse().ok()?,
            })
        })
        .collect()
}

fn parse_macos_vram_mb(raw: &str) -> Option<u64> {
    let mut parts = raw.split_whitespace();
    let value: u64 = parts.next()?.parse().ok()?;
    match parts.next().map(|u| u.to_ascii_uppercase()).as_deref() {
        Some("GB") => Some(value.saturating_mul(1024)),
        Some("MB") | None => Some(value),
        _ => None,
    }
}

fn parse_macos_displays_json(
    json: &str,
    total_ram_mb: u64,
    available_ram_mb: u64,
) -> Vec<GpuInfo> {
    let Ok(root) = serde_json::from_str::<serde_json::Value>(json) else {
        return Vec::new();
    };
    let Some(entries) = root.get("SPDisplaysDataType").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    // Metal's recommendedMaxWorkingSetSize on Apple Silicon is typically ~67-75%
    // of unified physical memory; estimate 75% when no discrete VRAM is reported.
    let unified_total_mb = (total_ram_mb.saturating_mul(3)) / 4;
    let unified_free_mb = available_ram_mb.min(unified_total_mb);

    entries
        .iter()
        .filter_map(|entry| {
            let has_metal = entry
                .get("spdisplays_mtlgpufamilysupport")
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty());
            let is_gpu = entry
                .get("sppci_device_type")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s == "spdisplays_gpu");
            if !has_metal && !is_gpu {
                return None;
            }
            let name = entry
                .get("sppci_model")
                .or_else(|| entry.get("_name"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())?
                .to_string();
            let discrete_vram = entry
                .get("spdisplays_vram")
                .or_else(|| entry.get("spdisplays_vram_shared"))
                .and_then(|v| v.as_str())
                .and_then(parse_macos_vram_mb);
            let (total_vram_mb, free_vram_mb) = match discrete_vram {
                Some(vram) if vram > 0 => (vram, vram),
                _ => (unified_total_mb, unified_free_mb),
            };
            Some(GpuInfo {
                name,
                total_vram_mb,
                free_vram_mb,
            })
        })
        .collect()
}

#[cfg(target_os = "macos")]
fn detect_macos_gpus(total_ram_mb: u64, available_ram_mb: u64) -> Vec<GpuInfo> {
    let Ok(output) = Command::new("system_profiler")
        .args(["SPDisplaysDataType", "-json"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_macos_displays_json(&stdout, total_ram_mb, available_ram_mb)
}

fn detect_gpus(total_ram_mb: u64, available_ram_mb: u64) -> Vec<GpuInfo> {
    #[cfg(target_os = "macos")]
    {
        detect_macos_gpus(total_ram_mb, available_ram_mb)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (total_ram_mb, available_ram_mb);
        detect_nvidia_gpus()
    }
}

fn normalize_computer_name(host: Option<String>) -> String {
    host.and_then(|name| {
        let trimmed = name.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
    .unwrap_or_else(|| "This computer".to_string())
}

pub fn computer_name() -> String {
    normalize_computer_name(System::host_name())
}

fn hardware_system() -> System {
    System::new_with_specifics(
        RefreshKind::nothing()
            .with_memory(MemoryRefreshKind::everything())
            .with_cpu(CpuRefreshKind::nothing()),
    )
}

pub fn collect_hardware() -> HardwareSummary {
    let sys = hardware_system();
    let total_ram_mb = sys.total_memory() / (1024 * 1024);
    let available_ram_mb = sys.available_memory() / (1024 * 1024);
    let cpu_cores = sys.cpus().len();
    let hostname = System::host_name().unwrap_or_else(|| "this-computer".to_string());
    HardwareSummary {
        hostname,
        lan_ip: detect_lan_ip(),
        cpu_cores,
        total_ram_mb,
        available_ram_mb,
        gpus: detect_gpus(total_ram_mb, available_ram_mb),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_system_memory_and_cpus() {
        let hw = collect_hardware();
        assert!(hw.cpu_cores > 0);
        assert!(hw.total_ram_mb > 0);
        #[cfg(target_os = "macos")]
        assert!(!hw.gpus.is_empty());
    }

    #[test]
    fn hardware_system_loads_memory_and_cpus_without_scanning_processes() {
        let sys = hardware_system();
        assert!(sys.total_memory() > 0);
        assert!(sys.available_memory() > 0);
        assert!(!sys.cpus().is_empty());
        assert!(sys.processes().is_empty());
    }

    #[test]
    fn computer_name_trims_and_falls_back_when_empty() {
        assert_eq!(normalize_computer_name(None), "This computer");
        assert_eq!(
            normalize_computer_name(Some(String::new())),
            "This computer"
        );
        assert_eq!(
            normalize_computer_name(Some("   \t\n ".to_string())),
            "This computer"
        );
        assert_eq!(
            normalize_computer_name(Some("  workstation-1  ".to_string())),
            "workstation-1"
        );
        assert!(!computer_name().trim().is_empty());
    }

    #[test]
    fn parses_apple_silicon_metal_gpu() {
        let sample = r#"{
            "SPDisplaysDataType": [
                {
                    "_name": "Apple M4",
                    "spdisplays_mtlgpufamilysupport": "spdisplays_metal3",
                    "spdisplays_vendor": "sppci_vendor_Apple",
                    "sppci_bus": "spdisplays_builtin",
                    "sppci_device_type": "spdisplays_gpu",
                    "sppci_model": "Apple M4"
                }
            ]
        }"#;
        let gpus = parse_macos_displays_json(sample, 16384, 10000);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Apple M4");
        assert_eq!(gpus[0].total_vram_mb, 12288);
        assert_eq!(gpus[0].free_vram_mb, 10000);
    }

    #[test]
    fn parses_discrete_macos_gpu_vram() {
        let sample = r#"{
            "SPDisplaysDataType": [
                {
                    "spdisplays_mtlgpufamilysupport": "spdisplays_metal3",
                    "sppci_model": "AMD Radeon Pro 5500M",
                    "spdisplays_vram": "8 GB"
                }
            ]
        }"#;
        let gpus = parse_macos_displays_json(sample, 16384, 9000);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD Radeon Pro 5500M");
        assert_eq!(gpus[0].total_vram_mb, 8192);
        assert_eq!(gpus[0].free_vram_mb, 8192);
    }
}
