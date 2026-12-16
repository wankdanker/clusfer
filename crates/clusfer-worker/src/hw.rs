//! What this machine has to run models on.
//!
//! NVIDIA GPUs come from `nvidia-smi`, AMD GPUs from sysfs (`/sys/class/drm`, no ROCm tools
//! needed), Apple Silicon from the target, and everything else is CPU.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

/// The kind of accelerator engines run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accel {
    Cuda,
    Rocm,
    Metal,
    Cpu,
}

impl Accel {
    pub fn is_gpu(self) -> bool {
        self != Accel::Cpu
    }
}

impl fmt::Display for Accel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Accel::Cuda => "cuda",
            Accel::Rocm => "rocm",
            Accel::Metal => "metal",
            Accel::Cpu => "cpu",
        })
    }
}

impl FromStr for Accel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "cuda" | "nvidia" => Ok(Accel::Cuda),
            "rocm" | "amd" => Ok(Accel::Rocm),
            "metal" => Ok(Accel::Metal),
            "cpu" => Ok(Accel::Cpu),
            _ => Err(format!("unknown accelerator '{s}' (cuda, rocm, metal, cpu)")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    /// Index as the vendor runtime numbers it (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`).
    pub index: usize,
    pub name: String,
    /// Device memory in MiB (unified memory on Apple Silicon).
    pub mem_mib: u64,
}

#[derive(Debug, Clone)]
pub struct Hardware {
    pub accel: Accel,
    pub gpus: Vec<Gpu>,
    pub cpus: usize,
    /// System memory in MiB, 0 when unknown.
    pub mem_mib: u64,
}

impl Hardware {
    pub fn gpu_indices(&self) -> Vec<usize> {
        self.gpus.iter().map(|g| g.index).collect()
    }

    /// A one-line description for logs.
    pub fn summary(&self) -> String {
        let gpus = if self.gpus.is_empty() {
            String::new()
        } else {
            let list: Vec<String> =
                self.gpus.iter().map(|g| format!("{}: {} ({} GiB)", g.index, g.name, g.mem_mib / 1024)).collect();
            format!(", GPUs [{}]", list.join(", "))
        };
        format!("{} ({} CPUs, {} GiB RAM{gpus})", self.accel, self.cpus, self.mem_mib / 1024)
    }
}

/// Detect the hardware. `force` (from `--accel`) skips detection of the accelerator kind
/// but still lists that kind's GPUs.
pub fn detect(force: Option<Accel>) -> Hardware {
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mem_mib = system_mem_mib();
    let cpu = Hardware { accel: Accel::Cpu, gpus: Vec::new(), cpus, mem_mib };
    let nvidia = || nvidia_gpus().filter(|g| !g.is_empty());
    let amd = || Some(amd_gpus(Path::new("/sys/class/drm"))).filter(|g| !g.is_empty());
    let found = match force {
        Some(Accel::Cpu) => return cpu,
        Some(Accel::Cuda) => nvidia().map(|g| (Accel::Cuda, g)),
        Some(Accel::Rocm) => amd().map(|g| (Accel::Rocm, g)),
        Some(Accel::Metal) => apple_gpu(mem_mib).map(|g| (Accel::Metal, g)),
        None => nvidia()
            .map(|g| (Accel::Cuda, g))
            .or_else(|| amd().map(|g| (Accel::Rocm, g)))
            .or_else(|| apple_gpu(mem_mib).map(|g| (Accel::Metal, g))),
    };
    match found {
        Some((accel, gpus)) => Hardware { accel, gpus, ..cpu },
        None => {
            if let Some(f) = force {
                tracing::warn!(accel = %f, "no GPU of the requested kind found; using the CPU");
            }
            cpu
        }
    }
}

fn nvidia_gpus() -> Option<Vec<Gpu>> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        tracing::warn!(stderr = %String::from_utf8_lossy(&out.stderr).trim(), "nvidia-smi failed");
        return None;
    }
    Some(parse_nvidia_smi(&String::from_utf8_lossy(&out.stdout)))
}

/// Lines of `index, name, memory.total` (MiB).
pub fn parse_nvidia_smi(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let mut f = line.split(',').map(str::trim);
            let index = f.next()?.parse().ok()?;
            let name = f.next()?.to_string();
            let mem_mib = f.next()?.parse().ok()?;
            Some(Gpu { index, name, mem_mib })
        })
        .collect()
}

/// AMD GPUs under a sysfs `drm` directory: `cardN/device/vendor` is `0x1002` and
/// `mem_info_vram_total` gives the memory. Numbered in card order, as ROCm does.
pub fn amd_gpus(drm: &Path) -> Vec<Gpu> {
    let Ok(entries) = std::fs::read_dir(drm) else { return Vec::new() };
    let mut cards: Vec<(usize, std::path::PathBuf)> = entries
        .filter_map(|e| {
            let e = e.ok()?;
            let name = e.file_name().into_string().ok()?;
            let n = name.strip_prefix("card")?.parse().ok()?;
            Some((n, e.path().join("device")))
        })
        .collect();
    cards.sort();
    let read = |p: &Path| std::fs::read_to_string(p).ok().map(|s| s.trim().to_string());
    let mut gpus = Vec::new();
    for (_, dev) in cards {
        if read(&dev.join("vendor")).as_deref() != Some("0x1002") {
            continue;
        }
        let Some(bytes) = read(&dev.join("mem_info_vram_total")).and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        let name = read(&dev.join("product_name"))
            .filter(|s| !s.is_empty())
            .or_else(|| read(&dev.join("device")).map(|id| format!("AMD GPU {id}")))
            .unwrap_or_else(|| "AMD GPU".into());
        gpus.push(Gpu { index: gpus.len(), name, mem_mib: bytes / (1024 * 1024) });
    }
    gpus
}

fn apple_gpu(mem_mib: u64) -> Option<Vec<Gpu>> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some(vec![Gpu { index: 0, name: "Apple Silicon".into(), mem_mib }])
    } else {
        None
    }
}

fn system_mem_mib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok())
            })
            .map(|kb| kb / 1024)
            .unwrap_or(0)
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_lines() {
        let gpus = parse_nvidia_smi("0, NVIDIA L40S, 46068\n1, NVIDIA L40S, 46068\nbad line\n");
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[1], Gpu { index: 1, name: "NVIDIA L40S".into(), mem_mib: 46068 });
    }

    #[test]
    fn amd_from_sysfs() {
        let dir = tempfile::tempdir().unwrap();
        let card = |n: &str, vendor: &str, vram: Option<u64>, product: Option<&str>| {
            let dev = dir.path().join(n).join("device");
            std::fs::create_dir_all(&dev).unwrap();
            std::fs::write(dev.join("vendor"), format!("{vendor}\n")).unwrap();
            std::fs::write(dev.join("device"), "0x744c\n").unwrap();
            if let Some(v) = vram {
                std::fs::write(dev.join("mem_info_vram_total"), v.to_string()).unwrap();
            }
            if let Some(p) = product {
                std::fs::write(dev.join("product_name"), p).unwrap();
            }
        };
        card("card1", "0x1002", Some(24 * 1024 * 1024 * 1024), None);
        card("card0", "0x10de", Some(1), None); // NVIDIA: skipped
        card("card2", "0x1002", Some(192 * 1024 * 1024 * 1024), Some("AMD Instinct MI300X"));
        card("card3", "0x1002", None, None); // no VRAM figure: skipped
        std::fs::create_dir_all(dir.path().join("card1-DP-1")).unwrap(); // connector: skipped
        let gpus = amd_gpus(dir.path());
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0], Gpu { index: 0, name: "AMD GPU 0x744c".into(), mem_mib: 24 * 1024 });
        assert_eq!(gpus[1].name, "AMD Instinct MI300X");
        assert_eq!(gpus[1].index, 1);
    }

    #[test]
    fn cpu_when_forced() {
        let hw = detect(Some(Accel::Cpu));
        assert_eq!(hw.accel, Accel::Cpu);
        assert!(hw.gpus.is_empty());
        assert!(hw.cpus >= 1);
    }
}
