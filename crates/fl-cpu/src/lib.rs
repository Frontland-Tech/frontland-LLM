//! What this machine's processor offers: instruction sets for kernel dispatch, and NUMA nodes.

/// Instruction-set level a CPU kernel is written for. Ordered: a processor runs every level up to its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Isa {
    /// No supported vector level (or not x86-64).
    Scalar,
    /// SSE4.2 and POPCNT: Nehalem, Westmere (Xeon X5670).
    Sse42,
    /// AVX2, FMA and F16C.
    Avx2,
    /// AVX-512 F, BW, VL and VNNI.
    Avx512Vnni,
}

impl Isa {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            macro_rules! has { ($($f:tt),*) => { $(std::arch::is_x86_feature_detected!($f))&&* } }
            if !has!("sse4.2", "popcnt") {
                return Isa::Scalar;
            }
            if !has!("avx2", "fma", "f16c") {
                return Isa::Sse42;
            }
            if !has!("avx512f", "avx512bw", "avx512vl", "avx512vnni") {
                return Isa::Avx2;
            }
            Isa::Avx512Vnni
        }
        #[cfg(not(target_arch = "x86_64"))]
        Isa::Scalar
    }

    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Sse42 => "SSE4.2",
            Isa::Avx2 => "AVX2",
            Isa::Avx512Vnni => "AVX-512 VNNI",
        }
    }
}

/// A NUMA node: its logical processors and memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: usize,
    pub cpus: Vec<usize>,
    pub memory_bytes: u64,
}

/// The NUMA nodes with processors, in id order. Empty where the system does not report them.
pub fn numa_nodes() -> Vec<Node> {
    let Ok(dir) = std::fs::read_dir("/sys/devices/system/node") else { return Vec::new() };
    let mut nodes: Vec<Node> = dir
        .flatten()
        .filter_map(|entry| {
            let id = entry.file_name().to_str()?.strip_prefix("node")?.parse().ok()?;
            let cpus = parse_cpu_list(&std::fs::read_to_string(entry.path().join("cpulist")).ok()?)?;
            let memory = std::fs::read_to_string(entry.path().join("meminfo")).unwrap_or_default();
            Some(Node { id, cpus, memory_bytes: parse_mem_total(&memory).unwrap_or(0) })
        })
        .filter(|n| !n.cpus.is_empty())
        .collect();
    nodes.sort_by_key(|n| n.id);
    nodes
}

/// Parses the kernel's list form, such as `0-5,12-17`.
fn parse_cpu_list(s: &str) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        cpus.extend(a.parse::<usize>().ok()?..=b.parse().ok()?);
    }
    Some(cpus)
}

fn parse_mem_total(s: &str) -> Option<u64> {
    let line = s.lines().find(|l| l.contains("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().rev().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// The processor's marketing name.
pub fn model_name() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("model name"))?;
    Some(line.split_once(':')?.1.split_whitespace().collect::<Vec<_>>().join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_kernel_formats() {
        // A dual X5670: each socket's hyper-threads are listed apart.
        assert_eq!(parse_cpu_list("0-2,12-13\n"), Some(vec![0, 1, 2, 12, 13]));
        assert_eq!(parse_cpu_list("3"), Some(vec![3]));
        assert_eq!(parse_cpu_list("\n"), Some(vec![]));
        assert_eq!(parse_cpu_list("a-b"), None);
        assert_eq!(parse_mem_total("Node 0 MemTotal:       49453056 kB\nNode 0 MemFree: 1 kB"), Some(49453056 << 10));
    }

    #[test]
    fn levels_are_ordered() {
        assert!(Isa::Scalar < Isa::Sse42 && Isa::Sse42 < Isa::Avx2 && Isa::Avx2 < Isa::Avx512Vnni);
    }
}
