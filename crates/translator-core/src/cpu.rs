use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

const CPU_SYSFS_DIR: &str = "/sys/devices/system/cpu";

/// The scheduler's per-core performance score (0..=1024), derived from the
/// vendor's per-microarchitecture rating and the max clock. Unlike the clock
/// alone, it separates big and little cores that run at the same frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CpuCapacity(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MaxFrequencyKhz(pub u32);

/// What the kernel says about one core. Either part can be missing: x86 has no
/// `cpu_capacity`, arm kernels before 4.10 lack it too, and emulators or
/// hotplugged-off cores on old kernels expose no cpufreq.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CoreSpeed {
    pub capacity: Option<CpuCapacity>,
    pub max_frequency: Option<MaxFrequencyKhz>,
}

/// A core's index as the kernel numbers it, used for affinity masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CoreId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuCluster {
    pub speed: CoreSpeed,
    /// Never empty.
    pub cores: Vec<CoreId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreClass {
    Performance,
    Efficiency,
}

/// Cores grouped by everything the kernel reports about their speed. When
/// there is more than one group the slowest is the efficiency one; cores the
/// kernel says nothing about sort below every reported group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// Fastest first, one entry per distinct speed, never empty.
    clusters: Vec<CpuCluster>,
}

/// How many threads an inference engine runs on. `Auto` uses every
/// performance core and none of the efficiency ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceThreads {
    Auto,
    Fixed(NonZeroUsize),
}

impl InferenceThreads {
    pub fn resolve(self, cpu: &CpuTopology) -> NonZeroUsize {
        match self {
            Self::Auto => cpu.performance_cores(),
            Self::Fixed(threads) => threads,
        }
    }
}

#[derive(Debug)]
pub enum CpuTopologyError {
    Io {
        path: PathBuf,
        error: std::io::Error,
    },
    Malformed {
        path: PathBuf,
        content: String,
    },
    NoCores,
}

impl fmt::Display for CpuTopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "reading {}: {error}", path.display()),
            Self::Malformed { path, content } => {
                write!(f, "unexpected content in {}: {content:?}", path.display())
            }
            Self::NoCores => write!(f, "the kernel lists no possible cores"),
        }
    }
}

impl std::error::Error for CpuTopologyError {}

impl CpuTopology {
    pub fn from_cores(
        cores: impl IntoIterator<Item = (CoreId, CoreSpeed)>,
    ) -> Result<Self, CpuTopologyError> {
        let cores_by_speed = cores.into_iter().fold(
            BTreeMap::<CoreSpeed, Vec<CoreId>>::new(),
            |mut grouped, (id, speed)| {
                grouped.entry(speed).or_default().push(id);
                grouped
            },
        );
        let clusters: Vec<CpuCluster> = cores_by_speed
            .into_iter()
            .rev()
            .map(|(speed, cores)| CpuCluster { speed, cores })
            .collect();
        if clusters.is_empty() {
            return Err(CpuTopologyError::NoCores);
        }
        Ok(Self { clusters })
    }

    pub fn clusters(&self) -> impl Iterator<Item = (CoreClass, &CpuCluster)> {
        let slowest = self.clusters.len() - 1;
        self.clusters
            .iter()
            .enumerate()
            .map(move |(index, cluster)| {
                let class = if index == slowest && slowest > 0 {
                    CoreClass::Efficiency
                } else {
                    CoreClass::Performance
                };
                (class, cluster)
            })
    }

    pub fn total_cores(&self) -> NonZeroUsize {
        let count = self
            .clusters
            .iter()
            .map(|cluster| cluster.cores.len())
            .sum();
        NonZeroUsize::new(count).expect("a topology holds at least one cluster")
    }

    pub fn performance_core_ids(&self) -> Vec<CoreId> {
        self.clusters()
            .filter(|(class, _)| *class == CoreClass::Performance)
            .flat_map(|(_, cluster)| cluster.cores.iter().copied())
            .collect()
    }

    /// The cores MNN's high-power mode pins `threads` workers to: whole
    /// clusters, fastest first, until there are at least as many cores as
    /// threads.
    pub fn fastest_core_ids(&self, threads: NonZeroUsize) -> Vec<CoreId> {
        self.clusters
            .iter()
            .fold(Vec::new(), |mut picked, cluster| {
                if picked.len() < threads.get() {
                    picked.extend(cluster.cores.iter().copied());
                }
                picked
            })
    }

    pub fn performance_cores(&self) -> NonZeroUsize {
        NonZeroUsize::new(self.performance_core_ids().len())
            .expect("the fastest cluster is always a performance one")
    }
}

impl fmt::Display for CpuTopology {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let clusters: Vec<String> = self
            .clusters()
            .map(|(class, cluster)| {
                let capacity = cluster
                    .speed
                    .capacity
                    .map_or("?".to_owned(), |capacity| capacity.0.to_string());
                let mhz = cluster
                    .speed
                    .max_frequency
                    .map_or("?".to_owned(), |frequency| (frequency.0 / 1000).to_string());
                format!(
                    "{}x(capacity={capacity} {mhz}MHz {class:?})",
                    cluster.cores.len()
                )
            })
            .collect();
        f.write_str(&clusters.join(" "))
    }
}

pub fn read_cpu_topology() -> Result<CpuTopology, CpuTopologyError> {
    read_cpu_topology_from(Path::new(CPU_SYSFS_DIR))
}

fn read_cpu_topology_from(cpu_dir: &Path) -> Result<CpuTopology, CpuTopologyError> {
    let possible_path = cpu_dir.join("possible");
    let possible = read_trimmed(&possible_path)?.ok_or_else(|| CpuTopologyError::Io {
        path: possible_path.clone(),
        error: std::io::ErrorKind::NotFound.into(),
    })?;
    let core_ids = parse_cpu_list(&possible).ok_or_else(|| CpuTopologyError::Malformed {
        path: possible_path,
        content: possible.clone(),
    })?;
    let cores = core_ids
        .into_iter()
        .map(|id| {
            Ok((
                CoreId(id),
                read_core_speed(&cpu_dir.join(format!("cpu{id}")))?,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    CpuTopology::from_cores(cores)
}

fn read_core_speed(core_dir: &Path) -> Result<CoreSpeed, CpuTopologyError> {
    Ok(CoreSpeed {
        capacity: read_number(&core_dir.join("cpu_capacity"))?.map(CpuCapacity),
        max_frequency: read_number(&core_dir.join("cpufreq/cpuinfo_max_freq"))?
            .map(MaxFrequencyKhz),
    })
}

/// Parses the kernel's cpulist format, e.g. `0-3,6-7` or `0`.
fn parse_cpu_list(list: &str) -> Option<Vec<u32>> {
    list.split(',')
        .map(|range| match range.split_once('-') {
            Some((first, last)) => Some((first.parse().ok()?..=last.parse().ok()?).collect()),
            None => Some(vec![range.parse().ok()?]),
        })
        .collect::<Option<Vec<Vec<u32>>>>()
        .map(|ranges| ranges.into_iter().flatten().collect())
}

fn read_number(path: &Path) -> Result<Option<u32>, CpuTopologyError> {
    let Some(content) = read_trimmed(path)? else {
        return Ok(None);
    };
    content
        .parse()
        .map(Some)
        .map_err(|_| CpuTopologyError::Malformed {
            path: path.to_path_buf(),
            content,
        })
}

fn read_trimmed(path: &Path) -> Result<Option<String>, CpuTopologyError> {
    match std::fs::read_to_string(path) {
        Ok(content) => Ok(Some(content.trim().to_owned())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(CpuTopologyError::Io {
            path: path.to_path_buf(),
            error,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn core(capacity: Option<u32>, mhz: Option<u32>) -> CoreSpeed {
        CoreSpeed {
            capacity: capacity.map(CpuCapacity),
            max_frequency: mhz.map(|mhz| MaxFrequencyKhz(mhz * 1000)),
        }
    }

    fn cores(count: usize, speed: CoreSpeed) -> impl Iterator<Item = CoreSpeed> {
        std::iter::repeat_n(speed, count)
    }

    fn performance_cores(all: impl IntoIterator<Item = CoreSpeed>) -> usize {
        let numbered = all
            .into_iter()
            .zip(0..)
            .map(|(speed, id)| (CoreId(id), speed));
        CpuTopology::from_cores(numbered)
            .unwrap()
            .performance_cores()
            .get()
    }

    #[test]
    fn picks_whole_fastest_clusters_until_every_thread_has_a_core() {
        let numbered = [(0, 400), (1, 400), (2, 870), (3, 870), (4, 1024)]
            .map(|(id, capacity)| (CoreId(id), core(Some(capacity), Some(2000))));
        let topology = CpuTopology::from_cores(numbered).unwrap();
        let picked = |threads| topology.fastest_core_ids(NonZeroUsize::new(threads).unwrap());
        assert_eq!(picked(1), vec![CoreId(4)]);
        assert_eq!(picked(2), vec![CoreId(4), CoreId(2), CoreId(3)]);
        assert_eq!(
            picked(4),
            vec![CoreId(4), CoreId(2), CoreId(3), CoreId(0), CoreId(1)]
        );
    }

    #[test]
    fn lists_the_ids_of_performance_cores() {
        let numbered = [(0, 400), (1, 400), (2, 1024), (3, 1024)]
            .map(|(id, capacity)| (CoreId(id), core(Some(capacity), Some(2000))));
        let topology = CpuTopology::from_cores(numbered).unwrap();
        assert_eq!(topology.performance_core_ids(), vec![CoreId(2), CoreId(3)]);
    }

    #[test]
    fn counts_every_cluster_above_the_slowest_as_performance() {
        // Snapdragon 888: 1x X1, 3x A78, 4x A55.
        let sd888 = cores(4, core(Some(448), Some(1804)))
            .chain(cores(3, core(Some(870), Some(2419))))
            .chain(cores(1, core(Some(1024), Some(2841))));
        assert_eq!(performance_cores(sd888), 4);
        // Helio G88: 2x A75, 6x A55.
        let g88 =
            cores(6, core(Some(400), Some(1800))).chain(cores(2, core(Some(1024), Some(2000))));
        assert_eq!(performance_cores(g88), 2);
    }

    #[test]
    fn separates_big_and_little_cores_at_the_same_clock_by_capacity() {
        // Helio P60: 4x A73 and 4x A53, both at 2.0 GHz.
        let p60 =
            cores(4, core(Some(1024), Some(2001))).chain(cores(4, core(Some(482), Some(2001))));
        assert_eq!(performance_cores(p60), 4);
    }

    #[test]
    fn separates_clusters_by_clock_when_the_kernel_reports_no_capacity() {
        let old_kernel = cores(4, core(None, Some(1300))).chain(cores(4, core(None, Some(1800))));
        assert_eq!(performance_cores(old_kernel), 4);
    }

    #[test]
    fn treats_cores_the_kernel_says_nothing_about_as_equal() {
        assert_eq!(performance_cores(cores(4, core(None, None))), 4);
        assert_eq!(performance_cores(cores(16, core(None, Some(5132)))), 16);
    }

    #[test]
    fn counts_only_described_cores_when_others_are_unplugged() {
        let partly_offline = cores(4, core(None, Some(1300))).chain(cores(4, core(None, None)));
        assert_eq!(performance_cores(partly_offline), 4);
    }

    #[test]
    fn rejects_an_empty_topology() {
        assert!(matches!(
            CpuTopology::from_cores(Vec::new()),
            Err(CpuTopologyError::NoCores)
        ));
    }

    #[test]
    fn parses_kernel_cpu_lists() {
        assert_eq!(parse_cpu_list("0"), Some(vec![0]));
        assert_eq!(parse_cpu_list("0-3"), Some(vec![0, 1, 2, 3]));
        assert_eq!(parse_cpu_list("0-1,4-5"), Some(vec![0, 1, 4, 5]));
        assert_eq!(parse_cpu_list("0-"), None);
    }

    fn write(path: &Path, content: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("{content}\n")).unwrap();
    }

    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cpu-topology-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn reads_a_modern_arm_sysfs() {
        let dir = scratch_dir("modern");
        write(&dir.join("possible"), "0-3");
        for (id, capacity, khz) in [
            (0, 400, 1_800_000),
            (1, 400, 1_800_000),
            (2, 1024, 2_000_000),
            (3, 1024, 2_000_000),
        ] {
            write(
                &dir.join(format!("cpu{id}/cpu_capacity")),
                &capacity.to_string(),
            );
            write(
                &dir.join(format!("cpu{id}/cpufreq/cpuinfo_max_freq")),
                &khz.to_string(),
            );
        }
        let topology = read_cpu_topology_from(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            topology.to_string(),
            "2x(capacity=1024 2000MHz Performance) 2x(capacity=400 1800MHz Efficiency)"
        );
    }

    #[test]
    fn reads_an_android_6_emulator_sysfs_without_cpufreq_or_capacity() {
        let dir = scratch_dir("android6");
        write(&dir.join("possible"), "0-3");
        for id in 0..4 {
            std::fs::create_dir_all(dir.join(format!("cpu{id}"))).unwrap();
        }
        let topology = read_cpu_topology_from(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(topology.performance_cores().get(), 4);
    }
}
