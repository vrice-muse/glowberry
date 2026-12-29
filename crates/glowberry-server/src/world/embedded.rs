//! A world folder owned entirely by the host. Only the IO workers see the
//! working copy. The host can export a checkpoint or take the final save.

#[cfg(all(test, feature = "embedded"))]
pub(crate) use super::storage::save_bytes;
use super::*;
#[cfg(all(test, feature = "embedded"))]
pub(crate) use jobs::HEADER;
pub(super) mod jobs;
mod transfer;
use crate::player_data::Statistics;
use glowberry_anvil::region::MemoryRegion;
use glowberry_nbt::{Compound, Limits, Tag};
pub use jobs::{WorldgenJob, WorldgenReply, WorldgenWorker};
use std::sync::{Mutex, MutexGuard};

/// World-relative file names use forward slashes on every platform.
pub type WorldFiles = HashMap<String, Vec<u8>>;

/// Loads one region file the host holds outside the embedded world
/// (region paging, 2026-12-27). Called synchronously on the game
/// thread, with the store locked, when a chunk in a
/// persisted-but-not-resident region is first read or written; it
/// must not re-enter the embedded server. Returning None for a path
/// the host declared persisted is a storage error, never a licence
/// to regenerate.
pub type RegionLoader = std::sync::Arc<dyn Fn(&str) -> Option<Vec<u8>> + Send + Sync>;

/// Region paging configuration: which `.mca` paths the host already
/// holds in its own storage, how to page one in, and the resident
/// region byte budget clean regions are evicted down to (0 disables
/// eviction). Non-region files always stay resident; they are small.
#[derive(Default)]
pub(crate) struct Paging {
    pub persisted: HashSet<String>,
    pub loader: Option<RegionLoader>,
    pub budget_bytes: usize,
}

struct ResidentRegion {
    region: MemoryRegion,
    /// Changed since the host last persisted it (or never persisted).
    /// Dirty regions are never evicted: the host copy is stale.
    dirty: bool,
    last_used: u64,
}

#[derive(Default)]
struct Store {
    external_worldgen: Option<u64>,
    files: WorldFiles,
    regions: HashMap<String, ResidentRegion>,
    /// `.mca` paths known to exist in host storage. A resident clean
    /// region in this set can be dropped and paged back in identical;
    /// a snapshot omits it and the host keeps its stored copy.
    persisted_regions: HashSet<String>,
    loader: Option<RegionLoader>,
    region_budget_bytes: usize,
    access_seq: u64,
    page_ins: u64,
    evictions: u64,
    /// Last failed page-in per path (access_seq), so a corrupt or
    /// missing region in view does not re-read host storage for
    /// every chunk request. Retried after 1000 further accesses.
    page_in_failures: HashMap<String, u64>,
    error: Option<String>,
}

/// World is Send for the standalone game thread. Here the dimensions all
/// run on the caller's thread and no two accesses can overlap.
#[derive(Clone, Default)]
pub(crate) struct Files(Arc<Mutex<Store>>);

const SETTINGS: &str = "data/minecraft/world_gen_settings.dat";
const CLOCKS: &str = "data/minecraft/world_clocks.dat";
const WEATHER: &str = "data/minecraft/weather.dat";
const RULES: &str = "data/minecraft/game_rules.dat";

fn dimension_path(dimension: Dimension, path: &str) -> String {
    let (namespace, name) = dimension.id().split_once(':').unwrap();
    format!("dimensions/{namespace}/{name}/{path}")
}

fn player_path(uuid: u128) -> String {
    format!("players/data/{}.dat", uuid::Uuid::from_u128(uuid))
}

impl Files {
    pub(super) fn external_worldgen(&self) -> Option<u64> {
        self.store().external_worldgen
    }

    pub(crate) fn with_paging(
        files: WorldFiles,
        external_worldgen: Option<u64>,
        paging: Paging,
    ) -> Self {
        Self(Arc::new(Mutex::new(Store {
            files,
            external_worldgen,
            persisted_regions: paging.persisted,
            loader: paging.loader,
            region_budget_bytes: paging.budget_bytes,
            ..Store::default()
        })))
    }

    fn store(&self) -> MutexGuard<'_, Store> {
        self.0.try_lock().expect("one owner of the embedded world")
    }

    /// Resident files for a host checkpoint. Clean regions the host
    /// already holds are omitted (paging): the host keeps its stored
    /// copy, so absence means "unchanged", not "deleted". Region
    /// files are never deleted by the core, which is what makes that
    /// reading safe.
    pub(crate) fn snapshot(&self) -> Result<WorldFiles, String> {
        let store = self.store();
        if let Some(error) = &store.error {
            return Err(error.clone());
        }
        let mut files = store.files.clone();
        for (path, resident) in &store.regions {
            if resident.dirty || !store.persisted_regions.contains(path) {
                files.insert(path.clone(), resident.region.to_bytes());
            }
        }
        Ok(files)
    }

    /// Paths a snapshot would carry, sorted, without copying any file
    /// data. Pair with `snapshot_file` to stream a checkpoint one file
    /// at a time: materialising every dirty region at once (the
    /// `snapshot` form) spikes the host heap by the whole dirty set,
    /// which on a memory-capped host can kill the instance mid-save.
    /// The caller must not tick the game between listing and reading
    /// the files, or the set can change under it.
    pub(crate) fn snapshot_paths(&self) -> Result<Vec<String>, String> {
        let store = self.store();
        if let Some(error) = &store.error {
            return Err(error.clone());
        }
        let mut paths: Vec<String> = store.files.keys().cloned().collect();
        for (path, resident) in &store.regions {
            if (resident.dirty || !store.persisted_regions.contains(path))
                && !store.files.contains_key(path)
            {
                paths.push(path.clone());
            }
        }
        paths.sort();
        Ok(paths)
    }

    /// One file of a streamed snapshot (see `snapshot_paths`). A dirty
    /// or never-persisted resident region wins over a same-path entry
    /// in `files`, matching `snapshot`.
    pub(crate) fn snapshot_file(&self, path: &str) -> Option<Vec<u8>> {
        let store = self.store();
        if let Some(resident) = store.regions.get(path) {
            if resident.dirty || !store.persisted_regions.contains(path) {
                return Some(resident.region.to_bytes());
            }
        }
        store.files.get(path).cloned()
    }

    /// The host persisted a snapshot: every `.mca` path in it now
    /// exists in host storage, resident copies of those paths are
    /// clean, and clean regions over budget are evicted.
    pub(crate) fn mark_persisted(&self, paths: &[String]) {
        let mut store = self.store();
        for path in paths {
            if path.ends_with(".mca") {
                store.persisted_regions.insert(path.clone());
                store.page_in_failures.remove(path);
                if let Some(resident) = store.regions.get_mut(path) {
                    resident.dirty = false;
                }
                // Legacy restore bytes for an untouched region: the
                // host copy exists now, so drop the resident bytes
                // instead of bypassing paging for the DO's life.
                store.files.remove(path);
            }
        }
        store.evict_clean(0);
    }

    /// Change the clean-region budget live and evict down to it now
    /// (memory-pressure purge). Dirty regions still never evict: the
    /// host must snapshot them clean first. A smaller budget trades
    /// page-in thrash for residency, which a memory-capped host may
    /// prefer over being killed.
    pub(crate) fn set_region_budget(&self, budget_bytes: usize) {
        let mut store = self.store();
        store.region_budget_bytes = budget_bytes;
        store.evict_clean(0);
    }

    /// (resident bytes, dirty bytes, resident regions, persisted
    /// regions, page-ins, evictions) for host metrics.
    pub(crate) fn region_stats(&self) -> (usize, usize, usize, usize, u64, u64) {
        let store = self.store();
        let mut resident = 0;
        let mut dirty = 0;
        for region in store.regions.values() {
            let bytes = region.region.resident_bytes();
            resident += bytes;
            if region.dirty {
                dirty += bytes;
            }
        }
        (
            resident,
            dirty,
            store.regions.len(),
            store.persisted_regions.len(),
            store.page_ins,
            store.evictions,
        )
    }

    /// The whole world folder, paging every persisted region back in.
    pub(crate) fn finish(self) -> Result<WorldFiles, String> {
        let Store {
            mut files,
            regions,
            persisted_regions,
            loader,
            error,
            ..
        } = Arc::into_inner(self.0)
            .expect("every dimension has closed")
            .into_inner()
            .unwrap();
        if let Some(error) = error {
            return Err(error);
        }
        for path in &persisted_regions {
            if !regions.contains_key(path) && !files.contains_key(path) {
                let bytes = loader
                    .as_ref()
                    .and_then(|load| load(path))
                    .ok_or_else(|| format!("paged region {path} missing from host storage"))?;
                files.insert(path.clone(), bytes);
            }
        }
        for (path, resident) in regions {
            files.insert(path, resident.region.to_bytes());
        }
        Ok(files)
    }

    pub(super) fn file(&self, path: &str) -> Option<Vec<u8>> {
        self.store().files.get(path).cloned()
    }

    pub(super) fn set_file(&self, path: &str, bytes: Vec<u8>) {
        self.store().files.insert(path.to_owned(), bytes);
    }

    pub(super) fn paths(&self) -> Vec<String> {
        self.store().files.keys().cloned().collect()
    }

    fn root(&self, path: &str) -> Result<Option<Compound>, String> {
        let store = self.store();
        let Some(bytes) = store.files.get(path) else {
            return Ok(None);
        };
        glowberry_nbt::read_disk_gzip(bytes.as_slice(), Limits::level_data())
            .map_err(|e| format!("{path}: {e}"))?
            .1
            .into_compound()
            .map(Some)
            .ok_or_else(|| format!("{path} has no root compound"))
    }

    fn data(&self, path: &str) -> Result<Option<Compound>, String> {
        let Some(mut root) = self.root(path)? else {
            return Ok(None);
        };
        if root.int("DataVersion") != Some(WORLD_VERSION) {
            return Err(format!("unsupported version of {path}"));
        }
        root.remove("data")
            .and_then(Tag::into_compound)
            .map(Some)
            .ok_or_else(|| format!("missing data in {path}"))
    }

    fn write(&self, path: impl Into<String>, root: Compound) {
        let mut bytes = Vec::new();
        match glowberry_nbt::write_disk_gzip(&mut bytes, "", &Tag::compound(root)) {
            Ok(()) => {
                self.store().files.insert(path.into(), bytes);
            }
            Err(e) => self.store().error = Some(e.to_string()),
        }
    }

    fn write_data(&self, path: &str, data: Compound) {
        self.write(
            path,
            Compound::new()
                .with("DataVersion", WORLD_VERSION)
                .with("data", data),
        );
    }

    fn last_map_id(&self) -> Result<i32, String> {
        let dir = maps::DIRECTORY;
        let counter = self
            .data(&format!("{dir}/last_id.dat"))?
            .and_then(|data| data.int("map"))
            .unwrap_or(-1);
        let prefix = format!("{dir}/");
        Ok(self
            .store()
            .files
            .keys()
            .filter_map(|path| maps::file_id(path.strip_prefix(&prefix)?))
            .fold(counter, i32::max))
    }

    pub(super) fn map_file(&self, id: i32) -> Option<maps::MapFile> {
        let data = self.data(&format!("{}/{id}.dat", maps::DIRECTORY)).ok()??;
        maps::MapFile::decode(data)
    }

    pub(super) fn save_level(&self, file: LevelFile) {
        match file {
            LevelFile::Sequences(data) => self.write_data(sequences::FILE, data),
            LevelFile::SavedData(path, data) => self.write_data(path, data),
            LevelFile::CommandStorage(path, data) => self.write_data(&path, data),
            LevelFile::Trader(data) => self.write_data(super::trader::FILE, data),
            LevelFile::EndFight(data) => self.write_data(dragon_fight::FILE, *data),
            LevelFile::Maps(save) => {
                let dir = maps::DIRECTORY;
                for id in save.first..=save.last {
                    self.write_data(&format!("{dir}/{id}.dat"), save.data());
                }
                if save.allocate {
                    self.write_data(&format!("{dir}/last_id.dat"), save.counter());
                }
            }
            LevelFile::Level(level) => {
                self.write("level.dat", Compound::new().with("Data", level.data))
            }
            LevelFile::GameRules(rules) => self.write_data(RULES, rules.data),
            LevelFile::Clocks(clocks) => self.write_data(CLOCKS, clocks.data),
            LevelFile::Weather(weather) => self.write_data(WEATHER, weather.to_data()),
        }
    }

    pub(super) fn save_dimension_data(&self, dimension: Dimension, file: &str, data: Compound) {
        self.write_data(&dimension_path(dimension, file), data);
    }

    pub(super) fn save_portals(&self, dimension: Dimension, blocks: Vec<i32>) {
        self.write(
            dimension_path(dimension, "data/glowberry/portals.dat"),
            Compound::new().with("blocks", Tag::int_array(blocks)),
        );
    }

    pub(super) fn player(&self, uuid: u128) -> Result<Option<PlayerData>, String> {
        Ok(self
            .root(&player_path(uuid))?
            .map(|data| PlayerData { data }))
    }

    pub(super) fn statistics(&self, uuid: u128) -> Statistics {
        Statistics::decode(Ok(self
            .store()
            .files
            .get(&Statistics::path(uuid))
            .map(Vec::as_slice)))
    }

    pub(super) fn advancements(&self, uuid: u128) -> Box<crate::advancements::Saved> {
        use crate::advancements::Saved;
        Box::new(Saved::decode(Ok(self
            .store()
            .files
            .get(&Saved::path(uuid))
            .map(Vec::as_slice))))
    }
    pub(super) fn save_player(
        &self,
        uuid: u128,
        player: PlayerData,
        statistics: Statistics,
        advancements: crate::advancements::Saved,
    ) {
        self.write(player_path(uuid), player.data);
        let mut store = self.store();
        if let Some(bytes) = advancements.encode() {
            store
                .files
                .insert(crate::advancements::Saved::path(uuid), bytes);
        }
        let path = Statistics::path(uuid);
        match statistics.merge(store.files.get(&path).map(Vec::as_slice)) {
            Ok(Some(bytes)) => {
                store.files.insert(path, bytes);
            }
            Ok(None) => {}
            Err(e) => store.error = Some(format!("saving {path}: {e}")),
        }
    }

    pub(super) fn read_chunk(
        &self,
        dimension: Dimension,
        entities: bool,
        x: i32,
        z: i32,
    ) -> glowberry_anvil::Result<Option<Vec<u8>>> {
        let mut store = self.store();
        let Some((region, files, dir)) = store.region(dimension, entities, x, z, false, false)?
        else {
            return Ok(None);
        };
        region.read(x, z, || {
            files
                .get(&format!("{dir}/c.{x}.{z}.mcc"))
                .cloned()
                .ok_or(std::io::ErrorKind::NotFound.into())
        })
    }

    pub(super) fn write_chunk(
        &self,
        dimension: Dimension,
        entities: bool,
        x: i32,
        z: i32,
        nbt: Option<&[u8]>,
    ) -> glowberry_anvil::Result<()> {
        let now = crate::host::system_time()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as u32;
        let mut store = self.store();
        let Some((region, files, dir)) =
            store.region(dimension, entities, x, z, nbt.is_some(), true)?
        else {
            return Ok(());
        };
        let external = format!("{dir}/c.{x}.{z}.mcc");
        match region.replace(x, z, now, nbt) {
            Some(bytes) => files.insert(external, bytes),
            None => files.remove(&external),
        };
        Ok(())
    }
}

impl Store {
    fn resident_region_bytes(&self) -> usize {
        self.regions
            .values()
            .map(|resident| resident.region.resident_bytes())
            .sum()
    }

    /// Evict least-recently-used clean regions until resident region
    /// bytes plus `incoming` fit the budget. Dirty regions and regions
    /// the host does not hold are never evicted, so the budget is a
    /// soft cap while exploration dirties regions faster than the
    /// host snapshots them.
    fn evict_clean(&mut self, incoming: usize) {
        if self.region_budget_bytes == 0 {
            return;
        }
        while self.resident_region_bytes() + incoming > self.region_budget_bytes {
            let victim = self
                .regions
                .iter()
                .filter(|(path, resident)| {
                    !resident.dirty && self.persisted_regions.contains(*path)
                })
                .min_by_key(|(_, resident)| resident.last_used)
                .map(|(path, _)| path.clone());
            let Some(victim) = victim else { break };
            self.regions.remove(&victim);
            self.evictions += 1;
        }
    }

    fn region(
        &mut self,
        dimension: Dimension,
        entities: bool,
        x: i32,
        z: i32,
        create: bool,
        write: bool,
    ) -> glowberry_anvil::Result<Option<(&mut MemoryRegion, &mut WorldFiles, String)>> {
        let dir = dimension_path(dimension, if entities { "entities" } else { "region" });
        let path = format!("{dir}/r.{}.{}.mca", x >> 5, z >> 5);
        self.access_seq += 1;
        let seq = self.access_seq;
        if !self.regions.contains_key(&path) {
            // Page in: resident file bytes first (legacy restore),
            // then host storage for a declared persisted region, then
            // a fresh region for a write. A declared region the host
            // cannot produce is an error, not empty terrain.
            let (region, dirty) = if let Some(bytes) = self.files.get(&path) {
                // A zero-byte region file is vanilla's empty region.
                let region = if bytes.is_empty() {
                    MemoryRegion::default()
                } else {
                    MemoryRegion::from_bytes(bytes)?
                };
                self.files.remove(&path);
                (region, true)
            } else if self.persisted_regions.contains(&path) {
                if let Some(&failed_at) = self.page_in_failures.get(&path) {
                    if seq.saturating_sub(failed_at) < 1000 {
                        return Err(glowberry_anvil::Error::Corrupt(format!(
                            "paged region {path} missing from host storage"
                        )));
                    }
                }
                let loaded = self.loader.as_ref().and_then(|load| load(&path));
                let Some(bytes) = loaded else {
                    self.page_in_failures.insert(path.clone(), seq);
                    return Err(glowberry_anvil::Error::Corrupt(format!(
                        "paged region {path} missing from host storage"
                    )));
                };
                self.page_ins += 1;
                self.page_in_failures.remove(&path);
                let region = if bytes.is_empty() {
                    MemoryRegion::default()
                } else {
                    MemoryRegion::from_bytes(&bytes)?
                };
                (region, false)
            } else if create {
                (MemoryRegion::default(), true)
            } else {
                return Ok(None);
            };
            self.evict_clean(region.resident_bytes());
            self.regions.insert(
                path.clone(),
                ResidentRegion {
                    region,
                    dirty,
                    last_used: seq,
                },
            );
        }
        let resident = self.regions.get_mut(&path).expect("just inserted");
        resident.last_used = seq;
        if write {
            resident.dirty = true;
        }
        Ok(Some((&mut resident.region, &mut self.files, dir)))
    }
}

impl World {
    pub(crate) fn take_worldgen_job(&mut self, peaceful: bool) -> Option<WorldgenJob> {
        self.io.take_job(peaceful)
    }

    pub(crate) fn complete_worldgen_job(&mut self, bytes: &[u8]) -> bool {
        self.io.complete_job(bytes)
    }

    pub(crate) fn has_worldgen_loans(&self) -> bool {
        self.io.has_loans()
    }

    pub(crate) fn snapshot_partials(&mut self, files: &Files) -> Result<(), String> {
        self.io.snapshot_partials(files, self.dimension)
    }

    pub(crate) fn complete_login(&mut self) {
        let read = self.io.joining_player();
        self.state_mut().players_read.push(read);
    }

    pub(crate) fn is_embedded(&self) -> bool {
        self.io.is_inline()
    }

    pub(crate) fn embedded(
        config: &Config,
        files: Files,
        mut game_rules: GameRules,
    ) -> Result<Self, String> {
        let (level, generators, game_rules, clocks, weather) =
            if let Some(mut root) = files.root("level.dat")? {
                let data = root
                    .remove("Data")
                    .and_then(Tag::into_compound)
                    .ok_or("missing level data")?;
                let level = LevelData { data };
                if level.data_version() != Some(WORLD_VERSION) {
                    return Err("unsupported embedded world version".into());
                }
                let dir = Path::new("embedded world");
                crate::packs::check_features(dir, &level)?;
                let settings = WorldGenSettings {
                    data: files
                        .data(SETTINGS)?
                        .ok_or_else(|| format!("missing {SETTINGS}"))?,
                    data_version: WORLD_VERSION,
                };
                let generators = Generators::saved(&settings)
                    .map_err(|e| format!("can't open {}: {e}", dir.display()))?;
                (
                    level,
                    generators,
                    match files.data(RULES)? {
                        Some(data) => GameRules {
                            data,
                            data_version: WORLD_VERSION,
                        },
                        None => GameRules::new(WORLD_VERSION),
                    },
                    match files.data(CLOCKS)? {
                        Some(data) => WorldClocks {
                            data,
                            data_version: WORLD_VERSION,
                        },
                        None => WorldClocks::new(WORLD_VERSION),
                    },
                    match files.data(WEATHER)? {
                        Some(data) => WeatherData::from_data(&data, WORLD_VERSION),
                        None => WeatherData::new(WORLD_VERSION),
                    },
                )
            } else {
                if !files.store().files.is_empty() {
                    return Err("missing level.dat".into());
                }
                let seed = config.seed.expect("embedded seed");
                let (generators, settings) = new_generators(config, seed)?;
                let level = generators.new_level("world", config, &settings);
                files.write_data(SETTINGS, settings.data);
                let mut clocks = WorldClocks::new(WORLD_VERSION);
                if generators.is_debug() {
                    debug::stand_still(&mut game_rules, &mut clocks);
                }
                (
                    level,
                    generators,
                    game_rules,
                    clocks,
                    WeatherData::new(WORLD_VERSION),
                )
            };
        let Generators {
            terrain,
            sources,
            seed,
            structures,
        } = generators;
        Self::in_memory(
            files,
            Dimension::Overworld,
            terrain,
            seed,
            Arc::new(MobRegistry::vanilla()),
            Arc::new(crate::block::Rules::vanilla()),
            Homes::new(Dimension::Overworld),
        )
        .with_level(
            level,
            (sources, seed, structures),
            game_rules,
            (clocks, weather),
            config.max_world_size,
        )
    }

    fn with_level(
        mut self,
        level: LevelData,
        (sources, seed, generate_structures): (preset::Sources, i64, bool),
        game_rules: GameRules,
        (clocks, weather): (WorldClocks, WeatherData),
        max_world_size: i32,
    ) -> Result<Self, String> {
        let spawn = level.spawn().ok_or("missing spawn")?;
        let rain_level = if weather.raining { 1.0 } else { 0.0 };
        let thunder_level = if weather.thundering { 1.0 } else { 0.0 };
        self.time = level.time();
        let (sequences, save_sequences) =
            sequences::load(self.io.files().expect("inline IO").data(sequences::FILE));
        let (clocks, clocks_extra) = Self::load_clock_states(clocks);
        let overworld_clock_id = Dimension::Overworld
            .default_clock_id()
            .expect("overworld has default clock") as usize;
        self.state = Some(Box::new(LevelState {
            improved_carts: crate::packs::improved_carts(&level),
            seed,
            spawn,
            flat: sources[0].is_flat(),
            debug: sources[0] == Source::Debug,
            bonus_chest: bonus_chest::planned(&level),
            others: preset::others(sources),
            generate_structures,
            #[cfg(not(target_arch = "wasm32"))]
            worldgen_threads: 0,
            fluid_sources: fluid::Sources::from_rules(&game_rules),
            game_rules,
            sky_darken: sky::darken(
                clocks[overworld_clock_id].total_ticks,
                rain_level,
                thunder_level,
            ),
            clocks,
            clocks_extra,
            overworld_clock_id,
            weather,
            structures: structures::Shelf::new(self.io.requests()),
            storage: {
                let files = self.io.files().expect("inline IO");
                let names: Vec<_> = files
                    .store()
                    .files
                    .keys()
                    .filter_map(|key| {
                        key.strip_prefix("data/")?
                            .strip_suffix("/command_storage.dat")
                            .map(str::to_owned)
                    })
                    .collect();
                super::command_storage::Storage::load(names.into_iter(), |path| files.data(path))
            },
            board: super::scoreboard::Board::load(|path| {
                self.io.files().expect("inline IO").data(path)
            }),
            border_time: [self.time; 3],
            borders: super::border::Border::load(self.time, max_world_size, |path| {
                self.io.files().expect("inline IO").data(path)
            }),
            trader: super::trader::TraderClock::load(
                self.io
                    .files()
                    .expect("inline IO")
                    .data(super::trader::FILE),
            ),
            schedule: super::schedule::Schedule::load(
                self.io
                    .files()
                    .expect("inline IO")
                    .data(super::schedule::FILE),
            ),
            // An embedded world has no packs.
            functions: Default::default(),
            rain_level,
            thunder_level,
            players_read: Vec::new(),
            sequences,
            save_sequences,
            sequences_changed: false,
            held_sequences: Default::default(),
            stopwatches: super::stopwatches::Stopwatches::load(
                self.io
                    .files()
                    .expect("inline IO")
                    .data(super::stopwatches::FILE),
            ),
            maps: Maps::new(
                self.io
                    .files()
                    .expect("inline IO")
                    .last_map_id()
                    .unwrap_or_else(|error| {
                        // As natively: exhaust the id space rather than risk a collision.
                        tracing::warn!(%error, "cannot read map ids, disabling map extension");
                        i32::MAX
                    }),
                self.io.requests(),
            ),
            files: self.io.requests(),
            #[cfg(not(target_arch = "wasm32"))]
            _lock: None,
            level,
            packs: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            mods: Path::new(crate::packs::MODS_DIR).into(),
            #[cfg(not(target_arch = "wasm32"))]
            pack_entries: None,
        }));
        self.difficulty_changed(self.difficulty());
        Ok(self)
    }

    pub(super) fn embedded_forced(files: &Files, dimension: Dimension) -> forced::Forced {
        files
            .data(&dimension_path(dimension, forced::FILE))
            .ok()
            .flatten()
            .map(|data| forced::Forced::decode(&data))
            .unwrap_or_default()
    }

    pub(super) fn in_memory(
        files: Files,
        dimension: Dimension,
        terrain: Terrain,
        seed: i64,
        mobs: Arc<MobRegistry>,
        rules: Arc<crate::block::Rules>,
        homes: Homes,
    ) -> Self {
        let overworld = terrain.overworld();
        let sea_level = terrain.sea_level();
        let staged = terrain.staged();
        let portals = files
            .root(&dimension_path(dimension, "data/glowberry/portals.dat"))
            .ok()
            .flatten()
            .and_then(|data| data.int_array("blocks").map(portals::Portals::from_blocks))
            .unwrap_or_default();
        let lodestones = files
            .data(&dimension_path(dimension, lodestones::FILE))
            .ok()
            .flatten()
            .map(|data| lodestones::Lodestones::decode(&data))
            .unwrap_or_default();
        let forced = Self::embedded_forced(&files, dimension);
        let claims = files
            .data(&dimension_path(dimension, claims::FILE))
            .ok()
            .flatten()
            .map(|data| claims::Claims::decode(&data))
            .unwrap_or_default();
        let raids = files
            .data(&dimension_path(dimension, raids::FILE))
            .ok()
            .flatten()
            .map(|data| raids::Raids::decode(&data))
            .unwrap_or_default();
        let fight = (dimension == Dimension::End)
            .then(|| Fight::load(files.data(dragon_fight::FILE), seed))
            .flatten();
        let io = Io::in_memory(files, dimension, terrain, seed, mobs.clone(), homes.clone());
        let mut world = Self::empty(
            dimension,
            #[cfg(not(target_arch = "wasm32"))]
            PathBuf::new(),
            io,
            mobs,
            rules,
            portals,
            homes,
        );
        world.claims = claims;
        world.raids = raids;
        world.lodestones = lodestones;
        world.forced = forced;
        world.fight = fight;
        world.overworld = overworld;
        world.staged = staged;
        world.sea_level = sea_level;
        world
    }
}

#[cfg(test)]
mod paging_tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    const REGION: &str = "dimensions/minecraft/overworld/region/r.0.0.mca";
    const REGION2: &str = "dimensions/minecraft/overworld/region/r.1.0.mca";

    fn host_storage() -> Arc<StdMutex<WorldFiles>> {
        Arc::new(StdMutex::new(WorldFiles::new()))
    }

    fn loader(storage: &Arc<StdMutex<WorldFiles>>) -> RegionLoader {
        let storage = storage.clone();
        Arc::new(move |path| storage.lock().unwrap().get(path).cloned())
    }

    #[test]
    fn paged_region_pages_in_evicts_and_snapshot_omits_clean() {
        // Seed host storage with one region holding chunk (0,0).
        let storage = host_storage();
        let seed = Files::with_paging(WorldFiles::new(), None, Paging::default());
        seed.write_chunk(Dimension::Overworld, false, 0, 0, Some(b"chunk-a"))
            .unwrap();
        let seeded = seed.finish().unwrap();
        storage.lock().unwrap().extend(seeded);

        // Restore with only the manifest: nothing resident until read.
        let files = Files::with_paging(
            WorldFiles::new(),
            None,
            Paging {
                persisted: [REGION.to_owned()].into_iter().collect(),
                loader: Some(loader(&storage)),
                // One region (~8 KiB header + record) fits; two do not.
                budget_bytes: 12 * 1024,
            },
        );
        assert_eq!(files.region_stats().2, 0);
        let read = files.read_chunk(Dimension::Overworld, false, 0, 0).unwrap();
        assert_eq!(read.as_deref(), Some(b"chunk-a".as_slice()));
        assert_eq!(files.region_stats().4, 1, "one page-in");

        // Clean persisted region is omitted from a snapshot.
        let snap = files.snapshot().unwrap();
        assert!(!snap.contains_key(REGION), "clean region omitted");

        // Writing a chunk in a second region dirties it; the clean
        // first region evicts to make room, the dirty one stays.
        files
            .write_chunk(Dimension::Overworld, false, 32, 0, Some(b"chunk-b"))
            .unwrap();
        let stats = files.region_stats();
        assert_eq!(stats.2, 1, "clean region evicted, dirty kept");
        assert!(stats.5 >= 1, "eviction counted");

        // Snapshot now carries only the dirty region; ack makes it
        // clean and persisted, and it pages back in after eviction.
        let snap = files.snapshot().unwrap();
        assert!(snap.contains_key(REGION2));
        assert!(!snap.contains_key(REGION));
        storage.lock().unwrap().extend(snap.clone());
        files.mark_persisted(&snap.keys().cloned().collect::<Vec<_>>());
        assert_eq!(files.region_stats().1, 0, "no dirty bytes after ack");
        let read = files.read_chunk(Dimension::Overworld, false, 0, 0).unwrap();
        assert_eq!(read.as_deref(), Some(b"chunk-a".as_slice()));
    }

    #[test]
    fn budget_cut_evicts_clean_keeps_dirty() {
        // Memory-pressure purge: cutting the budget live evicts clean
        // persisted regions at once, but a dirty region (host copy
        // stale) stays resident until a snapshot cleans it.
        let storage = host_storage();
        let seed = Files::with_paging(WorldFiles::new(), None, Paging::default());
        seed.write_chunk(Dimension::Overworld, false, 0, 0, Some(b"chunk-a"))
            .unwrap();
        storage.lock().unwrap().extend(seed.finish().unwrap());

        let files = Files::with_paging(
            WorldFiles::new(),
            None,
            Paging {
                persisted: [REGION.to_owned()].into_iter().collect(),
                loader: Some(loader(&storage)),
                budget_bytes: 64 * 1024,
            },
        );
        files.read_chunk(Dimension::Overworld, false, 0, 0).unwrap();
        files
            .write_chunk(Dimension::Overworld, false, 32, 0, Some(b"chunk-b"))
            .unwrap();
        assert_eq!(files.region_stats().2, 2, "clean + dirty resident");

        files.set_region_budget(1);
        let stats = files.region_stats();
        assert_eq!(stats.2, 1, "clean evicted, dirty kept");
        assert!(stats.1 > 0, "dirty bytes remain until snapshot");
        // The evicted clean region pages back in identical.
        let read = files.read_chunk(Dimension::Overworld, false, 0, 0).unwrap();
        assert_eq!(read.as_deref(), Some(b"chunk-a".as_slice()));
    }

    #[test]
    fn streamed_snapshot_matches_bulk_snapshot() {
        let storage = host_storage();
        let seed = Files::with_paging(WorldFiles::new(), None, Paging::default());
        seed.write_chunk(Dimension::Overworld, false, 0, 0, Some(b"chunk-a"))
            .unwrap();
        storage.lock().unwrap().extend(seed.finish().unwrap());

        let files = Files::with_paging(
            [("level.dat".to_owned(), vec![1, 2, 3])].into_iter().collect(),
            None,
            Paging {
                persisted: [REGION.to_owned()].into_iter().collect(),
                loader: Some(loader(&storage)),
                budget_bytes: 0,
            },
        );
        // Dirty a second region; the persisted one stays paged out.
        files
            .write_chunk(Dimension::Overworld, false, 32, 0, Some(b"chunk-b"))
            .unwrap();

        let bulk = files.snapshot().unwrap();
        let paths = files.snapshot_paths().unwrap();
        assert_eq!(paths.len(), bulk.len());
        assert!(paths.windows(2).all(|w| w[0] < w[1]), "sorted, unique");
        for path in &paths {
            assert_eq!(
                files.snapshot_file(path).as_deref(),
                bulk.get(path).map(Vec::as_slice),
                "{path}"
            );
        }
        assert!(!paths.iter().any(|p| p == REGION), "clean region omitted");
    }

    #[test]
    fn missing_paged_region_is_an_error_not_empty_terrain() {
        let storage = host_storage();
        let files = Files::with_paging(
            WorldFiles::new(),
            None,
            Paging {
                persisted: [REGION.to_owned()].into_iter().collect(),
                loader: Some(loader(&storage)),
                budget_bytes: 0,
            },
        );
        assert!(
            files.read_chunk(Dimension::Overworld, false, 0, 0).is_err(),
            "declared region missing from host storage must error"
        );
    }
}
