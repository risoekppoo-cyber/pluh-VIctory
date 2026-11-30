//! The shader containers behind the programs of the device's precompiled
//! pipeline methods (0x1c8 graphics, 0x218 compute).
//!
//! Those methods hand over console machine code, not containers. Its first
//! 24 bytes carry the program's hash (the console compiler starts every
//! program with it), and every such program is also in a container of the
//! title's shader pack. `victory shaders` writes, under the cache folder
//! `precompiled`, an index from those 24 bytes to the container's hash
//! (`index.txt`, one `<head hex> <stage> <container hash>` line each) and
//! each container once (`<container hash>.cdxil`); a run looks the code up
//! there and makes the pipeline from the container as
//! `CreateGraphicsPipelineState` and `CreateComputePipelineState` would.
//!
//! Based on gear-cgbj@cdb5a1e (ported from LukeFarch 5611a2f, 93d2aa3,
//! 34fffb3).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// The bytes of a program's code that name it.
pub const HEAD: usize = 24;

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Whether the precompiled pipeline method `slot` (0x1c8 graphics, 0x218
/// compute) makes pipelines: `VICTORY_PRECOMPILED=0` neither, `graphics`
/// only 0x1c8, `compute` only 0x218, else both. The A/B switch for
/// anything they draw wrong.
pub(crate) fn on(slot: usize) -> bool {
    static MODE: OnceLock<String> = OnceLock::new();
    match MODE
        .get_or_init(|| std::env::var("VICTORY_PRECOMPILED").unwrap_or_default())
        .as_str()
    {
        "0" => false,
        "graphics" => slot == 0x1c8,
        "compute" => slot == 0x218,
        _ => true,
    }
}

/// Looks programs up in (or, when translating ahead, writes them to) `dir`.
pub fn use_precompiled(dir: PathBuf) {
    let _ = DIR.set(dir);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A complete offline index. Containers are immutable and published first;
/// readers keep using the previous index until the final atomic replacement.
pub struct IndexBuild {
    dir: PathBuf,
    heads: BTreeMap<[u8; HEAD], Vec<(String, String)>>,
}

fn programs(container: &[u8]) -> Result<Vec<victory_shader::NativeProgram>, victory_shader::ShaderError> {
    use victory_shader::{Container, FourCC};
    let c = Container::parse(container)?;
    match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data),
        None => Ok(Vec::new()),
    }
}

fn store_container(dir: &Path, hash: &str, bytes: &[u8]) -> std::io::Result<()> {
    let file = dir.join(format!("{hash}.cdxil"));
    match std::fs::read(&file) {
        Ok(old) if old == bytes => return Ok(()),
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut pending = tempfile::NamedTempFile::new_in(dir)?;
    pending.write_all(bytes)?;
    pending.persist(file)?;
    Ok(())
}

impl IndexBuild {
    pub fn new(dir: PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir, heads: BTreeMap::new() })
    }

    /// Extracts native identifiers without translation or a host device.
    pub fn add(&mut self, container: &[u8], hash: &blake3::Hash) -> std::io::Result<()> {
        let programs = programs(container).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        if !programs.iter().any(|p| p.code.len() >= HEAD) {
            return Ok(());
        }
        let hash = hash.to_hex().to_string();
        store_container(&self.dir, &hash, container)?;
        for p in programs {
            if let Some(head) = p.code.first_chunk::<HEAD>() {
                // Some export and geometry stages share the same console
                // identifier. Keep all their containers, in input order.
                let entries = self.heads.entry(*head).or_default();
                let entry = (format!("{:?}", p.stage), hash.clone());
                if !entries.contains(&entry) {
                    entries.push(entry);
                }
            }
        }
        Ok(())
    }

    pub fn finish(self) -> std::io::Result<usize> {
        if self.heads.is_empty() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "no native shader programs found"));
        }
        let mut pending = tempfile::NamedTempFile::new_in(&self.dir)?;
        {
            let mut out = std::io::BufWriter::new(pending.as_file_mut());
            for (head, entries) in &self.heads {
                let head = hex(head);
                for (stage, hash) in entries {
                    writeln!(out, "{head} {stage} {hash}")?;
                }
            }
            out.flush()?;
        }
        pending.as_file().sync_all()?;
        pending.persist(self.dir.join("index.txt"))?;
        Ok(self.heads.len())
    }
}

/// When translating ahead: records the programs of `container` (each by
/// the first [`HEAD`] bytes of its code), so that a run finds the
/// container from the code a precompiled pipeline method hands over.
pub fn record(container: &[u8]) {
    if DIR.get().is_none() {
        return;
    }
    let Ok(programs) = programs(container) else { return };
    for p in &programs {
        record_program(&p.code, &format!("{:?}", p.stage), container);
    }
}

fn record_program(code: &[u8], stage: &str, container: &[u8]) {
    let Some(dir) = DIR.get() else { return };
    if code.len() < HEAD {
        return;
    }
    // A targeted warm-up may see a single shader. Keep its incremental
    // records apart from an archive scan's atomically published manifest.
    static INDEX: OnceLock<Option<Mutex<WarmIndex>>> = OnceLock::new();
    let Some(index) = INDEX.get_or_init(|| {
        match WarmIndex::open(dir) {
            Ok(f) => Some(Mutex::new(f)),
            Err(e) => {
                tracing::warn!(dir = %dir.display(), error = %e, "precompiled pipeline index not written");
                None
            }
        }
    }) else {
        return;
    };
    let hash = blake3::hash(container).to_hex();
    if let Err(error) = store_container(dir, hash.as_str(), container) {
        tracing::warn!(%error, %hash, "native shader container not cached");
        return;
    }
    let line = format!("{} {stage} {hash}", hex(&code[..HEAD]));
    if let Err(error) = index.lock().unwrap_or_else(|e| e.into_inner()).insert(line) {
        tracing::warn!(%error, "native shader index entry not written");
    }
}

struct WarmIndex {
    file: std::fs::File,
    rows: HashSet<String>,
}

impl WarmIndex {
    fn open(dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("index-warm.txt");
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
        let rows = std::fs::read_to_string(&path)?.lines().map(str::to_owned).collect();
        Ok(Self { file, rows })
    }

    fn insert(&mut self, line: String) -> std::io::Result<()> {
        if !self.rows.contains(&line) {
            // An interrupted writer can leave an unterminated tail. A
            // leading newline also separates concurrent process appends.
            self.file.write_all(format!("\n{line}\n").as_bytes())?;
            self.rows.insert(line);
        }
        Ok(())
    }
}

/// The index, read on first use: code head to (stage, container hash).
type ProgramIndex = HashMap<[u8; HEAD], Vec<(String, blake3::Hash)>>;

fn add_entries(map: &mut ProgramIndex, text: &str) {
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let (Some(head), Some(stage), Some(hash)) = (words.next(), words.next(), words.next()) else { continue };
        let Some(key) = unhex(head) else { continue };
        let Ok(hash) = blake3::Hash::from_hex(hash) else { continue };
        let entries = map.entry(key).or_default();
        if !entries.iter().any(|(seen, _)| seen == stage) {
            entries.push((stage.to_owned(), hash));
        }
    }
}

fn index() -> &'static ProgramIndex {
    static INDEX: OnceLock<ProgramIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut map = HashMap::new();
        if let Some(dir) = DIR.get() {
            for file in ["index.txt", "index-warm.txt"] {
                if let Ok(text) = std::fs::read_to_string(dir.join(file)) {
                    add_entries(&mut map, &text);
                }
            }
        }
        tracing::info!(
            programs = map.len(),
            "precompiled pipeline index ({})",
            if map.is_empty() {
                "none: run `victory shaders --index-only <shader-archive>` once to populate"
            } else {
                "read"
            }
        );
        map
    })
}

fn unhex(text: &str) -> Option<[u8; HEAD]> {
    let mut out = [0u8; HEAD];
    if text.len() != 2 * HEAD {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(text.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

/// The container of the program whose code starts with `head`, and its
/// stage as the index names it (`Vs`, `Ps`, `Cs`, ...).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn lookup(head: &[u8; HEAD], stages: &[&str]) -> Option<(&'static str, blake3::Hash)> {
    select(index(), head, stages)
}

fn select<'a>(map: &'a ProgramIndex, head: &[u8; HEAD], stages: &[&str]) -> Option<(&'a str, blake3::Hash)> {
    let entries = map.get(head)?;
    let (stage, hash) = entries.iter().find(|(stage, _)| stages.contains(&stage.as_str())).or_else(|| entries.first())?;
    Some((stage, *hash))
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn read_container(hash: blake3::Hash) -> Option<Vec<u8>> {
    std::fs::read(DIR.get()?.join(format!("{hash}.cdxil"))).ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn incomplete_scans_keep_the_published_index_and_retry_repairs_blobs() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let mut complete = super::IndexBuild::new(dir.to_owned()).unwrap();
        let hash = blake3::hash(b"container").to_hex().to_string();
        super::store_container(dir, &hash, b"container").unwrap();
        complete.heads.insert([3; super::HEAD], vec![("Ps".into(), hash.clone())]);
        assert_eq!(complete.finish().unwrap(), 1);
        let index = dir.join("index.txt");
        let original = std::fs::read(&index).unwrap();
        let mut invalid = super::IndexBuild::new(dir.to_owned()).unwrap();
        assert!(invalid.add(b"bad", &blake3::hash(b"bad")).is_err());
        drop(invalid);
        assert!(super::IndexBuild::new(dir.to_owned()).unwrap().finish().is_err());
        assert_eq!(std::fs::read(&index).unwrap(), original);
        let blob = dir.join(format!("{hash}.cdxil"));
        std::fs::write(&blob, b"corrupted").unwrap();
        super::store_container(dir, &hash, b"container").unwrap();
        assert_eq!(std::fs::read(blob).unwrap(), b"container");
    }

    #[test]
    fn warming_appends_once_across_restarts_and_preserves_the_complete_index() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let primary = dir.join("index.txt");
        std::fs::write(&primary, "primary").unwrap();
        let added = dir.join("index-warm.txt");
        std::fs::write(&added, "incomplete record").unwrap();
        for entry in ["first", "first", "second"] {
            super::WarmIndex::open(dir).unwrap().insert(entry.into()).unwrap();
        }
        let contents = std::fs::read_to_string(added).unwrap();
        assert_eq!(contents.lines().filter(|s| !s.is_empty()).collect::<Vec<_>>(), ["incomplete record", "first", "second"]);
        assert_eq!(std::fs::read_to_string(primary).unwrap(), "primary");
    }

    #[test]
    fn heads_round_trip_through_hex() {
        let head: [u8; super::HEAD] = std::array::from_fn(|i| (i * 11) as u8);
        assert_eq!(super::unhex(&super::hex(&head)), Some(head));
        assert_eq!(super::unhex("00"), None);
    }

    #[test]
    fn warm_entries_supplement_the_archive_and_bad_hashes_do_not_hide_valid_records() {
        let mut map = super::ProgramIndex::new();
        let (a, b) = ([1u8; super::HEAD], [2u8; super::HEAD]);
        let (ka, kb) = (super::hex(&a), super::hex(&b));
        let (x, y) = (blake3::hash(b"a"), blake3::hash(b"b"));
        super::add_entries(&mut map, &format!("{ka} Vs {x}\n{kb} Ps invalid"));
        super::add_entries(&mut map, &format!("{ka} Cs {y}\n{ka} Vs {y}\n{kb} Ps {y}"));
        assert_eq!(super::select(&map, &a, &["Cs"]), Some(("Cs", y)));
        assert_eq!(super::select(&map, &a, &["Vs", "Ps"]), Some(("Vs", x)));
        assert_eq!(super::select(&map, &b, &["Ps"]), Some(("Ps", y)));
        let mut shared = super::ProgramIndex::new();
        super::add_entries(&mut shared, &format!("{ka} Es {x}\n{ka} Vs {y}"));
        assert_eq!(super::select(&shared, &a, &["Vs", "Ps"]), Some(("Vs", y)));
    }
}
