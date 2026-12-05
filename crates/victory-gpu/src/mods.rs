//! Draw selection and the saved hide list for the opt-in F1 Mods menu.

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

const RECENT: usize = 64;
const HEADER: &str = "# Victory hidden draws v1";

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_MODS").is_some_and(|value| value == "1"))
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct Key([u8; 32]);

impl Key {
    pub(crate) fn draw(
        pipeline: blake3::Hash,
        topology: u32,
        args: [u32; 5],
        index: Option<(u64, u32)>,
        vertices: impl Iterator<Item = (u32, u64, u32)>,
    ) -> Self {
        let mut hash = blake3::Hasher::new();
        hash.update(pipeline.as_bytes());
        hash.update(&topology.to_le_bytes());
        for value in args {
            hash.update(&value.to_le_bytes());
        }
        hash.update(&[u8::from(index.is_some())]);
        if let Some((address, format)) = index {
            hash.update(&address.to_le_bytes());
            hash.update(&format.to_le_bytes());
        }
        for (slot, address, stride) in vertices {
            hash.update(&slot.to_le_bytes());
            hash.update(&address.to_le_bytes());
            hash.update(&stride.to_le_bytes());
        }
        Self(*hash.finalize().as_bytes())
    }

    pub(crate) fn short(self) -> String {
        blake3::Hash::from_bytes(self.0).to_hex()[..12].to_owned()
    }
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        blake3::Hash::from_bytes(self.0).fmt(f)
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) enum Draw {
    Normal,
    Highlight,
    Hidden,
}

#[derive(Default)]
struct Mods {
    file: Option<PathBuf>,
    recent: VecDeque<Key>,
    hidden: BTreeSet<Key>,
    selected: Option<Key>,
}

impl Mods {
    fn record(&mut self, key: Key) -> Draw {
        if let Some(at) = self.recent.iter().position(|&seen| seen == key) {
            self.recent.remove(at);
        } else if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(key);
        if self.hidden.contains(&key) {
            Draw::Hidden
        } else if self.selected == Some(key) {
            Draw::Highlight
        } else {
            Draw::Normal
        }
    }

    fn candidates(&self) -> Vec<Key> {
        let mut keys: Vec<_> = self.recent.iter().rev().copied().collect();
        keys.extend(self.hidden.iter().filter(|key| !self.recent.contains(key)));
        keys
    }

    fn toggle(&mut self, key: Key) -> io::Result<bool> {
        let path = self
            .file
            .as_deref()
            .ok_or_else(|| io::Error::other("no mods file path"))?;
        // Read the current keys so changes since startup survive a toggle.
        let mut hidden = load(path)?;
        let now_hidden = !hidden.remove(&key);
        if now_hidden {
            hidden.insert(key);
        }
        save(path, &hidden)?;
        self.hidden = hidden;
        Ok(now_hidden)
    }
}

fn load(path: &Path) -> io::Result<BTreeSet<Key>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(BTreeSet::new()),
        Err(error) => return Err(error),
    };
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing mods file header",
        ));
    }
    lines
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            blake3::Hash::from_hex(line)
                .map(|hash| Key(*hash.as_bytes()))
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
        })
        .collect()
}

fn save(path: &Path, keys: &BTreeSet<Key>) -> io::Result<()> {
    let dir = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    writeln!(file, "{HEADER}")?;
    for key in keys {
        writeln!(file, "{key}")?;
    }
    file.persist(path)?;
    Ok(())
}

fn state() -> MutexGuard<'static, Mods> {
    static STATE: OnceLock<Mutex<Mods>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            let file = std::env::var_os("VICTORY_MODS_FILE")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    crate::host::settings_file().map(|path| path.with_file_name("victory-mods.txt"))
                });
            let hidden = file.as_deref().map_or_else(BTreeSet::new, |path| {
                load(path).unwrap_or_else(|error| {
                    tracing::warn!(path = %path.display(), %error, "mods file could not be loaded");
                    BTreeSet::new()
                })
            });
            Mutex::new(Mods {
                file,
                hidden,
                ..Mods::default()
            })
        })
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

pub(crate) fn record(key: Key) -> Draw {
    state().record(key)
}

pub(crate) struct Picker {
    keys: Vec<Key>,
    at: usize,
    hidden: bool,
}

impl Picker {
    pub(crate) fn open() -> Self {
        let mut mods = state();
        let keys = mods.candidates();
        mods.selected = keys.first().copied();
        let hidden = mods.selected.is_some_and(|key| mods.hidden.contains(&key));
        Self {
            keys,
            at: 0,
            hidden,
        }
    }

    pub(crate) fn step(&mut self, direction: isize) {
        if !self.keys.is_empty() {
            self.at = (self.at as isize + direction).rem_euclid(self.keys.len() as isize) as usize;
            let key = self.keys[self.at];
            let mut mods = state();
            mods.selected = Some(key);
            self.hidden = mods.hidden.contains(&key);
        }
    }

    pub(crate) fn toggle(&mut self) -> io::Result<()> {
        if let Some(&key) = self.keys.get(self.at) {
            self.hidden = state().toggle(key)?;
        }
        Ok(())
    }

    pub(crate) fn label(&self) -> String {
        match self.keys.get(self.at) {
            Some(key) => format!(
                "Draw {}/{}  {}  {}",
                self.at + 1,
                self.keys.len(),
                key.short(),
                if self.hidden { "Hidden" } else { "Selected" }
            ),
            None => "No eligible draws yet".to_owned(),
        }
    }

    pub(crate) fn close(&self) {
        state().selected = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(first: u32, address: u64, indexed: bool) -> Key {
        Key::draw(
            blake3::hash(b"shader and pass"),
            4,
            [30, 1, first, 0, 0],
            indexed.then_some((0x1000, 57)),
            [(0, address, 24)].into_iter(),
        )
    }

    #[test]
    fn draw_keys_distinguish_ranges_buffers_and_indexed_draws() {
        let key = draw(2, 0x2000, true);
        assert_eq!(key, draw(2, 0x2000, true));
        assert_ne!(key, draw(3, 0x2000, true));
        assert_ne!(key, draw(2, 0x3000, true));
        assert_ne!(key, draw(2, 0x2000, false));
    }

    #[test]
    fn recent_keys_are_bounded_and_hidden_selection_takes_precedence() {
        let mut mods = Mods::default();
        let key = draw(0, 0x2000, false);
        mods.selected = Some(key);
        for first in 1..=RECENT as u32 {
            mods.record(draw(first, 0x2000, false));
        }
        assert!(mods.record(key) == Draw::Highlight);
        assert_eq!(mods.candidates().len(), RECENT);
        mods.hidden.insert(key);
        assert!(mods.record(key) == Draw::Hidden);
        assert_eq!(mods.candidates()[0], key);
        mods.recent.clear();
        assert_eq!(mods.candidates(), [key]);
    }

    #[test]
    fn toggles_round_trip_and_an_unrecognized_file_is_preserved() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mods.txt");
        let mut mods = Mods {
            file: Some(path.clone()),
            ..Mods::default()
        };
        let key = draw(2, 0x2000, true);
        assert!(mods.toggle(key).unwrap());
        assert_eq!(load(&path).unwrap(), BTreeSet::from([key]));
        assert!(!mods.toggle(key).unwrap());
        assert!(load(&path).unwrap().is_empty());
        let other = "some other file";
        std::fs::write(&path, other).unwrap();
        assert_eq!(
            mods.toggle(key).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(std::fs::read_to_string(path).unwrap(), other);
        assert!(mods.hidden.is_empty());
    }
}
