//! Why frame generation is off, in the words the start's notice, the F1 menu's Frame
//! generation row and the launcher say it (on several paths it used to be left off with no
//! word, or with a word that named the wrong cause). Every reason is in characters the
//! picture's dot font draws.

use std::path::Path;

use super::abi;

/// The files DLSS Frame Generation loads from NVIDIA's Streamline folder: the interposer, its
/// common plugin, the plugins of frame generation, Reflex and the latency markers (the layer
/// asks for all three, `load_and_init`), and NGX's frame generation DLL.
pub const DLSS_G_FILES: [&str; 6] =
    ["sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll", "nvngx_dlssg.dll"];

/// The two AMD files FSR 3 frame generation loads (`fsr::load`).
pub const FSR_FILES: [&str; 2] = [super::fsr::LOADER, super::fsr::FRAMEGEN];

/// Those of `files` that are not in `dir`, in their order.
pub fn missing(dir: &Path, files: &[&'static str]) -> Vec<&'static str> {
    files.iter().copied().filter(|f| !dir.join(f).is_file()).collect()
}

/// Why frame generation is off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FgOff {
    /// The launcher's DLSS row is off: it asks for frame generation only with DLSS's upscaling.
    DlssOff,
    /// NVIDIA's file of that name is not in the Streamline folder (`sl.interposer.dll`: no
    /// folder with Streamline in it was found).
    NvidiaFiles(&'static str),
    /// Streamline's interposer is there and did not load (its signature, an export, `slInit`).
    StreamlineFailed,
    /// AMD's FSR 3 file of that name is not there (`None`: neither of the two).
    AmdFiles(Option<&'static str>),
    /// AMD's two files are there and did not load (a signature, an export).
    AmdFailed,
    /// FSR 3 frame generation needs DLSS's upscaling, which does not run.
    FsrNeedsDlss,
    /// Neither thin command lists nor async submission: the line of submissions, which frame
    /// generation presents from, is not asked for.
    NeedsLine,
    /// The command relay is off: the line of submissions does not start without it.
    NeedsRelay,
    /// Lists are not cut at their waits (`VICTORY_CUT_WAITS=0` and the like): the line of
    /// submissions does not start.
    NeedsCuts,
    /// The title's upscaling was not patched to its FidelityFX path: frame generation is
    /// never given an upscaling.
    NotPatched,
    /// Streamline: not on this card.
    Card,
    /// Streamline: Windows' hardware-accelerated GPU scheduling is off.
    Hags,
    /// Streamline: the driver is older than DLSS Frame Generation needs.
    Driver,
    /// Streamline: Windows is older than DLSS Frame Generation needs.
    Os,
    /// Streamline refused it, with this result (its name).
    Refused(&'static str),
    /// Refused, with no answer of Streamline's kept (a card of the series that has it).
    Unavailable,
    /// Supported and loaded, and it did not start (the swap chain through the proxy).
    DidNotStart,
    /// The launcher left it off for a reason this build does not know.
    Dropped,
}

impl FgOff {
    /// The switch the launcher passes the reason in when it does not ask for frame generation.
    pub const SWITCH: &'static str = "VICTORY_FRAMEGEN_DROPPED";

    /// What Streamline's refusal of DLSS Frame Generation (or of Reflex, which it needs) says:
    /// its `sl::Result`; `None`: there was no adapter to ask about.
    pub(crate) fn of_result(code: Option<i32>) -> FgOff {
        match code {
            Some(2) => FgOff::Driver,
            Some(3) => FgOff::Os,
            Some(4) => FgOff::Hags,
            // No supported adapter, adapter not supported, feature not supported.
            Some(6 | 7 | 32) => FgOff::Card,
            Some(code) => FgOff::Refused(abi::result_name(code)),
            None => FgOff::Refused("no adapter"),
        }
    }

    /// The value of [`FgOff::SWITCH`] for the reasons the launcher finds.
    pub fn switch_value(self) -> String {
        match self {
            FgOff::DlssOff => "dlss-off".to_owned(),
            FgOff::NvidiaFiles(file) => format!("nvidia-files:{file}"),
            _ => "other".to_owned(),
        }
    }

    /// The reason a value of [`FgOff::SWITCH`] names; `None` for an empty one.
    pub fn from_switch(value: &str) -> Option<FgOff> {
        let value = value.trim();
        if value.is_empty() {
            return None;
        }
        Some(match value.split_once(':') {
            None if value == "dlss-off" => FgOff::DlssOff,
            Some(("nvidia-files", file)) => {
                DLSS_G_FILES.iter().find(|f| f.eq_ignore_ascii_case(file.trim())).map_or(FgOff::Dropped, |f| FgOff::NvidiaFiles(f))
            }
            _ => FgOff::Dropped,
        })
    }

    /// Whether rows of the F1 menu decide it (DLSS Super Resolution, Thin command lists, Async
    /// submission, Command relay): the menu reads those from its own rows, as they stand.
    pub(crate) fn menu_decides(self) -> bool {
        matches!(self, FgOff::DlssOff | FgOff::NeedsLine | FgOff::NeedsRelay)
    }

    /// The reason in a few words, at most 32 characters: "DLSS FRAME GEN OFF: " goes before
    /// it on the notice.
    fn short(self) -> &'static str {
        match self {
            FgOff::DlssOff => "DLSS IS OFF",
            FgOff::NvidiaFiles(_) => "NVIDIA FILES NOT FOUND",
            FgOff::StreamlineFailed => "NVIDIA FILES DID NOT LOAD",
            FgOff::AmdFiles(_) => "AMD FSR 3 FILES NOT FOUND",
            FgOff::AmdFailed => "AMD FSR 3 FILES DID NOT LOAD",
            FgOff::FsrNeedsDlss => "FSR 3 NEEDS DLSS UPSCALING ON",
            FgOff::NeedsLine => "NEEDS THIN OR ASYNC SUBMISSION",
            FgOff::NeedsRelay => "NEEDS COMMAND RELAY",
            FgOff::NeedsCuts => "NEEDS LISTS CUT AT THEIR WAITS",
            FgOff::NotPatched => "GAME UPSCALER NOT PATCHED IN",
            FgOff::Card => "NOT ON THIS CARD",
            FgOff::Hags => "HAGS OFF",
            FgOff::Driver => "NVIDIA DRIVER TOO OLD",
            FgOff::Os => "WINDOWS TOO OLD",
            FgOff::Refused(_) => "STREAMLINE SAID NO",
            FgOff::Unavailable => "UNAVAILABLE",
            FgOff::DidNotStart => "DID NOT START",
            FgOff::Dropped => "NOT ASKED BY THE LAUNCHER",
        }
    }

    /// What it is about, in brackets: the file (named as on disk), Streamline's word, or where
    /// to look.
    fn detail(self) -> Option<String> {
        Some(match self {
            FgOff::NvidiaFiles(file) | FgOff::AmdFiles(Some(file)) => format!("({file})"),
            FgOff::AmdFiles(None) => "(BOTH AMD FIDELITYFX DLLS)".to_owned(),
            FgOff::Refused(word) => format!("({})", word.to_ascii_uppercase()),
            FgOff::StreamlineFailed | FgOff::AmdFailed | FgOff::DidNotStart => "(SEE THE LOG)".to_owned(),
            FgOff::Unavailable => "(CHECK HAGS AND LOG)".to_owned(),
            FgOff::Card => "(RTX 40 AND UP)".to_owned(),
            _ => return None,
        })
    }

    /// What turns it on, in at most 52 characters with no apostrophe (the notice's font).
    fn todo(self) -> &'static str {
        match self {
            FgOff::DlssOff => "F1: turn DLSS Super Resolution on, then restart",
            FgOff::NvidiaFiles(_) | FgOff::AmdFiles(_) => "The console window and the log name their folder",
            FgOff::StreamlineFailed | FgOff::Refused(_) | FgOff::Unavailable | FgOff::DidNotStart => {
                "The log says why: search it for Streamline"
            }
            FgOff::AmdFailed => "The log says why: search it for FSR 3",
            FgOff::FsrNeedsDlss => "DLSS upscaling did not run: the notice says why",
            FgOff::NeedsLine => "F1: turn Thin command lists or Async submission on",
            FgOff::NeedsRelay => "F1: set Command relay to 2, then restart",
            FgOff::NeedsCuts => "Remove VICTORY_CUT_WAITS=0 or the like (see the log)",
            FgOff::NotPatched => "The game file is not the build the patch knows",
            FgOff::Card => "F1: Frame generation type FSR 3 gives 2x here",
            FgOff::Hags => "Windows: turn Hardware-accelerated GPU scheduling on",
            FgOff::Driver => "Update the NVIDIA graphics driver",
            FgOff::Os => "Update Windows",
            FgOff::Dropped => "The launcher window says why",
        }
    }

    /// The reason as the F1 menu's row and the launcher say it: `OFF: `, the reason, and what
    /// it is about.
    pub fn words(self) -> String {
        let reason = match self {
            FgOff::NeedsLine => "NEEDS THIN COMMAND LISTS OR ASYNC SUBMISSION",
            other => other.short(),
        };
        match self.detail() {
            Some(detail) => format!("OFF: {reason} {detail}"),
            None => format!("OFF: {reason}"),
        }
    }

    /// Its lines on the start's notice, at most 52 characters each: after `kind` ("DLSS ", or ""
    /// when it keeps every kind off), with what turns it on unless `todo` is false (another
    /// kind's lines say that).
    pub(crate) fn notice(self, kind: &str, todo: bool) -> Vec<String> {
        let mut lines = vec![format!("{kind}FRAME GEN OFF: {}", self.short())];
        lines.extend(self.detail().map(|d| d.to_ascii_uppercase()));
        if todo {
            lines.push(self.todo().to_ascii_uppercase());
        }
        lines
    }

    /// Its lines on the F1 menu's Frame generation row: the reason, and what turns it on.
    pub(crate) fn help(self) -> Vec<String> {
        vec![self.words(), self.todo().to_owned()]
    }

    /// One of each, with the longest file names and Streamline's longest word (for tests).
    #[cfg(test)]
    pub(crate) fn every() -> Vec<FgOff> {
        let mut all = vec![
            FgOff::DlssOff,
            FgOff::StreamlineFailed,
            FgOff::AmdFiles(None),
            FgOff::AmdFailed,
            FgOff::FsrNeedsDlss,
            FgOff::NeedsLine,
            FgOff::NeedsRelay,
            FgOff::NeedsCuts,
            FgOff::NotPatched,
            FgOff::Card,
            FgOff::Hags,
            FgOff::Driver,
            FgOff::Os,
            FgOff::Unavailable,
            FgOff::DidNotStart,
            FgOff::Dropped,
            FgOff::Refused("no adapter"),
        ];
        all.extend(DLSS_G_FILES.map(FgOff::NvidiaFiles));
        all.extend(FSR_FILES.map(|f| FgOff::AmdFiles(Some(f))));
        all.extend((0..40).map(|code| FgOff::of_result(Some(code))));
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The words the brief and the player read, exactly.
    #[test]
    fn each_reason_reads_as_the_player_sees_it() {
        assert_eq!(FgOff::DlssOff.words(), "OFF: DLSS IS OFF");
        assert_eq!(FgOff::NvidiaFiles("nvngx_dlssg.dll").words(), "OFF: NVIDIA FILES NOT FOUND (nvngx_dlssg.dll)");
        assert_eq!(FgOff::NeedsLine.words(), "OFF: NEEDS THIN COMMAND LISTS OR ASYNC SUBMISSION");
        assert_eq!(FgOff::NeedsRelay.words(), "OFF: NEEDS COMMAND RELAY");
        assert_eq!(FgOff::Card.words(), "OFF: NOT ON THIS CARD (RTX 40 AND UP)");
        assert_eq!(FgOff::Hags.words(), "OFF: HAGS OFF");
        // Streamline's answers: HAGS, the driver, Windows, the card; anything else by its name.
        assert_eq!(FgOff::of_result(Some(4)), FgOff::Hags);
        assert_eq!(FgOff::of_result(Some(2)), FgOff::Driver);
        assert_eq!(FgOff::of_result(Some(3)), FgOff::Os);
        for code in [6, 7, 32] {
            assert_eq!(FgOff::of_result(Some(code)), FgOff::Card);
        }
        assert_eq!(FgOff::of_result(Some(31)).words(), "OFF: STREAMLINE SAID NO (FEATURE MISSING)");
    }

    /// What the launcher passes reads back as the same reason; anything else is still a reason.
    #[test]
    fn the_launchers_switch_reads_back() {
        for why in [FgOff::DlssOff, FgOff::NvidiaFiles("sl.interposer.dll"), FgOff::NvidiaFiles("nvngx_dlssg.dll")] {
            assert_eq!(FgOff::from_switch(&why.switch_value()), Some(why));
        }
        assert_eq!(FgOff::from_switch(""), None);
        assert_eq!(FgOff::from_switch("nvidia-files:other.dll"), Some(FgOff::Dropped));
        assert_eq!(FgOff::from_switch("something new"), Some(FgOff::Dropped));
    }

    /// Every line of every reason fits the notice's box (52 columns) and has a picture in its
    /// font (capitals, digits and `.,:()/-_+=`); the menu's lines fit its column.
    #[test]
    fn every_reason_fits_the_notice_and_its_font() {
        let drawn = |line: &str| {
            line.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || b" .,:()/-_+=".contains(&c))
        };
        for why in FgOff::every() {
            for kind in ["", "DLSS "] {
                for line in why.notice(kind, true) {
                    assert!(line.len() <= 52 && drawn(&line), "{why:?}: {line}");
                }
            }
            for line in why.help() {
                assert!(line.len() <= 112 && drawn(&line.to_ascii_uppercase()), "{why:?}: {line}");
            }
            assert!(why.words().starts_with("OFF: "), "{why:?}");
        }
    }

    #[test]
    fn missing_files_are_named_in_their_order() {
        let dir = std::env::temp_dir().join(format!("victory-why-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for file in DLSS_G_FILES.iter().filter(|f| **f != "nvngx_dlssg.dll" && **f != "sl.pcl.dll") {
            std::fs::write(dir.join(file), b"").unwrap();
        }
        assert_eq!(missing(&dir, &DLSS_G_FILES), ["sl.pcl.dll", "nvngx_dlssg.dll"]);
        assert_eq!(missing(&dir, &FSR_FILES), FSR_FILES);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
