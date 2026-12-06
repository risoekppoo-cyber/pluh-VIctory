//! Windows: the title's window, ours, and pumping messages.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// The property our hook of the title's window procedure puts on the
/// windows the title makes (`TITLE_PROC` in `victory_hle::modules::lifecycle`).
pub(super) const TITLE_HOOK: PCWSTR = w!("victory.wndproc");

/// A visible top-level window of this process, as [`title_window`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Candidate {
    pub(super) hwnd: usize,
    pub(super) hooked: bool,
    pub(super) sized: bool,
}

/// Which of `candidates` (in z-order, topmost first) is the title's: the
/// one our hook marked, else the first with a client area. Pure, for testing.
pub(super) fn pick_title_window(candidates: &[Candidate]) -> Option<usize> {
    candidates
        .iter()
        .find(|c| c.hooked)
        .or_else(|| candidates.iter().find(|c| c.sized))
        .map(|c| c.hwnd)
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
pub(super) fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
                && !bootvideo::cover::is_cover(hwnd)
            {
                let mut area = RECT::default();
                let sized = GetClientRect(hwnd, &mut area).is_ok() && area.right > area.left && area.bottom > area.top;
                let hooked = !GetPropW(hwnd, TITLE_HOOK).0.is_null();
                (*(found.0 as *mut Vec<Candidate>)).push(Candidate { hwnd: hwnd.0 as usize, hooked, sized });
            }
        }
        true.into()
    }
    let mut found: Vec<Candidate> = Vec::new();
    // SAFETY: the callback only adds to `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let picked = pick_title_window(&found);
    if !found.iter().any(|c| c.hooked) {
        tracing::info!(
            windows = found.len(),
            "no window of the title's among ours: presenting to the first with a client area, if any"
        );
    }
    picked.map(|hwnd| HWND(hwnd as *mut _))
}

/// A window of the given client size, owned by its own message thread.
pub(super) fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// `VICTORY_HIDDEN_WINDOW`: non-intrusive automated-test window mode (off by default).
/// - `1` / `offscreen`: creates the window off-screen at `(-32000, -32000)` with
///   `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` and `[AUTOMATED TEST - DO NOT INTERACT]`
///   title so DWM still presents frames without stealing focus or covering the desktop.
/// - `banner`: keeps the window positioned normally without focus steal and sets the
///   `[AUTOMATED TEST - DO NOT INTERACT]` title banner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HiddenWindowMode {
    Off,
    Offscreen,
    Banner,
}

pub(super) fn hidden_window_mode_from(val: Option<&str>) -> HiddenWindowMode {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on" | "yes" | "offscreen") => HiddenWindowMode::Offscreen,
        Some("banner") => HiddenWindowMode::Banner,
        _ => HiddenWindowMode::Off,
    }
}

pub(super) fn hidden_window_mode() -> HiddenWindowMode {
    hidden_window_mode_from(std::env::var("VICTORY_HIDDEN_WINDOW").ok().as_deref())
}

pub(super) fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    const WS_EX_NOACTIVATE_RAW: u32 = 0x0800_0000;
    const WS_EX_TOOLWINDOW_RAW: u32 = 0x0000_0080;
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let hidden = hidden_window_mode();
        let display = (hidden == HiddenWindowMode::Off && borderless())
            .then(primary_display)
            .flatten();
        let mut place = window_place(width, height, display)?;
        let (ex_style, title) = match hidden {
            HiddenWindowMode::Off => (WINDOW_EX_STYLE(0), w!("VIctory")),
            HiddenWindowMode::Offscreen => {
                place.x = -32000;
                place.y = -32000;
                (
                    WINDOW_EX_STYLE(WS_EX_NOACTIVATE_RAW | WS_EX_TOOLWINDOW_RAW),
                    w!("[AUTOMATED TEST - DO NOT INTERACT] VIctory"),
                )
            }
            HiddenWindowMode::Banner => (
                WINDOW_EX_STYLE(WS_EX_NOACTIVATE_RAW),
                w!("[AUTOMATED TEST - DO NOT INTERACT] VIctory"),
            ),
        };
        CreateWindowExW(
            ex_style,
            CLASS,
            title,
            place.style | WS_VISIBLE,
            place.x,
            place.y,
            place.width,
            place.height,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

/// `VICTORY_BORDERLESS=1`: the window covers the primary display with no border or title bar
/// (windowed borderless, not exclusive full screen: the swap chain stretches the picture to it,
/// the title's render size is unchanged, alt-tab and other windows work as before).
pub(super) fn borderless() -> bool {
    std::env::var("VICTORY_BORDERLESS").is_ok_and(|v| v.trim() == "1")
}

/// The primary display's rectangle on the desktop; `None` when it cannot be asked.
pub(super) fn primary_display() -> Option<RECT> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint,
    };
    let mut info = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: the primary display's handle, and a MONITORINFO of the size it declares.
    let asked = unsafe {
        let monitor = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
        GetMonitorInfoW(monitor, &mut info).as_bool()
    };
    asked.then_some(info.rcMonitor)
}

/// Where the window goes and how it looks.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct WindowPlace {
    pub(super) style: WINDOW_STYLE,
    pub(super) x: i32,
    pub(super) y: i32,
    pub(super) width: i32,
    pub(super) height: i32,
}

/// A bordered window whose client area is `width` x `height` where the system puts it, or with a
/// display given, a borderless window that covers exactly that display.
pub(super) fn window_place(
    width: u32,
    height: u32,
    display: Option<RECT>,
) -> windows::core::Result<WindowPlace> {
    if let Some(d) = display {
        return Ok(WindowPlace {
            style: WS_POPUP,
            x: d.left,
            y: d.top,
            width: d.right - d.left,
            height: d.bottom - d.top,
        });
    }
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    };
    // SAFETY: adjusts a rectangle we own.
    unsafe { AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)? };
    Ok(WindowPlace {
        style: WS_OVERLAPPEDWINDOW,
        x: CW_USEDEFAULT,
        y: CW_USEDEFAULT,
        width: rect.right - rect.left,
        height: rect.bottom - rect.top,
    })
}

pub(super) fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}
