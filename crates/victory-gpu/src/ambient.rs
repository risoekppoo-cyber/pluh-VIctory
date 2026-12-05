//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `VICTORY_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Reflections are traced too, at half the picture's size: rays the
//! title's screen-space march resolves (`CS_ResolveScreenSpace`) take the
//! light seen on screen; the others go to the structures, find nothing, and
//! `CS_RayMiss` gives each the sky's light from the sky's cube maps (in a
//! cutscene frame, a frame capture: 10 to 30 against 0.01 to 0.1 for the room
//! the eyes and floors are in, and blue). `VICTORY_AMBIENT_SPECULAR` puts in,
//! right after that program, the same estimate taken along the reflected
//! direction ([`Role::Miss`]); the screen-space resolve that comes next
//! still writes what it found over it. That is the opaque layer's; the alpha
//! layer's misses are left as the title has them unless
//! `VICTORY_AMBIENT_SPECULAR_ALPHA` says otherwise ([`alpha`]: the estimate,
//! or the title's sky bounded by a multiple of the light around).
//!
//! `VICTORY_AMBIENT_MEAN_CLEAN=1`: the cells and the room's mean leave out
//! the magenta/violet garbage in the light surfaces send out, as `raise`
//! leaves it out of the resolve's ([`mean_clean`]).
//!
//! `VICTORY_AMBIENT_CAMERA=title`: the near plane, field of view and
//! rotation of the camera from the resolve's own constant buffer instead of
//! the guesses; `VICTORY_AMBIENT_NORMALS=title` (with it): `raise` takes the
//! surface's direction from the resolve's own normals ([`title`]).
//! `VICTORY_AMBIENT_FLIP=<seconds>` (diagnostics builds): with those on, the
//! passes are made with and without them too, and the stand-in records with
//! each in turn, so one run shows both sides of the same view (`flip`).

use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host};

pub(crate) mod probe;
pub(crate) mod surfaces;

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
    /// Gives the reflection rays that found nothing the sky's light
    /// (`CS_RayMiss`, not `CS_RayMiss_Volumetrics` nor the screen probes').
    Miss,
    /// Resolves the traced reflections (`CS_TemporalResolve2_Opaque`,
    /// `CS_TemporalResolve1_Alpha`).
    Reflect,
    /// Filters the light transparent surfaces and particles get, a volume
    /// before the eye (`CS_SpatialFilterAlpha`, the last program that writes
    /// it): only with `VICTORY_PARTICLE_LIGHT_CLAMP` ([`particle_light`]).
    ParticleLight,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    role_with(container, particle_light() > 0.0)
}

/// [`role`], with [`Role::ParticleLight`] given only when `particle_light` is on.
fn role_with(container: &[u8], particle_light: bool) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_TemporalResolve2_Opaque") || has(b"CS_TemporalResolve1_Alpha") {
        Some(Role::Reflect)
    } else if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else if particle_light && has(b"CS_SpatialFilterAlpha") {
        Some(Role::ParticleLight)
    } else if is_miss(container) {
        Some(Role::Miss)
    } else {
        None
    }
}

/// `CS_RayMiss_` and the eight hex digits of a variant's hash.
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME) && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit) && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_SpatialFilterAlpha` writes the light of transparent surfaces and
/// particles (a volume of R11G11B10; [`Role::ParticleLight`]).
pub(crate) const PARTICLE_LIGHT: (u8, u32) = (1, 24);
/// Where the miss program writes the reflected light (R11G11B10, half the
/// picture's size) and where it reads the depth it is given (a 32-bit depth
/// of the picture's size).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// The miss program's first root constant: which surfaces its rays are of.
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

/// The mip accessible to the lighting helper's Texture2D<float> depth read.
/// Word 5 of a TEXTURE2D SRV is its mip count; the plane is word 6.
pub(crate) fn depth_mip(desc: &D3D12_RESOURCE_DESC, srv: Option<&[u32; 10]>) -> Option<u32> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 {
        return None;
    }
    match srv {
        None => (desc.DepthOrArraySize == 1).then_some(0),
        Some(view) => {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
            };
            let format = crate::resource::pc_format(view[0]) as i32;
            (view[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32
                && view[6] == 0
                && format != DXGI_FORMAT_X24_TYPELESS_G8_UINT.0
                && format != DXGI_FORMAT_X32_TYPELESS_G8X24_UINT.0
                && view[4] < u32::from(desc.MipLevels))
            .then_some(view[4])
        }
    }
}

/// The diffuse resolve writes float RGB to u36 or packed RGB9E5 to u32;
/// the two reflection resolves use u31 or u36 respectively. The table
/// offsets differ between the opaque and alpha permutations.
pub(crate) fn color_output(role: Role, packed: bool, used: &[victory_shader::UsedResource]) -> Option<(u8, u32)> {
    use victory_shader::{ResourceType, RootType};
    let register = match (role, packed) {
        (Role::Resolve, true) => 32,
        (Role::Resolve, false) => 36,
        (Role::Reflect, true) => 36,
        (Role::Reflect, false) => 31,
        _ => return None,
    };
    used.iter()
        .find(|u| u.kind == ResourceType::Uav && u.root == RootType::Table && u.lower_bound == register)
        .map(|u| (u.slot, u.table_offset_dwords))
}

/// Bound table entry, shader register and byte offset of the flag that
/// selects the packed image in the title's resolve.
pub(crate) fn color_settings(role: Role) -> Option<((u8, u32), u32, u32)> {
    match role {
        Role::Resolve => Some(((1, 224), 3, 0x2c)),
        Role::Reflect => Some(((0, 1032), 17, 0x2a0)),
        _ => None,
    }
}

/// Inputs `(level, constant)` for the pass of `role`. Constant light skips
/// radiance/mean and air passes while preserving both resolve and reflections
/// (avatarmanz#195, preserving `Role::Reflect`).
fn parameters(preset: Set, role: Role) -> Option<(f32, f32)> {
    match (preset, role) {
        (Set::Estimate(level), _) => Some((level, 0.0)),
        (Set::Constant(level), Role::Resolve | Role::Reflect) => Some((0.0, level)),
        _ => None,
    }
}

/// The most a reflection may hold, as a multiple of the light around
/// (`VICTORY_AMBIENT_REFLECT=<multiple>`; `0` or `off`: the title's own;
/// unset: `1.0`).
fn reflect() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let held = std::env::var("VICTORY_AMBIENT_REFLECT").map_or(REFLECT, |v| parse_reflect(&v));
        if held > 0.0 && set() != Set::Off {
            tracing::info!(
                held,
                "reflections held to a multiple of the light around (VICTORY_AMBIENT_REFLECT)"
            );
        }
        held
    })
}

const REFLECT: f32 = 1.0;

fn parse_reflect(set: &str) -> f32 {
    let set = set.trim();
    if set.is_empty() {
        return REFLECT;
    }
    set.parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// How many times the estimate the title's own diffuse resolve may keep
/// (`VICTORY_AMBIENT_MOST=<multiple>`, `>= 0.0`, default `4.0`;
/// ToolxMaster#346 / trustno1@77e13a9).
fn most() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_MOST").unwrap_or_default();
        parse_most(&set)
    })
}

fn parse_most(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v >= 0.0)
        .unwrap_or(4.0)
}

/// How the slow mean of the light around follows the frames
/// (`VICTORY_AMBIENT_SETTLE=<time constant in ms>[,<jump factor>[,<fresh
/// seconds>]]`; unset: off -> `0.04` per frame).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Settle {
    ms: f32,
    jump: f32,
    fresh: f32,
}

fn parse_settle(set: &str) -> Option<Settle> {
    let mut parts = set.split(',').map(|p| p.trim().parse::<f32>().ok());
    let ms = parts.next().flatten().filter(|v| v.is_finite() && *v > 0.0)?;
    let jump = parts
        .next()
        .flatten()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(3.0);
    let fresh = parts
        .next()
        .flatten()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    Some(Settle { ms, jump, fresh })
}

fn settle() -> Option<Settle> {
    static SET: OnceLock<Option<Settle>> = OnceLock::new();
    *SET.get_or_init(|| {
        let raw = std::env::var("VICTORY_AMBIENT_SETTLE").ok()?;
        let parsed = parse_settle(&raw)?;
        tracing::info!(
            ms = parsed.ms,
            jump = parsed.jump,
            fresh = parsed.fresh,
            "the stand-in's mean of the light around settles by the clock (VICTORY_AMBIENT_SETTLE)"
        );
        Some(parsed)
    })
}

fn follow(role: Role, elapsed_ms: f32) -> f32 {
    match settle() {
        Some(settle) if role == Role::Radiance => 1.0 - (-elapsed_ms / settle.ms).exp(),
        _ => 0.04,
    }
}

fn frame_ms(role: Role) -> f32 {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    static DT: AtomicU32 = AtomicU32::new(0x4204_0000); // 33.0
    if role != Role::Radiance {
        return f32::from_bits(DT.load(Relaxed));
    }
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if ASKED.swap(now, Relaxed) == now {
        return f32::from_bits(DT.load(Relaxed));
    }
    let last = LAST.swap(now, Relaxed);
    let dt = match now.saturating_sub(last) {
        0 => 1.0,
        dt if last == 0 || dt > 1000 => 33.0,
        dt => dt as f32,
    };
    DT.store(dt.to_bits(), Relaxed);
    dt
}

const LOCAL_DEFAULT: f32 = 12.0;

fn parse_local(set: &str) -> f32 {
    let set = set.trim();
    if set.is_empty() || set == "1" {
        return LOCAL_DEFAULT;
    }
    if set.eq_ignore_ascii_case("off") || set == "0" {
        return 0.0;
    }
    set.parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v >= 0.0)
        .unwrap_or(LOCAL_DEFAULT)
}

fn local() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_LOCAL").map_or(LOCAL_DEFAULT, |v| parse_local(&v))
    })
}

fn parse_occlude(set: &str) -> f32 {
    let set = set.trim();
    if set.is_empty() || set.eq_ignore_ascii_case("off") {
        return 0.0;
    }
    set.parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v >= 0.0)
        .map_or(0.0, |v| v.min(1.0))
}

fn occlude() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("VICTORY_AMBIENT_OCCLUDE").map_or(0.0, |s| parse_occlude(&s));
        if v > 0.0 && set() != Set::Off {
            tracing::info!(occlude = v, "diffuse resolve attenuated by screen-space openness (VICTORY_AMBIENT_OCCLUDE)");
        }
        v
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// Whether a stand-in is on (for the diffuse light or for reflections):
/// set, and the title's rays find nothing.
pub(crate) fn on() -> bool {
    (set() != Set::Off || specular().is_some()) && !crate::pipeline::builder_runs()
}

/// `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>[,occluded]]`: reflections whose
/// rays found nothing take `share` of the estimate along the reflected
/// direction instead of the sky's light; `sky` (0 to 1, 0 if not given) of
/// them stays the title's sky, made no brighter than the estimate. Unset or
/// 0: the title's sky. `occluded`: the estimate is no brighter than the
/// diffuse light at the point and less where the reflected ray runs into the
/// depth (the `OCCLUDED` part of `reflect_light`); without it, the passes as
/// they were.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
    occluded: bool,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut fields = set.split(',');
    let number = |t: Option<&str>| t.and_then(|t| t.trim().parse::<f32>().ok()).filter(|v| v.is_finite());
    let share = number(fields.next()).filter(|v| *v > 0.0)?;
    let sky = number(fields.next()).map_or(0.0, |v| v.clamp(0.0, 1.0));
    let occluded = fields.next().is_some_and(|t| t.trim() == "occluded");
    Some(Specular { share, sky, occluded })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_SPECULAR").unwrap_or_default();
        if set.split(',').nth(2).is_some_and(|t| !t.trim().is_empty() && t.trim() != "occluded") {
            tracing::warn!(value = %set, "VICTORY_AMBIENT_SPECULAR: a third field that is not `occluded` is not taken");
        }
        parse_specular(&set)
    })
}

/// What becomes of the alpha layer's reflections (glass, the eyes' wet
/// layer, decals, foam and wakes on water) whose rays found nothing.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Alpha {
    /// The title's sky light, whatever is around (as the base has it).
    Title,
    /// The estimate along the reflected direction, as opaque surfaces get
    /// (wrong on water: the depth read there is the bottom's).
    Estimate,
    /// The title's sky light, no brighter than this multiple of the light
    /// around ([`Role::Miss`]'s bound pass).
    Bound(f32),
}

/// The multiples a bound may be set to.
const BOUND_RANGE: std::ops::RangeInclusive<f32> = 0.1..=16.0;

/// `VICTORY_AMBIENT_SPECULAR_ALPHA`, parsed; `None`: not one of its forms.
fn parse_alpha(set: &str) -> Option<Alpha> {
    match set.trim() {
        "" | "0" | "off" | "title" => Some(Alpha::Title),
        "1" | "estimate" => Some(Alpha::Estimate),
        "bound" => Some(Alpha::Bound(1.0)),
        set => set
            .strip_prefix("bound:")
            .and_then(|k| k.trim().parse::<f32>().ok())
            .filter(|k| BOUND_RANGE.contains(k))
            .map(Alpha::Bound),
    }
}

/// `VICTORY_AMBIENT_SPECULAR_ALPHA`:
/// - unset, `0`, `off` or `title`: the alpha layer is left as the title has
///   it (its depth is the opaque surface behind the glass, so the estimate is
///   wrong there: dark patches on water);
/// - `1` or `estimate`: the estimate along the reflected direction, as the
///   opaque layer gets (the upstream's default since 2026-11-27, kept here
///   behind the switch: no new picture default for now);
/// - `bound` or `bound:<k>` (k from 0.1 to 16): the title's sky light, no
///   brighter than 1 (or k) times the light around: the slow geometric mean
///   of the luminance of what the picture sends out. That reads neither the
///   surface's depth nor its normal, so the wrong (opaque) depth behind glass
///   and water does not matter.
///
/// Anything else: as unset, with a warning.
pub(crate) fn alpha() -> Alpha {
    static SET: OnceLock<Alpha> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_SPECULAR_ALPHA").unwrap_or_default();
        parse_alpha(&set).unwrap_or_else(|| {
            tracing::warn!(
                value = %set,
                "VICTORY_AMBIENT_SPECULAR_ALPHA is none of unset, 0, off, title, 1, estimate, bound, bound:<0.1 to 16>: \
                 the alpha layer is left as the title has it"
            );
            Alpha::Title
        })
    })
}

/// [`alpha`] as it can be had: a bound whose pipeline could not be made is
/// off (`make` said so), and the alpha layer is left as the title has it.
pub(crate) fn alpha_in_effect() -> Alpha {
    match alpha() {
        Alpha::Bound(_) if pass().is_none_or(|p| p.bound.is_none()) => Alpha::Title,
        a => a,
    }
}

/// `VICTORY_AMBIENT_MEAN_CLEAN`, parsed; `None`: not one of its forms.
fn parse_mean_clean(set: &str) -> Option<bool> {
    match set.trim() {
        "" | "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// `VICTORY_AMBIENT_MEAN_CLEAN=1` (the purple on frosted glass):
/// the keep counts the magenta/violet garbage in the light surfaces send out
/// (what `raise` drops of the resolve's light: `garbage` in the passes) as no
/// light, still one of a cell's 25 places, so the cells and the room's mean
/// leave it out. Its lamp clip takes little off it (green carries most of
/// the luminance), and a few such texels in a dark room made the mean
/// violet; the alpha layer's bound (`bound_sky`) gives its reflections the
/// mean's hue at the cap's brightness, and the occluded fill blends a fifth
/// of the mean in. The cells feed the gathered estimate too, so with it on
/// every stand-in reads the cleaned light.
///
/// Unset or `0`: the keep as it was (`MEAN_CLEAN` not defined, the base's
/// source). Anything else: as unset, with a warning. Off by default: it
/// changes the picture.
fn mean_clean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_MEAN_CLEAN").unwrap_or_default();
        parse_mean_clean(&set).unwrap_or_else(|| {
            tracing::warn!(
                value = %set,
                "VICTORY_AMBIENT_MEAN_CLEAN is none of unset, 0, 1: the room's mean takes in the light as before"
            );
            false
        })
    })
}

/// The keep's defines: with [`mean_clean`], `MEAN_CLEAN`; without, none
/// (the base's source).
fn keep_defines(clean: bool) -> &'static str {
    if clean { "#define MEAN_CLEAN\n" } else { "" }
}

/// What is done after a dispatch of the miss program ([`route`]).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissRoute {
    /// The estimate along the reflected direction (place, gather, reflect).
    Estimate,
    /// The title's sky light bounded by that multiple of the light around.
    Bound(f32),
    /// Left as the title had it: water, layers not known, the alpha layer
    /// with [`Alpha::Title`]. Counted as such.
    Left,
    /// The estimate is wanted but there is no depth it can be made from
    /// (none found, or one the format and size check refuses): left as the
    /// title had it, counted as not ready. Never another layer's path.
    NoDepth,
}

/// Where a dispatch of the miss program goes, by the layer its rays are of
/// (its first root constant), whether a depth was found in its tables,
/// whether that depth passed the format and size check, and the alpha
/// layer's switch ([`alpha_in_effect`]). [`MissRoute::Left`] does not depend
/// on the depth, so it can be decided before the tables are looked at.
pub(crate) fn route(layer: u32, depth_found: bool, depth_valid: bool, alpha: Alpha) -> MissRoute {
    let estimate = if depth_found && depth_valid { MissRoute::Estimate } else { MissRoute::NoDepth };
    match (layer, alpha) {
        (MISS_OPAQUE, _) | (MISS_ALPHA, Alpha::Estimate) => estimate,
        (MISS_ALPHA, Alpha::Bound(k)) => MissRoute::Bound(k),
        _ => MissRoute::Left,
    }
}

/// `VICTORY_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too.
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`: at 0.8 and walls that send out 0.6, 1.9 times
/// one bounce, more near pale surfaces and lamps (the overexposed rooms).
/// With this switch the raise notes, at the 25 places of each cell that the
/// next keep reads, which share of the light there is the title's own; the
/// keep counts each place's light by that share. Light that is the
/// surface's own (lamps) is counted down as well where the stand-in raised
/// it: shortcut, no albedo to tell the two apart.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default();
        set.trim().parse().ok().filter(|v: &f32| v.is_finite() && *v > 0.0).unwrap_or(0.0)
    })
}

/// The most light transparent surfaces and particles get from their volume,
/// as a multiple of the light around (`VICTORY_PARTICLE_LIGHT_CLAMP=<multiple>`;
/// unset or 0: what the title has, off; [`Role::ParticleLight`]). From
/// lobomfz/VIctory-xmem e5a0032 (there `VICTORY_AMBIENT_ALPHA`, on at 1).
///
/// The title keeps that light in a volume before the eye (32x16 cells, 64
/// deep) from rays of its own (`CS_GatherAlphaVBuffer`, `CS_ShadeAlpha`, then
/// a variance and a spatial filter). Without the structures its rays find the
/// sky from everywhere, and the dust and smoke in a room's air are lit as
/// under the open sky: white specks and a pale veil over the picture. Bounded
/// by the air's pass, right after the program that writes it, as the stand-in
/// for the indirect light runs (`VICTORY_AMBIENT`).
fn particle_light() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        particle_light_from(&std::env::var("VICTORY_PARTICLE_LIGHT_CLAMP").unwrap_or_default())
    })
}

/// [`particle_light`] from its setting: a finite multiple over 0, else 0 (off).
fn particle_light_from(set: &str) -> f32 {
    set.trim()
        .parse()
        .ok()
        .filter(|v: &f32| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

/// The bound the air's pass gives `role`'s volume: [`particle_light`] or [`air`].
fn volume_bound(role: Role) -> f32 {
    if role == Role::ParticleLight {
        particle_light()
    } else {
        air()
    }
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#ifdef DITHER_FRAME
#undef RS
#define RS "RootConstants(num32BitConstants=13, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#endif
#ifdef TITLE_CAMERA
// The title's camera (`VICTORY_AMBIENT_CAMERA=title`): one root signature for every pass, with the
// 13th constant (the frame) whether the dither moves or not, the resolve's constant buffer at b1
// (`camera`) and the title's normals at u3 (`raise` with TITLE_NORMALS).
#undef RS
#define RS "RootConstants(num32BitConstants=13, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), DescriptorTable(CBV(b1)), DescriptorTable(UAV(u3))"
#endif
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
#define POINTS_READY (PX * PY * 3)
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
#ifdef DITHER_FRAME
    uint frame;
#endif
};
#ifdef DITHER_FRAME
// The interleaved-gradient noise moved with the frame (`VICTORY_AMBIENT_DITHER=frame`), as its
// usual animated form has it: the texel shifted by 5.588238 per frame over 64 frames. At frame 0
// it is the still noise.
#define DITHERED(p) frac(52.9829189 * frac(dot(float2(p) + 5.588238 * float(frame % 64), float2(0.06711056, 0.00583715))))
#endif
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written).
#define SHARES (2 * CELLS + 1)
// After the shares, with a bound on (GEO_MEAN): the slow geometric mean of
// the cells' luminance (x; w: written).
#define GEO (SHARES + 25 * CELLS)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
#ifdef TITLE_CAMERA
// The camera the last resolve was given (`camera`), from CAMERA_SLOT on: its near plane, tan_y and
// 1 if it was taken (else the guesses); the three rows of its rotation from the world into the
// stand-in's view (x right, y up, z away); then how many times it was taken and fell back.
#define CAMERA_SLOT (GEO + 1)
// The guesses, as the constants give them (`near` and `tan_y` name the camera's from here on).
float2 guessed() { return float2(near, tan_y); }
static float camera_near = 0.1;
static float camera_tan_y = 0.45;
// The camera a pass works with: the last resolve's if it was taken, else the guesses. (The
// reflections' stand-in comes before the resolve in a frame: it takes the frame before's.)
void take_camera() {
    float4 c = cells[CAMERA_SLOT];
    float2 g = guessed();
    camera_near = c.z == 1.0 ? c.x : g.x;
    camera_tan_y = c.z == 1.0 ? c.y : g.y;
}
#define near camera_near
#define tan_y camera_tan_y
#endif
#ifdef TITLE_NORMALS
// The title's own normals (`VICTORY_AMBIENT_NORMALS=title`): this frame's, which the resolve has
// just written at u3, two 8-bit channels holding a world direction (z up) in the octahedral form.
// A curved mesh's normal is smooth there; the depth's is one flat direction a triangle.
RWTexture2D<float2> title_normals : register(u3);
// cos(75 degrees): the most the title's normal may lie from the depth's.
#define TITLE_NORMAL_CONE 0.258819
// The octahedral form: the channels, -1 to 1, are x and y on the octahedron |x| + |y| + |z| = 1,
// its upper half as it lies and the lower folded over the diagonals.
float3 octahedral(float2 e) {
    float2 f = e * 2.0 - 1.0;
    float3 n = float3(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}
// The title's normal at p (the point c), in the stand-in's view and towards the eye; `fallback`
// (the depth's) where the camera was not taken, at a step in the depth (an edge: the normal may be
// the other side's), on the sky, where the texel holds none (zero, not a number), or where it lies
// more than 75 degrees from the depth's.
float3 titled(int2 p, float3 c, float3 fallback, bool step) {
    if (cells[CAMERA_SLOT].z != 1.0 || step || c.z >= 999.0) return fallback;
    float2 e = title_normals[uint2(p)];
    if (any(isnan(e)) || all(e == 0.0)) return fallback;
    float3 w = octahedral(e);
    float3 n = float3(dot(cells[CAMERA_SLOT + 1].xyz, w), dot(cells[CAMERA_SLOT + 2].xyz, w), dot(cells[CAMERA_SLOT + 3].xyz, w));
    n = normalize(n);
    if (dot(n, c) > 0.0) n = -n;
    return any(isnan(n)) || dot(n, fallback) < TITLE_NORMAL_CONE ? fallback : n;
}
#endif

// The garbage the title's light holds: what `raise` drops of the resolve's
// light, and the keep (with MEAN_CLEAN) of the light surfaces send out.
bool garbage(float3 c) {
    // Magenta/violet garbage the probes' memory held (green far under red and
    // blue): dropped, as VIctory-Belobug-AMD does (ambient.rs, "Filter magenta
    // garbage probes"). Seen on an RTX 5080 as a purple-blue glow on a lit
    // sheet of paper in an indoor scene; not an AMD-only fault.
    if (c.g < 0.5 * min(c.r, c.b) && max(c.r, c.b) > 0.02) return true;
    // And the bluer kind of it (blue over 2.5x green and over red): left as
    // a faint violet by the line above. The sky's light keeps green above
    // 0.4x blue, sunsets keep blue low, so neither is touched.
    return c.b > 2.5 * c.g && c.b > c.r && c.b > 0.02;
}

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

// The surface's direction at a texel (towards the eye), from the depth around it: the
// neighbours on the side nearer its own depth. With NORMAL_SPAN (texels, `VICTORY_AMBIENT_NORMALS`)
// it is the mean of that and the directions across 2, 4, ... NORMAL_SPAN texels on each side,
// stopping at the first span that crosses a jump in depth: a curved mesh's faces then blend
// into one another instead of each taking one flat direction, and edges keep their own.
float3 facing(int2 p, float2 size, float3 c) {
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
#if NORMAL_SPAN > 1
    // A texel's width in metres at that depth; a span may change depth by 8 of them a texel.
    float texel = 2.0 * tan_y * c.z / size.y;
    float3 sum = n;
    [loop] for (int s = 2; s <= NORMAL_SPAN; s *= 2) {
        float3 l2 = seen(p + int2(-s, 0), size), r2 = seen(p + int2(s, 0), size);
        float3 u2 = seen(p + int2(0, -s), size), d2 = seen(p + int2(0, s), size);
        float most = 8.0 * s * texel;
        if (abs(l2.z - c.z) > most || abs(r2.z - c.z) > most || abs(u2.z - c.z) > most || abs(d2.z - c.z) > most) break;
        float3 m = normalize(cross(d2 - u2, r2 - l2) + float3(0, 0, -1e-9));
        if (dot(m, c) > 0.0) m = -m;
        sum += m;
    }
    n = normalize(sum);
#endif
#ifdef TITLE_NORMALS
    // The title's own where it has one: a neighbour more than 8 texels' widths away in depth is a step.
    float edge = 16.0 * tan_y * c.z / size.y;
    n = titled(p, c, n, max(max(abs(l.z - c.z), abs(r.z - c.z)), max(abs(u.z - c.z), abs(d.z - c.z))) > edge);
#endif
    return n;
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
#ifdef MEAN_CLEAN
        // The garbage `raise` drops (`VICTORY_AMBIENT_MEAN_CLEAN`): no light,
        // still one of the 25. Before the clip below, which takes little off
        // it: green carries most of the luminance.
        if (garbage(c)) c = 0.0;
#endif
        // Lamps and glints count, but not for everything.
        c /= max(1.0, dot(c, LUMA) / 20.0);
        // Not the stand-in's own light, reflected (`once`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
#ifndef SETTLE_JUMP
#define SETTLE_JUMP 0.0
#endif
#ifndef SETTLE_FRESH
#define SETTLE_FRESH 0.0
#endif
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
#ifdef GEO_MEAN
    // Also the mean of the logarithms of the luminance of the cells that send
    // out anything: a window with the sunset in it is a third of a cell and
    // 200 times the room, and the plain mean is the window's; this one is the
    // room's. Only with a bound on (it is 2,304 logarithms in one thread).
    float logs = 0, lit = 0;
    for (uint i = 0; i < CELLS; i++) {
        sum += cells[i].rgb;
        float l = dot(cells[i].rgb, LUMA);
        if (l > 1e-5) { logs += log(l); lit += 1.0; }
    }
#else
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
#endif
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    if (was.a == 0.0 && !any(now > 0.0)) return;
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = SETTLE_JUMP > 0.0 && was.a > 0.0 && max(a / b, b / a) > SETTLE_JUMP;
    float step = jumped ? 1.0 : follow;
    float next_a = SETTLE_FRESH > 0.0 ? (was.a > 0.0 && !jumped ? was.a + 0.033 : 0.001) : 1.0;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, step) : now, next_a);
#ifdef GEO_MEAN
    float4 wasg = cells[GEO];
    float g = lit > 0.0 ? exp(logs / lit) : 0.0;
    cells[GEO] = float4(wasg.a > 0.0 ? lerp(wasg.x, g, step) : g, 0.0, 0.0, 1.0);
#endif
}
#endif

#ifdef PLACE
#ifndef LOCAL_DIST
#define LOCAL_DIST 12.0
#endif
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
#ifdef TITLE_CAMERA
    take_camera();
#endif
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    float wz = LOCAL_DIST > 0.0 ? min(p.z, LOCAL_DIST) : p.z;
    float w = (LOCAL_DIST > 0.0 && p.z >= 400.0) ? 0.01 : wz * wz;
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, w);
}
#endif
#ifdef CAMERA_CHECK
// `VICTORY_AMBIENT_CAMERA=title`: the camera the resolve is given, from its constant buffer (b1, as
// the resolve's table holds it). At row CAMERA_ROTATION a 4x4 whose 3x3 block's columns are the
// camera's axes in the world (x right, y up, z back: it looks down -z), at row CAMERA_PROJECTION
// its projection, taking points as rows (w is -z; depth reversed, 1 at the near plane). Taken if
// the block is a rotation (rows of unit length and orthogonal within 1e-2, determinant +1), w is
// -z, tan_y is from 0.05 to 2 and the near plane from 0.001 to 10; else the guesses. Each dispatch
// counted as one or the other. (Any comparison with a NaN is false: not taken.)
cbuffer Camera : register(b1) { float4 camera_rows[CAMERA_ROWS]; };
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void camera() {
    float3 r0 = camera_rows[CAMERA_ROTATION].xyz;
    float3 r1 = camera_rows[CAMERA_ROTATION + 1].xyz;
    float3 r2 = camera_rows[CAMERA_ROTATION + 2].xyz;
    float4 p1 = camera_rows[CAMERA_PROJECTION + 1];
    float4 p2 = camera_rows[CAMERA_PROJECTION + 2];
    float4 p3 = camera_rows[CAMERA_PROJECTION + 3];
    float t = 1.0 / p1.y;
    float n = p3.z / (1.0 + abs(p2.z));
    bool unit = abs(length(r0) - 1.0) <= 1e-2 && abs(length(r1) - 1.0) <= 1e-2 && abs(length(r2) - 1.0) <= 1e-2;
    bool square = abs(dot(r0, r1)) <= 1e-2 && abs(dot(r0, r2)) <= 1e-2 && abs(dot(r1, r2)) <= 1e-2;
    bool proper = dot(r0, cross(r1, r2)) > 0.0;
    bool lens = abs(p2.w + 1.0) <= 1e-3 && t >= 0.05 && t <= 2.0 && n >= 1e-3 && n <= 10.0;
    bool taken = unit && square && proper && lens;
    cells[CAMERA_SLOT] = taken ? float4(n, t, 1.0, 0.0) : float4(guessed(), 0.0, 0.0);
    // Into the stand-in's view: the block's columns, the third turned (its z is away).
    cells[CAMERA_SLOT + 1] = float4(r0.x, r1.x, r2.x, 0.0);
    cells[CAMERA_SLOT + 2] = float4(r0.y, r1.y, r2.y, 0.0);
    cells[CAMERA_SLOT + 3] = float4(-r0.z, -r1.z, -r2.z, 0.0);
    cells[CAMERA_SLOT + 4] += taken ? float4(1.0, 0.0, 0.0, 0.0) : float4(0.0, 1.0, 0.0, 0.0);
}
// No constant buffer where the camera should be: the guesses, counted as a fall back.
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void camera_guess() {
    cells[CAMERA_SLOT] = float4(guessed(), 0.0, 0.0);
    cells[CAMERA_SLOT + 4] += float4(0.0, 1.0, 0.0, 0.0);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
#ifdef TITLE_CAMERA
    take_camera();
#endif
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
    if (all(at.xy == 0)) points[POINTS_READY] = float4(cells[CELLS].a > 0.0 ? 1.0 : 0.0, 0, 0, 0);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float3 c = scattered[at];
    if (any(isnan(c)) || any(isinf(c))) { scattered[at] = 0; return; }
    if (points[POINTS_READY].x == 0.0) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float cap = air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far);
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
#ifdef OCCLUDED
// How open a point is, as `raise` takes it (the creases' shade).
float open_at(int2 p, float2 size, float3 c, float3 n) {
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
#ifdef DITHER_FRAME
    noise = DITHERED(p);
#endif
    if (!(strength > 0.0 && px >= 1.5 && c.z < 400.0)) return 1.0;
    float sum = 0.0;
    const int N = 12;
    for (int i = 0; i < N; i++) {
        float a = i * 2.399963 + noise * 6.2831853;
        float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
        float3 v = seen(p + int2(round(o)), size) - c;
        float vv = dot(v, v);
        float over = dot(v, n) - 0.004 * c.z - 0.005;
        sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
    }
    return saturate(1.0 - strength * 2.0 * sum / N);
}
// How open the reflected ray's way out is: marched over the depth in 5 steps
// (closer together near the point), out to a metre or up to 4 for points
// farther away. At the first step behind the depth (by more than a little,
// by less than a wall's thickness) the ray is taken as blocked and the fill
// scaled down, the more the nearer the hit: 0.3 at the point, 0.7 at the
// march's end. Off the screen, towards the eye, or clear: open.
//
// Scaled, not the light of the hit's point: that light is in the cells only,
// 64x36 of the frame before, and a hit's cell can hold a window or a lamp
// (the bright squares again); and where the hit is on screen the title's own
// screen-space resolve, which comes next, writes it over this texel anyway.
// What stays of this value is where that march found nothing, and there a
// darker fill is the safer guess for a ray into a wall or a corner.
float ray_open(float3 c, float3 ray, float2 size) {
    float reach = clamp(0.3 * c.z, 1.0, 4.0);
    float aspect = size.x / size.y;
    [unroll] for (int i = 1; i <= 5; i++) {
        float t = reach * float(i * i) / 25.0;
        float3 q = c + ray * t;
        if (q.z <= near) return 1.0;
        float2 ndc = float2(q.x / (tan_y * aspect * q.z), -q.y / (tan_y * q.z));
        if (any(abs(ndc) >= 1.0)) return 1.0;
        float z = seen(int2((ndc * 0.5 + 0.5) * size), size).z;
        float behind = q.z - z;
        if (behind > 0.01 + 0.01 * z && behind < 0.5 + 0.25 * z) return 0.3 + 0.4 * t / reach;
    }
    return 1.0;
}
#endif
// Each texel of the reflections' image (half the picture's size): the light
// the points around send along the reflected direction, as `raise` takes it
// along the normal; `level` is the share, `constant` the share of the
// title's sky kept, made no brighter than that.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
#ifdef TITLE_CAMERA
    take_camera();
#endif
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float3 n = facing(p, size, c);
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    // Radiance from the first moments: three times the direction's share
    // for an even spread of directions, a little less for a smooth image.
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
#ifdef OCCLUDED
    // No brighter than the diffuse light at the point (`raise`'s level there,
    // with the reflections' share for the diffuse one: this pass is not given
    // that), instead of 3 times the points' mean; less where the ray runs
    // into the depth.
    float3 diffuse = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    diffuse = clamp(diffuse, 0.2 * all, 2.5 * all);
    diffuse = lerp(diffuse, cells[CELLS].rgb, 0.2) * level * open_at(p, size, c, n);
    found = max(found, 0.1 * all);
    found = min(lerp(found, cells[CELLS].rgb, 0.2) * level, diffuse) * ray_open(c, ray, size);
#else
    found = clamp(found, 0.1 * all, 3.0 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level;
#endif
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    was *= min(1.0, dot(found, LUMA) / max(has, 1e-6));
    reflected[at.xy] = lerp(found, was, constant);
}
#endif

#ifdef BOUND
RWTexture2D<float3> reflected : register(u0);
// The alpha layer's reflections keep the title's sky light, but no more than
// `level` times the light around: the slow geometric mean of the luminance of
// what the picture sent out (GEO; until a mean has been written, the plain
// mean's luminance), one value for the whole picture. Nothing of the texel's
// own depth or normal is read. What is taken away goes towards the colour
// around, so what is left of a blue sky indoors is not a blue sheen. Both
// ends of the blend have luminance `cap`, so the result has too.
//
// Adapted from upstream VIctory pull request #63 (its BOUND pass and log
// mean; `Pass::bound`).
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void bound_sky(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 was = reflected[at.xy];
    if (any(isnan(was)) || any(isinf(was))) { reflected[at.xy] = 0.0; return; }
    was = max(was, 0.0);
    float has = dot(was, LUMA);
    if (has <= 0.0) return;
    float3 room = max(cells[CELLS].rgb, 0.0);
    float4 geo = cells[GEO];
    float around = geo.w > 0.0 ? geo.x : dot(room, LUMA);
    float cap = level * around;
    if (has <= cap) return;
    float kept = cap / has;
    float3 toned = room * (cap / max(dot(room, LUMA), 1e-6));
    reflected[at.xy] = lerp(toned, was * kept, kept);
}
#endif

#if defined(RAISE) || defined(HOLD)
#ifdef FLOAT_COLOR
RWTexture2D<float4> light : register(u0);
float3 read_light(int2 p) { return light[p].rgb; }
void write_light(int2 p, float3 c) { light[p] = float4(c, light[p].a); }
#else
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    if (any(isnan(c)) || any(isinf(c))) return 0u;
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
float3 read_light(int2 p) { return unpack(light[p]); }
void write_light(int2 p, float3 c) { light[p] = pack(c); }
#endif
#endif

#ifdef RAISE
#ifndef COLOR_GUARD
#define COLOR_GUARD
#endif
#ifndef OCCLUDE_STRENGTH
#define OCCLUDE_STRENGTH 0.0
#endif
#ifndef SETTLE_FRESH
#define SETTLE_FRESH 0.0
#endif
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    COLOR_GUARD
#ifdef TITLE_CAMERA
    take_camera();
#endif
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    if (constant <= 0.0 && cells[CELLS].a == 0.0) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 n = facing(p, size, c);
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
#ifdef DITHER_FRAME
    noise = DITHERED(p);
#endif
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        write_light(p, found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    float macro_open = open;
    if (OCCLUDE_STRENGTH > 0.0 && c.z < 400.0) {
        float mrad = 12.0;
        float mpx = min(mrad * size.y / (2.0 * tan_y * c.z), 256.0);
        if (mpx >= 3.0) {
            float msum = 0.0;
            float valid = 0.0;
            const int M = 16;
            for (int j = 0; j < M; j++) {
                float a = j * 2.399963 + noise * 6.2831853 + 1.0471975;
                float2 o = float2(cos(a), sin(a)) * (sqrt((j + 0.5) / M) * mpx);
                int2 q = p + int2(round(o));
                if (q.x < 0 || q.x >= int(width) || q.y < 0 || q.y >= int(height)) {
                    continue;
                }
                valid += 1.0;
                float3 v = seen(q, size) - c;
                float vv = dot(v, v);
                float over = dot(v, n) - 0.01 * c.z - 0.05;
                float sky_w = v.y > 0.0 ? 1.35 : 0.85;
                msum += sky_w * max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (mrad * mrad));
            }
            if (valid > 0.0) {
                macro_open = min(open, saturate(1.0 - 2.2 * msum / valid));
            }
        }
    }
    float vis = OCCLUDE_STRENGTH > 0.0 ? lerp(open, macro_open, OCCLUDE_STRENGTH) : open;
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * vis;
    if (any(isnan(found)) || any(isinf(found))) found = 0.0;
    float3 was = read_light(p);
    if (any(isnan(was)) || any(isinf(was))) was = 0.0;
    if (OCCLUDE_STRENGTH > 0.0) {
        was *= lerp(1.0, macro_open, OCCLUDE_STRENGTH);
    }
    // The magenta/violet garbage the probes' memory held: dropped.
    if (garbage(was)) was = 0.0;
    // What the program left counts as far as it can be true: the sky's light
    // outdoors, not the blocks of other memory.
    float bound_most = SETTLE_FRESH > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / SETTLE_FRESH)) : most;
    float top = max(dot(found, LUMA) * bound_most, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    float3 now = max(was, found);
    if (any(isnan(now)) || any(isinf(now))) now = 0.0;
    write_light(p, now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = dot(was, LUMA) / max(dot(now, LUMA), 1e-6);
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points' (one extra slot for `POINTS_READY`).
const CELLS: u64 = 64 * 36;
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
const POINT_BYTES: u64 = (160 * 90 * 3 + 1) * 16;

/// The cells' buffer: one more value (the geometric mean, `GEO`) with a
/// bound on, as the base has it without.
const fn cell_bytes(geo: bool) -> u64 {
    if geo { CELL_BYTES + 16 } else { CELL_BYTES }
}

/// Color-checked `raise` and `hold` (`Role::Reflect`) pipelines sharing P26's
/// `cells` and `points` buffers, binding `ColorSettings` CBV at root slot 5.
struct ColorPass {
    root: ID3D12RootSignature,
    raise: ID3D12PipelineState,
    raise_float: ID3D12PipelineState,
    raise_titled: Option<ID3D12PipelineState>,
    raise_titled_float: Option<ID3D12PipelineState>,
    hold: ID3D12PipelineState,
    hold_float: ID3D12PipelineState,
}

struct Pass {
    /// Made with `DITHER_FRAME`: the root signature has 13 constants.
    dither: bool,
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    /// The alpha layer's bound ([`Alpha::Bound`], `bound_sky`): made only
    /// with it on, and then the mean keeps the geometric mean too.
    ///
    /// The bound and its log-mean luminance are adapted from upstream VIctory
    /// pull request #63. Taken: the BOUND pass and the log mean. Changed here: off unless
    /// asked for, routed on layer and checked depth, the log mean only with
    /// the bound on, a failed pipeline turns the bound off alone, its own
    /// count in the ten-second line.
    bound: Option<ID3D12PipelineState>,
    /// With the title's camera ([`title::Title::camera`]): the pass that
    /// takes it from the resolve's constant buffer, and the one that gives
    /// the guesses where there is none (`camera`, `camera_guess`).
    camera: Option<(ID3D12PipelineState, ID3D12PipelineState)>,
    /// With the title's normals as well: `raise` reading them.
    raise_titled: Option<ID3D12PipelineState>,
    /// Color-checked `raise` (packed & float, plain & titled) and `hold`
    /// (`Role::Reflect`) sharing this `Pass`'s `cells` and `points`.
    color: ColorPass,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

impl Pass {
    /// How many root constants its root signature has: the base's 12, and
    /// the frame with [`dither`] or the title's camera.
    fn constants(&self) -> usize {
        if self.dither || self.camera.is_some() { 13 } else { 12 }
    }
}

/// `VICTORY_AMBIENT_NORMALS=<texels>` (2 to 32; unset, 0 or 1: off): the stand-in takes a
/// surface's direction over that span of the depth around it, not from its neighbours alone
/// (a normal from the nearest depth is one flat direction across each triangle, so a
/// curved mesh in shade shows its faces). Off by default: the passes as they were. `title`: no
/// span, `raise` takes the title's own normals instead ([`title`], with `VICTORY_AMBIENT_CAMERA`).
fn normal_span() -> u32 {
    static SPAN: OnceLock<u32> = OnceLock::new();
    *SPAN.get_or_init(|| parse_span(&std::env::var("VICTORY_AMBIENT_NORMALS").unwrap_or_default()))
}

fn parse_span(value: &str) -> u32 {
    value.trim().parse::<u32>().ok().filter(|&n| n >= 2).map_or(0, |n| n.min(32))
}

/// `VICTORY_AMBIENT_DITHER=frame`: the interleaved-gradient noise
/// that turns the creases' shade samples (and which points `raise` takes)
/// moves with the frame, so the upscaler averages it away instead of keeping
/// it as a still grain on the floor. Unset, `off`, `0` or anything else: off,
/// and the passes and their constants are the base's (`DITHER_FRAME` is not
/// defined, 12 root constants).
fn dither() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_DITHER").unwrap_or_default();
        if !matches!(set.trim(), "" | "off" | "0" | "frame") {
            tracing::warn!(value = %set, "VICTORY_AMBIENT_DITHER is none of unset, off, 0, frame: the dither stays still");
        }
        parse_dither(&set)
    })
}

fn parse_dither(value: &str) -> bool {
    value.trim() == "frame"
}

/// Color-settings root signature override and CBV selector injected only into
/// `ColorPass` pipelines (`color_source`), keeping `SOURCE` free of `b1`/`u3`
/// outside the title camera/normals blocks.
const COLOR_SETTINGS_HEADER: &str = r#"static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
#undef RS
#define RS "RootConstants(num32BitConstants=13, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), DescriptorTable(CBV(b1)), DescriptorTable(UAV(u3))"
cbuffer ColorSettings : register(b1) {
#ifdef HOLD
    uint packed_color : packoffset(c42.x);
#else
    uint packed_color : packoffset(c2.w);
#endif
};
bool writes_this_image() {
#ifdef FLOAT_COLOR
    return packed_color == 0;
#else
    return packed_color != 0;
#endif
}
"#;

/// Reflection-hold pass (`Role::Reflect`) appended only to `ColorPass` shaders
/// so it shares P26's `cells` and `points` buffers without altering `SOURCE`.
const COLOR_HOLD_SOURCE: &str = r#"
#ifdef HOLD
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
    if (!writes_this_image()) return;
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 around = float3(1.0, 0.98, 0.94) * constant;
    if (constant <= 0.0) {
        if (points[POINTS_READY].x == 0.0) return;
        float2 g = (float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY) - 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        around = 0;
        for (int k = 0; k < 4; k++) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
            float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
            uint at0 = (q.y * PX + q.x) * 3;
            around += b.x * b.y * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        }
        around = lerp(around, cells[CELLS].rgb, 0.2);
    }
    float3 c = read_light(at.xy);
    if (any(isnan(c)) || any(isinf(c))) { write_light(at.xy, 0.0); return; }
    float top = most * dot(around, LUMA);
    float has = dot(c, LUMA);
    if (has > top) write_light(at.xy, c * (top / has));
}
#endif
"#;

fn color_source(part: &str, span: u32, more: &str, dither: bool) -> String {
    const ANCHOR: &str = "static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);\n";
    let guard = "#define COLOR_GUARD if (!writes_this_image()) return;\n";
    let base = source(part, span, &format!("{guard}{more}"), dither);
    format!("{}{COLOR_HOLD_SOURCE}", base.replacen(ANCHOR, COLOR_SETTINGS_HEADER, 1))
}

/// The source of one pass: `part` and the span defined, then `more` (defines
/// after the base's two; none: the base's source), then with `dither`
/// `DITHER_FRAME`. Without it the string is the base's.
fn source(part: &str, span: u32, more: &str, dither: bool) -> String {
    let dither = if dither { "#define DITHER_FRAME\n" } else { "" };
    format!("#define {part}\n#define NORMAL_SPAN {span}\n{more}{dither}{SOURCE}")
}

/// The passes. `bound`: the alpha layer's bound is wanted ([`Alpha::Bound`]);
/// if its pipeline cannot be made it is off, with a warning, and the rest
/// are made as without it. `occluded`: the reflections' estimate with its
/// march and cap ([`Specular`]'s third field). `dither`: the noise moves with
/// the frame ([`dither`]); every pass then has `DITHER_FRAME` defined and the
/// root signature a 13th constant, the frame. `clean`: the keep leaves the
/// light's garbage out ([`mean_clean`], `MEAN_CLEAN`); the other passes are
/// made as without it.
///
/// Nothing keeps these pipelines across runs or calls (they do not go into
/// the host's pipeline library): each is compiled from its source here,
/// with every switch it depends on given in its defines. (The runtime makes
/// them with [`build`], which takes the title's switches too.)
#[cfg(test)]
fn make(
    device: &ID3D12Device,
    buffer: impl Fn(u64) -> Option<ID3D12Resource>,
    span: u32,
    bound: bool,
    occluded: bool,
    dither: bool,
    clean: bool,
) -> windows::core::Result<Pass> {
    build(device, buffer, Switches { span, bound, occluded, dither, clean, title: title::Title::default() })
}

/// What the passes are made with ([`make`]'s, and what of the title they
/// take).
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct Switches {
    span: u32,
    bound: bool,
    occluded: bool,
    dither: bool,
    clean: bool,
    title: title::Title,
}

/// The passes, as [`make`] says, and with the title's camera
/// ([`title::Title::camera`]) every pass made with its defines (one root
/// signature for all, the 13th constant and the camera's and normals'
/// tables), the camera's two passes, and with the normals a `raise` that
/// reads them (none, with a warning, if the card cannot load them through
/// an unordered view). Without the title, the base's passes.
fn build(
    device: &ID3D12Device,
    buffer: impl Fn(u64) -> Option<ID3D12Resource>,
    switches: Switches,
) -> windows::core::Result<Pass> {
    let Switches { span, bound, occluded, dither, clean, title } = switches;
    let taken = title::defines(title);
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, more: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let more = format!("{more}{taken}");
        let code = crate::host::compile(&source(part, span, &more, dither), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", keep_defines(clean), s!("keep"))?;
    let bound = if bound {
        pipeline("BOUND", "", s!("bound_sky"))
            .inspect_err(|e| {
                tracing::warn!(
                    error = %e,
                    "no bound for the alpha layer's reflections (VICTORY_AMBIENT_SPECULAR_ALPHA): it is left as the \
                     title has it; the other stand-ins run as before"
                );
            })
            .ok()
    } else {
        None
    };
    let geo = bound.is_some();
    let local_def = format!("#define LOCAL_DIST {:.6}\n", local());
    let settle_jump = settle().map_or(0.0, |s| s.jump);
    let settle_fresh = settle().map_or(0.0, |s| s.fresh);
    let mean_defs = format!(
        "{}#define SETTLE_JUMP {:.6}\n#define SETTLE_FRESH {:.6}\n",
        if geo { "#define GEO_MEAN\n" } else { "" },
        settle_jump,
        settle_fresh,
    );
    let raise_defs = format!(
        "#define OCCLUDE_STRENGTH {:.6}\n#define SETTLE_FRESH {:.6}\n",
        occlude(),
        settle_fresh,
    );
    let mean = pipeline("KEEP", &mean_defs, s!("mean"))?;
    let place = pipeline("PLACE", &local_def, s!("place"))?;
    let gather = pipeline("GATHER", "", s!("gather"))?;
    let raise = pipeline("RAISE", &raise_defs, s!("raise"))?;
    let air = pipeline("AIR", "", s!("clear_air"))?;
    let reflect = pipeline("REFLECT", if occluded { "#define OCCLUDED\n" } else { "" }, s!("reflect_light"))?;
    let camera = if title.camera {
        Some((pipeline("CAMERA_CHECK", "", s!("camera"))?, pipeline("CAMERA_CHECK", "", s!("camera_guess"))?))
    } else {
        None
    };
    let can_load_r8g8 = title.camera && title.normals && title::loads_r8g8(device);
    let raise_titled = if title.camera && title.normals {
        if can_load_r8g8 {
            let titled_defs = format!("{raise_defs}{}", title::NORMALS_DEFINE);
            pipeline("RAISE", &titled_defs, s!("raise"))
                .inspect_err(|e| tracing::warn!(error = %e, "no raise with the title's normals: the depth's directions"))
                .ok()
        } else {
            tracing::warn!(
                "the card loads no R8G8_UNORM through an unordered view: no raise with the title's normals \
                 (VICTORY_AMBIENT_NORMALS=title), the depth's directions"
            );
            None
        }
    } else {
        None
    };
    let mut color_root: Option<ID3D12RootSignature> = None;
    let mut color_pipeline = |part: &str, more: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let more = format!("{more}{taken}");
        let code = crate::host::compile(&color_source(part, span, &more, dither), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if color_root.is_none() {
                color_root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&color_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let color_raise = color_pipeline("RAISE", &raise_defs, s!("raise"))?;
    let color_raise_float = color_pipeline("RAISE", &format!("#define FLOAT_COLOR\n{raise_defs}"), s!("raise"))?;
    let (color_raise_titled, color_raise_titled_float) = if raise_titled.is_some() {
        let titled_defs = format!("{raise_defs}{}", title::NORMALS_DEFINE);
        let packed = color_pipeline("RAISE", &titled_defs, s!("raise")).ok();
        let float = color_pipeline("RAISE", &format!("#define FLOAT_COLOR\n{titled_defs}"), s!("raise")).ok();
        (packed, float)
    } else {
        (None, None)
    };
    let color_hold = color_pipeline("HOLD", "", s!("hold"))?;
    let color_hold_float = color_pipeline("HOLD", "#define FLOAT_COLOR\n", s!("hold"))?;
    let color = ColorPass {
        root: color_root.ok_or_else(windows::core::Error::empty)?,
        raise: color_raise,
        raise_float: color_raise_float,
        raise_titled: color_raise_titled,
        raise_titled_float: color_raise_titled_float,
        hold: color_hold,
        hold_float: color_hold_float,
    };
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        dither,
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        reflect,
        bound,
        camera,
        raise_titled,
        color,
        cells: made(title::cell_bytes(geo, title.camera))?,
        points: made(POINT_BYTES)?,
    })
}

fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let bound = matches!(alpha(), Alpha::Bound(_));
        let occluded = specular().is_some_and(|s| s.occluded);
        let dither = dither();
        if dither {
            tracing::info!("the stand-in's dither moves with the frame (VICTORY_AMBIENT_DITHER=frame)");
        }
        let clean = mean_clean();
        if clean {
            tracing::info!("ambient: the room's mean leaves out magenta/violet garbage (VICTORY_AMBIENT_MEAN_CLEAN=1)");
        }
        let title = title::wanted();
        if title.camera {
            tracing::info!(
                normals = title.normals,
                "ambient: the stand-in's camera from the resolve's constant buffer where it passes the check \
                 (VICTORY_AMBIENT_CAMERA=title; normals: VICTORY_AMBIENT_NORMALS=title)"
            );
        }
        let switches = Switches { span: normal_span(), bound, occluded, dither, clean, title };
        let made = build(&host.device, |bytes| host.uav_buffer(bytes), switches)
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok();
        // `VICTORY_AMBIENT_FLIP`: the passes without the title's switches
        // too, at the same start (unset: nothing is made).
        #[cfg(feature = "diagnostics")]
        if let Some(titled) = &made {
            flip::make(&host.device, titled, switches);
        }
        made
    })
    .as_ref()
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth (the image's but for [`Role::Miss`]).
    pub(crate) depth_size: [u32; 2],
    /// For [`Role::Resolve`], what of the title the passes take
    /// ([`title`]); none for the other roles.
    pub(crate) title: title::TitleViews,
}

/// For the line every ten seconds: what the stand-in for reflections did.
struct Said {
    /// Dispatches of the miss program it followed, frames they were in,
    /// and those it left as they were: of water, and before a frame's
    /// light was kept (or no tables).
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    last_frame: AtomicU64,
    /// Bit 0 opaque surfaces, 1 alpha, 2 water, 3 others.
    layers: AtomicU64,
    /// Dispatches of the alpha layer whose sky light was bounded (not
    /// counted in `ran`, `water` or `not_ready`).
    bounded: AtomicU64,
}

static SAID_MISS: Said = Said {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
    bounded: AtomicU64::new(0),
};

/// What came of a dispatch of the miss program, counted for the line.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum MissNote {
    /// The estimate, on surfaces of that layer.
    Ran(u32),
    /// The alpha layer's sky light, bounded ([`MissRoute::Bound`]).
    Bounded,
    Water,
    NotReady,
}

/// Counts what came of a dispatch of the miss program; every ten seconds an
/// info line says it, so a run shows that the stand-in ran and where.
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    if specular().is_none() {
        return;
    }
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Bounded => {
            s.bounded.fetch_add(1, Relaxed);
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let layers = s.layers.swap(0, Relaxed);
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    let Specular { share, sky, occluded } = specular().unwrap_or(Specular { share: 0.0, sky: 0.0, occluded: false });
    // With the field, as it was set; without, the line is the base's.
    let sky = if occluded { format!("{sky},occluded") } else { sky.to_string() };
    // With a bound on, its own count; without, the line is the base's.
    let bounded = s.bounded.swap(0, Relaxed);
    let bounded = match alpha_in_effect() {
        Alpha::Bound(k) => format!(
            "{bounded} of the alpha layer kept the title's sky light, bounded at {k} times the light around \
             (VICTORY_AMBIENT_SPECULAR_ALPHA); "
        ),
        _ => String::new(),
    };
    tracing::info!(
        "a stand-in for reflections (VICTORY_AMBIENT_SPECULAR={share},{sky}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {bounded}{} of water or the alpha layer \
         and {} before a frame's light was kept left as the title had them",
        now.duration_since(since).as_secs_f32(),
        s.frames.swap(0, Relaxed),
        s.ran.swap(0, Relaxed),
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water.swap(0, Relaxed),
        s.not_ready.swap(0, Relaxed),
    );
}

/// Whether any of the opt-in P26 stand-in features (title camera/normals,
/// specular miss stand-in, moving dither, clean mean, single-bounce, wide
/// depth normal span) are enabled. Off by default so R27's proven daytime /
/// local-gather / reflection-hold / air-NaN / probe / surface-tap pipeline
/// runs unchanged until explicitly opted in.
pub(crate) fn use_p26() -> bool {
    title::wanted().camera
        || specular().is_some()
        || dither()
        || mean_clean()
        || once()
        || normal_span() >= 2
}

/// R27 stand-in HLSL: local solid-angle distance cap, settle/jump/fresh,
/// optional macro-occlusion, air NaN scrub + `POINTS_READY`, dual packed/float
/// color outputs with `ColorSettings` CBV selector, `HOLD` reflection cap,
/// `PROBE`, and `SURFACE_TAP`.
const OURS_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), DescriptorTable(CBV(b1))"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
#define POINTS_READY (PX * PY * 3)
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float local;
    float jump; float fresh; float dt; float occlude;
};
Texture2D<float> depth : register(t0);
#ifdef SURFACE_TAP
RWStructuredBuffer<uint> surface_samples : register(u1);
#else
RWStructuredBuffer<float4> cells : register(u1);
#endif
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

#if defined(PROBE) || defined(SURFACE_TAP)
cbuffer ProbeSettings : register(b1) {
#ifdef DIFFUSE
    uint mode_word : packoffset(c2.w);
#else
    uint mode_word : packoffset(c42.x);
#endif
};
#ifdef PROBE
[RootSignature(RS)] [numthreads(1, 1, 1)]
void mode_probe() { cells[0] = asfloat(uint4(mode_word, 0, 0, 0)); }
#endif
#endif

#ifdef SURFACE_TAP
RWTexture2D<uint> surface_image : register(u0);
static const float4 rects[5] = {
    float4(.035,.17,.12,.27), float4(.25,.49,.30,.60),
    float4(.505,.56,.57,.64), float4(.82,.26,.91,.43), float4(.69,.80,.78,.875)
};
[RootSignature(RS)] [numthreads(96, 1, 1)]
void surface_tap(uint i : SV_GroupIndex) {
    if (i == 0) surface_samples[0] = mode_word;
    if (i >= 90) {
        if (i < 95) surface_samples[1 + i] = 0;
        return;
    }
    uint w, h;
    surface_image.GetDimensions(w, h);
    uint j = i % 9;
    float4 r = rects[(i / 9) % 5];
    float2 uv = lerp(r.xy, r.zw, (float2(j % 3, j / 3) + .5) / 3);
    if (i >= 45) {
        float2 picture = min(float2(w,h), float2(2.0*h,.5*w));
        uv = .5 + (uv - .5) * picture / float2(w,h);
    }
    surface_samples[1 + i] = mode_word != 0
        ? surface_image[min(uint2(uv * float2(w,h)), uint2(w-1,h-1))] : 0;
}
#endif

float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        sum += c / max(1.0, dot(c, LUMA) / 20.0);
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    if (was.a == 0.0 && !any(now > 0.0)) return;
    float a = max(dot(now, LUMA), 1e-5), b = max(dot(was.rgb, LUMA), 1e-5);
    bool jumped = jump > 0.0 && max(a / b, b / a) > jump;
    float age = was.a > 0.0 && !jumped ? was.a + dt : 0.001;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, jumped ? 1.0 : follow) : now, age);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    float wz = local > 0.0 ? min(p.z, local) : p.z;
    float w = (local > 0.0 && p.z >= 400.0) ? 0.01 : wz * wz;
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, w);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
    if (all(at.xy == 0)) points[POINTS_READY] = float4(cells[CELLS].a > 0.0 ? 1.0 : 0.0, 0, 0, 0);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    float3 c = scattered[at];
    if (any(isnan(c)) || any(isinf(c))) { scattered[at] = 0; return; }
    if (points[POINTS_READY].x == 0.0) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float cap = air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far);
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#if defined(RAISE) || defined(HOLD)
#ifdef FLOAT_COLOR
RWTexture2D<float4> light : register(u0);
float3 read_light(int2 p) { return light[p].rgb; }
void write_light(int2 p, float3 c) { light[p] = float4(c, light[p].a); }
#else
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
float3 read_light(int2 p) { return unpack(light[p]); }
void write_light(int2 p, float3 c) { light[p] = pack(c); }
#endif
cbuffer ColorSettings : register(b1) {
#ifdef HOLD
    uint packed_color : packoffset(c42.x);
#else
    uint packed_color : packoffset(c2.w);
#endif
};
bool writes_this_image() {
#ifdef FLOAT_COLOR
    return packed_color == 0;
#else
    return packed_color != 0;
#endif
}
#endif

#ifdef HOLD
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold(uint3 at : SV_DispatchThreadID) {
    if (!writes_this_image()) return;
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float3 around = float3(1.0, 0.98, 0.94) * constant;
    if (constant <= 0.0) {
        if (points[POINTS_READY].x == 0.0) return;
        float2 g = (float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY) - 0.5;
        int2 g0 = int2(floor(g));
        float2 f = g - float2(g0);
        around = 0;
        for (int k = 0; k < 4; k++) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
            float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
            uint at0 = (q.y * PX + q.x) * 3;
            around += b.x * b.y * float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
        }
        around = lerp(around, cells[CELLS].rgb, 0.2);
    }
    float top = most * dot(around, LUMA);
    float3 c = read_light(at.xy);
    float has = dot(c, LUMA);
    if (has > top) write_light(at.xy, c * (top / has));
}
#endif

#ifdef RAISE
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    if (!writes_this_image()) return;
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    if (constant <= 0.0 && cells[CELLS].a == 0.0) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / N);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        write_light(p, found);
        return;
    }
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    float macro_open = open;
    if (occlude > 0.0 && c.z < 400.0) {
        float mrad = 12.0;
        float mpx = min(mrad * size.y / (2.0 * tan_y * c.z), 256.0);
        if (mpx >= 3.0) {
            float msum = 0.0;
            float valid = 0.0;
            const int M = 16;
            for (int j = 0; j < M; j++) {
                float a = j * 2.399963 + noise * 6.2831853 + 1.0471975;
                float2 o = float2(cos(a), sin(a)) * (sqrt((j + 0.5) / M) * mpx);
                int2 q = p + int2(round(o));
                if (q.x < 0 || q.x >= int(width) || q.y < 0 || q.y >= int(height)) {
                    continue;
                }
                valid += 1.0;
                float3 v = seen(q, size) - c;
                float vv = dot(v, v);
                float over = dot(v, n) - 0.01 * c.z - 0.05;
                float sky_w = v.y > 0.0 ? 1.35 : 0.85;
                msum += sky_w * max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (mrad * mrad));
            }
            if (valid > 0.0) {
                macro_open = min(open, saturate(1.0 - 2.2 * msum / valid));
            }
        }
    }
    float vis = occlude > 0.0 ? lerp(open, macro_open, occlude) : open;
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * vis;
    float3 was = read_light(p);
    if (occlude > 0.0) {
        was *= lerp(1.0, macro_open, occlude);
    }
    float bound = fresh > 0.0 ? lerp(1.0, most, saturate(cells[CELLS].a / fresh)) : most;
    float top = max(dot(found, LUMA) * bound, 1e-6);
    float has = dot(was, LUMA);
    was *= min(1.0, top / max(has, 1e-6));
    write_light(p, max(was, found));
}
#endif
"#;

const OURS_CELL_BYTES: u64 = (2 * CELLS + 1) * 16;
const OURS_POINT_BYTES: u64 = (160 * 90 * 3 + 1) * 16;

struct OursPass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    raise_float: ID3D12PipelineState,
    air: ID3D12PipelineState,
    hold: ID3D12PipelineState,
    hold_float: ID3D12PipelineState,
    probes: Option<[ID3D12PipelineState; 2]>,
    surface_taps: Option<[ID3D12PipelineState; 2]>,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for OursPass {}
// SAFETY: as above.
unsafe impl Sync for OursPass {}

fn make_ours(
    device: &ID3D12Device,
    buffer: impl Fn(u64) -> Option<ID3D12Resource>,
    enable_surface_taps: bool,
) -> windows::core::Result<OursPass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{OURS_SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let raise_float = pipeline("RAISE\n#define FLOAT_COLOR", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let hold = pipeline("HOLD", s!("hold"))?;
    let hold_float = pipeline("HOLD\n#define FLOAT_COLOR", s!("hold"))?;
    let probes = if probe::on() {
        Some([pipeline("PROBE\n#define DIFFUSE", s!("mode_probe"))?, pipeline("PROBE", s!("mode_probe"))?])
    } else {
        None
    };
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    let surface_taps = if enable_surface_taps {
        pipeline("SURFACE_TAP\n#define DIFFUSE", s!("surface_tap"))
            .and_then(|diffuse| Ok([diffuse, pipeline("SURFACE_TAP", s!("surface_tap"))?]))
            .inspect_err(|e| tracing::warn!(error = %e, "scene surface taps unavailable"))
            .ok()
    } else {
        None
    };
    Ok(OursPass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        raise_float,
        air,
        hold,
        hold_float,
        probes,
        surface_taps,
        cells: made(OURS_CELL_BYTES)?,
        points: made(OURS_POINT_BYTES)?,
    })
}

fn ours_pass() -> Option<&'static OursPass> {
    static PASS: OnceLock<Option<OursPass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make_ours(&host.device, |bytes| host.uav_buffer(bytes), surfaces::on())
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

/// Views for the R27 stand-in (supports optional color selector CBV and surface taps).
pub(crate) struct OursViews {
    /// Physical guest allocation of the selected packed probe UAV, when observed.
    pub(crate) surface_memory: Option<usize>,
    /// The image the title's program just wrote.
    pub(crate) image: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The title's resolve settings, and whether the selected output is packed RGB9E5.
    pub(crate) color: Option<(D3D12_GPU_DESCRIPTOR_HANDLE, bool)>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
}

static OURS_KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// R27 stand-in pass runner (default path when no P26 opt-in switch is set,
/// and for [`Role::Reflect`]).
pub(crate) fn after_ours(list: &HostList, role: Role, shader: &str, views: &OursViews) -> bool {
    use std::sync::atomic::Ordering;
    let preset = set();
    let Some((level, constant)) = parameters(preset, role) else {
        if matches!(preset, Set::Constant(_)) && role == Role::Radiance {
            uav_barrier(&list.list);
        }
        return false;
    };
    if role != Role::Radiance && constant == 0.0 && !OURS_KEPT.load(Ordering::Relaxed) {
        return false;
    }
    if matches!(role, Role::Air | Role::ParticleLight) && volume_bound(role) == 0.0 {
        return false;
    }
    if role == Role::Reflect && reflect() == 0.0 {
        return false;
    }
    let Some(pass) = ours_pass() else {
        return false;
    };
    static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let bit = 1u8 << role as u8;
    if SAID.load(Ordering::Relaxed) & bit == 0 && SAID.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 16];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.size[0];
    words[7] = views.size[1];
    let elapsed_ms = frame_ms(role);
    words[8] = follow(role, elapsed_ms).to_bits();
    let cap = match role {
        Role::Reflect => reflect(),
        _ => most(),
    };
    words[9] = cap.to_bits();
    words[10] = volume_bound(role).to_bits();
    words[11] = local().to_bits();
    words[12] = settle().map_or(0.0, |s| s.jump).to_bits();
    words[13] = settle().map_or(0.0, |s| s.fresh).to_bits();
    words[14] = (elapsed_ms / 1000.0).to_bits();
    words[15] = occlude().to_bits();
    let l = &list.list;
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
        if let Some(depth) = views.depth {
            l.SetComputeRootDescriptorTable(1, depth);
        }
        if let Some(image) = views.image {
            l.SetComputeRootDescriptorTable(2, image);
        }
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        if let Some((settings, _)) = views.color {
            l.SetComputeRootDescriptorTable(5, settings);
        }
        let taps = pass.surface_taps.as_ref().and_then(|psos| surfaces::begin(psos, role, shader, views));
        if let Some(ref tap) = taps {
            tap.sample(list, false);
            uav_barrier(l);
            l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        }
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                OURS_KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air | Role::ParticleLight => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Reflect => {
                let [w, h] = views.size;
                if let Some((_, packed)) = views.color {
                    run(if packed { &pass.hold } else { &pass.hold_float }, w.div_ceil(8), h.div_ceil(8), 1);
                }
            }
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, 45, 1);
                }
                if let Some((_, packed)) = views.color {
                    run(if packed { &pass.raise } else { &pass.raise_float }, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                }
            }
            Role::Miss => return false,
        }
        if let Some(tap) = taps {
            tap.sample(list, true);
            tap.copy(list);
        }
    }
    true
}

/// P26 stand-in pass runner (active when any P26 opt-in switch is enabled or
/// for [`Role::Miss`]).
/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing. `bound`, for [`Role::Miss`]: the image is the
/// alpha layer's and only bounded, by that multiple ([`MissRoute::Bound`]).
#[allow(dead_code)]
pub(crate) fn after_p26(list: &HostList, role: Role, views: &Views, bound: Option<f32>) -> bool {
    after_p26_color(list, role, views, bound, None)
}

/// P26 parameters `(level, constant)` for `role`, `bound`, `preset`, and `specular`.
fn p26_parameters(role: Role, bound: Option<f32>, preset: Set, spec: Option<Specular>) -> Option<(f32, f32)> {
    match (role, bound, preset, spec) {
        (Role::Miss, Some(k), _, Some(_)) => Some((k, 0.0)),
        (Role::Miss, None, _, Some(s)) => Some((s.share, s.sky)),
        (Role::Miss, _, _, None) => None,
        (_, Some(_), _, _) => None,
        (Role::Radiance, None, Set::Off, Some(_)) => Some((0.0, 0.0)),
        (_, None, Set::Off, _) => None,
        (_, None, Set::Estimate(level), _) => Some((level, 0.0)),
        (_, None, Set::Constant(level), _) => Some((0.0, level)),
    }
}

/// P26 stand-in pass runner with optional `ColorSettings` CBV & packed/float
/// selector (`color: Some((settings_cbv, is_packed))`) for [`Role::Resolve`]
/// and [`Role::Reflect`], unified over P26's `cells`, `points`, and `KEPT`.
pub(crate) fn after_p26_color(
    list: &HostList,
    role: Role,
    views: &Views,
    bound: Option<f32>,
    color: Option<(D3D12_GPU_DESCRIPTOR_HANDLE, bool)>,
) -> bool {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    // The share of the estimate, and the constant (for reflections: the
    // share of the title's sky kept); the keep runs for either stand-in.
    // For the bound: its multiple, nothing of the title's sky blended.
    let Some((level, constant)) = p26_parameters(role, bound, set(), specular()) else {
        return false;
    };
    if bound.is_some() && pass.bound.is_none() {
        return false;
    }
    if role == Role::Reflect && (reflect() == 0.0 || color.is_none()) {
        return false;
    }
    let estimate = role == Role::Miss || constant == 0.0;
    if role != Role::Radiance && estimate && !KEPT.load(Ordering::Relaxed) {
        if role == Role::Miss {
            note_miss(MissNote::NotReady);
        }
        return false;
    }
    if matches!(role, Role::Air | Role::ParticleLight)
        && (constant > 0.0 || volume_bound(role) == 0.0)
    {
        return false;
    }
    static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let bit = 1u8 << role as u8;
    if SAID.load(Ordering::Relaxed) & bit == 0 && SAID.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        if role == Role::Reflect {
            tracing::info!(held = reflect(), "reflections held to a multiple of the light around (VICTORY_AMBIENT_REFLECT)");
        }
        tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
    }
    // `VICTORY_AMBIENT_FLIP`: the run's passes or those without the title's
    // switches, as the schedule has this frame (unset: the run's). Both have
    // the same bound, cells and points.
    #[cfg(feature = "diagnostics")]
    let pass = flip::recording(pass);
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; 13];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    let elapsed_ms = frame_ms(role);
    words[8] = follow(role, elapsed_ms).to_bits();
    words[9] = match role {
        Role::Reflect => reflect(),
        _ => most(),
    }
    .to_bits();
    words[10] = volume_bound(role).to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    // With the dither moving, the frame (its low bits: the shader takes it
    // modulo 64); without (nor the title's camera), the base's 12 constants
    // alone are given.
    words[12] = crate::frame::current() as u32;
    if !record_color(&list.list, pass, role, &words[..pass.constants()], views, constant, bound.is_some(), color) {
        return false;
    }
    if role == Role::Radiance {
        KEPT.store(true, Ordering::Relaxed);
    }
    // What the camera pass counted, once a second.
    if role == Role::Resolve && pass.camera.is_some() {
        title::note(list, &pass.cells);
    }
    true
}

/// The passes of `role`, recorded in `l` with the heap of `views` set and the
/// constants `words` (as many as [`Pass::constants`]). `bound`: for
/// [`Role::Miss`], the bound alone (false, with nothing recorded, if there is
/// no bound pipeline or another role).
#[cfg(test)]
fn record(
    l: &ID3D12GraphicsCommandList,
    pass: &Pass,
    role: Role,
    words: &[u32],
    views: &Views,
    constant: f32,
    bound: bool,
) -> bool {
    record_color(l, pass, role, words, views, constant, bound, None)
}

#[allow(clippy::too_many_arguments)]
fn record_color(
    l: &ID3D12GraphicsCommandList,
    pass: &Pass,
    role: Role,
    words: &[u32],
    views: &Views,
    constant: f32,
    bound: bool,
    color: Option<(D3D12_GPU_DESCRIPTOR_HANDLE, bool)>,
) -> bool {
    let bound = match (bound, role, &pass.bound) {
        (false, ..) => None,
        (true, Role::Miss, Some(pso)) => Some(pso),
        (true, ..) => return false,
    };
    if words.len() != pass.constants() {
        debug_assert!(false, "{} constants for a root signature of {}", words.len(), pass.constants());
        return false;
    }
    if role == Role::Reflect && color.is_none() {
        return false;
    }
    let mut color_words = [0u32; 13];
    color_words[..words.len()].copy_from_slice(words);
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        // (Each pass an event of its own, `crate::pass_events`.)
        let run = |event: &str, pso: &ID3D12PipelineState, x, y, z| {
            let _event = crate::pass_events::begin(l, event);
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        if role == Role::Reflect {
            let Some((settings, packed)) = color else {
                return false;
            };
            l.SetComputeRootSignature(&pass.color.root);
            l.SetComputeRoot32BitConstants(0, 13, color_words.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(2, views.image);
            l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
            l.SetComputeRootDescriptorTable(5, settings);
            let pso = if packed { &pass.color.hold } else { &pass.color.hold_float };
            run("ours: ambient hold", pso, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            return true;
        }
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        // The bound reads no depth, and there may be none to give.
        if bound.is_none() {
            l.SetComputeRootDescriptorTable(1, views.depth);
        }
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        match role {
            Role::Radiance => {
                run("ours: ambient keep", &pass.keep, 8, 9, 1);
                run("ours: ambient mean", &pass.mean, 1, 1, 1);
            }
            Role::Air | Role::ParticleLight => run(
                "ours: ambient clear_air",
                &pass.air,
                views.size[0].div_ceil(8),
                views.size[1].div_ceil(8),
                views.slices.div_ceil(2),
            ),
            Role::Resolve => {
                // The title's camera first, for every pass after it: from the
                // resolve's constant buffer, or the guesses where there is none.
                if let Some((check, guess)) = &pass.camera {
                    match views.title.camera {
                        Some(table) => {
                            l.SetComputeRootDescriptorTable(5, table);
                            run("ours: ambient camera", check, 1, 1, 1);
                        }
                        None => run("ours: ambient camera guess", guess, 1, 1, 1),
                    }
                }
                if constant == 0.0 {
                    run("ours: ambient place", &pass.place, 8, 9, 1);
                    run("ours: ambient gather", &pass.gather, 20, 45, 1);
                }
                if let Some((settings, packed)) = color {
                    l.SetComputeRootSignature(&pass.color.root);
                    l.SetComputeRoot32BitConstants(0, 13, color_words.as_ptr().cast(), 0);
                    l.SetComputeRootDescriptorTable(1, views.depth);
                    l.SetComputeRootDescriptorTable(2, views.image);
                    l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                    l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                    l.SetComputeRootDescriptorTable(5, settings);
                    let raise = match (views.title.normals, packed) {
                        (Some(normals), true) if pass.color.raise_titled.is_some() => {
                            l.SetComputeRootDescriptorTable(6, normals);
                            pass.color.raise_titled.as_ref().unwrap_or(&pass.color.raise)
                        }
                        (Some(normals), false) if pass.color.raise_titled_float.is_some() => {
                            l.SetComputeRootDescriptorTable(6, normals);
                            pass.color.raise_titled_float.as_ref().unwrap_or(&pass.color.raise_float)
                        }
                        (_, true) => &pass.color.raise,
                        (_, false) => &pass.color.raise_float,
                    };
                    run("ours: ambient raise", raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                } else {
                    let raise = match (views.title.normals, &pass.raise_titled) {
                        (Some(normals), Some(titled)) => {
                            l.SetComputeRootDescriptorTable(6, normals);
                            titled
                        }
                        _ => &pass.raise,
                    };
                    run("ours: ambient raise", raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                }
            }
            Role::Miss => match bound {
                // The bound reads the cells' means alone, as the last keep
                // left them.
                Some(pso) => run("ours: ambient bound_sky", pso, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1),
                None => {
                    // The points afresh, from this frame's depth: the diffuse
                    // stand-in makes them later in the frame.
                    run("ours: ambient place", &pass.place, 8, 9, 1);
                    run("ours: ambient gather", &pass.gather, 20, 45, 1);
                    run("ours: ambient reflect_light", &pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                }
            },
            Role::Reflect => return false,
        }
    }
    true
}

/// `VICTORY_AMBIENT_LIST_VIEWS=1` (diagnostics builds): after a dispatch of
/// a program with a [`Role`], the shader views and unordered views its root
/// tables hold, once per distinct set, so that one run names the title's
/// normal target among the resolve's views (a curved
/// mesh shows flat faces in shade where the direction is taken from the
/// depth). Each view: the root slot and place in the table (dwords), the
/// resource's dimension, size, layers or depth, levels and format (the host
/// copy's description, or the title's for a placed texture without one),
/// the view's format where it differs, and whether the resource is a render
/// target or a depth. Nothing is made for it: the host copies are those the
/// dispatch made (`host_made`, `texture_at_made`).
///
/// Off (unset, anything but `1`): nothing is read, logged or allocated.
#[cfg(feature = "diagnostics")]
pub(crate) mod views {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    use super::Role;
    use crate::descriptor::View;
    use crate::object::This;

    fn parse(value: Option<&std::ffi::OsStr>) -> bool {
        value.is_some_and(|v| v == "1")
    }

    /// Whether the listing is on.
    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| parse(std::env::var_os("VICTORY_AMBIENT_LIST_VIEWS").as_deref()))
    }

    /// The DXGI formats' names, by number (0 to 115; the rest are video and
    /// feedback formats no view here has).
    const NAMES: [&str; 116] = [
        "UNKNOWN", "R32G32B32A32_TYPELESS", "R32G32B32A32_FLOAT", "R32G32B32A32_UINT", "R32G32B32A32_SINT",
        "R32G32B32_TYPELESS", "R32G32B32_FLOAT", "R32G32B32_UINT", "R32G32B32_SINT", "R16G16B16A16_TYPELESS",
        "R16G16B16A16_FLOAT", "R16G16B16A16_UNORM", "R16G16B16A16_UINT", "R16G16B16A16_SNORM", "R16G16B16A16_SINT",
        "R32G32_TYPELESS", "R32G32_FLOAT", "R32G32_UINT", "R32G32_SINT", "R32G8X24_TYPELESS",
        "D32_FLOAT_S8X24_UINT", "R32_FLOAT_X8X24_TYPELESS", "X32_TYPELESS_G8X24_UINT", "R10G10B10A2_TYPELESS",
        "R10G10B10A2_UNORM", "R10G10B10A2_UINT", "R11G11B10_FLOAT", "R8G8B8A8_TYPELESS", "R8G8B8A8_UNORM",
        "R8G8B8A8_UNORM_SRGB", "R8G8B8A8_UINT", "R8G8B8A8_SNORM", "R8G8B8A8_SINT", "R16G16_TYPELESS",
        "R16G16_FLOAT", "R16G16_UNORM", "R16G16_UINT", "R16G16_SNORM", "R16G16_SINT", "R32_TYPELESS", "D32_FLOAT",
        "R32_FLOAT", "R32_UINT", "R32_SINT", "R24G8_TYPELESS", "D24_UNORM_S8_UINT", "R24_UNORM_X8_TYPELESS",
        "X24_TYPELESS_G8_UINT", "R8G8_TYPELESS", "R8G8_UNORM", "R8G8_UINT", "R8G8_SNORM", "R8G8_SINT",
        "R16_TYPELESS", "R16_FLOAT", "D16_UNORM", "R16_UNORM", "R16_UINT", "R16_SNORM", "R16_SINT", "R8_TYPELESS",
        "R8_UNORM", "R8_UINT", "R8_SNORM", "R8_SINT", "A8_UNORM", "R1_UNORM", "R9G9B9E5_SHAREDEXP",
        "R8G8_B8G8_UNORM", "G8R8_G8B8_UNORM", "BC1_TYPELESS", "BC1_UNORM", "BC1_UNORM_SRGB", "BC2_TYPELESS",
        "BC2_UNORM", "BC2_UNORM_SRGB", "BC3_TYPELESS", "BC3_UNORM", "BC3_UNORM_SRGB", "BC4_TYPELESS", "BC4_UNORM",
        "BC4_SNORM", "BC5_TYPELESS", "BC5_UNORM", "BC5_SNORM", "B5G6R5_UNORM", "B5G5R5A1_UNORM", "B8G8R8A8_UNORM",
        "B8G8R8X8_UNORM", "R10G10B10_XR_BIAS_A2_UNORM", "B8G8R8A8_TYPELESS", "B8G8R8A8_UNORM_SRGB",
        "B8G8R8X8_TYPELESS", "B8G8R8X8_UNORM_SRGB", "BC6H_TYPELESS", "BC6H_UF16", "BC6H_SF16", "BC7_TYPELESS",
        "BC7_UNORM", "BC7_UNORM_SRGB", "AYUV", "Y410", "Y416", "NV12", "P010", "P016", "420_OPAQUE", "YUY2", "Y210",
        "Y216", "NV11", "AI44", "IA44", "P8", "A8P8", "B4G4R4A4_UNORM",
    ];

    fn name(format: u32) -> &'static str {
        NAMES.get(format as usize).copied().unwrap_or("?")
    }

    /// What a table entry is, for its line.
    #[derive(Debug, Clone, Copy)]
    pub(crate) enum Found {
        /// A texture: its description, the view's format (0: the
        /// resource's), and whether the description is the title's (a
        /// placed texture with no host copy yet).
        Texture { desc: D3D12_RESOURCE_DESC, view: u32, title: bool },
        /// A buffer of that many bytes.
        Buffer(u64),
        /// A texture with no host copy made.
        NotMade,
        /// No view of a resource there (none, or a constant buffer or
        /// sampler where the program reads a view).
        Nothing,
    }

    /// What the view recorded at a table's place shows.
    pub(crate) fn found(view: Option<View>) -> Found {
        let pc = |words: Option<[u32; 10]>| words.map_or(0, |d| crate::resource::pc_format(d[0]));
        let texture = |r: This, view: u32| match crate::resource::host_made(r) {
            // SAFETY: a live resource.
            Some(host) => Found::Texture { desc: unsafe { host.GetDesc() }, view, title: false },
            None => match crate::resource::buffer_bytes(r) {
                Some((_, bytes)) => Found::Buffer(bytes),
                None => Found::NotMade,
            },
        };
        match view {
            Some(View::Shader(r, d)) => texture(r as This, pc(d)),
            Some(View::Unordered(r, _, d)) => texture(r as This, pc(d)),
            Some(View::Placed(_, r, _)) if r[0] == 1 => Found::Buffer(u64::from(r[4]) | u64::from(r[5]) << 32),
            Some(View::Placed(_, r, d)) => {
                let view = crate::resource::pc_format(d[0]);
                let address = u64::from(d[10]) | u64::from(d[11]) << 32;
                match crate::resource::texture_at_made(address, &r) {
                    Some(made) => texture(made, view),
                    None => Found::Texture { desc: described(&r), view, title: true },
                }
            }
            _ => Found::Nothing,
        }
    }

    /// A resource description kept as words (`D3D12_RESOURCE_DESC`'s layout;
    /// words 1 and 13 are filler).
    fn described(r: &[u32; 14]) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION(r[0] as i32),
            Alignment: u64::from(r[2]) | u64::from(r[3]) << 32,
            Width: u64::from(r[4]) | u64::from(r[5]) << 32,
            Height: r[6],
            DepthOrArraySize: r[7] as u16,
            MipLevels: (r[7] >> 16) as u16,
            Format: DXGI_FORMAT(crate::resource::pc_format(r[8]) as i32),
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: r[9], Quality: r[10] },
            Layout: D3D12_TEXTURE_LAYOUT(r[11] as i32),
            Flags: D3D12_RESOURCE_FLAGS(r[12] as i32),
        }
    }

    /// One view's line: root slot and place in its table (dwords), kind,
    /// then what is there.
    pub(crate) fn line(slot: u8, offset: u32, uav: bool, found: &Found) -> String {
        let kind = if uav { "uav" } else { "srv" };
        let what = match *found {
            Found::Texture { desc, view, title } => {
                let (dimension, layers) = match desc.Dimension {
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D => ("1d", "array"),
                    D3D12_RESOURCE_DIMENSION_TEXTURE2D => ("2d", "array"),
                    D3D12_RESOURCE_DIMENSION_TEXTURE3D => ("3d", "depth"),
                    D3D12_RESOURCE_DIMENSION_BUFFER => ("buffer", "array"),
                    _ => ("?", "array"),
                };
                let format = desc.Format.0 as u32;
                let mut text = format!(
                    "{dimension} {}x{} {layers} {} mips {} {}({format})",
                    desc.Width,
                    desc.Height,
                    desc.DepthOrArraySize,
                    desc.MipLevels,
                    name(format)
                );
                if view != 0 && view != format {
                    text.push_str(&format!(" view {}({view})", name(view)));
                }
                if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
                    text.push_str(" target");
                }
                if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) {
                    text.push_str(" depth");
                }
                if desc.SampleDesc.Count > 1 {
                    text.push_str(&format!(" samples {}", desc.SampleDesc.Count));
                }
                if title {
                    text.push_str(" (title's description: no host copy)");
                }
                text
            }
            Found::Buffer(bytes) => format!("buffer {bytes} bytes"),
            Found::NotMade => "texture, no host copy".to_owned(),
            Found::Nothing => "-".to_owned(),
        };
        format!("s{slot}+{offset} {kind} {what}")
    }

    /// The most sets listed for a role.
    const MOST: usize = 32;

    /// The sets listed so far.
    #[derive(Default)]
    pub(crate) struct Seen {
        sets: HashSet<(String, Vec<String>)>,
        per_role: [usize; 6],
    }

    impl Seen {
        /// The number of `lines` among `role`'s sets listed (with `program`'s
        /// name) if they are a set not listed before and fewer than [`MOST`]
        /// were; `Err(())` the first time one is not for the cap.
        pub(crate) fn first(&mut self, role: Role, program: &str, lines: &[String]) -> Result<Option<usize>, ()> {
            let count = &mut self.per_role[role as usize];
            if *count > MOST {
                return Ok(None);
            }
            let key = (format!("{role:?} {program}"), lines.to_vec());
            if self.sets.contains(&key) {
                return Ok(None);
            }
            if *count == MOST {
                *count += 1;
                return Err(());
            }
            self.sets.insert(key);
            *count += 1;
            Ok(Some(*count - 1))
        }
    }

    /// Logs `lines`, the views of `program` (of `role`), if they are a set
    /// not listed before.
    pub(crate) fn note(role: Role, program: &str, lines: &[String]) {
        static SEEN: Mutex<Option<Seen>> = Mutex::new(None);
        let first = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Seen::default).first(role, program, lines);
        match first {
            Ok(Some(set)) => {
                let frame = crate::frame::current();
                tracing::info!(?role, program, set, frame, views = lines.len(), "stand-in views: a set of the program's tables");
                for view in lines {
                    tracing::info!(?role, set, "stand-in view {view}");
                }
            }
            Ok(None) => {}
            Err(()) => tracing::info!(?role, most = MOST, "stand-in views: more sets of this role are not listed"),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        #[test]
        fn the_switch() {
            assert!(!parse(None));
            assert!(!parse(Some("".as_ref())));
            assert!(!parse(Some("0".as_ref())));
            assert!(!parse(Some("yes".as_ref())));
            assert!(parse(Some("1".as_ref())));
        }

        #[test]
        fn names_by_number() {
            for (format, text) in [
                (DXGI_FORMAT_UNKNOWN, "UNKNOWN"),
                (DXGI_FORMAT_R16G16B16A16_SNORM, "R16G16B16A16_SNORM"),
                (DXGI_FORMAT_R10G10B10A2_UNORM, "R10G10B10A2_UNORM"),
                (DXGI_FORMAT_R11G11B10_FLOAT, "R11G11B10_FLOAT"),
                (DXGI_FORMAT_R16G16_SNORM, "R16G16_SNORM"),
                (DXGI_FORMAT_R32_UINT, "R32_UINT"),
                (DXGI_FORMAT_X24_TYPELESS_G8_UINT, "X24_TYPELESS_G8_UINT"),
                (DXGI_FORMAT_R9G9B9E5_SHAREDEXP, "R9G9B9E5_SHAREDEXP"),
                (DXGI_FORMAT_BC5_SNORM, "BC5_SNORM"),
                (DXGI_FORMAT_B8G8R8X8_UNORM_SRGB, "B8G8R8X8_UNORM_SRGB"),
                (DXGI_FORMAT_BC7_UNORM_SRGB, "BC7_UNORM_SRGB"),
                (DXGI_FORMAT_B4G4R4A4_UNORM, "B4G4R4A4_UNORM"),
            ] {
                assert_eq!(name(format.0 as u32), text);
            }
            assert_eq!(name(130), "?");
        }

        fn texture(dimension: D3D12_RESOURCE_DIMENSION, format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
            D3D12_RESOURCE_DESC {
                Dimension: dimension,
                Alignment: 0,
                Width: 2560,
                Height: 1440,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: flags,
            }
        }

        #[test]
        fn a_views_line() {
            let normal = texture(
                D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                DXGI_FORMAT_R10G10B10A2_TYPELESS,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            );
            let found = Found::Texture { desc: normal, view: DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32, title: false };
            assert_eq!(
                line(0, 472, false, &found),
                "s0+472 srv 2d 2560x1440 array 1 mips 1 R10G10B10A2_TYPELESS(23) view R10G10B10A2_UNORM(24) target"
            );
            // The view's format only where it differs; a depth; a volume.
            let depth = texture(D3D12_RESOURCE_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
            let found = Found::Texture { desc: depth, view: DXGI_FORMAT_R32_TYPELESS.0 as u32, title: false };
            assert_eq!(line(0, 464, false, &found), "s0+464 srv 2d 2560x1440 array 1 mips 1 R32_TYPELESS(39) depth");
            let mut volume = texture(D3D12_RESOURCE_DIMENSION_TEXTURE3D, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            volume.Width = 160;
            volume.Height = 90;
            volume.DepthOrArraySize = 64;
            let found = Found::Texture { desc: volume, view: 0, title: true };
            assert_eq!(
                line(1, 32, true, &found),
                "s1+32 uav 3d 160x90 depth 64 mips 1 R16G16B16A16_FLOAT(10) (title's description: no host copy)"
            );
            assert_eq!(line(1, 8, false, &Found::Buffer(4096)), "s1+8 srv buffer 4096 bytes");
            assert_eq!(line(1, 16, false, &Found::Nothing), "s1+16 srv -");
        }

        #[test]
        fn a_placed_description_as_words() {
            let mut words = [0u32; 14];
            words[0] = 3;
            words[4] = 2560;
            words[6] = 1440;
            words[7] = 1 | 5 << 16;
            words[8] = 24;
            words[9] = 1;
            words[12] = 1;
            let d = described(&words);
            assert_eq!((d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels), (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 2560, 1440, 1, 5));
            assert_eq!((d.Format, d.Flags), (DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET));
        }

        #[test]
        fn once_per_distinct_set() {
            let mut seen = Seen::default();
            let a = vec!["s1+176 uav 2d 2560x1440 array 1 mips 1 R32_UINT(42)".to_owned()];
            let b = vec!["s1+176 uav 2d 1280x720 array 1 mips 1 R32_UINT(42)".to_owned()];
            assert_eq!(seen.first(Role::Resolve, "p", &a), Ok(Some(0)));
            assert_eq!(seen.first(Role::Resolve, "p", &a), Ok(None), "the same set again");
            assert_eq!(seen.first(Role::Resolve, "p", &b), Ok(Some(1)), "another set");
            assert_eq!(seen.first(Role::Resolve, "p", &b), Ok(None));
            assert_eq!(seen.first(Role::Resolve, "q", &a), Ok(Some(2)), "another program of the role");
            assert_eq!(seen.first(Role::Miss, "p", &a), Ok(Some(0)), "another role counts its own");
        }

        #[test]
        fn sets_stop_at_the_most() {
            let mut seen = Seen::default();
            for i in 0..MOST {
                assert_eq!(seen.first(Role::Air, "p", &[i.to_string()]), Ok(Some(i)));
            }
            assert_eq!(seen.first(Role::Air, "p", &["0".to_owned()]), Ok(None), "one listed is still not new");
            assert_eq!(seen.first(Role::Air, "p", &["new".to_owned()]), Err(()), "said once");
            assert_eq!(seen.first(Role::Air, "p", &["newer".to_owned()]), Ok(None));
            assert_eq!(seen.first(Role::Resolve, "p", &["new".to_owned()]), Ok(Some(0)));
        }
    }
}

/// `VICTORY_AMBIENT_FIND_CAMERA=1` (diagnostics builds): the world-to-view
/// rotation and the projection looked for in the resolve's constant
/// buffers by their numbers, where `after` has guesses.
#[cfg(feature = "diagnostics")]
pub(crate) mod camera;

/// `VICTORY_AMBIENT_CAMERA=title`, `VICTORY_AMBIENT_NORMALS=title`: the
/// camera and the normals the resolve is given, for the stand-in.
pub(crate) mod title;

/// `VICTORY_AMBIENT_FLIP=<seconds>` (diagnostics builds): the title's
/// switches on and off in turn, so one run shows both sides.
#[cfg(feature = "diagnostics")]
mod flip;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
    }

    #[test]
    fn specular_settings() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        let set = |share, sky| Some(Specular { share, sky, occluded: false });
        assert_eq!(parse_specular("1"), set(1.0, 0.0));
        assert_eq!(parse_specular("0.6, 0.25"), set(0.6, 0.25));
        assert_eq!(parse_specular("0.6,7"), set(0.6, 1.0));
        assert_eq!(parse_specular("0.6,x"), set(0.6, 0.0));
        // The third field.
        let occluded = |share, sky| Some(Specular { share, sky, occluded: true });
        assert_eq!(parse_specular("1,0,occluded"), occluded(1.0, 0.0));
        assert_eq!(parse_specular("0.6, 0.25 , occluded "), occluded(0.6, 0.25));
        assert_eq!(parse_specular("1,,occluded"), occluded(1.0, 0.0));
        assert_eq!(parse_specular("1,0,"), set(1.0, 0.0));
        assert_eq!(parse_specular("1,0,occlude"), set(1.0, 0.0));
        assert_eq!(parse_specular("1,0,Occluded"), set(1.0, 0.0));
        assert_eq!(parse_specular("0,0,occluded"), None);
    }

    /// The alpha layer unset keeps the title's value (its depth is the opaque surface behind
    /// the glass, so the estimate is wrong there: dark patches on water); the upstream's
    /// estimate and the base's bound only when asked for.
    #[test]
    fn the_alpha_layer_unset_keeps_the_titles_value_and_the_others_are_asked_for() {
        assert_eq!(parse_alpha(""), Some(Alpha::Title), "unset");
        assert_eq!(parse_alpha("estimate"), Some(Alpha::Estimate));
        assert_eq!(parse_alpha("1"), Some(Alpha::Estimate));
        assert_eq!(parse_alpha("bound"), Some(Alpha::Bound(1.0)));
    }

    /// Every form of `VICTORY_AMBIENT_SPECULAR_ALPHA`; `None` is off with a
    /// warning ([`alpha`]).
    #[test]
    fn alpha_layer_settings() {
        for off in ["", "0", "off", "title", " title "] {
            assert_eq!(parse_alpha(off), Some(Alpha::Title), "{off:?}");
        }
        for estimate in ["1", "estimate", " estimate "] {
            assert_eq!(parse_alpha(estimate), Some(Alpha::Estimate), "{estimate:?}");
        }
        assert_eq!(parse_alpha("bound"), Some(Alpha::Bound(1.0)));
        assert_eq!(parse_alpha(" bound "), Some(Alpha::Bound(1.0)));
        assert_eq!(parse_alpha("bound:2.5"), Some(Alpha::Bound(2.5)));
        assert_eq!(parse_alpha("bound: 6 "), Some(Alpha::Bound(6.0)));
        assert_eq!(parse_alpha("bound:0.1"), Some(Alpha::Bound(0.1)));
        assert_eq!(parse_alpha("bound:16"), Some(Alpha::Bound(16.0)));
        for other in [
            "bound:0.09", "bound:16.5", "bound:0", "bound:-1", "bound:nan", "bound:inf", "bound:", "bound:x", "bound6",
            "Bound", "2", "on", "yes", "estimate:1",
        ] {
            assert_eq!(parse_alpha(other), None, "{other:?}");
        }
    }

    /// Every layer and depth case, for every form of the switch.
    #[test]
    fn miss_routes() {
        use MissRoute::*;
        let alphas = [Alpha::Title, Alpha::Estimate, Alpha::Bound(1.0), Alpha::Bound(4.0)];
        // Found, valid; valid without found is not a case the caller gives,
        // but it is no depth either.
        let depths = [(false, false), (true, false), (true, true), (false, true)];
        for alpha in alphas {
            for (found, valid) in depths {
                let usable = found && valid;
                let estimate = if usable { Estimate } else { NoDepth };
                let at = |layer| route(layer, found, valid, alpha);
                // Opaque: the estimate with a usable depth, else nothing.
                assert_eq!(at(MISS_OPAQUE), estimate, "opaque {alpha:?} {found} {valid}");
                // Alpha: as the switch says; the estimate never falls through
                // to anything else without depth.
                let want = match alpha {
                    Alpha::Title => Left,
                    Alpha::Estimate => estimate,
                    Alpha::Bound(k) => Bound(k),
                };
                assert_eq!(at(MISS_ALPHA), want, "alpha {alpha:?} {found} {valid}");
                // Water and layers not known: left, whatever is set.
                for other in [2, 3, 7, u32::MAX] {
                    assert_eq!(at(other), Left, "layer {other} {alpha:?} {found} {valid}");
                }
            }
            // What is left does not depend on the depth (the caller decides it
            // before looking at the tables).
            for layer in [MISS_OPAQUE, MISS_ALPHA, 2, u32::MAX] {
                let left = route(layer, false, false, alpha) == Left;
                for (found, valid) in depths {
                    assert_eq!(route(layer, found, valid, alpha) == Left, left, "layer {layer} {alpha:?}");
                }
            }
        }
    }

    /// The cells' buffer with the bound off is the base's.
    #[test]
    fn the_cells_grow_only_with_a_bound() {
        assert_eq!(cell_bytes(false), (2 * 64 * 36 + 1 + 25 * 64 * 36) * 16);
        assert_eq!(cell_bytes(true), cell_bytes(false) + 16);
    }

    /// The software adapter, and what the passes' fixtures need of it: their
    /// own device (not the host's, which may be the card), list and heap.
    pub(super) mod warp {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::Interface;

        pub(crate) struct Rig {
            pub(crate) device: ID3D12Device,
            queue: ID3D12CommandQueue,
            allocator: ID3D12CommandAllocator,
            pub(crate) list: ID3D12GraphicsCommandList,
            fence: ID3D12Fence,
            done: u64,
            event: HANDLE,
            heap: ID3D12DescriptorHeap,
            step: u32,
            /// Upload buffers the list still reads.
            held: Vec<ID3D12Resource>,
            _turn: std::sync::MutexGuard<'static, ()>,
        }

        impl Rig {
            /// None without a software adapter.
            pub(crate) fn new() -> Option<Self> {
                let turn = crate::indirect::tests::warp_turn();
                // SAFETY: plain DXGI and D3D12 creations.
                unsafe {
                    let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                    let mut device: Option<ID3D12Device> = None;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                    let device = device?;
                    let queue: ID3D12CommandQueue = device
                        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                            ..Default::default()
                        })
                        .ok()?;
                    let allocator: ID3D12CommandAllocator =
                        device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                    let list: ID3D12GraphicsCommandList =
                        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    let event = CreateEventW(None, false, false, None).ok()?;
                    let heap: ID3D12DescriptorHeap = device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 8,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                    list.SetDescriptorHeaps(&[Some(heap.clone())]);
                    Some(Self { device, queue, allocator, list, fence, done: 0, event, heap, step, held: Vec::new(), _turn: turn })
                }
            }

            pub(crate) fn buffer(&self, kind: D3D12_HEAP_PROPERTIES, bytes: u64, uav: bool, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bytes.max(4),
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                    ..Default::default()
                };
                let mut buffer: Option<ID3D12Resource> = None;
                // SAFETY: a plain creation.
                unsafe {
                    self.device.CreateCommittedResource(&kind, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut buffer).unwrap();
                }
                buffer.unwrap()
            }

            /// A buffer shaders write and the test reads and writes through a
            /// mapping (the passes' cells and points).
            pub(crate) fn mapped(&self, bytes: u64) -> Option<ID3D12Resource> {
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                };
                Some(self.buffer(heap, bytes, true, D3D12_RESOURCE_STATE_COMMON))
            }

            /// A 2D texture of 32-bit texels holding `texels`, left in `state`.
            pub(crate) fn texture(
                &mut self,
                format: DXGI_FORMAT,
                size: [u32; 2],
                texels: &[u32],
                uav: bool,
                state: D3D12_RESOURCE_STATES,
            ) -> ID3D12Resource {
                self.texture_of(format, size, texels, uav, state)
            }

            /// A 2D texture of 16-bit texels holding `texels`, left in `state`.
            pub(crate) fn texture16(
                &mut self,
                format: DXGI_FORMAT,
                size: [u32; 2],
                texels: &[u16],
                uav: bool,
                state: D3D12_RESOURCE_STATES,
            ) -> ID3D12Resource {
                self.texture_of(format, size, texels, uav, state)
            }

            /// A constant buffer view at place `at` of the heap of a buffer
            /// in upload memory holding `bytes` (256-byte rounded). The
            /// buffer is the caller's to keep while the list reads it.
            pub(crate) fn cbv(&self, at: u32, bytes: &[u8]) -> (ID3D12Resource, D3D12_GPU_DESCRIPTOR_HANDLE) {
                let size = (bytes.len() as u32).next_multiple_of(256);
                let buffer = self.buffer(
                    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                    u64::from(size),
                    false,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                let (cpu, gpu) = self.handles(at);
                // SAFETY: the mapping is of `size` bytes, at least `bytes`; a
                // live buffer and a place of our heap.
                unsafe {
                    let mut data = std::ptr::null_mut();
                    buffer.Map(0, None, Some(&mut data)).unwrap();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
                    buffer.Unmap(0, None);
                    let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: buffer.GetGPUVirtualAddress(), SizeInBytes: size };
                    self.device.CreateConstantBufferView(Some(&desc), cpu);
                }
                (buffer, gpu)
            }

            /// A 2D texture of texels of `T`'s size holding `texels`.
            fn texture_of<T: Copy>(
                &mut self,
                format: DXGI_FORMAT,
                size: [u32; 2],
                texels: &[T],
                uav: bool,
                state: D3D12_RESOURCE_STATES,
            ) -> ID3D12Resource {
                let [w, h] = size;
                assert_eq!(texels.len(), (w * h) as usize);
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(w),
                    Height: h,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                    ..Default::default()
                };
                let mut texture: Option<ID3D12Resource> = None;
                let pitch = (w * size_of::<T>() as u32).next_multiple_of(256);
                let upload = self.buffer(
                    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                    u64::from(pitch * h),
                    false,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                );
                // SAFETY: plain creation; the mapping is of `pitch * h` bytes;
                // the copy and the barrier are recorded in our open list.
                unsafe {
                    self.device
                        .CreateCommittedResource(
                            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut texture,
                        )
                        .unwrap();
                    let texture = texture.unwrap();
                    let mut data = std::ptr::null_mut();
                    upload.Map(0, None, Some(&mut data)).unwrap();
                    for (y, row) in texels.chunks(w as usize).enumerate() {
                        std::ptr::copy_nonoverlapping(row.as_ptr(), data.cast::<u8>().add(y * pitch as usize).cast(), row.len());
                    }
                    upload.Unmap(0, None);
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&upload),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                            },
                        },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    self.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    self.transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, state);
                    self.held.push(upload);
                    texture
                }
            }

            pub(crate) fn transition(&self, resource: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            // SAFETY: a borrowed pointer the barrier does not keep.
                            pResource: unsafe { std::mem::transmute_copy(resource) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: from,
                            StateAfter: to,
                        }),
                    },
                    ..Default::default()
                };
                // SAFETY: our open list.
                unsafe { self.list.ResourceBarrier(&[barrier]) };
            }

            pub(crate) fn handles_pub(&self, at: u32) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
                self.handles(at)
            }

            fn handles(&self, at: u32) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
                // SAFETY: our heap; `at` is within its 8 places.
                unsafe {
                    let (mut cpu, mut gpu) =
                        (self.heap.GetCPUDescriptorHandleForHeapStart(), self.heap.GetGPUDescriptorHandleForHeapStart());
                    cpu.ptr += (at * self.step) as usize;
                    gpu.ptr += u64::from(at * self.step);
                    (cpu, gpu)
                }
            }

            /// A 2D UAV of `texture` at place `at` of the heap.
            pub(crate) fn uav(&self, at: u32, texture: &ID3D12Resource, format: DXGI_FORMAT) -> D3D12_GPU_DESCRIPTOR_HANDLE {
                let (cpu, gpu) = self.handles(at);
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                };
                // SAFETY: a live texture and a place of our heap.
                unsafe { self.device.CreateUnorderedAccessView(texture, None, Some(&desc), cpu) };
                gpu
            }

            /// A 2D SRV of `texture` at place `at` of the heap.
            pub(crate) fn srv(&self, at: u32, texture: &ID3D12Resource, format: DXGI_FORMAT) -> D3D12_GPU_DESCRIPTOR_HANDLE {
                let (cpu, gpu) = self.handles(at);
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                    },
                };
                // SAFETY: a live texture and a place of our heap.
                unsafe { self.device.CreateShaderResourceView(texture, Some(&desc), cpu) };
                gpu
            }

            /// Runs what is recorded and waits; the list is open again after,
            /// with the heap set.
            pub(crate) fn submit(&mut self) {
                self.done += 1;
                // SAFETY: our list, queue and fence.
                unsafe {
                    self.list.Close().unwrap();
                    self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
                    self.queue.Signal(&self.fence, self.done).unwrap();
                    self.fence.SetEventOnCompletion(self.done, self.event).unwrap();
                    WaitForSingleObject(self.event, INFINITE);
                    self.allocator.Reset().unwrap();
                    self.list.Reset(&self.allocator, None).unwrap();
                    self.list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
                }
                self.held.clear();
            }

            /// The texels of a 2D texture of 32-bit texels that is in `state`,
            /// after what is recorded has run.
            pub(crate) fn read(&mut self, texture: &ID3D12Resource, size: [u32; 2], state: D3D12_RESOURCE_STATES) -> Vec<u32> {
                let [w, h] = size;
                let pitch = (w * 4).next_multiple_of(256);
                let back = self.buffer(
                    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    u64::from(pitch * h),
                    false,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                self.transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                // SAFETY: as in `texture`, the other way.
                unsafe {
                    let format = texture.GetDesc().Format;
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&back),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                            },
                        },
                    };
                    self.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                self.transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state);
                self.submit();
                let mut texels = vec![0u32; (w * h) as usize];
                // SAFETY: the copy has run; the mapping is of `pitch * h` bytes.
                unsafe {
                    let mut data = std::ptr::null_mut();
                    back.Map(0, None, Some(&mut data)).unwrap();
                    for (y, row) in texels.chunks_mut(w as usize).enumerate() {
                        std::ptr::copy_nonoverlapping(data.cast::<u8>().add(y * pitch as usize).cast(), row.as_mut_ptr(), row.len());
                    }
                    back.Unmap(0, None);
                }
                texels
            }
        }

        /// The float4s of a mapped buffer from `at` on.
        pub(crate) fn float4s(buffer: &ID3D12Resource, at: u64, n: usize) -> Vec<[f32; 4]> {
            let mut out = vec![[0f32; 4]; n];
            // SAFETY: a mapped buffer of the rig's, `at + n` float4s long; the
            // GPU is done with it.
            unsafe {
                let mut data = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                std::ptr::copy_nonoverlapping(data.cast::<[f32; 4]>().add(at as usize), out.as_mut_ptr(), n);
                buffer.Unmap(0, None);
            }
            out
        }

        /// Writes float4s into a mapped buffer from `at` on.
        pub(crate) fn put_float4s(buffer: &ID3D12Resource, at: u64, values: &[[f32; 4]]) {
            // SAFETY: as in `float4s`.
            unsafe {
                let mut data = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                std::ptr::copy_nonoverlapping(values.as_ptr(), data.cast::<[f32; 4]>().add(at as usize), values.len());
                buffer.Unmap(0, None);
            }
        }

        /// One channel of R11G11B10_FLOAT (5 exponent bits, `m` mantissa
        /// bits, no sign), rounded to nearest; what the fixtures put in.
        fn small(v: f32, m: u32) -> u32 {
            // The largest finite value.
            let top = (30 << m) | ((1 << m) - 1);
            if v.is_nan() {
                return (31 << m) | 1;
            }
            if v.is_infinite() {
                return 31 << m;
            }
            if v <= 0.0 {
                return 0;
            }
            let bits = v.to_bits();
            let e = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            if e <= 0 {
                return 0;
            }
            let full = (e as u32) << m | ((bits & 0x7f_ffff) >> (23 - m));
            let round = (bits >> (22 - m)) & 1;
            (full + round).min(top)
        }

        fn unsmall(v: u32, m: u32) -> f32 {
            let (e, f) = (v >> m, v & ((1 << m) - 1));
            match e {
                31 if f == 0 => f32::INFINITY,
                31 => f32::NAN,
                0 => f as f32 / (1 << m) as f32 * 2f32.powi(-14),
                _ => (1.0 + f as f32 / (1 << m) as f32) * 2f32.powi(e as i32 - 15),
            }
        }

        pub(crate) fn r11g11b10(c: [f32; 3]) -> u32 {
            small(c[0], 6) | small(c[1], 6) << 11 | small(c[2], 5) << 22
        }

        pub(crate) fn rgb(v: u32) -> [f32; 3] {
            [unsmall(v & 0x7ff, 6), unsmall((v >> 11) & 0x7ff, 6), unsmall(v >> 22, 5)]
        }

        pub(crate) fn luma(c: [f32; 3]) -> f32 {
            0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        }
    }

    /// The passes' constants as `after` lays them out.
    fn words(level: f32, constant: f32, strength: f32, depth_size: [u32; 2]) -> [u32; 12] {
        let floats = [level, constant, strength, 0.6, 0.1, 0.45];
        let mut words = [0u32; 12];
        for (to, v) in words.iter_mut().zip(floats) {
            *to = v.to_bits();
        }
        words[6] = depth_size[0];
        words[7] = depth_size[1];
        words[8] = 0.04f32.to_bits();
        words[9] = 4.0f32.to_bits();
        words
    }

    /// Where the geometric mean is, in float4s.
    const GEO: u64 = 2 * CELLS + 1 + 25 * CELLS;

    /// The mean with a bound on keeps the geometric mean of the cells'
    /// luminance beside the plain mean; without, the buffer is the base's.
    #[test]
    fn warp_the_mean_keeps_the_log_mean_with_a_bound() {
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let off = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("the passes");
        assert!(off.bound.is_none());
        // SAFETY: a live buffer.
        assert_eq!(unsafe { off.cells.GetDesc() }.Width, CELL_BYTES, "the base's buffer without a bound");
        let pass = make(&rig.device, |b| rig.mapped(b), 0, true, false, false, false).expect("the passes, with the bound");
        // Half the cells send out 1, half 4 (grey: luminance as much).
        let cells: Vec<[f32; 4]> = (0..CELLS).map(|i| if i % 2 == 0 { [1.0, 1.0, 1.0, 1.0] } else { [4.0, 4.0, 4.0, 1.0] }).collect();
        warp::put_float4s(&pass.cells, 0, &cells);
        // No history yet: the mean blends with what its slots hold when their alpha is set,
        // and mapped memory is not promised to start at zero (1 run in 4 read another value).
        warp::put_float4s(&pass.cells, CELLS, &[[0.0; 4]]);
        warp::put_float4s(&pass.cells, GEO, &[[0.0; 4]]);
        let w = words(1.0, 0.0, 0.0, [64, 36]);
        // SAFETY: our open list; the mean reads and writes the cells alone.
        unsafe {
            rig.list.SetComputeRootSignature(&pass.root);
            rig.list.SetComputeRoot32BitConstants(0, 12, w.as_ptr().cast(), 0);
            rig.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
            rig.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
            rig.list.SetPipelineState(&pass.mean);
            rig.list.Dispatch(1, 1, 1);
        }
        rig.submit();
        let mean = warp::float4s(&pass.cells, CELLS, 1)[0];
        let geo = warp::float4s(&pass.cells, GEO, 1)[0];
        assert!((mean[1] - 2.5).abs() < 1e-4 && mean[3] == 1.0, "the plain mean: {mean:?}");
        assert!((geo[0] - 2.0).abs() < 1e-3 && geo[3] == 1.0, "the geometric mean: {geo:?}");
    }

    /// The purple on frosted glass: the keep took the light buffer's magenta/violet
    /// garbage (what `raise` drops) into the room's mean, and its lamp clip takes little off it
    /// (green carries most of the luminance), so a few such texels in a dark room made the mean
    /// violet; the alpha layer's bound then gave its reflections that hue. A dark grey room (0.05)
    /// with 24 magenta texels (60, 0, 60) and 8 of the bluer kind (2, 2, 40) of its 57,600: with
    /// the keep as it was the mean is violet (red and blue over 1.3 times green); with
    /// `MEAN_CLEAN` they are no light, still counted among the 25 of their cells, and the mean is
    /// the room's grey.
    #[test]
    fn warp_the_mean_leaves_out_the_magenta_garbage_with_the_filter() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_FLOAT};
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        // 5x5 texels a cell: the keep's 25 places in a cell are each of its texels once.
        let size = [5 * 64u32, 5 * 36];
        let mut texels = vec![warp::r11g11b10([0.05, 0.05, 0.05]); (size[0] * size[1]) as usize];
        // Spread over the picture, each in a texel of its own (31 * 1439 < 57,600).
        for i in 0..32usize {
            texels[i * 1439] = if i < 24 { warp::r11g11b10([60.0, 0.0, 60.0]) } else { warp::r11g11b10([2.0, 2.0, 40.0]) };
        }
        // The grey the room is, as the format keeps it, less what the garbage's texels took.
        let grey = warp::rgb(texels[1])[1] * (texels.len() - 32) as f32 / texels.len() as f32;
        // With the bound on, as on the deck: its mean keeps the geometric mean too.
        let pass = make(&rig.device, |b| rig.mapped(b), 0, true, false, false, false).expect("the passes, with the bound");
        // The keep from the same source with `MEAN_CLEAN` defined.
        let code = crate::host::compile(&source("KEEP", 0, "#define MEAN_CLEAN\n", false), s!("keep"), s!("cs_5_1"))
            .expect("the keep with the filter compiles");
        // SAFETY: the pass's root signature, borrowed for the call; plain creation.
        let clean: ID3D12PipelineState = unsafe {
            rig.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&pass.root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
        .expect("the keep with the filter");
        let radiance = rig.texture(DXGI_FORMAT_R11G11B10_FLOAT, size, &texels, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let image = rig.uav(0, &radiance, DXGI_FORMAT_R11G11B10_FLOAT);
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &vec![0; texels.len()], false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let depth = rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT);
        let w = words(1.0, 0.0, 0.0, size);
        // The keep given, then the pass's mean: the room's mean, `cells[CELLS]`.
        let run = |rig: &mut warp::Rig, pass: &Pass, keep: &ID3D12PipelineState| -> [f32; 4] {
            // No history yet (mapped memory is not promised to start at zero, and the means blend
            // with what their slots hold when their alpha is set).
            warp::put_float4s(&pass.cells, CELLS, &[[0.0; 4]]);
            warp::put_float4s(&pass.cells, GEO, &[[0.0; 4]]);
            // SAFETY: our open list with the rig's heap set; the views are of that heap.
            unsafe {
                rig.list.SetComputeRootSignature(&pass.root);
                rig.list.SetComputeRoot32BitConstants(0, 12, w.as_ptr().cast(), 0);
                rig.list.SetComputeRootDescriptorTable(1, depth);
                rig.list.SetComputeRootDescriptorTable(2, image);
                rig.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                rig.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                rig.list.SetPipelineState(keep);
                rig.list.Dispatch(8, 9, 1);
                uav_barrier(&rig.list);
                rig.list.SetPipelineState(&pass.mean);
                rig.list.Dispatch(1, 1, 1);
            }
            rig.submit();
            warp::float4s(&pass.cells, CELLS, 1)[0]
        };
        let violet = |m: [f32; 4]| m[0] > 1.3 * m[1] && m[2] > 1.3 * m[1];
        let near_grey = |m: [f32; 4]| [m[0], m[2]].iter().all(|&c| c <= 1.3 * m[1] && c * 1.3 >= m[1]);
        let off = run(&mut rig, &pass, &pass.keep);
        let on = run(&mut rig, &pass, &clean);
        eprintln!("the room's mean: {off:?} as it was, {on:?} with the filter (grey {grey})");
        // As it was: violet, the fault.
        assert!(violet(off), "the keep as it was: the mean is not violet: {off:?}");
        // With the filter: the room's grey, as dark as it is.
        assert!(near_grey(on), "with the filter the mean is not near grey: {on:?}");
        assert!((on[1] - grey).abs() < 1e-3 && on[3] == 1.0, "with the filter the mean is not the room's {grey}: {on:?}");
        // And the passes as the switch makes them (`VICTORY_AMBIENT_MEAN_CLEAN=1`): that keep.
        let switched = make(&rig.device, |b| rig.mapped(b), 0, true, false, false, true).expect("the passes, the mean clean");
        let made = run(&mut rig, &switched, &switched.keep);
        assert!(made == on, "the switch's keep gives {made:?}, the filter's {on:?}");
    }

    /// The bound on a synthetic half-size image of the reflections: below the
    /// ceiling as it was, above it at the ceiling's luminance, NaN and Inf
    /// 0; with the bound off nothing is recorded and nothing changes.
    #[test]
    fn warp_the_bound_caps_the_alpha_layers_sky() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let size = [16u32, 8];
        let below = warp::r11g11b10([0.25, 0.5, 0.125]);
        let above = warp::r11g11b10([8.0, 4.0, 2.0]);
        let nan = (31 << 6 | 1) | warp::r11g11b10([0.0, 1.0, 1.0]);
        let inf = 31 << 6;
        let mut texels = vec![below; 16 * 8];
        texels[..4].copy_from_slice(&[above, nan, inf, 0]);
        texels[9] = warp::r11g11b10([0.5, 1.0, 0.5]);
        // Room grey 0.5, geometric mean 0.5, k 2: the ceiling is 1.
        let k = 2.0f32;
        let ceiling = 1.0f32;
        let pass = make(&rig.device, |b| rig.mapped(b), 0, true, false, false, false).expect("the passes, with the bound");
        warp::put_float4s(&pass.cells, CELLS, &[[0.5, 0.5, 0.5, 1.0]]);
        warp::put_float4s(&pass.cells, GEO, &[[0.5, 0.0, 0.0, 1.0]]);
        let image = rig.texture(DXGI_FORMAT_R11G11B10_FLOAT, size, &texels, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let view = rig.uav(0, &image, DXGI_FORMAT_R11G11B10_FLOAT);
        let views = Views { image: view, depth: view, size, slices: 1, depth_size: [32, 16], title: Default::default() };
        assert!(record(&rig.list, &pass, Role::Miss, &words(k, 0.0, 1.0, [32, 16]), &views, 0.0, true));
        let out = rig.read(&image, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (i, (&was, &now)) in texels.iter().zip(&out).enumerate() {
            match i {
                0 => {
                    let l = warp::luma(warp::rgb(now));
                    assert!((l - ceiling).abs() < 0.03 * ceiling, "above the ceiling: luminance {l}, {:?}", warp::rgb(now));
                }
                1 | 2 => assert_eq!(now, 0, "texel {i} (NaN or Inf): {:?}", warp::rgb(now)),
                _ => assert_eq!(now, was, "texel {i}, below the ceiling: {:?} for {:?}", warp::rgb(now), warp::rgb(was)),
            }
        }
        // The bound off: no pipeline, nothing recorded, the image as it was.
        let off = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("the passes");
        let image = rig.texture(DXGI_FORMAT_R11G11B10_FLOAT, size, &texels, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let view = rig.uav(1, &image, DXGI_FORMAT_R11G11B10_FLOAT);
        let views = Views { image: view, depth: view, size, slices: 1, depth_size: [32, 16], title: Default::default() };
        assert!(!record(&rig.list, &off, Role::Miss, &words(k, 0.0, 1.0, [32, 16]), &views, 0.0, true));
        assert_eq!(route(MISS_ALPHA, true, true, Alpha::Title), MissRoute::Left, "the switch off routes nothing");
        assert_eq!(rig.read(&image, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), texels, "the bound off changes nothing");
    }

    /// The reflections' estimate over a synthetic corner: a floor 1.5 m below
    /// the eye, and a wall 5 m ahead on the left half of the view only (the
    /// right half is floor out to the sky). The room's light is the same
    /// everywhere, so without the field every floor texel gets the same fill
    /// (the old result). With it, a floor texel whose reflected ray runs into
    /// the wall gets less than its mirror on the right, whose ray runs into
    /// open space and keeps the old fill. (The creases' shade is off here, so
    /// that what differs is the march's.)
    #[test]
    fn warp_occluded_reflections_are_less_where_the_ray_meets_a_wall() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_FLOAT};
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let depth_size = [320u32, 180];
        let size = [160u32, 90];
        let (near, tan_y) = (0.1f32, 0.45f32);
        // The depth as the title keeps it (near / distance; 0 the sky).
        let mut depth = Vec::new();
        for y in 0..depth_size[1] {
            for x in 0..depth_size[0] {
                let ndc = [
                    (x as f32 + 0.5) / depth_size[0] as f32 * 2.0 - 1.0,
                    (y as f32 + 0.5) / depth_size[1] as f32 * 2.0 - 1.0,
                ];
                let down = ndc[1] * tan_y;
                let floor = if down > 0.0 { 1.5 / down } else { f32::INFINITY };
                let wall = if ndc[0] < 0.0 { 5.0 } else { f32::INFINITY };
                let z = floor.min(wall);
                depth.push(if z.is_finite() { (near / z).to_bits() } else { 0 });
            }
        }
        // Floor texels 4.4 m away, on the left (towards the wall) and right.
        let (left, right) = ([40usize, 78usize], [119usize, 78usize]);
        let run = |rig: &mut warp::Rig, occluded: bool, place: u32| -> Vec<f32> {
            let pass = make(&rig.device, |b| rig.mapped(b), 0, false, occluded, false, false).expect("the passes");
            let mut cells = vec![[1.0f32, 1.0, 1.0, 1.0]; CELLS as usize + 1];
            cells[CELLS as usize] = [1.0, 1.0, 1.0, 1.0];
            warp::put_float4s(&pass.cells, 0, &cells);
            let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, depth_size, &depth, false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let sky = vec![warp::r11g11b10([10.0, 12.0, 20.0]); (size[0] * size[1]) as usize];
            let image = rig.texture(DXGI_FORMAT_R11G11B10_FLOAT, size, &sky, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let views = Views {
                image: rig.uav(place, &image, DXGI_FORMAT_R11G11B10_FLOAT),
                depth: rig.srv(place + 1, &seen, DXGI_FORMAT_R32_FLOAT),
                size,
                slices: 1,
                depth_size,
                title: Default::default(),
            };
            assert!(record(&rig.list, &pass, Role::Miss, &words(1.0, 0.0, 0.0, depth_size), &views, 0.0, false));
            rig.read(&image, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS).into_iter().map(|t| warp::luma(warp::rgb(t))).collect()
        };
        let at = |out: &[f32], [x, y]: [usize; 2]| out[y * size[0] as usize + x];
        let old = run(&mut rig, false, 0);
        let new = run(&mut rig, true, 2);
        let (old_left, old_right) = (at(&old, left), at(&old, right));
        let (new_left, new_right) = (at(&new, left), at(&new, right));
        eprintln!("fill without the field {old_left} | {old_right}; with it {new_left} | {new_right}");
        // Without the field: the old fill, the same on both sides.
        assert!((old_left - 1.0).abs() < 0.02 && (old_right - 1.0).abs() < 0.02, "the old fill: {old_left}, {old_right}");
        // With it: open space keeps that fill, the wall takes some away.
        assert!((new_right - old_right).abs() < 0.02, "open space: {new_right} against {old_right}");
        assert!(new_left < 0.8 * new_right, "into the wall {new_left}, into open space {new_right}");
        // And the whole band of floor next to the wall, on average.
        let band = |out: &[f32], xs: std::ops::Range<usize>| xs.clone().map(|x| at(out, [x, 78])).sum::<f32>() / xs.len() as f32;
        assert!(band(&new, 30..50) < 0.8 * band(&new, 110..130), "the floor before the wall against the open floor");
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve2_Opaque_FrameStatistics_357e0818"), Some(Role::Reflect));
        assert_eq!(role(b"CS_TemporalResolve1_Alpha_68979fba"), Some(Role::Reflect));
        assert_eq!(role(b"CS_TemporalResolve"), None);
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
    }

    /// `CS_SpatialFilterAlpha` is bounded only with `VICTORY_PARTICLE_LIGHT_CLAMP`; off, no
    /// role, as before.
    #[test]
    fn particle_light_is_a_role_only_with_its_switch() {
        let filter = b"..indirect_light_probes:CS_SpatialFilterAlpha_08e7839f_Wrapped..";
        assert_eq!(role_with(filter, false), None);
        assert_eq!(role_with(filter, true), Some(Role::ParticleLight));
        assert_eq!(
            role_with(b"..CS_VarianceFilterAlpha_b92710bc_Wrapped..", true),
            None
        );
        assert_eq!(
            role_with(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef", true),
            Some(Role::Air)
        );
        assert_eq!(particle_light_from(""), 0.0);
        assert_eq!(particle_light_from("0"), 0.0);
        assert_eq!(particle_light_from("-1"), 0.0);
        assert_eq!(particle_light_from("nan"), 0.0);
        assert_eq!(particle_light_from("inf"), 0.0);
        assert_eq!(particle_light_from("off"), 0.0);
        assert_eq!(particle_light_from(" 1 "), 1.0);
        assert_eq!(particle_light_from("0.75"), 0.75);
        assert_eq!(volume_bound(Role::Air), air());
    }

    /// The keep and raise as they act on the light, frame after frame, for
    /// surfaces that send out `a` of the light they get and the title's own
    /// light `title` on each (`VICTORY_AMBIENT_ONCE`'s model): the light it
    /// settles at on each surface.
    fn settle(level: f32, a: f32, title: &[f32], once: bool) -> Vec<f32> {
        let mut light = title.to_vec();
        let mut share = vec![1.0f32; title.len()];
        for _ in 0..500 {
            // Keep: what the surfaces sent out (the frame before), counted by
            // the share of the title's own light there with `once`.
            let sent: f32 = light
                .iter()
                .zip(&share)
                .map(|(l, s)| a * l * if once { *s } else { 1.0 })
                .sum::<f32>()
                / title.len() as f32;
            // Raise: never below the title's own light.
            for (i, t) in title.iter().enumerate() {
                light[i] = t.max(level * sent);
                share[i] = t / light[i].max(1e-6);
            }
        }
        light
    }

    /// Without it the stand-in's own light comes back to it: a lit wall and a
    /// dark one settle at `level a t / 2 / (1 - level a / 2)` on the dark one,
    /// a third more than one bounce at walls that send out 0.6, three
    /// quarters more at 0.9. With it, one bounce of the title's light.
    #[test]
    fn once_is_one_bounce_of_the_titles_light() {
        for a in [0.6f32, 0.9] {
            let one_bounce = 0.8 * a * 1.0 / 2.0;
            let fed = settle(0.8, a, &[1.0, 0.0], false)[1];
            let once = settle(0.8, a, &[1.0, 0.0], true)[1];
            assert!(
                (fed - one_bounce / (1.0 - 0.8 * a / 2.0)).abs() < 1e-4,
                "a={a}: fed back {fed}"
            );
            assert!((once - one_bounce).abs() < 1e-4, "a={a}: once {once}");
            assert!(fed > 1.3 * once);
        }
        // Where the title's light is above the estimate nothing changes.
        assert_eq!(settle(0.8, 0.6, &[1.0, 1.0], true), vec![1.0, 1.0]);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[test]
    fn the_passes_build() {
        let Some(host) = host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes), 0, false, false, false, false).expect("the passes");
        // and with the wider surface direction (`VICTORY_AMBIENT_NORMALS`)
        make(&host.device, |bytes| host.uav_buffer(bytes), 8, false, false, false, false).expect("the passes, with a span of 8");
        // and with the alpha layer's bound (`VICTORY_AMBIENT_SPECULAR_ALPHA=bound`)
        let pass = make(&host.device, |bytes| host.uav_buffer(bytes), 0, true, false, false, false).expect("the passes, with the bound");
        assert!(pass.bound.is_some(), "the bound's pipeline");
        // and with the reflections' march and cap (`VICTORY_AMBIENT_SPECULAR=<share>,<sky>,occluded`)
        make(&host.device, |bytes| host.uav_buffer(bytes), 0, false, true, false, false).expect("the passes, occluded");
        make(&host.device, |bytes| host.uav_buffer(bytes), 8, true, true, false, false).expect("the passes, all but the dither on");
        // and with the dither moving with the frame (`VICTORY_AMBIENT_DITHER=frame`)
        let pass = make(&host.device, |bytes| host.uav_buffer(bytes), 0, false, false, true, false).expect("the passes, dithered");
        assert_eq!(pass.constants(), 13, "the frame's constant");
        make(&host.device, |bytes| host.uav_buffer(bytes), 8, true, true, true, false).expect("the passes, all but the clean mean on");
        // and with the light's garbage left out of the mean (`VICTORY_AMBIENT_MEAN_CLEAN=1`)
        make(&host.device, |bytes| host.uav_buffer(bytes), 0, false, false, false, true).expect("the passes, the mean clean");
        make(&host.device, |bytes| host.uav_buffer(bytes), 8, true, true, true, true).expect("the passes, all on");
        make_ours(&host.device, |bytes| host.uav_buffer(bytes), false).expect("ours passes");
    }

    /// `VICTORY_AMBIENT_MEAN_CLEAN`: unset and `0` off, `1` on, anything else not one of its
    /// forms (off, with a warning, in [`mean_clean`]); off, the keep's source is the base's.
    #[test]
    fn the_mean_is_clean_only_for_1() {
        assert_eq!(parse_mean_clean(""), Some(false), "unset");
        assert_eq!(parse_mean_clean("0"), Some(false));
        assert_eq!(parse_mean_clean(" 0 "), Some(false));
        assert_eq!(parse_mean_clean("1"), Some(true));
        assert_eq!(parse_mean_clean(" 1 "), Some(true));
        for other in ["2", "-1", "01", "1.0", "1,0", "on", "off", "yes", "true", "clean", "x"] {
            assert_eq!(parse_mean_clean(other), None, "{other:?}");
        }
        assert_eq!(keep_defines(false), "", "off: no define, the base's source");
        assert_eq!(keep_defines(true), "#define MEAN_CLEAN\n");
        assert_eq!(source("KEEP", 0, keep_defines(false), false), source("KEEP", 0, "", false));
    }

    /// With the clean mean off the keep compiles to the same bytes as the source without the
    /// `MEAN_CLEAN` block, with and without the dither and the span; with it on, the keep
    /// differs. The source reads the define in one block, the keep's.
    #[test]
    fn off_the_keep_is_the_bases() {
        let base = without_block(SOURCE, "MEAN_CLEAN");
        assert_ne!(base, SOURCE, "the clean mean's block is in the source");
        assert!(
            !base.contains("#ifdef MEAN_CLEAN") && !base.contains("garbage(c))"),
            "nothing of the clean mean's code is left outside its block"
        );
        assert_eq!(SOURCE.matches("#ifdef MEAN_CLEAN").count(), 1, "one block, in the keep");
        let compile = |text: &str| crate::host::compile(text, s!("keep"), s!("cs_5_1")).expect("the keep compiles");
        for dither in [false, true] {
            for span in [0, 8] {
                let d = if dither { "#define DITHER_FRAME\n" } else { "" };
                let off = compile(&source("KEEP", span, keep_defines(false), dither));
                let was = compile(&format!("#define KEEP\n#define NORMAL_SPAN {span}\n{d}{base}"));
                assert!(off == was, "span {span} dither {dither}: off is not the base's bytes");
                let on = compile(&source("KEEP", span, keep_defines(true), dither));
                assert!(on != off, "span {span} dither {dither}: the clean mean changes nothing");
            }
        }
    }

    #[test]
    fn the_dither_moves_only_for_frame() {
        assert!(parse_dither("frame"));
        assert!(parse_dither(" frame "));
        for off in ["", "off", "0", "1", "on", "Frame", "frames", "frame:2"] {
            assert!(!parse_dither(off), "{off:?} is off");
        }
    }

    /// `SOURCE` with its `DITHER_FRAME` blocks taken out: the base's source.
    fn without_dither(source: &str) -> String {
        without_block(source, "DITHER_FRAME")
    }

    /// `source` with its `#ifdef <name>` blocks taken out (blocks with no `#if` inside them).
    pub(super) fn without_block(source: &str, name: &str) -> String {
        let start = format!("#ifdef {name}");
        let mut out = String::new();
        let mut inside = false;
        for line in source.split_inclusive('\n') {
            match line.trim() {
                l if l == start => inside = true,
                "#endif" if inside => inside = false,
                _ if !inside => out.push_str(line),
                _ => {}
            }
        }
        out
    }

    /// With the dither off every pass compiles to the same bytes as the source
    /// without the dither's blocks (the base's), for each set of defines the
    /// passes are made with; with it on every pass differs (its root signature
    /// has the frame).
    #[test]
    fn off_the_passes_are_the_bases() {
        let base = without_dither(SOURCE);
        assert_ne!(base, SOURCE, "the dither's blocks are in the source");
        assert!(!base.contains("DITHER") && !base.contains("uint frame"), "nothing of the dither is left outside its blocks");
        let passes = [
            ("KEEP", "", s!("keep")),
            ("KEEP", "#define MEAN_CLEAN\n", s!("keep")),
            ("KEEP", "#define GEO_MEAN\n", s!("mean")),
            ("PLACE", "", s!("place")),
            ("GATHER", "", s!("gather")),
            ("RAISE", "", s!("raise")),
            ("AIR", "", s!("clear_air")),
            ("REFLECT", "", s!("reflect_light")),
            ("REFLECT", "#define OCCLUDED\n", s!("reflect_light")),
            ("BOUND", "", s!("bound_sky")),
        ];
        let compile = |text: &str, entry| crate::host::compile(text, entry, s!("cs_5_1")).expect("the pass compiles");
        let mut compared = 0;
        for span in [0, 8] {
            for (part, more, entry) in passes {
                let off = compile(&source(part, span, more, false), entry);
                let was = compile(&format!("#define {part}\n#define NORMAL_SPAN {span}\n{more}{base}"), entry);
                assert!(off == was, "{part} {more:?} span {span}: off is not the base's bytes");
                let on = compile(&source(part, span, more, true), entry);
                assert!(on != off, "{part} {more:?} span {span}: the dither changes nothing");
                compared += 1;
            }
        }
        assert_eq!(compared, 20);
    }

    /// `raise` with its two filters in `garbage` does what it did with them inline (they no
    /// longer compile to the same bytes: one test of either, not one after the other; the second
    /// test of a value the first zeroed is false). On WARP, over 65,536 packed values of every
    /// exponent, its output is bit for bit that of the base's two lines; the values reach both
    /// filters (without the bluer kind's line, or without either, the output differs), and the
    /// magenta (60, 0, 60) and the bluer (2, 2, 40) come out as no light did.
    #[test]
    fn warp_raise_drops_the_garbage_as_it_did() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        // `raise`'s use of `garbage`, and the base's two lines it stands for.
        const CALL: &str = "    if (garbage(was)) was = 0.0;\n";
        const MAGENTA: &str = "    if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;\n";
        const BLUER: &str = "    if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;\n";
        assert_eq!(SOURCE.matches(CALL).count(), 1, "raise calls garbage, once");
        let pass = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("the passes");
        let with = |instead: &str| -> ID3D12PipelineState {
            let text = source("RAISE", 0, "", false).replace(CALL, instead);
            let code = crate::host::compile(&text, s!("raise"), s!("cs_5_1")).expect("raise compiles");
            // SAFETY: the pass's root signature, borrowed for the call; plain creation.
            unsafe {
                rig.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&pass.root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .expect("raise")
        };
        let base = with(&format!("{MAGENTA}{BLUER}"));
        let magenta_only = with(MAGENTA);
        let neither = with("");
        // Shared exponent `e`, mantissas as given: the value is the mantissa times 2^(e - 24).
        let packed = |r: u32, g: u32, b: u32, e: u32| r | g << 9 | b << 18 | e << 27;
        let size = [256u32, 256];
        let mut seed = 0x9e37_79b9u32;
        let mut texels: Vec<u32> = (0..size[0] * size[1])
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            })
            .collect();
        texels[..6].copy_from_slice(&[
            packed(60, 0, 60, 24),
            packed(2, 2, 40, 24),
            0,
            packed(50, 50, 50, 24),
            // At each line's edge: green half the least of red and blue; blue 2.5 times green.
            // Light, not garbage.
            packed(100, 50, 100, 24),
            packed(10, 40, 100, 24),
        ]);
        // No points (no light gathered), the room's mean 0.001 a channel, so what `raise` adds
        // is 0.0002 a channel; no creases' shade; and no bound on what the program left.
        warp::put_float4s(&pass.points, 0, &vec![[0.0; 4]; (POINT_BYTES / 16) as usize]);
        warp::put_float4s(&pass.cells, CELLS, &[[1e-3, 1e-3, 1e-3, 1.0]]);
        let mut w = words(1.0, 0.0, 0.0, size);
        w[9] = 1e9f32.to_bits();
        // Everything 5 m away.
        let far = vec![(0.1f32 / 5.0).to_bits(); texels.len()];
        let run = |rig: &mut warp::Rig, raise: &ID3D12PipelineState| -> Vec<u32> {
            let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &far, false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let light = rig.texture(DXGI_FORMAT_R32_UINT, size, &texels, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let (image, depth) = (rig.uav(0, &light, DXGI_FORMAT_R32_UINT), rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT));
            // SAFETY: our open list with the rig's heap set; the views are of that heap.
            unsafe {
                rig.list.SetComputeRootSignature(&pass.root);
                rig.list.SetComputeRoot32BitConstants(0, 12, w.as_ptr().cast(), 0);
                rig.list.SetComputeRootDescriptorTable(1, depth);
                rig.list.SetComputeRootDescriptorTable(2, image);
                rig.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                rig.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                rig.list.SetPipelineState(raise);
                rig.list.Dispatch(size[0] / 8, size[1] / 8, 1);
            }
            rig.read(&light, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        };
        let differ = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let now = run(&mut rig, &pass.raise);
        let was = run(&mut rig, &base);
        let first = run(&mut rig, &magenta_only);
        let none = run(&mut rig, &neither);
        let (bluer, magenta) = (differ(&was, &first), differ(&first, &none));
        eprintln!("{} values; the bluer kind's line takes {bluer}, the magenta line {magenta}", texels.len());
        assert!(now == was, "{} of {} texels differ from the base's raise", differ(&now, &was), texels.len());
        assert!(bluer > 100 && magenta > 100, "the values reach both lines: {bluer}, {magenta}");
        assert_eq!(now[0], now[2], "the magenta texel as no light");
        assert_eq!(now[1], now[2], "the bluer texel as no light");
        for i in [3, 4, 5] {
            assert_ne!(now[i], now[2], "texel {i} is light, not garbage");
        }
    }

    /// The creases' shade (`raise` with a constant level) over a synthetic
    /// corner: a floor 1.5 m below the eye and a wall 5 m ahead on the left
    /// half. With the dither off the frame is not given; with it on, frame 0
    /// (and 64) is the still noise and frame 1 moves the samples.
    #[test]
    fn warp_the_dither_moves_with_the_frame() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let size = [160u32, 90];
        let (near, tan_y) = (0.1f32, 0.45f32);
        let mut depth = Vec::new();
        for y in 0..size[1] {
            for x in 0..size[0] {
                let ndc = [(x as f32 + 0.5) / size[0] as f32 * 2.0 - 1.0, (y as f32 + 0.5) / size[1] as f32 * 2.0 - 1.0];
                let down = ndc[1] * tan_y;
                let floor = if down > 0.0 { 1.5 / down } else { f32::INFINITY };
                let wall = if ndc[0] < 0.0 { 5.0 } else { f32::INFINITY };
                let z = floor.min(wall);
                depth.push(if z.is_finite() { (near / z).to_bits() } else { 0 });
            }
        }
        let off = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("the passes");
        let on = make(&rig.device, |b| rig.mapped(b), 0, false, false, true, false).expect("the passes, dithered");
        // Level 0, constant 1, the creases' shade at full strength.
        let base = words(0.0, 1.0, 1.0, size);
        let run = |rig: &mut warp::Rig, pass: &Pass, frame: Option<u32>| -> Vec<u32> {
            let mut w = base.to_vec();
            w.extend(frame);
            let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &depth, false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            let light = rig.texture(DXGI_FORMAT_R32_UINT, size, &vec![0; (size[0] * size[1]) as usize], true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            let views = Views {
                image: rig.uav(0, &light, DXGI_FORMAT_R32_UINT),
                depth: rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT),
                size,
                slices: 1,
                depth_size: size,
                title: Default::default(),
            };
            assert!(record(&rig.list, pass, Role::Resolve, &w, &views, 1.0, false));
            rig.read(&light, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
        };
        let still = run(&mut rig, &off, None);
        let shaded = still.iter().filter(|&&t| t != still[0]).count();
        assert!(shaded > 100, "the corner is shaded somewhere: {shaded} texels");
        let first = run(&mut rig, &on, Some(0));
        let next = run(&mut rig, &on, Some(1));
        let again = run(&mut rig, &on, Some(64));
        let moved = still.iter().zip(&next).filter(|(a, b)| a != b).count();
        eprintln!("{shaded} texels shaded; {moved} differ at frame 1");
        assert!(first == still, "frame 0 is the still noise");
        assert!(again == first, "the noise repeats after 64 frames");
        assert!(moved > shaded / 4, "frame 1 moves the samples: {moved} of {shaded} shaded texels differ");
    }

    #[test]
    fn the_normal_span_is_off_unless_two_or_more() {
        assert_eq!(parse_span(""), 0);
        assert_eq!(parse_span("0"), 0);
        assert_eq!(parse_span("1"), 0);
        assert_eq!(parse_span("off"), 0);
        assert_eq!(parse_span("8"), 8);
        assert_eq!(parse_span(" 4 "), 4);
        assert_eq!(parse_span("100"), 32);
    }

    #[test]
    fn lighting_reads_the_depth_plane_at_the_selected_mip() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 1,
            MipLevels: 3,
            ..Default::default()
        };
        desc.SampleDesc.Count = 1;
        let mut view = [0; 10];
        view[0] = 46; // R24_UNORM_X8_TYPELESS
        view[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
        view[4] = 2;
        view[5] = 1;
        assert_eq!(depth_mip(&desc, Some(&view)), Some(2));
        view[6] = 1;
        assert_eq!(depth_mip(&desc, Some(&view)), None);
        view[6] = 0;
        for stencil in [22, 47, 120] {
            view[0] = stencil;
            assert_eq!(depth_mip(&desc, Some(&view)), None);
        }
        assert_eq!(depth_mip(&desc, None), Some(0));
        desc.SampleDesc.Count = 4;
        assert_eq!(depth_mip(&desc, None), None);
    }

    #[test]
    fn ours_settings() {
        assert_eq!(parse_reflect(""), REFLECT);
        assert_eq!(parse_reflect("off"), 0.0);
        assert_eq!(parse_reflect("0"), 0.0);
        assert_eq!(parse_reflect("1.5"), 1.5);
        assert_eq!(parse_most(""), 4.0);
        assert_eq!(parse_most("0"), 0.0);
        assert_eq!(parse_most("2.5"), 2.5);
        assert_eq!(parse_most("-1"), 4.0);
        assert_eq!(parse_settle("250,3"), Some(Settle { ms: 250.0, jump: 3.0, fresh: 0.0 }));
        assert_eq!(parse_settle("0"), None);
        assert_eq!(parse_local(""), LOCAL_DEFAULT);
        assert_eq!(parse_local("1"), LOCAL_DEFAULT);
        assert_eq!(parse_local("0"), 0.0);
        assert_eq!(parse_local("off"), 0.0);
        assert_eq!(parse_local("16"), 16.0);
        assert_eq!(parse_local("-4"), LOCAL_DEFAULT);
        assert_eq!(parse_occlude(""), 0.0);
        assert_eq!(parse_occlude("off"), 0.0);
        assert_eq!(parse_occlude("0.75"), 0.75);
        assert_eq!(parse_occlude("2.0"), 1.0);
        assert_eq!(parse_occlude("-1"), 0.0);
    }

    #[test]
    fn reflection_output_selects_packed_rgb_in_the_opaque_and_alpha_layouts() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        let uav = |offset, register| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: offset,
            lower_bound: register,
            stride: 4,
            dwords: 8,
            user_data: 0,
            slot: 1,
            written: true,
        };
        let opaque = [uav(128, 31), uav(136, 35), uav(144, 36)];
        let alpha = [uav(136, 31), uav(152, 36)];
        assert_eq!(color_output(Role::Reflect, true, &opaque), Some((1, 144)));
        assert_eq!(color_output(Role::Reflect, true, &alpha), Some((1, 152)));
        assert_eq!(color_output(Role::Reflect, true, &opaque[..2]), None);
        assert_eq!(color_output(Role::Reflect, false, &opaque), Some((1, 128)));
        let diffuse = [uav(176, 36), uav(184, 32)];
        assert_eq!(color_output(Role::Resolve, false, &diffuse), Some((1, 176)));
        assert_eq!(color_output(Role::Resolve, true, &diffuse), Some((1, 184)));
    }

    #[test]
    fn constant_light_skips_radiance_and_air_but_keeps_resolve_and_reflect() {
        let constant = Set::Constant(0.8);
        assert_eq!(parameters(constant, Role::Resolve), Some((0.0, 0.8)));
        assert_eq!(parameters(constant, Role::Reflect), Some((0.0, 0.8)));
        assert_eq!(parameters(constant, Role::Radiance), None);
        assert_eq!(parameters(constant, Role::Air), None);
        let estimate = Set::Estimate(0.8);
        for r in [Role::Radiance, Role::Resolve, Role::Air, Role::Reflect] {
            assert_eq!(parameters(estimate, r), Some((0.8, 0.0)));
        }
        assert_eq!(parameters(Set::Off, Role::Resolve), None);
    }

    #[test]
    fn local_gather_prevents_distant_street_and_sky_bleed() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_SAMPLE_DESC};
        let Some(host) = host() else { return };
        let pass = make_ours(&host.device, |bytes| host.uav_buffer(bytes), false).expect("ambient passes");
        let (w, h) = (64u32, 36u32);
        let run_case = |depth_at: &dyn Fn(u32, u32) -> f32, rad_at: &dyn Fn(u32, u32) -> [f32; 3], local_m: f32| -> ([f32; 3], [f32; 3]) {
            let device = &host.device;
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut depth_tex: Option<ID3D12Resource> = None;
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &tex_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut depth_tex,
                    )
                    .unwrap();
            }
            let depth_tex = depth_tex.unwrap();
            let row_pitch = ((w * 4) as usize).next_multiple_of(256);
            let (up_depth, up_depth_ptr) = host.upload_buffer((row_pitch * h as usize) as u64).unwrap();
            let (up_cells, up_cells_ptr) = host.upload_buffer(OURS_CELL_BYTES).unwrap();
            let readback = host.read_back_buffer(OURS_POINT_BYTES).unwrap();
            unsafe {
                for y in 0..h {
                    let row = up_depth_ptr.add(y as usize * row_pitch).cast::<f32>();
                    for x in 0..w {
                        let z = depth_at(x, y);
                        row.add(x as usize).write(0.1 / z);
                    }
                }
                let cells_ptr = up_cells_ptr.cast::<[f32; 4]>();
                let mut sum = [0.0f32; 3];
                for y in 0..h {
                    for x in 0..w {
                        let r = rad_at(x, y);
                        for k in 0..3 {
                            sum[k] += r[k];
                        }
                        cells_ptr.add((y * w + x) as usize).write([r[0], r[1], r[2], 1.0]);
                    }
                }
                cells_ptr.add(CELLS as usize).write([sum[0] / CELLS as f32, sum[1] / CELLS as f32, sum[2] / CELLS as f32, 1.0]);
            }
            let heap: ID3D12DescriptorHeap = unsafe {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 1,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        ..Default::default()
                    })
                    .unwrap()
            };
            unsafe {
                device.CreateShaderResourceView(
                    &depth_tex,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    }),
                    heap.GetCPUDescriptorHandleForHeapStart(),
                );
            }
            let list = host.new_list().unwrap();
            let l = &list.list;
            let mut words = [0u32; 16];
            for (to, v) in words.iter_mut().zip([0.8f32, 0.0, 1.0, 0.6, 0.1, 0.45]) {
                *to = v.to_bits();
            }
            words[6] = w;
            words[7] = h;
            words[8] = 0.04f32.to_bits();
            words[9] = 64.0f32.to_bits();
            words[10] = 1.5f32.to_bits();
            words[11] = local_m.to_bits();
            words[15] = 0.0f32.to_bits();
            unsafe {
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(depth_tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(up_depth.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32_FLOAT,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: row_pitch as u32,
                            },
                        },
                    },
                };
                l.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
                std::mem::ManuallyDrop::into_inner(src_loc.pResource);
                l.CopyBufferRegion(&pass.cells, 0, &up_cells, 0, OURS_CELL_BYTES);
                l.ResourceBarrier(&[
                    crate::host::transition(&depth_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    crate::host::transition(&pass.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);
                l.SetDescriptorHeaps(&[Some(heap.clone())]);
                l.SetComputeRootSignature(&pass.root);
                l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
                l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                l.SetPipelineState(&pass.place);
                l.Dispatch(8, 9, 1);
                uav_barrier(l);
                l.SetPipelineState(&pass.gather);
                l.Dispatch(20, 45, 1);
                l.ResourceBarrier(&[crate::host::transition(
                    &pass.points,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                l.CopyBufferRegion(&readback, 0, &pass.points, 0, OURS_POINT_BYTES);
                l.ResourceBarrier(&[
                    crate::host::transition(&pass.points, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                    crate::host::transition(&pass.cells, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                ]);
            }
            list.close();
            host.execute(&[&list]);
            assert!(crate::descriptor::host::device_removed().is_none());
            let mut ptr = std::ptr::null_mut();
            let sample = |px: usize, py: usize, base: *const [f32; 4]| unsafe {
                let at0 = (py * 160 + px) * 3;
                [(*base.add(at0))[3], (*base.add(at0 + 1))[3], (*base.add(at0 + 2))[3]]
            };
            unsafe {
                readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: OURS_POINT_BYTES as usize }), Some(&mut ptr)).unwrap();
                let base = ptr.cast::<[f32; 4]>();
                let left = sample(12, 20, base);
                let right = sample(138, 31, base);
                readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                (left, right)
            }
        };
        let depth_alley = |x: u32, y: u32| -> f32 {
            if x >= 59 && y < 14 {
                1000.0
            } else if x >= 59 {
                45.0
            } else if x >= 48 {
                16.0
            } else {
                4.0
            }
        };
        let rad_alley = |x: u32, y: u32| -> [f32; 3] {
            if x >= 59 && y < 14 {
                [16.0, 16.0, 16.0]
            } else if x >= 59 {
                [8.0, 7.0, 6.0]
            } else {
                [0.4, 0.4, 0.4]
            }
        };
        let (legacy_left, legacy_right) = run_case(&depth_alley, &rad_alley, 0.0);
        let (local_left, local_right) = run_case(&depth_alley, &rad_alley, LOCAL_DEFAULT);
        let legacy_bleed = legacy_right[0] - 0.4;
        let local_bleed = local_right[0] - 0.4;
        assert!(
            legacy_bleed > 0.08 && local_bleed >= 0.0 && legacy_bleed > local_bleed * 5.0,
            "legacy={legacy_right:?} (bleed {legacy_bleed:.4}) local={local_right:?} (bleed {local_bleed:.4})"
        );
        assert!(
            legacy_left[0] > 0.4 && local_left[0].is_finite() && (local_left[0] - 0.4).abs() < 0.05,
            "legacy_left={legacy_left:?} local_left={local_left:?}"
        );
        let (sky_left, sky_right) = run_case(&|_, _| 1000.0, &|_, _| [5.0, 5.0, 5.0], LOCAL_DEFAULT);
        assert!((sky_left[0] - 5.0).abs() < 0.05 && (sky_right[0] - 5.0).abs() < 0.05, "sky={sky_left:?}/{sky_right:?}");
    }

    #[test]
    fn macro_occlude_darkens_overhang_alley_while_preserving_open_wall() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else { return };
        let Ok(pass) = make_ours(&host.device, |bytes| host.uav_buffer(bytes), false) else { return };
        let (w, h) = (320u32, 180u32);
        let row_pitch_d = ((w as usize) * 4).next_multiple_of(256);
        let row_pitch_c = ((w as usize) * 16).next_multiple_of(256);
        let make_tex = |format, flags, state| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut res: Option<ID3D12Resource> = None;
            unsafe {
                host.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res).unwrap();
            }
            res.unwrap()
        };
        let run_raise = |occlude_val: f32| -> (f32, f32) {
            let depth_tex = make_tex(DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
            let light_tex = make_tex(
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let (up_depth, dp) = host.upload_buffer((row_pitch_d * h as usize) as u64).unwrap();
            let (up_light, lp) = host.upload_buffer((row_pitch_c * h as usize) as u64).unwrap();
            let (up_cells, cp) = host.upload_buffer(OURS_CELL_BYTES).unwrap();
            let (up_cbv, cbvp) = host.upload_buffer(256).unwrap();
            let (readback, rbp) = host.shared_buffer((row_pitch_c * h as usize) as u64).unwrap();
            unsafe {
                std::ptr::write_bytes(cbvp, 0, 256);
                for y in 0..h {
                    let drow = dp.add(y as usize * row_pitch_d).cast::<f32>();
                    let lrow = lp.add(y as usize * row_pitch_c).cast::<[f32; 4]>();
                    for x in 0..w {
                        let z = if x >= 230 && y >= 45 {
                            11.0f32
                        } else if x >= 208 {
                            5.0f32
                        } else {
                            4.0f32
                        };
                        *drow.add(x as usize) = 0.1 / z;
                        *lrow.add(x as usize) = [4.0, 4.0, 4.0, 1.0];
                    }
                }
                let cells = cp.cast::<[f32; 4]>();
                for i in 0..CELLS as usize {
                    *cells.add(i) = [0.25, 0.25, 0.25, 1.0];
                }
                *cells.add(CELLS as usize) = [0.25, 0.25, 0.25, 1.0];
            }
            let heap: ID3D12DescriptorHeap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: 3,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        ..Default::default()
                    })
                    .unwrap()
            };
            let inc = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
            let cpu0 = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
            let gpu0 = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
            unsafe {
                host.device.CreateShaderResourceView(
                    &depth_tex,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    }),
                    cpu0,
                );
                host.device.CreateUnorderedAccessView(
                    &light_tex,
                    None,
                    Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                        },
                    }),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + inc },
                );
                host.device.CreateConstantBufferView(
                    Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC {
                        BufferLocation: up_cbv.GetGPUVirtualAddress(),
                        SizeInBytes: 256,
                    }),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 2 * inc },
                );
            }
            let list = host.new_list().unwrap();
            let l = &list.list;
            let mut words = [0u32; 16];
            for (to, v) in words.iter_mut().zip([0.8f32, 0.0, 1.0, 0.6, 0.1, 0.45]) {
                *to = v.to_bits();
            }
            words[6] = w;
            words[7] = h;
            words[8] = 0.04f32.to_bits();
            words[9] = 64.0f32.to_bits();
            words[10] = 1.5f32.to_bits();
            words[11] = LOCAL_DEFAULT.to_bits();
            words[15] = occlude_val.to_bits();
            unsafe {
                let copy_tex = |dst: &ID3D12Resource, src: &ID3D12Resource, fmt, pitch| {
                    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::ManuallyDrop::new(Some(dst.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::ManuallyDrop::new(Some(src.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: fmt,
                                    Width: w,
                                    Height: h,
                                    Depth: 1,
                                    RowPitch: pitch as u32,
                                },
                            },
                        },
                    };
                    l.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                    std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
                    std::mem::ManuallyDrop::into_inner(src_loc.pResource);
                };
                copy_tex(&depth_tex, &up_depth, DXGI_FORMAT_R32_FLOAT, row_pitch_d);
                copy_tex(&light_tex, &up_light, DXGI_FORMAT_R32G32B32A32_FLOAT, row_pitch_c);
                l.CopyBufferRegion(&pass.cells, 0, &up_cells, 0, OURS_CELL_BYTES);
                l.ResourceBarrier(&[
                    crate::host::transition(&depth_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    crate::host::transition(&light_tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    crate::host::transition(&pass.cells, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ]);
                l.SetDescriptorHeaps(&[Some(heap.clone())]);
                l.SetComputeRootSignature(&pass.root);
                l.SetComputeRoot32BitConstants(0, 16, words.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu0);
                l.SetComputeRootDescriptorTable(2, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + inc as u64 });
                l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
                l.SetComputeRootDescriptorTable(5, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + 2 * inc as u64 });
                l.SetPipelineState(&pass.place);
                l.Dispatch(8, 9, 1);
                uav_barrier(l);
                l.SetPipelineState(&pass.gather);
                l.Dispatch(20, 45, 1);
                uav_barrier(l);
                l.SetPipelineState(&pass.raise_float);
                l.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                l.ResourceBarrier(&[crate::host::transition(
                    &light_tex,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                                Width: w,
                                Height: h,
                                Depth: 1,
                                RowPitch: row_pitch_c as u32,
                            },
                        },
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::ManuallyDrop::new(Some(light_tex.clone())),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                l.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
                std::mem::ManuallyDrop::into_inner(dst_loc.pResource);
                std::mem::ManuallyDrop::into_inner(src_loc.pResource);
                l.ResourceBarrier(&[crate::host::transition(
                    &pass.cells,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            assert!(crate::descriptor::host::device_removed().is_none());
            let avg = |x0: usize, x1: usize, y0: usize, y1: usize| unsafe {
                let mut sum = 0.0f32;
                let mut n = 0usize;
                for y in y0..y1 {
                    let row = rbp.add(y * row_pitch_c).cast::<[f32; 4]>();
                    for x in x0..x1 {
                        sum += (*row.add(x))[0];
                        n += 1;
                    }
                }
                sum / n as f32
            };
            (avg(12, 38, 36, 54), avg(250, 282, 54, 81))
        };
        let (open_off, alley_off) = run_raise(0.0);
        let (open_on, alley_on) = run_raise(0.8);
        assert!(
            open_on >= open_off * 0.90,
            "open left wall near border darkened unexpectedly: off={open_off:.3} on={open_on:.3}"
        );
        assert!(
            alley_on <= alley_off * 0.65,
            "recessed alley under overhang not darkened enough: off={alley_off:.3} on={alley_on:.3}"
        );
    }

    #[test]
    fn p26_parameters_and_points_ready_layout() {
        assert_eq!(POINT_BYTES, (160 * 90 * 3 + 1) * 16);
        const { assert!(POINT_BYTES < CELL_BYTES) };
        let spec = Some(Specular { share: 1.0, sky: 0.0, occluded: false });
        assert_eq!(p26_parameters(Role::Reflect, None, Set::Estimate(0.8), spec), Some((0.8, 0.0)));
        assert_eq!(p26_parameters(Role::Reflect, None, Set::Constant(0.5), spec), Some((0.0, 0.5)));
        assert_eq!(p26_parameters(Role::Reflect, None, Set::Off, spec), None);
        assert_eq!(p26_parameters(Role::Reflect, Some(1.0), Set::Estimate(0.8), spec), None);
        assert_eq!(p26_parameters(Role::Miss, None, Set::Off, spec), Some((1.0, 0.0)));
        assert_eq!(p26_parameters(Role::Radiance, None, Set::Off, spec), Some((0.0, 0.0)));
    }

    #[test]
    fn warp_p26_clear_air_scrubs_nans_and_waits_for_points_ready() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_SAMPLE_DESC};
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let pass = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("p26 passes");
        let (w, h, d) = (8u32, 8u32, 2u32);
        let pitch = (w * 4).next_multiple_of(256);
        let slice_bytes = pitch * h;
        let total = u64::from(slice_bytes * d);
        let nan = (31 << 6) | 1;
        let inf = 31 << 6;
        let bright = warp::r11g11b10([20.0, 20.0, 20.0]);
        let dim = warp::r11g11b10([0.25, 0.25, 0.25]);
        let run = |rig: &mut warp::Rig, ready: f32| -> [u32; 4] {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: d as u16,
                MipLevels: 1,
                Format: DXGI_FORMAT_R11G11B10_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut tex: Option<ID3D12Resource> = None;
            let upload = rig.buffer(
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                total,
                false,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let readback = rig.buffer(
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                total,
                false,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let mut init = vec![dim; (w * h * d) as usize];
            init[0] = nan;
            init[1] = inf;
            init[2] = bright;
            init[3] = dim;
            let mut w_words = words(0.8, 0.0, 0.0, [160, 90]);
            w_words[10] = 1.5f32.to_bits();
            warp::put_float4s(&pass.cells, CELLS, &[[0.5, 0.5, 0.5, 1.0]]);
            let mut pts = vec![[0.0, 0.0, 0.0, 0.5f32]; (POINT_BYTES / 16) as usize];
            pts[160 * 90 * 3] = [ready, 0.0, 0.0, 0.0];
            warp::put_float4s(&pass.points, 0, &pts);
            // SAFETY: WARP test device, open command list, valid descriptor heap slot 0.
            unsafe {
                rig.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut tex,
                    )
                    .unwrap();
                let tex = tex.unwrap();
                let mut ptr = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut ptr)).unwrap();
                for z in 0..d {
                    for y in 0..h {
                        let dst = ptr.cast::<u8>().add((z * slice_bytes + y * pitch) as usize).cast::<u32>();
                        let src = &init[((z * h + y) * w) as usize..((z * h + y + 1) * w) as usize];
                        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
                    }
                }
                upload.Unmap(0, None);
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R11G11B10_FLOAT,
                        Width: w,
                        Height: h,
                        Depth: d,
                        RowPitch: pitch,
                    },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                rig.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                rig.transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                let (cpu, gpu) = rig.handles_pub(0);
                let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R11G11B10_FLOAT,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Texture3D: D3D12_TEX3D_UAV { MipSlice: 0, FirstWSlice: 0, WSize: d },
                    },
                };
                rig.device.CreateUnorderedAccessView(&tex, None, Some(&uav_desc), cpu);
                let views = Views {
                    image: gpu,
                    depth: gpu,
                    size: [w, h],
                    slices: d,
                    depth_size: [w, h],
                    title: Default::default(),
                };
                assert!(record(&rig.list, &pass, Role::Air, &w_words, &views, 0.0, false));
                rig.transition(&tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                let rb_dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                let rb_src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                rig.list.CopyTextureRegion(&rb_dst, 0, 0, 0, &rb_src, None);
                rig.submit();
                let mut out_ptr = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut out_ptr)).unwrap();
                let row = std::slice::from_raw_parts(out_ptr.cast::<u32>(), 4);
                let got = [row[0], row[1], row[2], row[3]];
                readback.Unmap(0, None);
                got
            }
        };
        let unready = run(&mut rig, 0.0);
        assert_eq!(unready[0], 0, "NaN scrubbed even before POINTS_READY");
        assert_eq!(unready[1], 0, "Inf scrubbed even before POINTS_READY");
        assert_eq!(unready[2], bright, "finite air preserved before POINTS_READY");
        assert_eq!(unready[3], dim, "dim air preserved before POINTS_READY");

        let ready = run(&mut rig, 1.0);
        assert_eq!(ready[0], 0, "NaN scrubbed when POINTS_READY");
        assert_eq!(ready[1], 0, "Inf scrubbed when POINTS_READY");
        let capped = warp::luma(warp::rgb(ready[2]));
        assert!(capped > 0.5 && capped < 1.0, "bright air clamped to ~0.75: {capped}");
        assert_eq!(ready[3], dim, "dim air untouched");
    }

    #[test]
    fn warp_p26_place_attenuates_sky_and_distant_cells() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let pass = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("p26 passes");
        let size = [64u32, 36];
        let mut depth = vec![0u32; (size[0] * size[1]) as usize];
        // Left half: near wall at 4 m; middle-right: distant street at 50 m; far-right: sky (d = 0 -> z = 1000 m).
        for y in 0..size[1] {
            for x in 0..size[0] {
                let d = if x < 20 {
                    (0.1f32 / 4.0).to_bits()
                } else if x < 44 {
                    (0.1f32 / 50.0).to_bits()
                } else {
                    0
                };
                depth[(y * size[0] + x) as usize] = d;
            }
        }
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &depth, false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let depth_srv = rig.srv(0, &seen, DXGI_FORMAT_R32_FLOAT);
        let w = words(0.8, 0.0, 0.0, size);
        // SAFETY: WARP test list with descriptor heap set and mapped cells/points buffers.
        unsafe {
            rig.list.SetComputeRootSignature(&pass.root);
            rig.list.SetComputeRoot32BitConstants(0, 12, w.as_ptr().cast(), 0);
            rig.list.SetComputeRootDescriptorTable(1, depth_srv);
            rig.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
            rig.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
            rig.list.SetPipelineState(&pass.place);
            rig.list.Dispatch(8, 9, 1);
        }
        rig.submit();
        let placed = warp::float4s(&pass.cells, CELLS + 1, CELLS as usize);
        let near_w = placed[10][3];
        let far_w = placed[30][3];
        let sky_w = placed[55][3];
        assert!((near_w - 16.0).abs() < 0.1, "near wall 4 m weight = 16: {near_w}");
        assert!((far_w - 144.0).abs() < 0.5, "distant 50 m capped at local=12 m -> 144: {far_w}");
        assert!((sky_w - 0.01).abs() < 1e-4, "sky attenuated to 0.01 (not 1e6): {sky_w}");
    }

    #[test]
    fn warp_p26_hold_and_raise_color_settings_and_zero_guard() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};
        let Some(mut rig) = warp::Rig::new() else {
            return;
        };
        let pass = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("p26 passes");
        let size = [16u32, 8];
        let n = (size[0] * size[1]) as usize;
        let packed = |r: u32, g: u32, b: u32, e: u32| r | (g << 9) | (b << 18) | (e << 27);
        let bright = packed(400, 400, 400, 17); // 400 * 2^(17-24) = 3.125
        let dim = packed(64, 64, 64, 15); // 64 * 2^(15-24) = 0.125

        // 1. P26 raise must NOT wipe light when cells[CELLS].a == 0.0.
        warp::put_float4s(&pass.cells, CELLS, &[[0.0; 4]]);
        warp::put_float4s(&pass.points, 0, &vec![[0.0; 4]; (POINT_BYTES / 16) as usize]);
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &vec![(0.1f32 / 5.0).to_bits(); n], false, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let light = rig.texture(DXGI_FORMAT_R32_UINT, size, &vec![bright; n], true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let mut settings_bytes = vec![0u8; 1024];
        // Role::Resolve packed_color at c2.w (byte 0x2c) = 1.
        settings_bytes[0x2c..0x30].copy_from_slice(&1u32.to_le_bytes());
        let (_cb_buf, cbv) = rig.cbv(2, &settings_bytes);
        let views = Views {
            image: rig.uav(0, &light, DXGI_FORMAT_R32_UINT),
            depth: rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT),
            size,
            slices: 1,
            depth_size: size,
            title: Default::default(),
        };
        assert!(record_color(&rig.list, &pass, Role::Resolve, &words(0.8, 0.0, 0.0, size), &views, 0.0, false, Some((cbv, true))));
        let after_zero_mean = rig.read(&light, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        assert_eq!(after_zero_mean[0], bright, "raise must leave light intact when cells[CELLS].a == 0");

        // 2. P26 Role::Reflect (hold) clamps bright reflections using PASS.cells/points and respects c42.x.
        warp::put_float4s(&pass.cells, CELLS, &[[0.5, 0.5, 0.5, 1.0]]);
        let mut pts = vec![[0.0, 0.0, 0.0, 0.5f32]; (POINT_BYTES / 16) as usize];
        pts[160 * 90 * 3] = [1.0, 0.0, 0.0, 0.0];
        warp::put_float4s(&pass.points, 0, &pts);
        let mut refl_init = vec![dim; n];
        refl_init[0] = bright;
        let refl_tex = rig.texture(DXGI_FORMAT_R32_UINT, size, &refl_init, true, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let mut refl_cb = vec![0u8; 1024];
        // Role::Reflect packed_color at c42.x (byte 0x2a0) = 1.
        refl_cb[0x2a0..0x2a4].copy_from_slice(&1u32.to_le_bytes());
        let (_rcb_buf, rcbv) = rig.cbv(3, &refl_cb);
        let refl_uav = rig.uav(4, &refl_tex, DXGI_FORMAT_R32_UINT);
        let refl_views = Views {
            image: refl_uav,
            depth: refl_uav,
            size,
            slices: 1,
            depth_size: size,
            title: Default::default(),
        };
        let mut rw = words(0.8, 0.0, 0.0, size);
        rw[9] = 1.0f32.to_bits(); // reflect cap = 1.0 * 0.5 = 0.5
        assert!(record_color(&rig.list, &pass, Role::Reflect, &rw, &refl_views, 0.0, false, Some((rcbv, true))));
        let out = rig.read(&refl_tex, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        assert_ne!(out[0], bright, "hold must clamp bright sky reflection");
        assert_eq!(out[1], dim, "hold must preserve dim reflection below cap");
    }
}
