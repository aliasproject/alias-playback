//! How every app's player is set up, and the colour settings for each way of drawing.
//!
//! The apps differ in only a few choices (where frames are drawn, hardware decoding, sound,
//! cover art), so those are fields, and everything else is the same for all of them.

/// Who made a graphics card, which decides how it decodes video and what a jail must let
/// through for that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Vendor {
    /// NVDEC, through CUDA.
    Nvidia,
    /// VA-API, through the render node.
    Amd,
    Intel,
    /// The M1's decoder is a V4L2 device; FFmpeg can't use it yet, so this decodes on the CPU.
    Apple,
    Other,
}

impl Vendor {
    /// From the PCI vendor number and the kernel driver's name in /sys.
    pub fn from_sys(pci_vendor: Option<u32>, driver: &str) -> Self {
        match (pci_vendor, driver) {
            // nouveau has no NVDEC, and its jail mustn't get /proc. An NVIDIA card whose driver
            // can't be read is taken to run NVIDIA's own.
            (Some(0x10de), "nouveau") => Self::Other,
            (Some(0x10de), _) | (_, "nvidia") => Self::Nvidia,
            (Some(0x1002), _) | (_, "amdgpu" | "radeon") => Self::Amd,
            (Some(0x8086), _) | (_, "i915" | "xe") => Self::Intel,
            (_, "asahi") => Self::Apple,
            _ => Self::Other,
        }
    }
}

/// Where frames are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderPath {
    /// libmpv's software renderer, into memory the app gives it: Gannet's jailed preview.
    Cpu,
    /// libmpv's OpenGL renderer, into the app's framebuffer: Nitrate.
    Gpu,
}

/// Whether to decode on the graphics card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hwdec {
    Off,
    /// NVDEC, VA-API or V4L2 where the card and the file allow, and the CPU where they don't.
    Auto,
    /// Only the method for this card's maker, and the CPU where it can't: what a jailed
    /// player uses, since its jail only has that maker's devices.
    For(Vendor),
}

/// Where sound goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Audio {
    /// Sound is decoded and thrown away, so timing is the same, and no sound server is opened.
    Off,
    PipeWire,
    /// PipeWire's PulseAudio socket, or PulseAudio itself. A jail can hand a player this one
    /// socket and nothing else.
    Pulse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub render: RenderPath,
    pub hwdec: Hwdec,
    pub audio: Audio,
    /// Show a music file's embedded cover art as its picture. Pictures in files beside it are
    /// never looked for: a jailed player can't see them, and the rest shouldn't differ.
    pub cover_art: bool,
    /// Start paused. Gannet's preview starts paused until it knows the file has a picture, so
    /// a sound-only file doesn't play for a moment first.
    pub start_paused: bool,
}

impl Options {
    /// A software-rendered player with no hardware decoding: Gannet's preview.
    pub const fn cpu() -> Self {
        Self { render: RenderPath::Cpu, hwdec: Hwdec::Off, audio: Audio::Off, cover_art: false, start_paused: true }
    }

    /// Every option, name and value, in the order they're set.
    ///
    /// On an M1, which decodes on the CPU, a seek decodes every frame on the way to its target
    /// instead of skipping the ones nothing refers to (libmpv's default): 4K HEVC seeks take
    /// about 340 ms instead of 470 (ALI-3058). The same change made the desktop's seeks slower,
    /// twice as slow with NVDEC and slower on the CPU too, so nothing else is given the option.
    /// Either way the seek lands on the exact frame.
    ///
    /// An M1 also scales the picture more cheaply ([`M1_SCALING`]), and more cheaply still on
    /// battery ([`on_battery`]).
    pub fn pairs(&self) -> Vec<(&'static str, &'static str)> {
        let mut pairs = BASE.to_vec();
        pairs.push(("hwdec", hwdec_value(self.render, self.hwdec)));
        pairs.push(("ao", audio_value(self.audio)));
        pairs.push(("audio-display", if self.cover_art { "embedded-first" } else { "no" }));
        pairs.push(("pause", if self.start_paused { "yes" } else { "no" }));
        if self.hwdec == Hwdec::For(Vendor::Apple) {
            pairs.push(("hr-seek-framedrop", "no"));
            pairs.extend_from_slice(M1_SCALING);
        }
        pairs
    }
}

/// How an M1 scales the picture, on mains and on battery (ALI-3030). libmpv's defaults take
/// several passes over every frame, which an M1 pays for in power. These draw colour detail
/// (chroma) and pictures shrunk to the screen in one pass each, which saves about 2.3 W on 4K
/// HEVC with no visible change fullscreen: chroma is half the picture's size and soft already,
/// and 4K shrinks only about 10% to fit the M1's screen. In a small window, where 4K shrinks
/// several times over, fine detail can shimmer a little more than with libmpv's defaults. The
/// colour tests pass with them.
pub const M1_SCALING: &[(&str, &str)] = &[("cscale", "bilinear"), ("dscale", "bilinear"), ("correct-downscaling", "no"), ("linear-downscaling", "no")];

/// What to change when the machine starts or stops running on battery, while playing. Only the
/// GPU helper takes the `battery` and `mains` words: the CPU renderer doesn't use these options. On
/// battery an M1 enlarges pictures in one pass too, as Qt does, which saves about 0.7 W more
/// on 1080p and 4K HEVC 8-bit. A 1080p video stretched to an M1's screen is a little softer
/// that way, so on mains it goes back to libmpv's own upscaling. Nothing else is changed:
/// these were measured on an M1 only.
pub fn on_battery(hwdec: Hwdec, battery: bool) -> &'static [(&'static str, &'static str)] {
    match (hwdec, battery) {
        (Hwdec::For(Vendor::Apple), true) => &[("scale", "bilinear"), ("sigmoid-upscaling", "no")],
        // libmpv's defaults.
        (Hwdec::For(Vendor::Apple), false) => &[("scale", "lanczos"), ("sigmoid-upscaling", "yes")],
        _ => &[],
    }
}

/// The value of `hwdec` for a path: the methods to try, in order, before the CPU. The
/// software renderer can only draw frames that are in memory, so it gets the copy-back ones.
///
/// Named rather than libmpv's `auto-safe`, which also tries VDPAU. On NVIDIA, VDPAU accepts
/// H.264 4:4:4, which the card can't decode, then fails every frame without falling back to
/// the CPU, so the video never starts (the GPU colour bench found it). NVDEC turns it down
/// properly. Vulkan decoding is left out as libmpv's `auto-safe` leaves it out.
fn hwdec_value(render: RenderPath, hwdec: Hwdec) -> &'static str {
    match (hwdec, render) {
        (Hwdec::Off, _) => "no",
        (Hwdec::Auto, RenderPath::Cpu) => "nvdec-copy,vaapi-copy,v4l2m2m-copy",
        (Hwdec::Auto, RenderPath::Gpu) => "nvdec,vaapi,nvdec-copy,vaapi-copy,v4l2m2m-copy",
        (Hwdec::For(Vendor::Nvidia), RenderPath::Cpu) => "nvdec-copy",
        (Hwdec::For(Vendor::Nvidia), RenderPath::Gpu) => "nvdec,nvdec-copy",
        (Hwdec::For(Vendor::Amd | Vendor::Intel), RenderPath::Cpu) => "vaapi-copy",
        (Hwdec::For(Vendor::Amd | Vendor::Intel), RenderPath::Gpu) => "vaapi,vaapi-copy",
        (Hwdec::For(Vendor::Apple | Vendor::Other), _) => "v4l2m2m-copy",
    }
}

fn audio_value(audio: Audio) -> &'static str {
    match audio {
        Audio::Off => "null",
        Audio::PipeWire => "pipewire",
        Audio::Pulse => "pulse",
    }
}

/// The same for every app.
const BASE: &[(&str, &str)] = &[
    // Nothing of the user's mpv setup, or left over from last time.
    ("config", "no"),
    ("load-scripts", "no"),
    ("load-auto-profiles", "no"),
    ("resume-playback", "no"),
    ("save-position-on-quit", "no"),
    // Only the one file: no looking for files beside it, or for streams online.
    ("sub-auto", "no"),
    ("sid", "no"),
    ("audio-file-auto", "no"),
    ("cover-art-auto", "no"),
    // A Matroska file can name other files to play its chapters from, and a playlist or EDL
    // file can name anything. Neither is followed.
    ("ordered-chapters", "no"),
    ("access-references", "no"),
    ("ytdl", "no"),
    // The app has the controls, so no terminal, key bindings or on-screen display.
    ("terminal", "no"),
    ("input-default-bindings", "no"),
    ("input-builtin-bindings", "no"),
    ("osc", "no"),
    ("osd-level", "0"),
    ("vo", "libmpv"),
    // A video ends on its last frame, paused, instead of closing, in every app. The player
    // stays alive with nothing loaded too, so the app's controls keep working.
    ("idle", "yes"),
    ("keep-open", "yes"),
    ("keep-open-pause", "yes"),
    ("volume-max", "100"),
];

/// mpv's built-in scripts, for a window and an on-screen display these players don't have.
/// Each is an interpreter they have no use for, and Lua's compiler asks for executable
/// memory, which a jail's filter rightly refuses. Not every version has all of them, so an
/// unknown one is skipped.
pub const BUILT_IN_SCRIPTS: &[&str] = &["load-stats-overlay", "load-console", "load-osd-console", "load-commands", "load-select", "load-positioning", "load-context-menu"];

/// The colour settings, for every app at once. The colour tests (`tests/colour.rs`) prove
/// each path draws a clip's patches within two steps of the colours they were made from.
///
/// These are set after the rest, and a libmpv that doesn't know one only loses that fix.
pub fn colour(render: RenderPath) -> &'static [(&'static str, &'static str)] {
    match render {
        // The software renderer's converter, zimg, lifts the darks of a video tagged with the
        // sRGB transfer (ALI-2418: Tarnished's #121C24 drew as #1D282F), and of full-range
        // video with no transfer tag, which it takes for sRGB. Labelling every picture BT.1886
        // before it's converted fixes both, and the other SDR tags come out the same either
        // way, which the colour tests check. Turning zimg off would fix it
        // too, but swscale works on one thread: about ten times as long a frame on x86_64
        // and two to three times on an M1, too slow for 4K.
        RenderPath::Cpu => &[("vf", "format=gamma=bt.1886")],
        // The GPU renderer draws every SDR tag correctly as it is.
        RenderPath::Gpu => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(options: &Options, name: &str) -> Option<&'static str> {
        options.pairs().into_iter().rev().find(|(n, _)| *n == name).map(|(_, v)| v)
    }

    #[test]
    fn only_the_m1_decodes_every_frame_on_a_seek() {
        for render in [RenderPath::Cpu, RenderPath::Gpu] {
            let m1 = Options { render, hwdec: Hwdec::For(Vendor::Apple), ..Options::cpu() };
            assert_eq!(value(&m1, "hr-seek-framedrop"), Some("no"));
            for hwdec in [Hwdec::Off, Hwdec::Auto, Hwdec::For(Vendor::Nvidia), Hwdec::For(Vendor::Amd), Hwdec::For(Vendor::Intel), Hwdec::For(Vendor::Other)] {
                let other = Options { render, hwdec, ..Options::cpu() };
                assert_eq!(value(&other, "hr-seek-framedrop"), None, "{hwdec:?}");
            }
        }
    }

    #[test]
    fn only_the_m1_scales_cheaply() {
        for render in [RenderPath::Cpu, RenderPath::Gpu] {
            let m1 = Options { render, hwdec: Hwdec::For(Vendor::Apple), ..Options::cpu() };
            for (name, wanted) in M1_SCALING {
                assert_eq!(value(&m1, name), Some(*wanted), "{name}");
            }
            for hwdec in [Hwdec::Off, Hwdec::Auto, Hwdec::For(Vendor::Nvidia), Hwdec::For(Vendor::Amd), Hwdec::For(Vendor::Intel), Hwdec::For(Vendor::Other)] {
                let other = Options { render, hwdec, ..Options::cpu() };
                for name in ["cscale", "dscale", "correct-downscaling", "linear-downscaling", "scale", "sigmoid-upscaling"] {
                    assert_eq!(value(&other, name), None, "{hwdec:?} {name}");
                }
                assert!(on_battery(hwdec, true).is_empty() && on_battery(hwdec, false).is_empty(), "{hwdec:?}");
            }
        }
    }

    #[test]
    fn battery_and_mains_change_the_same_options() {
        let apple = Hwdec::For(Vendor::Apple);
        let names = |b| on_battery(apple, b).iter().map(|(n, _)| *n).collect::<Vec<_>>();
        assert_eq!(names(true), names(false));
        assert!(!on_battery(apple, true).is_empty());
        assert_ne!(on_battery(apple, true), on_battery(apple, false));
        // None of them is also fixed at start, which would be undone on mains.
        for (name, _) in on_battery(apple, true) {
            assert!(M1_SCALING.iter().all(|(n, _)| n != name), "{name}");
        }
    }

    #[test]
    fn every_app_stops_on_the_last_frame() {
        for render in [RenderPath::Cpu, RenderPath::Gpu] {
            let options = Options { render, ..Options::cpu() };
            assert_eq!(value(&options, "keep-open"), Some("yes"));
            assert_eq!(value(&options, "keep-open-pause"), Some("yes"));
            assert_eq!(value(&options, "idle"), Some("yes"));
        }
    }

    #[test]
    fn nothing_of_the_users_mpv_is_read() {
        let options = Options::cpu();
        for (name, expected) in
            [("config", "no"), ("load-scripts", "no"), ("ytdl", "no"), ("sub-auto", "no"), ("cover-art-auto", "no"), ("audio-file-auto", "no"), ("ordered-chapters", "no"), ("access-references", "no")]
        {
            assert_eq!(value(&options, name), Some(expected), "{name}");
        }
    }

    #[test]
    fn the_software_renderer_only_gets_frames_in_memory() {
        let cpu = Options { hwdec: Hwdec::Auto, ..Options::cpu() };
        assert!(value(&cpu, "hwdec").unwrap().split(',').all(|method| method.ends_with("-copy")));
        let gpu = Options { render: RenderPath::Gpu, ..cpu };
        assert!(value(&gpu, "hwdec").unwrap().starts_with("nvdec,vaapi,"));
        for vendor in [Vendor::Nvidia, Vendor::Amd, Vendor::Intel, Vendor::Apple, Vendor::Other] {
            let one = Options { hwdec: Hwdec::For(vendor), ..Options::cpu() };
            let methods = value(&one, "hwdec").unwrap();
            let expected = match vendor {
                Vendor::Nvidia => "nvdec",
                Vendor::Amd | Vendor::Intel => "vaapi",
                Vendor::Apple | Vendor::Other => "v4l2m2m",
            };
            assert!(methods.split(',').all(|m| m.starts_with(expected)), "{vendor:?}: {methods}");
            assert!(methods.split(',').all(|m| m.ends_with("-copy")), "the CPU path copies back");
        }
        assert_eq!(Vendor::from_sys(Some(0x10de), "nvidia"), Vendor::Nvidia);
        assert_eq!(Vendor::from_sys(Some(0x10de), "nouveau"), Vendor::Other, "no NVDEC, no /proc");
        assert_eq!(Vendor::from_sys(Some(0x10de), ""), Vendor::Nvidia, "driver not readable");
        assert_eq!(Vendor::from_sys(Some(0x1002), "amdgpu"), Vendor::Amd);
        assert_eq!(Vendor::from_sys(Some(0x8086), "i915"), Vendor::Intel);
        assert_eq!(Vendor::from_sys(None, "asahi"), Vendor::Apple);
        assert_eq!(Vendor::from_sys(None, "virtio_gpu"), Vendor::Other);
        for options in [cpu, gpu] {
            assert!(!value(&options, "hwdec").unwrap().contains("vdpau"), "VDPAU stalls on what it can't decode");
        }
        assert_eq!(value(&Options::cpu(), "hwdec"), Some("no"));
    }

    #[test]
    fn no_sound_opens_no_sound_server() {
        let options = Options::cpu();
        assert_eq!(value(&options, "ao"), Some("null"));
        let pipewire = Options { audio: Audio::PipeWire, ..options };
        assert_eq!(value(&pipewire, "ao"), Some("pipewire"));
    }

    #[test]
    fn cover_art_only_when_asked_and_only_from_the_file() {
        assert_eq!(value(&Options::cpu(), "audio-display"), Some("no"));
        let music = Options { cover_art: true, ..Options::cpu() };
        assert_eq!(value(&music, "audio-display"), Some("embedded-first"));
        assert_eq!(value(&music, "cover-art-auto"), Some("no"));
    }

    #[test]
    fn the_srgb_fix_is_only_on_the_software_path() {
        assert_eq!(colour(RenderPath::Cpu), &[("vf", "format=gamma=bt.1886")]);
        assert!(colour(RenderPath::Gpu).is_empty());
    }
}
