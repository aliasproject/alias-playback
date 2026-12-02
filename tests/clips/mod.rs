//! The colour test clips (ALI-2420), shared by the CPU tests (`tests/colour.rs`) and the GPU
//! bench (`examples/colour-gpu.rs`): the cases, the clips made from them, and the check.
//!
//! The expected colours come from the source RGB, not from another player. Each clip's Y'CbCr
//! is worked out here, from the source RGB with the case's matrix, range and bit depth, and
//! handed to FFmpeg as raw frames to encode losslessly with the case's tags. FFmpeg converts
//! nothing. Each clip is then checked before it's played: its tags, read back with ffprobe,
//! must be the case's, and FFmpeg must decode it back to the Y'CbCr made here. So a failure is
//! the player's, never the clip's.
//!
//! Primaries are BT.709 throughout, so a case tests the matrix alone and the right answer
//! needs no gamut conversion. SDR transfer tags change nothing: a player shows the coded
//! values as they are, which is what mpv's window does for each of them.
//!
//! Needs `ffmpeg` and `ffprobe` with libx264, libx265, libvpx and libaom.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use alias_playback::{Event, Hwdec, Options, Player, SwFormat, SwRender};

/// Steps per channel, 8-bit, for SDR (ALI-2420).
pub const TOLERANCE: i32 = 2;
/// Each patch is a square this size, and only its middle, `INSET` in from each edge, is
/// checked, well clear of chroma shared with its neighbours.
pub const PATCH: usize = 64;
pub const INSET: usize = 16;
pub const COLUMNS: usize = 4;
pub const ROWS: usize = 4;
pub const WIDTH: usize = PATCH * COLUMNS;
pub const HEIGHT: usize = PATCH * ROWS;
pub const FRAMES: usize = 2;

/// The source colours: black, white and greys, the primaries and secondaries, skin tones, and
/// aliasOS theme colours.
pub const PATCHES: [(&str, [u8; 3]); COLUMNS * ROWS] = [
    ("black", [0x00, 0x00, 0x00]),
    ("near black", [0x10, 0x10, 0x10]),
    ("Tarnished background", [0x12, 0x1c, 0x24]),
    ("dark grey", [0x40, 0x40, 0x40]),
    ("middle grey", [0x80, 0x80, 0x80]),
    ("light grey", [0xc0, 0xc0, 0xc0]),
    ("white", [0xff, 0xff, 0xff]),
    ("red", [0xff, 0x00, 0x00]),
    ("green", [0x00, 0xff, 0x00]),
    ("blue", [0x00, 0x00, 0xff]),
    ("cyan", [0x00, 0xff, 0xff]),
    ("magenta", [0xff, 0x00, 0xff]),
    ("yellow", [0xff, 0xff, 0x00]),
    ("light skin", [0xf1, 0xc2, 0x7d]),
    ("medium skin", [0xc6, 0x86, 0x42]),
    ("dark skin", [0x8d, 0x55, 0x24]),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codec {
    H264,
    Hevc,
    Vp9,
    Av1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Range {
    Limited,
    Full,
    /// Full range said by FFmpeg's old `yuvj` pixel formats, as MJPEG and some phones' H.264
    /// still are.
    Yuvj,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Transfer {
    Bt709,
    Srgb,
    Unspecified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Case {
    pub codec: Codec,
    pub range: Range,
    pub matrix: Matrix,
    pub transfer: Transfer,
    pub depth: u32,
    /// 4:4:4 rather than 4:2:0.
    pub full_chroma: bool,
}

impl Case {
    pub fn name(&self) -> String {
        let codec = match self.codec {
            Codec::H264 => "h264",
            Codec::Hevc => "hevc",
            Codec::Vp9 => "vp9",
            Codec::Av1 => "av1",
        };
        let range = match self.range {
            Range::Limited => "limited",
            Range::Full => "full",
            Range::Yuvj => "yuvj",
        };
        let matrix = match self.matrix {
            Matrix::Bt601 => "601",
            Matrix::Bt709 => "709",
            Matrix::Bt2020 => "2020",
        };
        let transfer = match self.transfer {
            Transfer::Bt709 => "trc709",
            Transfer::Srgb => "srgb",
            Transfer::Unspecified => "notrc",
        };
        let chroma = if self.full_chroma { "444" } else { "420" };
        format!("{codec}-{range}-{matrix}-{transfer}-{}bit-{chroma}", self.depth)
    }

    pub fn pix_fmt(&self) -> String {
        let chroma = if self.full_chroma { "444" } else { "420" };
        match (self.range, self.depth) {
            (Range::Yuvj, _) => format!("yuvj{chroma}p"),
            (_, 8) => format!("yuv{chroma}p"),
            (_, depth) => format!("yuv{chroma}p{depth}le"),
        }
    }

    pub fn full_range(&self) -> bool {
        self.range != Range::Limited
    }

    /// FFmpeg's names for the tags, which ffprobe reports back. An unspecified transfer is
    /// left out when encoding.
    pub fn tags(&self) -> (&'static str, &'static str, Option<&'static str>) {
        let range = if self.full_range() { "pc" } else { "tv" };
        let matrix = match self.matrix {
            Matrix::Bt601 => "smpte170m",
            Matrix::Bt709 => "bt709",
            Matrix::Bt2020 => "bt2020nc",
        };
        let transfer = match self.transfer {
            Transfer::Bt709 => Some("bt709"),
            Transfer::Srgb => Some("iec61966-2-1"),
            Transfer::Unspecified => None,
        };
        (range, matrix, transfer)
    }

    /// Lossless settings, and the container each codec usually comes in.
    pub fn encoder(&self) -> (&'static [&'static str], &'static str) {
        match self.codec {
            Codec::H264 => (&["-c:v", "libx264", "-qp", "0", "-preset", "ultrafast"], "mp4"),
            Codec::Hevc => (&["-c:v", "libx265", "-x265-params", "lossless=1:log-level=error", "-tag:v", "hvc1"], "mp4"),
            Codec::Vp9 => (&["-c:v", "libvpx-vp9", "-lossless", "1", "-deadline", "realtime", "-cpu-used", "8"], "webm"),
            Codec::Av1 => (&["-c:v", "libaom-av1", "-aom-params", "lossless=1", "-cpu-used", "8", "-row-mt", "1"], "mkv"),
        }
    }
}

/// Every case. Not every combination of six axes (there would be hundreds), but every value
/// of each, and the combinations that have gone wrong or could:
///
/// - the tags (range, matrix and transfer, all 27 together) on H.264, 8-bit 4:2:0;
/// - every codec at 8 and 10 bits, 4:2:0 and 4:4:4;
/// - every codec with full range and with the sRGB transfer, which each codec signals its
///   own way.
pub fn cases() -> Vec<Case> {
    let base = Case { codec: Codec::H264, range: Range::Limited, matrix: Matrix::Bt709, transfer: Transfer::Bt709, depth: 8, full_chroma: false };
    let mut cases = Vec::new();
    for range in [Range::Limited, Range::Full, Range::Yuvj] {
        for matrix in [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020] {
            for transfer in [Transfer::Bt709, Transfer::Srgb, Transfer::Unspecified] {
                cases.push(Case { range, matrix, transfer, ..base });
            }
        }
    }
    for codec in [Codec::H264, Codec::Hevc, Codec::Vp9, Codec::Av1] {
        for depth in [8, 10] {
            for full_chroma in [false, true] {
                cases.push(Case { codec, depth, full_chroma, ..base });
            }
        }
        cases.push(Case { codec, range: Range::Full, ..base });
        cases.push(Case { codec, transfer: Transfer::Srgb, ..base });
        cases.push(Case { codec, range: Range::Full, transfer: Transfer::Srgb, ..base });
    }
    let mut seen = std::collections::HashSet::new();
    cases.retain(|case| seen.insert(*case));
    cases
}

/// One source colour as the case codes it: Y', Cb, Cr at the case's depth (ITU-T H.273).
pub fn ycbcr(rgb: [u8; 3], case: &Case) -> [u16; 3] {
    let (kr, kb) = match case.matrix {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020 => (0.2627, 0.0593),
    };
    let [r, g, b] = rgb.map(|v| f64::from(v) / 255.0);
    let y = kr * r + (1.0 - kr - kb) * g + kb * b;
    let pb = (b - y) / (2.0 * (1.0 - kb));
    let pr = (r - y) / (2.0 * (1.0 - kr));
    let n = case.depth;
    let max = f64::from((1u32 << n) - 1);
    let (y, pb, pr) = if case.full_range() {
        let mid = f64::from(1u32 << (n - 1));
        (max * y, max * pb + mid, max * pr + mid)
    } else {
        let scale = f64::from(1u32 << (n - 8));
        ((219.0 * y + 16.0) * scale, (224.0 * pb + 128.0) * scale, (224.0 * pr + 128.0) * scale)
    };
    [y, pb, pr].map(|v| v.round().clamp(0.0, max) as u16)
}

/// One frame's planes, as raw bytes in the case's pixel format.
pub fn frame(case: &Case) -> Vec<u8> {
    let (cw, ch) = if case.full_chroma { (WIDTH, HEIGHT) } else { (WIDTH / 2, HEIGHT / 2) };
    let patch_at = |x: usize, y: usize, w: usize, h: usize| (y * ROWS / h) * COLUMNS + x * COLUMNS / w;
    let mut out = Vec::new();
    let mut put = |v: u16| {
        if case.depth == 8 {
            out.push(v as u8);
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    };
    for plane in 0..3 {
        let (w, h) = if plane == 0 { (WIDTH, HEIGHT) } else { (cw, ch) };
        for y in 0..h {
            for x in 0..w {
                put(ycbcr(PATCHES[patch_at(x, y, w, h)].1, case)[plane]);
            }
        }
    }
    out
}

pub fn run(command: &mut Command) -> Result<Vec<u8>, String> {
    let output = command.stderr(Stdio::piped()).output().map_err(|e| format!("{command:?}: {e}"))?;
    if !output.status.success() {
        return Err(format!("{command:?}: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    Ok(output.stdout)
}

/// Encodes the case's clip, and checks it's what it should be before anything plays it.
pub fn make_clip(case: &Case, dir: &Path) -> Result<PathBuf, String> {
    let (encoder, container) = case.encoder();
    let clip = dir.join(format!("{}.{container}", case.name()));
    let raw = dir.join(format!("{}.yuv", case.name()));
    std::fs::write(&raw, frame(case).repeat(FRAMES)).map_err(|e| e.to_string())?;
    let (range, matrix, transfer) = case.tags();
    let pix_fmt = case.pix_fmt();
    let size = format!("{WIDTH}x{HEIGHT}");
    let mut tags = vec!["-color_range", range, "-colorspace", matrix, "-color_primaries", "bt709"];
    if let Some(transfer) = transfer {
        tags.extend(["-color_trc", transfer]);
    }
    let mut ffmpeg = Command::new("ffmpeg");
    ffmpeg.args(["-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", &pix_fmt, "-s", &size, "-r", "10"]).args(&tags).arg("-i").arg(&raw);
    ffmpeg.args(encoder).args(["-pix_fmt", &pix_fmt]).args(&tags).arg(&clip);
    run(&mut ffmpeg)?;
    let _ = std::fs::remove_file(&raw);

    let probed = run(Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries", "-of", "default=nw=1"])
        .arg(&clip))?;
    let probed = String::from_utf8_lossy(&probed);
    let expected = [format!("color_range={range}"), format!("color_space={matrix}"), "color_primaries=bt709".to_owned(), format!("color_transfer={}", transfer.unwrap_or("unknown"))];
    for line in &expected {
        if !probed.lines().any(|l| l == line) {
            return Err(format!("the clip's tags aren't the case's: wanted {line}, ffprobe says {}", probed.trim().replace('\n', ", ")));
        }
    }
    // FFmpeg's H.264 and HEVC decoders still say `yuvj` for any full-range 8-bit picture,
    // however it was made: the same bits either way.
    let decoded_format = probed.lines().find_map(|l| l.strip_prefix("pix_fmt=")).unwrap_or_default().to_owned();
    if (decoded_format != pix_fmt && decoded_format != pix_fmt.replacen("yuv", "yuvj", 1)) || (decoded_format.starts_with("yuvj") && !case.full_range()) {
        return Err(format!("the clip decodes as {decoded_format}, not {pix_fmt}"));
    }

    // Decoded by FFmpeg as it's stored, with no conversion, it must be the Y'CbCr made here.
    let decoded = run(Command::new("ffmpeg").args(["-nostdin", "-v", "error", "-i"]).arg(&clip).args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", &decoded_format, "-"]))?;
    if decoded != frame(case) {
        return Err("the clip doesn't decode to the Y'CbCr it was made from".into());
    }
    Ok(clip)
}

/// The patches that missed: each with the colour expected, and the furthest pixel from it.
pub fn misses(pixels: &[u32], size: (usize, usize)) -> Vec<String> {
    let mut found = Vec::new();
    for (i, (name, rgb)) in PATCHES.iter().enumerate() {
        let (scale_x, scale_y) = (size.0 as f64 / WIDTH as f64, size.1 as f64 / HEIGHT as f64);
        let (px, py) = ((i % COLUMNS) * PATCH, (i / COLUMNS) * PATCH);
        let x_range = ((px + INSET) as f64 * scale_x).ceil() as usize..((px + PATCH - INSET) as f64 * scale_x).floor() as usize;
        let y_range = ((py + INSET) as f64 * scale_y).ceil() as usize..((py + PATCH - INSET) as f64 * scale_y).floor() as usize;
        let mut worst = (0, [0u8; 3]);
        for y in y_range {
            for x in x_range.clone() {
                let p = pixels[y * size.0 + x];
                let got = [(p >> 16) as u8, (p >> 8) as u8, p as u8];
                let off = (0..3).map(|c| (i32::from(got[c]) - i32::from(rgb[c])).abs()).max().unwrap_or(0);
                if off > worst.0 {
                    worst = (off, got);
                }
            }
        }
        if worst.0 > TOLERANCE {
            let hex = |c: [u8; 3]| format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2]);
            found.push(format!("{name} {} drew {} ({} steps)", hex(*rgb), hex(worst.1), worst.0));
        }
    }
    found
}

/// The Y'CbCr maths against values from the standards, so the expected colours rest on it.
pub fn check_the_maths() {
    let case = |range, matrix, depth| Case { codec: Codec::H264, range, matrix, transfer: Transfer::Bt709, depth, full_chroma: false };
    let limited = case(Range::Limited, Matrix::Bt709, 8);
    assert_eq!(ycbcr([0, 0, 0], &limited), [16, 128, 128]);
    assert_eq!(ycbcr([255, 255, 255], &limited), [235, 128, 128]);
    assert_eq!(ycbcr([255, 0, 0], &limited), [63, 102, 240], "BT.709 red");
    assert_eq!(ycbcr([255, 0, 0], &case(Range::Limited, Matrix::Bt601, 8)), [81, 90, 240], "BT.601 red");
    assert_eq!(ycbcr([255, 255, 255], &case(Range::Limited, Matrix::Bt709, 10)), [940, 512, 512]);
    assert_eq!(ycbcr([0, 0, 0], &case(Range::Limited, Matrix::Bt2020, 10)), [64, 512, 512]);
    assert_eq!(ycbcr([255, 255, 255], &case(Range::Full, Matrix::Bt709, 8)), [255, 128, 128]);
    assert_eq!(ycbcr([255, 255, 255], &case(Range::Full, Matrix::Bt709, 10)), [1023, 512, 512]);
}

/// The first frame of `clip`, as the apps' software renderer draws it at `size`, as
/// `0x00RRGGBB` words, and the decoder libmpv used. `colour_fix: false` draws it without the
/// crate's colour settings, to show what they change.
pub fn play_cpu(clip: &Path, size: (usize, usize), hwdec: Hwdec, colour_fix: bool) -> Result<(Vec<u32>, String), String> {
    let player = Player::new(&Options { hwdec, ..Options::cpu() }).map_err(|e| e.to_string())?;
    if !colour_fix {
        player.command(&[b"set", b"vf", b""]).map_err(|e| e.to_string())?;
    }
    let mut render = SwRender::new(&player).map_err(|e| e.to_string())?;
    player.load(clip).map_err(|e| e.to_string())?;
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut restarted = false;
    while Instant::now() < deadline {
        match player.wait_event(Duration::from_millis(5)) {
            Some(Event::Failed) => return Err("libmpv couldn't play it".into()),
            Some(Event::Loaded { video: false }) => return Err("libmpv found no picture".into()),
            Some(Event::Restarted) => restarted = true,
            _ => {}
        }
        if restarted && render.new_frame() {
            let mut pixels = vec![0u32; size.0 * size.1];
            // SAFETY: any bytes are valid u32s, and the slice covers exactly these words.
            let bytes = unsafe { std::slice::from_raw_parts_mut(pixels.as_mut_ptr() as *mut u8, pixels.len() * 4) };
            render.render(size.0 as u32, size.1 as u32, size.0 * 4, SwFormat::Bgr0, bytes).map_err(|e| e.to_string())?;
            return Ok((pixels, decoder(&player)));
        }
    }
    Err("no frame within 20 seconds".into())
}

/// The hardware decoder libmpv is using, or "software".
pub fn decoder(player: &Player) -> String {
    player.get(c"hwdec-current").filter(|d| !d.is_empty() && d != "no").unwrap_or_else(|| "software".into())
}
