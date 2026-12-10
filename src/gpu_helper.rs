//! A player in another process that draws on the graphics card and hands its frames over as
//! dmabufs: the GPU counterpart of `helper`, for an app that shows video with `linux-dmabuf`.
//!
//! The app gives the player the file (descriptor 3), one end of a `SOCK_SEQPACKET` socket
//! (4) and the render node of the card its compositor uses (5). The player decodes, on the
//! card where it can, draws each frame with libmpv's OpenGL renderer into one of a few GBM
//! buffers, and says which buffer holds the new frame. A buffer's dmabuf goes to the app once,
//! with the message that first describes it; after that only its number does. The app
//! attaches the buffers to a surface and says when the compositor has let one go. Frames never
//! leave the card, and the player never sees the app's Wayland connection.
//!
//! Every message is one packet of text, so none can be split or run together. Descriptors
//! ride on the `buffer` message only, and the app checks each message before believing it.

use std::ffi::c_int;
use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::gpu::{GL_RGBA8, Gpu, Target};
use crate::helper::{EXIT_BAD_START, EXIT_CANT_PLAY, EXIT_NO_MPV, PlayState};
use crate::options::{Options, RenderPath};
use crate::player::{Event, Player, Request};
use crate::render::{GlRender, Native};

pub const FD_FILE: c_int = 3;
pub const FD_SOCKET: c_int = 4;
pub const FD_NODE: c_int = 5;
/// Buffers in turn: one on screen, one waiting for the compositor, one being drawn.
pub const SLOTS: usize = 3;
/// The largest frame drawn. A bigger window scales it up.
pub const MAX_W: u32 = 7680;
pub const MAX_H: u32 = 4320;
const MAX_MESSAGE: usize = 256;
/// The most a driver pads a buffer's row by: tiled layouts round rows up to their tile's
/// width, a few KiB at most.
const MAX_ROW_PADDING: u64 = 64 * 1024;
const REPORT_EVERY: Duration = Duration::from_millis(100);

/// What the player says.
#[derive(Clone, Debug, PartialEq)]
pub enum Said {
    Hello,
    /// A buffer's layout. Its dmabuf came with this message.
    Buffer {
        slot: usize,
        width: u32,
        height: u32,
        fourcc: u32,
        modifier: u64,
        stride: u32,
        offset: u32,
    },
    /// The newest frame is in this buffer, finished drawing.
    Frame {
        slot: usize,
    },
    State(PlayState),
    /// Frames libmpv dropped or showed late, so far.
    Dropped {
        decoder: u64,
        late: u64,
    },
    /// How it's decoding, once the first frame is drawn: a libmpv hardware decoder's name,
    /// such as `nvdec` or `vaapi`, or `software`.
    Decoder(String),
    NoVideo,
    CantPlay,
    /// A tag from the file, once it's loaded: its title, artist or album, cleaned by
    /// [`clean_meta`]. Only tags the file has are said.
    Meta(MetaField, String),
}

/// The tags a player says, for an app's music view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetaField {
    Title,
    Artist,
    Album,
}

impl MetaField {
    pub const ALL: [MetaField; 3] = [MetaField::Title, MetaField::Artist, MetaField::Album];

    /// The word in a `meta` message.
    pub fn word(self) -> &'static str {
        match self {
            MetaField::Title => "title",
            MetaField::Artist => "artist",
            MetaField::Album => "album",
        }
    }

    fn from_word(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.word() == word)
    }

    /// The id its `Player::ask` goes by.
    fn ask_id(self) -> u32 {
        match self {
            MetaField::Title => 1,
            MetaField::Artist => 2,
            MetaField::Album => 3,
        }
    }

    fn from_ask_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.ask_id() == id)
    }

    /// libmpv's property for the tag. Tag names are matched without regard to case, so
    /// Vorbis's `TITLE` and ID3's `title` both answer.
    fn property(self) -> &'static std::ffi::CStr {
        match self {
            MetaField::Title => c"metadata/by-key/title",
            MetaField::Artist => c"metadata/by-key/artist",
            MetaField::Album => c"metadata/by-key/album",
        }
    }
}

/// The `Player::ask` id for the video track, which confirms a file has no picture. Apart
/// from the tags' ids (1 to 3).
const VID_ASK: u32 = 4;

/// The most of a tag that's kept, in bytes (cut at a character's edge). With `meta album `
/// before it, a message stays well inside a packet.
pub const META_MAX: usize = 160;

/// A tag as an app may show and speak it: control characters, bidirectional overrides,
/// isolates and marks, and line and paragraph separators taken out, runs of white space made
/// one space, trimmed, and cut to [`META_MAX`] bytes. A tag is the file's own text, so
/// nothing in it may reorder or break the line it's drawn on.
pub fn clean_meta(text: &str) -> String {
    let unwanted = |c: char| c.is_control() || matches!(c, '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{2028}' | '\u{2029}' | '\u{FEFF}');
    let mut out = String::new();
    for word in text.split(|c: char| c.is_whitespace()).map(|w| w.chars().filter(|c| !unwanted(*c)).collect::<String>()).filter(|w| !w.is_empty()) {
        let gap = usize::from(!out.is_empty());
        if out.len() + gap + word.len() > META_MAX {
            if out.len() + gap < META_MAX {
                if gap == 1 {
                    out.push(' ');
                }
                for c in word.chars() {
                    if out.len() + c.len_utf8() > META_MAX {
                        break;
                    }
                    out.push(c);
                }
            }
            break;
        }
        if gap == 1 {
            out.push(' ');
        }
        out.push_str(&word);
    }
    out.trim_end().to_owned()
}

/// A message from the player, or `None` if it isn't a sensible one.
pub fn parse_said(line: &str) -> Option<Said> {
    if let Some(rest) = line.strip_prefix("meta ") {
        let (word, text) = rest.split_once(' ')?;
        let text = clean_meta(text);
        return (!text.is_empty()).then_some(Said::Meta(MetaField::from_word(word)?, text));
    }
    let words: Vec<&str> = line.split_ascii_whitespace().collect();
    let n = |i: usize| words.get(i)?.parse::<u64>().ok();
    let small = |i: usize| u32::try_from(n(i)?).ok();
    let slot = |i: usize| n(i).map(|s| s as usize).filter(|s| *s < SLOTS);
    match (words.first().copied()?, words.len()) {
        ("hello", 1) => Some(Said::Hello),
        ("novideo", 1) => Some(Said::NoVideo),
        ("cantplay", 1) => Some(Said::CantPlay),
        ("frame", 2) => Some(Said::Frame { slot: slot(1)? }),
        ("decoder", 2) => {
            let name = words[1];
            (name.len() <= 32 && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')).then(|| Said::Decoder(name.to_owned()))
        }
        ("dropped", 3) => Some(Said::Dropped { decoder: n(1)?, late: n(2)? }),
        ("buffer", 8) => {
            let (width, height, stride) = (small(2)?, small(3)?, small(6)?);
            // Only the one format the player makes, and a row no longer than a padded one.
            let row = u64::from(width) * 4;
            if width == 0 || height == 0 || width > MAX_W || height > MAX_H || u64::from(stride) < row || u64::from(stride) > row + MAX_ROW_PADDING || small(4)? != crate::gpu::FOURCC_XRGB8888 {
                return None;
            }
            Some(Said::Buffer { slot: slot(1)?, width, height, fourcc: small(4)?, modifier: n(5)?, stride, offset: small(7)? })
        }
        ("state", 7) => match crate::helper::parse_said(line)? {
            crate::helper::Said::State(state) => Some(Said::State(state)),
            _ => None,
        },
        _ => None,
    }
}

// ---- Packets with descriptors ----

/// Sends one packet, with `fds` attached if there are any.
pub fn send(socket: &OwnedFd, text: &str, fds: &[RawFd]) -> std::io::Result<()> {
    let mut iov = libc::iovec { iov_base: text.as_ptr() as *mut _, iov_len: text.len() };
    // SAFETY: a zeroed msghdr is valid; the buffers below outlive the call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    // SAFETY: arithmetic on a length.
    let space = unsafe { libc::CMSG_SPACE(std::mem::size_of_val(fds) as u32) } as usize;
    let mut control = vec![0u8; space];
    if !fds.is_empty() {
        msg.msg_control = control.as_mut_ptr() as *mut _;
        msg.msg_controllen = space;
        // SAFETY: the control buffer is sized for one header with these descriptors.
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&msg);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(std::mem::size_of_val(fds) as u32) as usize;
            std::ptr::copy_nonoverlapping(fds.as_ptr(), libc::CMSG_DATA(header) as *mut RawFd, fds.len());
        }
    }
    // SAFETY: a valid socket and message.
    let sent = unsafe { libc::sendmsg(socket.as_raw_fd(), &msg, libc::MSG_NOSIGNAL) };
    if sent < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
}

/// Receives one packet and any descriptors with it. `None` at the end. A packet too long,
/// or with more descriptors than one, is cut short and marked so the caller drops it.
pub fn receive(socket: &OwnedFd) -> std::io::Result<Option<(String, Vec<OwnedFd>)>> {
    let mut buf = [0u8; MAX_MESSAGE];
    let mut iov = libc::iovec { iov_base: buf.as_mut_ptr() as *mut _, iov_len: buf.len() };
    let space = unsafe { libc::CMSG_SPACE((4 * size_of::<RawFd>()) as u32) } as usize;
    let mut control = vec![0u8; space];
    // SAFETY: a zeroed msghdr is valid; the buffers outlive the call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr() as *mut _;
    msg.msg_controllen = space;
    // SAFETY: a valid socket and message. Received descriptors are close-on-exec.
    let got = unsafe { libc::recvmsg(socket.as_raw_fd(), &mut msg, libc::MSG_CMSG_CLOEXEC) };
    if got < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if got == 0 {
        return Ok(None);
    }
    let mut fds = Vec::new();
    // SAFETY: walking the control messages the kernel just wrote, taking ownership of each
    // descriptor it passed, so none leak even if the message is then refused.
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&msg);
        while !header.is_null() {
            if (*header).cmsg_level == libc::SOL_SOCKET && (*header).cmsg_type == libc::SCM_RIGHTS {
                let count = ((*header).cmsg_len - libc::CMSG_LEN(0) as usize) / size_of::<RawFd>();
                let data = libc::CMSG_DATA(header) as *const RawFd;
                for i in 0..count {
                    fds.push(OwnedFd::from_raw_fd(std::ptr::read_unaligned(data.add(i))));
                }
            }
            header = libc::CMSG_NXTHDR(&msg, header);
        }
    }
    let cut = msg.msg_flags & (libc::MSG_TRUNC | libc::MSG_CTRUNC) != 0;
    let text = if cut { String::new() } else { String::from_utf8_lossy(&buf[..got as usize]).into_owned() };
    Ok(Some((text, fds)))
}

// ---- The app's side ----

pub struct Started {
    pub child: Child,
    pub socket: OwnedFd,
}

/// Starts a player, as `helper::start` does, with `node` the render node of the compositor's
/// card. `command` is the app's helper command, jailed or not, with its helper argument.
/// With `debug`, the player sends libmpv's log as `log` messages.
pub fn start(command: Command, file: File, node: OwnedFd, size: (u32, u32), debug: bool) -> std::io::Result<Started> {
    start_with(command, Some(file), node, size, debug)
}

/// Starts a player with no file yet, warming up: OpenGL, libmpv and its renderer start now,
/// so a file given later with `load` shows sooner. It says `hello` once it's ready.
pub fn start_warm(command: Command, node: OwnedFd, size: (u32, u32), debug: bool) -> std::io::Result<Started> {
    start_with(command, None, node, size, debug)
}

/// Gives a player started warm its file.
pub fn load(socket: &OwnedFd, file: &File) -> std::io::Result<()> {
    send(socket, "load", &[file.as_raw_fd()])
}

fn start_with(mut command: Command, file: Option<File>, node: OwnedFd, size: (u32, u32), debug: bool) -> std::io::Result<Started> {
    let warm = file.is_none();
    // Descriptor 3 is always something: the file, or nothing to read for a warm start.
    let file = match file {
        Some(file) => file,
        None => File::open("/dev/null")?,
    };
    let (ours, theirs) = socketpair()?;
    let high = |fd: RawFd| -> std::io::Result<OwnedFd> {
        // SAFETY: duplicating a descriptor we hold, taking ownership of a good result.
        let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 64) };
        if copy < 0 { Err(std::io::Error::last_os_error()) } else { Ok(unsafe { OwnedFd::from_raw_fd(copy) }) }
    };
    let (file, theirs, node) = (high(file.as_raw_fd())?, high(theirs.as_raw_fd())?, high(node.as_raw_fd())?);
    let fds = [file.as_raw_fd(), theirs.as_raw_fd(), node.as_raw_fd()];
    command.arg(size.0.clamp(1, MAX_W).to_string()).arg(size.1.clamp(1, MAX_H).to_string());
    if debug {
        command.arg("debug");
    }
    if warm {
        command.arg("warm");
    }
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    // SAFETY: only async-signal-safe calls.
    unsafe {
        command.pre_exec(move || {
            for (from, to) in fds.iter().zip([FD_FILE, FD_SOCKET, FD_NODE]) {
                if libc::dup2(*from, to) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            if libc::close_range((FD_NODE + 1) as libc::c_uint, libc::c_uint::MAX, libc::CLOSE_RANGE_CLOEXEC as libc::c_int) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = command.spawn()?;
    drop(command);
    Ok(Started { child, socket: ours })
}

fn socketpair() -> std::io::Result<(OwnedFd, OwnedFd)> {
    let mut pair = [0; 2];
    // SAFETY: a valid array for the two descriptors.
    if unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0, pair.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: two new descriptors, owned by nothing else.
    Ok(unsafe { (OwnedFd::from_raw_fd(pair[0]), OwnedFd::from_raw_fd(pair[1])) })
}

// ---- The player's side ----

#[derive(Default)]
struct Shared {
    /// Woken for libmpv's events and frames, and for the app's messages.
    pending: bool,
    /// Buffers the app has, and hasn't given back.
    held: [bool; SLOTS],
    size: (u32, u32),
    commands: Vec<String>,
    /// A file to play from a `load` message, for a player started warm.
    file: Option<OwnedFd>,
    gone: bool,
}

struct Wake {
    shared: Mutex<Shared>,
    ready: Condvar,
}

impl Wake {
    fn with<T>(&self, f: impl FnOnce(&mut Shared) -> T) -> T {
        let mut shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let result = f(&mut shared);
        shared.pending = true;
        self.ready.notify_one();
        result
    }

    fn wait(&self, deadline: Option<Instant>) -> Shared {
        let shared = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        let mut shared = match deadline {
            Some(at) => self.ready.wait_timeout_while(shared, at.saturating_duration_since(Instant::now()), |s| !s.pending).unwrap_or_else(|e| e.into_inner()).0,
            None => self.ready.wait_while(shared, |s| !s.pending).unwrap_or_else(|e| e.into_inner()),
        };
        shared.pending = false;
        Shared { pending: false, held: shared.held, size: shared.size, commands: std::mem::take(&mut shared.commands), file: shared.file.take(), gone: shared.gone }
    }
}

/// Runs a GPU player, and never returns. As `helper::run`, with `options` on the GPU path,
/// except that `lock_down` runs first, before any other thread exists (see
/// `jail::lock_down_gpu_helper`).
pub fn run(args: &[String], options: &Options, sandbox_code: i32, lock_down: impl FnOnce() -> bool) -> ! {
    let parse = |i: usize| args.get(i).and_then(|a| a.parse::<u32>().ok());
    let (Some(w), Some(h)) = (parse(0), parse(1)) else { std::process::exit(EXIT_BAD_START) };
    // `debug` after the size: libmpv's log goes to the app as `log` messages, for a player
    // that can't write a log file anywhere.
    let debug = args.get(2..).is_some_and(|rest| rest.iter().any(|a| a == "debug"));
    // `warm`: no file yet; it comes with a `load` message.
    let warm = args.get(2..).is_some_and(|rest| rest.iter().any(|a| a == "warm"));
    if options.render != RenderPath::Gpu {
        std::process::exit(EXIT_BAD_START);
    }
    // SAFETY: plain integers.
    unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0) };
    // SAFETY: descriptors `start` put there, owned by nothing else in this process.
    let (socket, node) = unsafe { (OwnedFd::from_raw_fd(FD_SOCKET), OwnedFd::from_raw_fd(FD_NODE)) };
    // libmpv's VA-API decoder gets the card opened again, not OpenGL's descriptor: sharing
    // one, Mesa and iHD closed each other's buffers, and Intel stopped decoding 1080p after
    // a few frames ("Failed to end picture decode issue: 23"). As the jail grants only the
    // card's node, the old one stays as the fallback.
    let decoder_node = crate::gpu::reopen(&node);
    let node_fd = decoder_node.as_ref().map_or(node.as_raw_fd(), |n| n.as_raw_fd());
    // First, while this is the only thread, so every thread libmpv and the drivers start
    // inherits it.
    if !lock_down() {
        std::process::exit(sandbox_code);
    }
    // libmpv starts while the card's OpenGL does: the two take about 50 and 110 ms.
    let began = Instant::now();
    let options = Options { start_paused: true, ..*options };
    // The hardware decoding asked for, to go back to after a file falls back to software.
    let hwdec = options.pairs().into_iter().find(|(name, _)| *name == "hwdec").map_or("no", |(_, value)| value);
    let starting = std::thread::spawn(move || Player::new(&options));
    let Ok(gpu) = Gpu::new(node) else { std::process::exit(EXIT_CANT_PLAY) };
    let gpu_ready = began.elapsed();
    let player = match starting.join() {
        Ok(Ok(player)) => player,
        Ok(Err(crate::player::Error::Load(_))) => std::process::exit(EXIT_NO_MPV),
        _ => std::process::exit(EXIT_CANT_PLAY),
    };
    let (find, context) = gpu.proc_address();
    // SAFETY: the context is current on this thread for the life of the process, and the
    // render node stays open, inside `gpu` or in `decoder_node`, until it exits.
    let mpv_ready = began.elapsed();
    let Ok(mut render) = (unsafe { GlRender::new(&player, find, context, Native::RenderNode(node_fd)) }) else { std::process::exit(EXIT_CANT_PLAY) };
    let render_ready = began.elapsed();
    // Where start-up and each frame's finish go, for `debug`.
    let mut finishing = (Duration::ZERO, 0u32);
    let wake = Arc::new(Wake { shared: Mutex::new(Shared { size: (w.clamp(1, MAX_W), h.clamp(1, MAX_H)), ..Shared::default() }), ready: Condvar::new() });
    let (for_events, for_frames) = (wake.clone(), wake.clone());
    player.on_wakeup(move || for_events.with(|_| ()));
    if debug && let Ok(logs) = socket.try_clone() {
        player.on_log(c"v", move |module, text| {
            let mut line: String = format!("log {module}: {text}").chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
            // In bytes, as a packet is: a longer one would be cut and dropped.
            line.truncate(line.floor_char_boundary(MAX_MESSAGE - 1));
            let _ = send(&logs, &line, &[]);
        });
    }
    render.on_update(move || for_frames.with(|_| ()));
    let say = |text: &str| {
        if send(&socket, text, &[]).is_err() {
            std::process::exit(0);
        }
    };
    say("hello");
    if debug {
        say(&format!("log timing: OpenGL {} ms, libmpv {} ms, its renderer {} ms", gpu_ready.as_millis(), mpv_ready.as_millis(), render_ready.as_millis()));
    }
    let reading = socket.try_clone().unwrap_or_else(|_| std::process::exit(EXIT_CANT_PLAY));
    let for_reader = wake.clone();
    let spawned = std::thread::Builder::new().name("app".into()).spawn(move || {
        while let Ok(Some((text, mut fds))) = receive(&reading) {
            for_reader.with(|shared| {
                let mut words = text.split_ascii_whitespace();
                match words.next() {
                    Some("release") => {
                        if let Some(slot) = words.next().and_then(|s| s.parse::<usize>().ok()).filter(|s| *s < SLOTS) {
                            shared.held[slot] = false;
                        }
                    }
                    Some("size") => {
                        let mut n = || words.next().and_then(|s| s.parse::<u32>().ok());
                        if let (Some(w), Some(h)) = (n(), n()) {
                            shared.size = (w.clamp(1, MAX_W), h.clamp(1, MAX_H));
                        }
                    }
                    // The newest file chosen: one still waiting to be loaded is dropped for it.
                    Some("load") if fds.len() == 1 => shared.file = fds.pop(),
                    _ => shared.commands.push(text.clone()),
                }
            });
        }
        for_reader.with(|shared| shared.gone = true);
    });
    if spawned.is_err() {
        std::process::exit(EXIT_CANT_PLAY);
    }
    if !warm && player.load_fd(FD_FILE).is_err() {
        std::process::exit(EXIT_CANT_PLAY);
    }
    // The file loaded last, open for as long as libmpv may read it, and the one before, which
    // libmpv may still be closing.
    let mut files: [Option<OwnedFd>; 2] = [None, None];

    let mut targets: [Option<Target>; SLOTS] = [None, None, None];
    let mut next = 0usize;
    let mut state = PlayState { volume: 100.0, paused: true, ..PlayState::default() };
    let (mut reported, mut last_report) = (String::new(), Instant::now() - REPORT_EVERY);
    let mut dropped_reported = String::new();
    let mut natural: Option<(f64, f64)> = None;
    // The picture's size, decoder and dropped frames, as libmpv reports them. Never asked for
    // on this thread: asking waits on libmpv's core, which may be waiting for this thread to
    // draw, and then a frame is lost (a cover's only one, for a start).
    let mut shown_size = (0.0, 0.0);
    let mut decoder: Option<&'static str> = None;
    let (mut decoder_drops, mut late_frames) = (0u64, 0u64);
    let mut first_drawn = false;
    let mut wanted_paused = true;
    let mut told_decoder = false;
    // Hardware decoding in use, and whether this file has already fallen back from it.
    let (mut hardware, mut fell_back) = (false, false);
    // A new frame not drawn yet, as every buffer was held; and the size of the last drawn.
    let (mut owed, mut drawn_size) = (false, None);
    // A restart whose draw waits for the picture's size.
    let mut pending_restart = false;
    loop {
        let deadline = (state.line() != reported).then_some(last_report + REPORT_EVERY);
        let woken = wake.wait(deadline);
        if woken.gone {
            std::process::exit(0);
        }
        if let Some(file) = woken.file {
            // Hardware decoding again, if the last file fell back to software.
            if fell_back {
                let _ = player.command(&[b"set", b"hwdec", hwdec.as_bytes()]);
            }
            // A new file: its own decoder, frames and fallback. The last file's frame may still
            // be drawn before this one is loaded; that only starts this one a moment early.
            (fell_back, first_drawn, told_decoder, hardware, decoder, owed, drawn_size) = (false, false, false, false, None, false, None);
            pending_restart = false;
            if player.load_fd(file.as_raw_fd()).is_err() {
                say("cantplay");
            }
            files = [Some(file), files[0].take()];
        }
        for command in &woken.commands {
            let mut words = command.split_ascii_whitespace();
            let number = |w: Option<&str>| w.and_then(|w| w.parse::<f64>().ok()).filter(|n| n.is_finite());
            let _ = match words.next() {
                Some("pause") => {
                    wanted_paused = true;
                    player.set_paused(true)
                }
                Some("play") => {
                    wanted_paused = false;
                    // Before the first frame is drawn, it starts once that's on screen.
                    if first_drawn { player.play() } else { Ok(()) }
                }
                Some("seek") => number(words.next()).map_or(Ok(()), |by| player.seek_by(by)),
                Some("seekat") => number(words.next()).map_or(Ok(()), |at| player.seek_to(at)),
                Some("volume") => number(words.next()).map_or(Ok(()), |v| player.set_volume(v.clamp(0.0, 100.0))),
                Some("mute") => player.set_muted(true),
                Some("unmute") => player.set_muted(false),
                // The machine started or stopped running on battery: an M1 changes how it
                // scales (`options::on_battery`); everything else changes nothing.
                Some(word @ ("battery" | "mains")) => {
                    for (name, value) in crate::options::on_battery(options.hwdec, word == "battery") {
                        let _ = player.command(&[b"set", name.as_bytes(), value.as_bytes()]);
                    }
                    Ok(())
                }
                _ => Ok(()),
            };
        }
        let (mut urgent, mut restarted) = (false, false);
        while let Some(event) = player.next_event() {
            match event {
                Event::Shutdown => std::process::exit(0),
                Event::Loaded { video } => {
                    // The file's tags, asked for without waiting on libmpv's core (a wait here
                    // stalled a song's cover): each is said when its answer comes.
                    for field in MetaField::ALL {
                        let _ = player.ask(field.property(), field.ask_id());
                    }
                    // No picture: confirmed by asking the file now loading, as a late Loaded
                    // about the previous file can still arrive (its answer would be this
                    // file's). Only that answer starts sound alone.
                    if !video {
                        let _ = player.ask(c"vid", VID_ASK);
                    }
                }
                Event::Failed | Event::Refused(Request::Load) => say("cantplay"),
                Event::Answered(VID_ASK) => {
                    let none = player.answer(VID_ASK).is_some_and(|v| v == "no");
                    if none && !first_drawn {
                        say("novideo");
                        // Sound alone has no first frame to wait for: it starts now, if asked to.
                        first_drawn = true;
                        if !wanted_paused {
                            let _ = player.set_paused(false);
                        }
                    }
                }
                Event::Answered(id) => {
                    if let Some(field) = MetaField::from_ask_id(id) {
                        let text = player.answer(id).map(|t| clean_meta(&t)).unwrap_or_default();
                        if !text.is_empty() {
                            say(&format!("meta {} {text}", field.word()));
                        }
                    }
                }
                Event::Refused(_) => {}
                Event::VideoChanged => {}
                // Width and height come one at a time: the size is settled after the batch.
                Event::Width(w) => shown_size.0 = w,
                Event::Height(h) => shown_size.1 = h,
                Event::Decoder(name) => decoder = name,
                Event::DecoderDrops(n) => decoder_drops = n,
                Event::LateFrames(n) => late_frames = n,
                Event::Position(at) => state.position = at,
                Event::Duration(d) => (state.duration, urgent) = (d, true),
                Event::Paused(p) => (state.paused, urgent) = (p, true),
                Event::Volume(v) => (state.volume, urgent) = (v, true),
                Event::Muted(m) => (state.muted, urgent) = (m, true),
                // A hardware decoder that stops giving frames without an error ends the file
                // early (Intel's iHD did, at 1080p). libmpv falls back to the CPU only on an
                // error, so this does: the decoder starts again in software where the picture
                // stopped, and the video plays on.
                Event::Ended(true) if falls_back(hardware && !fell_back, state.position, state.duration) => {
                    (hardware, fell_back, told_decoder, decoder) = (false, true, false, None);
                    let _ = player.command(&[b"set", b"hwdec", b"no"]);
                    if !wanted_paused {
                        let _ = player.set_paused(false);
                    }
                    if debug {
                        say(&format!("log fallback: hardware decoding ended at {:.3} s of {:.3} s; on in software", state.position, state.duration));
                    }
                }
                Event::Ended(e) => {
                    (state.ended, urgent) = (e, true);
                    if debug && e && finishing.1 > 0 {
                        say(&format!("log timing: finishing a frame took {:.2} ms on average over {} frames", finishing.0.as_secs_f64() * 1000.0 / f64::from(finishing.1), finishing.1));
                    }
                }
                // libmpv gives up waiting for a frame to be drawn after a while (200 ms) and
                // stops flagging it as new, though it's still the one on screen. That happens
                // when this thread is held up in a call that waits on libmpv's core while the
                // core waits on this thread: a cover's one frame comes at once, while
                // `VideoChanged` asks for the size. Once playback (re)starts, the current
                // frame is drawn whatever the flag says, so a lost wake-up can't leave the
                // picture undrawn and the player paused for good.
                Event::Restarted => (urgent, restarted) = (true, true),
            }
        }
        let now = Some(shown_size).filter(|n| n.0 > 0.0 && n.1 > 0.0);
        if now != natural {
            natural = now;
            // The buffers are made now, before the first frame is drawn, so making them isn't
            // in the way of showing it.
            if let Some(natural) = natural {
                let size = fit(natural, woken.size);
                for (slot, _) in woken.held.iter().enumerate().filter(|(_, held)| !**held) {
                    prepare(&gpu, &socket, &mut targets, slot, size);
                }
            }
        }
        // After the size is settled, which may have come in the same batch.
        // A restart while the size is still unknown is kept until it's known.
        pending_restart |= restarted;
        if natural.is_some() {
            owed |= std::mem::take(&mut pending_restart);
        }
        // Drawn before the state is reported, so the last frame reaches the app before it
        // hears the video has ended.
        'draw: {
            owed |= render.new_frame();
            // libmpv tells the picture's size only once its core is free, and the core waits
            // for a new frame to be drawn: without the size yet, the frame is drawn at the
            // window's size (libmpv keeps its shape, with borders), and again at its own
            // size once that comes.
            let (fw, fh) = match natural {
                Some(natural) => fit(natural, woken.size),
                None if owed => woken.size,
                None => break 'draw,
            };
            // A new size draws the frame again, paused or stopped too.
            let resized = drawn_size.is_some_and(|size| size != (fw, fh));
            if !owed && !resized {
                break 'draw;
            }
            // The next buffer the app isn't holding. With none free, the frame waits for one:
            // the app giving one back wakes this loop.
            let Some(slot) = (0..SLOTS).map(|i| (next + i) % SLOTS).find(|s| !woken.held[*s]) else { break 'draw };
            prepare(&gpu, &socket, &mut targets, slot, (fw, fh));
            let target = targets[slot].as_ref().expect("made above");
            // SAFETY: the context is current and the framebuffer is this size.
            if unsafe { render.render(target.fbo as i32, fw as i32, fh as i32, GL_RGBA8, false) }.is_ok() {
                // Whole before the app shows it. An explicit fence would let the card run ahead.
                let finish = Instant::now();
                gpu.finish();
                finishing = (finishing.0 + finish.elapsed(), finishing.1 + 1);
                render.report_swap();
                (owed, drawn_size) = (false, Some((fw, fh)));
                wake.with(|shared| shared.held[slot] = true);
                say(&format!("frame {slot}"));
                // Held paused until now, so the first frame is drawn without hurrying and none is
                // dropped while the decoder and the card warm up.
                if !first_drawn {
                    first_drawn = true;
                    if !wanted_paused {
                        let _ = player.set_paused(false);
                    }
                }
                next = (slot + 1) % SLOTS;
            }
        }
        // Once a frame is on screen and libmpv has said how it's decoding.
        if first_drawn
            && !told_decoder
            && let Some(name) = decoder
        {
            told_decoder = true;
            hardware = name != "software";
            say(&format!("decoder {name}"));
        }
        let line = state.line();
        if line != reported && (urgent || last_report.elapsed() >= REPORT_EVERY) {
            say(&line);
            let dropped = format!("dropped {decoder_drops} {late_frames}");
            if dropped != dropped_reported && parse_said(&dropped).is_some() {
                say(&dropped);
                dropped_reported = dropped;
            }
            reported = line;
            last_report = Instant::now();
        }
    }
}

/// Whether a file that ended at `position` of `duration` seconds stopped early, and should
/// go on in software: only with hardware decoding that hasn't fallen back already, and
/// more than a second short of a known length. A file that really is shorter than it says
/// (cut off while it was copied) costs one start in software before it ends there too.
fn falls_back(hardware: bool, position: f64, duration: f64) -> bool {
    hardware && duration > 0.0 && position + 1.0 < duration
}

/// Makes sure `slot` has a buffer of `size`, making and announcing a new one if not.
fn prepare(gpu: &Gpu, socket: &OwnedFd, targets: &mut [Option<Target>; SLOTS], slot: usize, size: (u32, u32)) {
    if targets[slot].as_ref().is_some_and(|t| (t.width, t.height) != size) {
        gpu.drop_target(targets[slot].take().expect("checked"));
    }
    if targets[slot].is_some() {
        return;
    }
    let Ok(target) = gpu.target(size.0, size.1, &[]) else { std::process::exit(EXIT_CANT_PLAY) };
    let plane = &target.planes[0];
    let text = format!("buffer {slot} {} {} {} {} {} {}", size.0, size.1, target.fourcc, target.modifier, plane.stride, plane.offset);
    if target.planes.len() != 1 || send(socket, &text, &[plane.fd.as_raw_fd()]).is_err() {
        std::process::exit(EXIT_CANT_PLAY);
    }
    targets[slot] = Some(target);
}

/// The largest size with the picture's shape that fits in `wanted`, at least one pixel.
fn fit(natural: (f64, f64), wanted: (u32, u32)) -> (u32, u32) {
    let scale = (wanted.0 as f64 / natural.0).min(wanted.1 as f64 / natural.1);
    (((natural.0 * scale).round() as u32).clamp(1, MAX_W), ((natural.1 * scale).round() as u32).clamp(1, MAX_H))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_decoding_that_ends_early_falls_back_once() {
        assert!(falls_back(true, 0.233, 5.0), "Intel's iHD stopped after 7 frames of 150");
        assert!(!falls_back(true, 4.967, 5.0), "the real end");
        assert!(!falls_back(false, 0.233, 5.0), "software, or fallen back already");
        assert!(!falls_back(true, 0.0, 0.0), "no known length");
    }

    #[test]
    fn sensible_messages_parse() {
        assert_eq!(parse_said("hello"), Some(Said::Hello));
        assert_eq!(parse_said("frame 2"), Some(Said::Frame { slot: 2 }));
        assert_eq!(parse_said("dropped 3 4"), Some(Said::Dropped { decoder: 3, late: 4 }));
        assert_eq!(parse_said("decoder nvdec"), Some(Said::Decoder("nvdec".into())));
        assert_eq!(parse_said("decoder ../../x"), None);
        let buffer = Said::Buffer { slot: 1, width: 1920, height: 1080, fourcc: crate::gpu::FOURCC_XRGB8888, modifier: 0, stride: 7680, offset: 0 };
        assert_eq!(parse_said(&format!("buffer 1 1920 1080 {} 0 7680 0", crate::gpu::FOURCC_XRGB8888)), Some(buffer));
        assert!(matches!(parse_said("state 1 2 0 100 0 0"), Some(Said::State(_))));
    }

    #[test]
    fn each_tag_has_its_own_ask_id() {
        for f in MetaField::ALL {
            assert_eq!(MetaField::from_ask_id(f.ask_id()), Some(f));
            assert_ne!(f.ask_id(), VID_ASK);
        }
        assert_eq!(MetaField::from_ask_id(0), None);
    }

    #[test]
    fn tags_are_said_cleaned() {
        assert_eq!(parse_said("meta title Night Drive"), Some(Said::Meta(MetaField::Title, "Night Drive".into())));
        assert_eq!(parse_said("meta artist  The\tTest   Signals "), Some(Said::Meta(MetaField::Artist, "The Test Signals".into())));
        assert_eq!(parse_said("meta album Calibration"), Some(Said::Meta(MetaField::Album, "Calibration".into())));
        assert_eq!(parse_said("meta genre Rock"), None, "only the three tags");
        assert_eq!(parse_said("meta title \u{202E}\u{0007}"), None, "nothing left to show");
        assert_eq!(parse_said("meta title"), None);
    }

    #[test]
    fn control_and_bidi_characters_are_stripped() {
        assert_eq!(clean_meta("a\u{0}b\u{1b}[31mc\u{7f}d"), "ab[31mcd");
        assert_eq!(clean_meta("line\none\r\ntwo\u{2028}three\u{2029}four"), "line one two three four");
        for bidi in ['\u{061C}', '\u{200E}', '\u{200F}', '\u{202A}', '\u{202B}', '\u{202C}', '\u{202D}', '\u{202E}', '\u{2066}', '\u{2067}', '\u{2068}', '\u{2069}', '\u{FEFF}'] {
            assert_eq!(clean_meta(&format!("evil{bidi}gpj.exe")), "evilgpj.exe", "U+{:04X}", bidi as u32);
        }
        assert_eq!(clean_meta("  Ünïcödé  名前  "), "Ünïcödé 名前", "other text is kept");
    }

    #[test]
    fn tags_are_capped_at_a_character_edge() {
        let long = "é".repeat(200);
        let cut = clean_meta(&long);
        assert!(cut.len() <= META_MAX && cut.len() >= META_MAX - 1);
        assert!(cut.chars().all(|c| c == 'é'));
        let words = "word ".repeat(100);
        let cut = clean_meta(&words);
        assert!(cut.len() <= META_MAX && !cut.ends_with(' '));
        assert!(format!("meta album {}", clean_meta(&"x".repeat(1000))).len() < MAX_MESSAGE);
        let line = format!("meta title {}", "y".repeat(400));
        assert_eq!(parse_said(&line), Some(Said::Meta(MetaField::Title, "y".repeat(META_MAX))));
    }

    #[test]
    fn nonsense_is_refused() {
        let xr24 = crate::gpu::FOURCC_XRGB8888;
        for line in [
            "".to_owned(),
            "frame 3".into(),
            "frame".into(),
            "frame 1 2".into(),
            format!("buffer 3 10 10 {xr24} 0 40 0"),
            format!("buffer 0 10 10 {xr24} 0 39 0"),
            format!("buffer 0 0 10 {xr24} 0 40 0"),
            format!("buffer 0 7681 10 {xr24} 0 30724 0"),
            format!("buffer 0 10 10 {xr24} 0 40"),
            "buffer 0 10 10 1 0 40 0".into(),
            format!("buffer 0 10 10 {xr24} 0 {} 0", 40 + 64 * 1024 + 1),
            "dropped 1".into(),
            "hello again".into(),
            "exec sh".into(),
        ] {
            assert_eq!(parse_said(&line), None, "{line}");
        }
    }

    #[test]
    fn descriptors_cross_the_socket() {
        let (a, b) = socketpair().unwrap();
        let file = File::open("/dev/null").unwrap();
        send(&a, "buffer 0 1 1 1 0 4 0", &[file.as_raw_fd()]).unwrap();
        let (text, fds) = receive(&b).unwrap().unwrap();
        assert_eq!(text, "buffer 0 1 1 1 0 4 0");
        assert_eq!(fds.len(), 1);
        drop(a);
        assert!(receive(&b).unwrap().is_none(), "the end of the other side");
    }
}
