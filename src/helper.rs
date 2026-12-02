//! A player in another process, drawing on the CPU into shared memory.
//!
//! libmpv isn't memory-safe and plays whatever files people have, so an app can run it in a
//! copy of itself, inside a jail (`crate::jail`), with a seccomp filter of the app's own on
//! top. The app gives the player one file on a descriptor and a block of shared memory; frames
//! come back in that memory, and everything else as short lines of text on two pipes.
//! Everything the player says is checked before it's believed.
//!
//! The app's side is `start`, `watch`, `Frames` and `Remote`. The player's side is `run`,
//! which the app calls when it's started with its helper argument.

use std::ffi::c_int;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
use rustix::mm::{MapFlags, ProtFlags, mmap, munmap};
use rustix::pipe::{PipeFlags, pipe_with};

use crate::options::{Options, RenderPath};
use crate::player::{Event, Player, Request};
use crate::render::{SwFormat, SwRender};

/// How a player ended, besides the codes the app's own sandbox uses.
pub const EXIT_NO_MPV: i32 = 7;
pub const EXIT_CANT_PLAY: i32 = 8;
/// The helper's arguments or setup were wrong: it was started by something other than `start`.
pub const EXIT_BAD_START: i32 = 9;
/// After the size: a file with no picture plays as sound.
const SOUND_ARG: &str = "sound";

/// The largest frame the player draws. A bigger window scales it up.
pub const MAX_W: u32 = 3840;
pub const MAX_H: u32 = 2160;
const FRAME_BYTES: usize = MAX_W as usize * MAX_H as usize * 4;
/// Two frames, one being drawn and one showing. Memory only gets used once it's touched.
const SHARED_BYTES: usize = FRAME_BYTES * 2;

/// Where the file and the frame memory are in the player.
pub const FD_FILE: c_int = 3;
pub const FD_FRAMES: c_int = 4;
/// Longer than any line the player has a reason to say.
const MAX_LINE: usize = 128;
const EXIT_GRACE: Duration = Duration::from_millis(500);
/// A little under one frame at 120 fps.
const DELIVER_GAP: Duration = Duration::from_millis(7);
/// How often the position is reported while it plays. Every other change goes at once.
const REPORT_EVERY: Duration = Duration::from_millis(100);

// ---- What the two sides say ----

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Said {
    /// It got as far as running, so a failure after this isn't the jail's.
    Hello,
    Frame {
        index: usize,
        w: u32,
        h: u32,
    },
    State(PlayState),
    NoVideo,
    /// It has no picture, and it's playing as sound, as it was told it could.
    Sound,
    CantPlay,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlayState {
    pub position: f64,
    pub duration: f64,
    pub paused: bool,
    pub volume: f64,
    pub muted: bool,
    /// Stopped on its last frame.
    pub ended: bool,
}

impl PlayState {
    pub(crate) fn line(&self) -> String {
        format!("state {:.3} {:.3} {} {:.0} {} {}", self.position, self.duration, u8::from(self.paused), self.volume, u8::from(self.muted), u8::from(self.ended))
    }
}

/// A line from the player, or `None` if it isn't a sensible one.
pub fn parse_said(line: &str) -> Option<Said> {
    let mut words = line.split_ascii_whitespace();
    let said = match words.next()? {
        "hello" => Said::Hello,
        "novideo" => Said::NoVideo,
        "sound" => Said::Sound,
        "cantplay" => Said::CantPlay,
        "frame" => {
            let index: usize = words.next()?.parse().ok()?;
            let w: u32 = words.next()?.parse().ok()?;
            let h: u32 = words.next()?.parse().ok()?;
            if index > 1 || w == 0 || h == 0 || w > MAX_W || h > MAX_H {
                return None;
            }
            Said::Frame { index, w, h }
        }
        "state" => {
            let number = |word: Option<&str>| word?.parse::<f64>().ok().filter(|n| n.is_finite() && *n >= 0.0);
            let flag = |word: Option<&str>| match word? {
                "0" => Some(false),
                "1" => Some(true),
                _ => None,
            };
            Said::State(PlayState {
                position: number(words.next())?,
                duration: number(words.next())?,
                paused: flag(words.next())?,
                volume: number(words.next())?.min(100.0),
                muted: flag(words.next())?,
                ended: flag(words.next())?,
            })
        }
        _ => return None,
    };
    words.next().is_none().then_some(said)
}

// ---- The app's side ----

/// The frames another process draws. Dropping this hands the memory back.
pub struct Frames {
    ptr: *mut std::ffi::c_void,
}

// SAFETY: mapped read-only here and sealed against resizing, and only `Drop` unmaps it. The
// player can write these pages at any time, so what's read can change mid-frame, and any bytes
// are valid pixels. The worst it can do is a torn or nonsense picture.
unsafe impl Send for Frames {}
// SAFETY: as above.
unsafe impl Sync for Frames {}

impl Frames {
    fn map(fd: &OwnedFd) -> Option<Self> {
        // SAFETY: a new read-only mapping at an address the kernel chooses, of a file that's
        // already that size and can't change size.
        let ptr = unsafe { mmap(std::ptr::null_mut(), SHARED_BYTES, ProtFlags::READ, MapFlags::SHARED, fd, 0) }.ok()?;
        Some(Self { ptr })
    }

    /// One frame as `0x00RRGGBB` words, Wayland's `XRGB8888`, `w` to a row. `parse_said` has
    /// checked the sizes.
    pub fn frame(&self, index: usize, w: u32, h: u32) -> &[u32] {
        let (w, h) = (w.min(MAX_W) as usize, h.min(MAX_H) as usize);
        // SAFETY: two frames of `FRAME_BYTES` are mapped until drop, page-aligned, and any
        // bytes are valid `u32`s. The sizes are clamped to one frame.
        unsafe { std::slice::from_raw_parts((self.ptr as *const u8).add(index.min(1) * FRAME_BYTES) as *const u32, w * h) }
    }
}

impl Drop for Frames {
    fn drop(&mut self) {
        // SAFETY: this is the mapping from `map`, and nothing can still borrow it.
        let _ = unsafe { munmap(self.ptr, SHARED_BYTES) };
    }
}

/// Telling a running player what to do.
pub struct Remote {
    commands: File,
}

impl Remote {
    /// Never waits: a player too busy to read just misses this one.
    pub fn say(&mut self, line: &str) {
        let _ = self.commands.write_all(format!("{line}\n").as_bytes());
    }
    pub fn set_paused(&mut self, paused: bool) {
        self.say(if paused { "pause" } else { "play" });
    }
    pub fn seek_by(&mut self, seconds: f64) {
        self.say(&format!("seek {seconds:.3}"));
    }
    /// To a share of the way through, from 0 to 1.
    pub fn seek_to_fraction(&mut self, fraction: f64) {
        self.say(&format!("seekto {:.3}", fraction.clamp(0.0, 1.0) * 100.0));
    }
    pub fn seek_to(&mut self, seconds: f64) {
        self.say(&format!("seekat {:.3}", seconds.max(0.0)));
    }
    pub fn set_volume(&mut self, volume: f64) {
        self.say(&format!("volume {:.0}", volume.clamp(0.0, 100.0)));
    }
    pub fn set_muted(&mut self, muted: bool) {
        self.say(if muted { "mute" } else { "unmute" });
    }
    /// The size to draw at, in pixels. The frame fits inside it, keeping its shape.
    pub fn set_size(&mut self, w: u32, h: u32) {
        self.say(&format!("size {} {}", w.clamp(1, MAX_W), h.clamp(1, MAX_H)));
    }
}

/// A player's handles with nothing on the other end, for tests of what an app does with them.
pub fn parts_for_test() -> (Remote, Frames) {
    let shared = memfd_create("test", MemfdFlags::CLOEXEC).expect("memfd");
    rustix::fs::ftruncate(&shared, SHARED_BYTES as u64).expect("size");
    let (_read, write) = pipe_with(PipeFlags::CLOEXEC | PipeFlags::NONBLOCK).expect("pipe");
    (Remote { commands: File::from(write) }, Frames::map(&shared).expect("map"))
}

#[derive(Debug)]
pub enum StartError {
    /// The program in `command` isn't there, such as bubblewrap not being installed.
    NotFound,
    Other(std::io::Error),
}

impl From<std::io::Error> for StartError {
    fn from(e: std::io::Error) -> Self {
        Self::Other(e)
    }
}

impl From<rustix::io::Errno> for StartError {
    fn from(e: rustix::io::Errno) -> Self {
        Self::Other(e.into())
    }
}

/// A player that's been started, for the thread that looks after it.
pub struct Started {
    pub child: Child,
    pub said: File,
    pub remote: Remote,
    pub frames: Frames,
}

/// Starts a player. `command` is how the app runs its helper, ready for this to add the
/// size: its own program with its helper argument, inside `bwrap` if it's jailed. The file
/// goes to the player as descriptor 3 and the frame memory as 4, and nothing else this
/// process has open goes with them. With `sound`, a file with no picture plays, rather than
/// stopping at `Said::NoVideo`.
///
/// The player is killed when the thread that calls this ends, not just the process: that's
/// how `PR_SET_PDEATHSIG` and bubblewrap's `--die-with-parent` work. Call it from a thread
/// that lives as long as the player should, such as the one that runs `watch`.
pub fn start(mut command: Command, file: File, size: (u32, u32), sound: bool) -> Result<Started, StartError> {
    let shared = memfd_create("alias-playback-frames", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
    rustix::fs::ftruncate(&shared, SHARED_BYTES as u64)?;
    // Without this, a player shrinking it would fault the app when it read a frame.
    fcntl_add_seals(&shared, SealFlags::SHRINK | SealFlags::GROW | SealFlags::SEAL)?;
    let frames = Frames::map(&shared).ok_or_else(|| StartError::Other(std::io::Error::other("can't map the frames")))?;
    let (their_commands, our_commands) = pipe_with(PipeFlags::CLOEXEC)?;
    let (our_said, their_said) = pipe_with(PipeFlags::CLOEXEC)?;
    rustix::io::ioctl_fionbio(&our_commands, true)?;
    // Well away from the numbers they're about to be given, so neither lands on the other.
    let (file_copy, shared_copy) = (high(&file)?, high(&shared)?);
    let (file_fd, shared_fd) = (file_copy.as_raw_fd(), shared_copy.as_raw_fd());
    command.arg(size.0.clamp(1, MAX_W).to_string()).arg(size.1.clamp(1, MAX_H).to_string());
    if sound {
        command.arg(SOUND_ARG);
    }
    command.stdin(Stdio::from(their_commands)).stdout(Stdio::from(their_said)).stderr(Stdio::null());
    // SAFETY: only async-signal-safe calls.
    unsafe {
        command.pre_exec(move || {
            if libc::dup2(file_fd, FD_FILE) < 0 || libc::dup2(shared_fd, FD_FRAMES) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // Refusing beats handing the player whatever else this process has open.
            if libc::close_range((FD_FRAMES + 1) as libc::c_uint, libc::c_uint::MAX, libc::CLOSE_RANGE_CLOEXEC as libc::c_int) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = command.spawn().map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { StartError::NotFound } else { StartError::Other(e) })?;
    drop(command);
    Ok(Started { child, said: File::from(our_said), remote: Remote { commands: File::from(our_commands) }, frames })
}

/// A copy of `fd` numbered 64 or above, closed on exec.
fn high(fd: &impl AsRawFd) -> std::io::Result<OwnedFd> {
    // SAFETY: duplicating a descriptor we hold, and only taking ownership of a good result.
    let copy = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 64) };
    if copy < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: a new descriptor from the call above, owned by nothing else.
    Ok(unsafe { OwnedFd::from_raw_fd(copy) })
}

/// What the player has said since it was last asked. Only the latest frame and state matter,
/// so a player talking faster than anyone's listening costs nothing.
#[derive(Default)]
struct Inbox {
    hello: bool,
    no_video: bool,
    sound: bool,
    cant_play: bool,
    frame: Option<Said>,
    state: Option<Said>,
}

impl Inbox {
    fn hear(&mut self, said: Said) {
        match said {
            Said::Hello => self.hello = true,
            Said::NoVideo => self.no_video = true,
            Said::Sound => self.sound = true,
            Said::CantPlay => self.cant_play = true,
            Said::Frame { .. } => self.frame = Some(said),
            Said::State(_) => self.state = Some(said),
        }
    }

    fn deliver(&mut self, on_said: &mut impl FnMut(Said)) -> bool {
        let inbox = std::mem::take(self);
        let singles = [(inbox.hello, Said::Hello), (inbox.no_video, Said::NoVideo), (inbox.sound, Said::Sound), (inbox.cant_play, Said::CantPlay)];
        let mut any = false;
        for said in singles.into_iter().filter(|s| s.0).map(|s| s.1).chain(inbox.state).chain(inbox.frame) {
            on_said(said);
            any = true;
        }
        any
    }
}

/// Reads lines, sorting them into the inbox. Lines come out whole or not at all: one that's
/// too long or not text is skipped, and goes no further than this buffer.
fn read_lines(said: File, inbox: &Mutex<Inbox>, ready: &OwnedFd) {
    let mut reader = BufReader::with_capacity(4096, said);
    let mut line = Vec::with_capacity(MAX_LINE);
    let mut too_long = false;
    loop {
        let available = match reader.fill_buf() {
            Ok(available) => available,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return,
        };
        if available.is_empty() {
            return;
        }
        let (part, had_newline) = match available.iter().position(|&b| b == b'\n') {
            Some(at) => (&available[..at], true),
            None => (available, false),
        };
        too_long |= line.len() + part.len() > MAX_LINE;
        if !too_long {
            line.extend_from_slice(part);
        }
        let used = part.len() + usize::from(had_newline);
        if had_newline {
            if !too_long && let Some(said) = std::str::from_utf8(&line).ok().and_then(parse_said) {
                inbox.lock().unwrap_or_else(|e| e.into_inner()).hear(said);
                // A full pipe already says there's something to read.
                let _ = rustix::io::write(ready, &[1u8]);
            }
            line.clear();
            too_long = false;
        }
        reader.consume(used);
    }
}

/// Watches a running player until `cancel` is readable or it stops, passing on what it says.
/// Returns its exit status, or `None` if cancelled. Either way the player is gone afterwards,
/// whatever it does with its pipes, and how much it says makes no difference to how often
/// `on_said` runs.
pub fn watch(mut child: Child, said: File, cancel: &OwnedFd, mut on_said: impl FnMut(Said)) -> Option<ExitStatus> {
    let stop = |child: &mut Child| {
        let _ = child.kill();
        let _ = child.wait();
    };
    let Ok((lines_ready, line_written)) = pipe_with(PipeFlags::CLOEXEC | PipeFlags::NONBLOCK) else {
        stop(&mut child);
        return None;
    };
    let inbox = Arc::new(Mutex::new(Inbox::default()));
    let reading = inbox.clone();
    // It ends when the pipe does, and it isn't waited for: the player might have passed its
    // end on.
    let reader = std::thread::Builder::new().name("playback-read".into()).spawn(move || read_lines(said, &reading, &line_written));
    if reader.is_err() {
        stop(&mut child);
        return None;
    }
    let mut buf = [0u8; 4096];
    let mut pipe_ended_at: Option<Instant> = None;
    loop {
        let mut fds = [PollFd::new(cancel, PollFlags::IN), PollFd::new(&lines_ready, PollFlags::IN)];
        // Waits for as long as it takes while the player runs: no timer at rest.
        let (watching, timeout) = match pipe_ended_at {
            Some(_) => (1, Some(Timespec { tv_sec: 0, tv_nsec: 5_000_000 })),
            None => (2, None),
        };
        let _ = poll(&mut fds[..watching], timeout.as_ref());
        if !fds[0].revents().is_empty() {
            stop(&mut child);
            return None;
        }
        if pipe_ended_at.is_none() && !fds[1].revents().is_empty() && matches!(rustix::io::read(&lines_ready, &mut buf), Ok(0)) {
            pipe_ended_at = Some(Instant::now());
        }
        let any = inbox.lock().unwrap_or_else(|e| e.into_inner()).deliver(&mut on_said);
        if let Some(ended) = pipe_ended_at {
            match child.try_wait() {
                Ok(Some(status)) => return Some(status),
                // A player with no way to report anything has nothing left to do.
                Ok(None) if ended.elapsed() >= EXIT_GRACE => stop(&mut child),
                Ok(None) => {}
                Err(_) => {
                    stop(&mut child);
                    return None;
                }
            }
        } else if any {
            // However fast the player talks, the app hears about it at this rate at most.
            let pause = Timespec { tv_sec: 0, tv_nsec: DELIVER_GAP.subsec_nanos() as _ };
            let mut cancel_only = [PollFd::new(cancel, PollFlags::IN)];
            let _ = poll(&mut cancel_only, Some(&pause));
        }
    }
}

/// How a player ended, read through bubblewrap, which reports a child's signal as 128 and
/// the number. `sandbox_code` is the code the app's helper exits with when its sandbox
/// can't go on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    NoMpv,
    NoSandbox,
    /// mpv is there, but it wouldn't start, or the file wouldn't play.
    PlayerFailed,
    SandboxStopped,
    JailFailed,
    Other,
}

pub fn ending(status: ExitStatus, said_hello: bool, sandbox_code: i32) -> Ending {
    let by_sandbox = status.signal() == Some(libc::SIGSYS) || status.code() == Some(128 + libc::SIGSYS);
    match status.code() {
        _ if by_sandbox => Ending::SandboxStopped,
        Some(EXIT_NO_MPV) => Ending::NoMpv,
        Some(code) if code == sandbox_code => Ending::NoSandbox,
        Some(EXIT_CANT_PLAY) => Ending::PlayerFailed,
        // Bubblewrap's own failures, before the player was ever running.
        Some(1) if !said_hello => Ending::JailFailed,
        // Something crashed loading libmpv.
        _ if !said_hello => Ending::PlayerFailed,
        _ => Ending::Other,
    }
}

/// Whether a file is worth trying as a video, from how it starts. Containers that hold only
/// sound get told apart once the player has looked. Ogg is left out, as it's nearly always
/// just sound.
pub fn looks_like_video(head: &[u8]) -> bool {
    let at = |offset: usize, magic: &[u8]| head.get(offset..offset + magic.len()) == Some(magic);
    // The same container holds photos.
    const STILL_BRANDS: [&[u8]; 12] = [b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevm", b"hevs", b"avif", b"mif1", b"mif2", b"msf1", b"crx "];
    if at(4, b"ftyp") {
        return !STILL_BRANDS.iter().any(|brand| at(8, brand));
    }
    // A packet every 188 bytes, three in a row.
    let packets = |first: usize| (0..3).all(|i| at(first + i * 188, &[0x47]));
    // These words start plenty of text, so the size before them has to look like one. Text
    // never starts with a zero byte, and an atom this early isn't 16 MB.
    let padding = at(0, &[0]) && [&b"wide"[..], b"free", b"skip"].iter().any(|atom| at(4, atom));
    padding
        || at(4, b"moov")
        || at(4, b"mdat")
        || at(0, &[0x1a, 0x45, 0xdf, 0xa3])
        || (at(0, b"RIFF") && at(8, b"AVI "))
        || at(0, b"FLV\x01")
        || at(0, &[0, 0, 1, 0xba])
        || at(0, &[0x30, 0x26, 0xb2, 0x75])
        || packets(0)
        || packets(4)
}

// ---- The player's side ----

/// Wakes the player's loop: from libmpv's threads, and from the thread reading commands.
struct Wake {
    pending: Mutex<bool>,
    ready: Condvar,
}

impl Wake {
    fn signal(&self) {
        *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.ready.notify_one();
    }

    /// Waits for a signal, or until `deadline` if there is one.
    fn wait(&self, deadline: Option<Instant>) {
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let mut pending = match deadline {
            Some(at) => self.ready.wait_timeout_while(pending, at.saturating_duration_since(Instant::now()), |p| !*p).unwrap_or_else(|e| e.into_inner()).0,
            None => self.ready.wait_while(pending, |p| !*p).unwrap_or_else(|e| e.into_inner()),
        };
        *pending = false;
    }
}

/// The player starts paused until it knows there's a picture, and a press in that time
/// mustn't be forgotten or get ahead of that.
#[derive(Default)]
struct StartGate {
    /// Whether it has loaded, and whether it was last asked to pause.
    state: Mutex<(bool, bool)>,
}

impl StartGate {
    /// Records what was asked for, and returns whether it can happen now.
    fn asked(&self, paused: bool) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.1 = paused;
        state.0
    }

    fn loaded(&self, player: &Player) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 = true;
        if !state.1 {
            let _ = player.set_paused(false);
        }
    }
}

/// Runs a player, and never returns. `args` are what follow the app's helper argument;
/// `options` must use the CPU path. `lock_down` runs once libmpv is loaded and started and
/// before the file is opened: the place for limits and a seccomp filter. If it says no, the
/// player exits with `sandbox_code`.
pub fn run(args: &[String], options: &Options, sandbox_code: i32, lock_down: impl FnOnce() -> bool) -> ! {
    let parse = |i: usize| args.get(i).and_then(|a| a.parse::<u32>().ok());
    let (Some(w), Some(h)) = (parse(0), parse(1)) else { std::process::exit(EXIT_BAD_START) };
    if options.render != RenderPath::Cpu {
        std::process::exit(EXIT_BAD_START);
    }
    let sound_only_plays = args.get(2).is_some_and(|a| a == SOUND_ARG);
    // SAFETY: plain integers.
    unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0) };
    // Starting paused whatever the app asked: it plays once it's known what it has.
    let options = Options { start_paused: true, ..*options };
    let player = match Player::new(&options) {
        Ok(player) => player,
        Err(crate::player::Error::Load(_)) => std::process::exit(EXIT_NO_MPV),
        Err(_) => std::process::exit(EXIT_CANT_PLAY),
    };
    let Ok(mut render) = SwRender::new(&player) else { std::process::exit(EXIT_CANT_PLAY) };
    let wake: Arc<Wake> = Arc::new(Wake { pending: Mutex::new(false), ready: Condvar::new() });
    let (for_events, for_frames) = (wake.clone(), wake.clone());
    player.on_wakeup(move || for_events.signal());
    render.on_update(move || for_frames.signal());
    // SAFETY: the app put memory of this size on this descriptor, sealed against resizing,
    // and only this process writes it.
    let shared = unsafe { mmap(std::ptr::null_mut(), SHARED_BYTES, ProtFlags::READ | ProtFlags::WRITE, MapFlags::SHARED, std::os::fd::BorrowedFd::borrow_raw(FD_FRAMES), 0) };
    let Ok(shared) = shared else { std::process::exit(EXIT_BAD_START) };
    // SAFETY: the mapping above, kept for the life of the process, and written only through
    // this slice.
    let shared: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(shared as *mut u8, SHARED_BYTES) };
    if !lock_down() {
        std::process::exit(sandbox_code);
    }
    let said = |line: &str| {
        let mut out = std::io::stdout().lock();
        if out.write_all(line.as_bytes()).is_err() || out.write_all(b"\n").is_err() || out.flush().is_err() {
            std::process::exit(0);
        }
    };
    said("hello");
    let size = Arc::new((AtomicU32::new(w.clamp(1, MAX_W)), AtomicU32::new(h.clamp(1, MAX_H))));
    let start = Arc::new(StartGate::default());
    let reader = (player.clone(), size.clone(), start.clone(), wake.clone());
    // The app going away closes this, and the player goes too.
    let spawned = std::thread::Builder::new().name("commands".into()).spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            obey(&reader.0, &reader.1, &reader.2, &line);
            reader.3.signal();
        }
        std::process::exit(0);
    });
    if spawned.is_err() {
        std::process::exit(EXIT_CANT_PLAY);
    }
    if player.load_fd(FD_FILE).is_err() {
        std::process::exit(EXIT_CANT_PLAY);
    }

    let mut next = 0usize;
    let mut state = PlayState { volume: 100.0, paused: true, ..PlayState::default() };
    let mut reported = String::new();
    let mut last_report = Instant::now() - REPORT_EVERY;
    let mut last_size = (0, 0);
    let mut have_video = false;
    let mut natural: Option<(f64, f64)> = None;
    // The picture's size as libmpv reports it, never asked for: asking waits on libmpv's core,
    // which may be waiting for this thread to draw.
    let mut shown_size = (0.0, 0.0);
    loop {
        // Waits with no timer unless a position change is waiting to be reported.
        let line = state.line();
        let deadline = (line != reported).then_some(last_report + REPORT_EVERY);
        wake.wait(deadline);
        let mut urgent = false;
        while let Some(event) = player.next_event() {
            match event {
                Event::Shutdown => std::process::exit(0),
                Event::Loaded { video } => {
                    have_video = video;
                    if video {
                        start.loaded(&player);
                    } else if sound_only_plays {
                        said("sound");
                        start.loaded(&player);
                    } else {
                        said("novideo");
                    }
                }
                Event::Failed | Event::Refused(Request::Load) => said("cantplay"),
                // Width and height come one at a time: the size is settled after the batch.
                Event::Width(w) => shown_size.0 = w,
                Event::Height(h) => shown_size.1 = h,
                Event::VideoChanged | Event::Decoder(_) | Event::DecoderDrops(_) | Event::LateFrames(_) | Event::Refused(_) | Event::Answered(_) => {}
                Event::Position(at) => state.position = at,
                Event::Duration(d) => (state.duration, urgent) = (d, true),
                Event::Paused(p) => (state.paused, urgent) = (p, true),
                Event::Volume(v) => (state.volume, urgent) = (v, true),
                Event::Muted(m) => (state.muted, urgent) = (m, true),
                Event::Ended(e) => (state.ended, urgent) = (e, true),
                Event::Restarted => urgent = true,
            }
        }
        // The position goes at most every `REPORT_EVERY`; anything a person did goes at once.
        let line = state.line();
        if line != reported && (urgent || last_report.elapsed() >= REPORT_EVERY) {
            said(&line);
            reported = line;
            last_report = Instant::now();
        }
        let now = Some(shown_size).filter(|n| n.0 > 0.0 && n.1 > 0.0);
        if now != natural {
            natural = now;
            last_size = (0, 0);
        }
        let new_frame = render.new_frame();
        let wanted = (size.0.load(Ordering::Relaxed), size.1.load(Ordering::Relaxed));
        let Some(natural) = natural.filter(|_| have_video) else { continue };
        if new_frame || wanted != last_size {
            let (fw, fh) = fit(natural, wanted);
            let frame = &mut shared[next * FRAME_BYTES..(next + 1) * FRAME_BYTES];
            if render.render(fw, fh, fw as usize * 4, SwFormat::Bgr0, frame).is_ok() {
                said(&format!("frame {next} {fw} {fh}"));
                next = 1 - next;
                last_size = wanted;
            }
        }
    }
}

/// The largest size with the picture's shape that fits in `wanted`, at least one pixel.
fn fit(natural: (f64, f64), wanted: (u32, u32)) -> (u32, u32) {
    let scale = (wanted.0 as f64 / natural.0).min(wanted.1 as f64 / natural.1);
    (((natural.0 * scale).round() as u32).clamp(1, MAX_W), ((natural.1 * scale).round() as u32).clamp(1, MAX_H))
}

/// Only ever these. Anything else from the pipe is ignored.
fn obey(player: &Player, size: &(AtomicU32, AtomicU32), start: &StartGate, line: &str) {
    let mut words = line.split_ascii_whitespace();
    let number = |word: Option<&str>| word.and_then(|w| w.parse::<f64>().ok()).filter(|n| n.is_finite());
    let _ = match words.next() {
        Some("pause") if start.asked(true) => player.set_paused(true),
        Some("play") if start.asked(false) => player.play(),
        Some("mute") => player.set_muted(true),
        Some("unmute") => player.set_muted(false),
        Some("seek") => number(words.next()).map_or(Ok(()), |by| player.seek_by(by)),
        Some("seekto") => number(words.next()).map_or(Ok(()), |to| player.seek_to_fraction(to / 100.0)),
        Some("seekat") => number(words.next()).map_or(Ok(()), |at| player.seek_to(at)),
        Some("volume") => number(words.next()).map_or(Ok(()), |v| player.set_volume(v)),
        Some("size") => {
            if let (Some(w), Some(h)) = (number(words.next()), number(words.next())) {
                size.0.store((w as u32).clamp(1, MAX_W), Ordering::Relaxed);
                size.1.store((h as u32).clamp(1, MAX_H), Ordering::Relaxed);
            }
            Ok(())
        }
        _ => Ok(()),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensible_lines_parse() {
        assert_eq!(parse_said("hello"), Some(Said::Hello));
        assert_eq!(parse_said("frame 1 640 360"), Some(Said::Frame { index: 1, w: 640, h: 360 }));
        let state = PlayState { position: 1.5, duration: 10.0, paused: true, volume: 50.0, muted: false, ended: true };
        assert_eq!(parse_said("state 1.5 10 1 50 0 1"), Some(Said::State(state)));
        assert_eq!(parse_said(&state.line()), Some(Said::State(state)), "what the player says, the app reads");
        assert_eq!(parse_said("novideo"), Some(Said::NoVideo));
        assert_eq!(parse_said("sound"), Some(Said::Sound));
    }

    #[test]
    fn a_player_cant_make_the_app_read_past_its_frames() {
        for line in ["frame 2 10 10", "frame 0 3841 10", "frame 0 10 2161", "frame 0 0 10", "frame 0 10 0", "frame 0 4294967295 4294967295", "frame -1 10 10", "frame 0 10"] {
            assert_eq!(parse_said(line), None, "{line}");
        }
    }

    #[test]
    fn nonsense_from_a_player_is_ignored() {
        for line in
            ["", "exec /bin/sh", "hello there", "state nan 1 0 1 0 0", "state inf 1 0 1 0 0", "state -1 1 0 1 0 0", "state 1 1 0", "state 1 1 2 1 0 0", "frame 0 10 10 extra", "state 1 1 0 1 0 0 0"]
        {
            assert_eq!(parse_said(line), None, "{line}");
        }
    }

    #[test]
    fn volume_from_a_player_stays_in_range() {
        let Some(Said::State(state)) = parse_said("state 0 0 0 900 0 0") else { panic!() };
        assert_eq!(state.volume, 100.0);
    }

    #[test]
    fn frames_keep_their_shape_and_fit() {
        assert_eq!(fit((1920.0, 1080.0), (640, 640)), (640, 360));
        assert_eq!(fit((1080.0, 1920.0), (640, 640)), (360, 640));
        assert_eq!(fit((7680.0, 4320.0), (7680, 4320)), (MAX_W, MAX_H), "never past the shared memory");
        assert_eq!(fit((10000.0, 1.0), (100, 100)), (100, 1), "never zero");
    }

    #[test]
    fn video_files_are_told_from_other_things() {
        assert!(looks_like_video(b"\0\0\0\x20ftypisom"));
        assert!(looks_like_video(&[0x1a, 0x45, 0xdf, 0xa3, 0]));
        assert!(looks_like_video(b"RIFF\0\0\0\0AVI LIST"));
        assert!(!looks_like_video(b"RIFF\0\0\0\0WAVEfmt "));
        assert!(looks_like_video(b"\0\0\0\x14ftypqt  "), "a .mov");
        assert!(looks_like_video(b"\0\0\0\x08wide\0\0\0\0mdat"), "an old .mov");
        assert!(!looks_like_video(b"\0\0\0\x18ftypheic"), "a phone photo");
        assert!(!looks_like_video(b"\0\0\0\x18ftypavif"));
        assert!(!looks_like_video(b"\0\0\0\x18ftypmif1"));
        assert!(!looks_like_video(b"FLV is a format, says this note"));
        assert!(!looks_like_video(b"The free software movement"), "words that look like atoms");
        assert!(!looks_like_video(b"Our wide range of goods"));
        assert!(!looks_like_video(b"\0\0\0\x18ftypcrx "), "a Canon raw photo");
        let mut stream = vec![0u8; 400];
        (stream[0], stream[188], stream[376]) = (0x47, 0x47, 0x47);
        assert!(looks_like_video(&stream), "a transport stream");
        stream[376] = 0;
        assert!(!looks_like_video(&stream), "a G here and there isn't one");
        assert!(!looks_like_video(b"just some words"));
        assert!(!looks_like_video(b""));
    }

    fn player(script: &str) -> (Child, File) {
        let (read, write) = pipe_with(PipeFlags::CLOEXEC).unwrap();
        let child = Command::new("sh").args(["-c", script]).stdout(Stdio::from(write)).stdin(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        (child, File::from(read))
    }

    fn cancel_fd() -> OwnedFd {
        rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK).unwrap()
    }

    fn cancel_after(cancel: &OwnedFd, wait: Duration) {
        let cancel = cancel.try_clone().unwrap();
        std::thread::spawn(move || {
            std::thread::sleep(wait);
            rustix::io::write(&cancel, &1u64.to_ne_bytes()).unwrap();
        });
    }

    /// Fails rather than hangs the test run if `watch` never returns.
    fn watched(script: &str, cancel: Option<Duration>) -> (Option<ExitStatus>, Vec<Said>, Duration) {
        let (tx, rx) = std::sync::mpsc::channel();
        let (child, said) = player(script);
        let token = cancel_fd();
        if let Some(wait) = cancel {
            cancel_after(&token, wait);
        }
        std::thread::spawn(move || {
            let start = Instant::now();
            let mut heard = Vec::new();
            let status = watch(child, said, &token, |s| heard.push(s));
            let _ = tx.send((status, heard, start.elapsed()));
        });
        rx.recv_timeout(Duration::from_secs(20)).expect("watch came back")
    }

    #[test]
    fn a_normal_exit_is_seen_with_its_code_and_everything_said() {
        let (status, heard, _) = watched("echo hello; echo frame 0 10 10; exit 8", None);
        assert_eq!(status.unwrap().code(), Some(8));
        assert!(heard.contains(&Said::Hello) && heard.contains(&Said::Frame { index: 0, w: 10, h: 10 }), "{heard:?}");
    }

    #[test]
    fn closing_its_output_and_carrying_on_doesnt_hide_a_player() {
        let (status, _, took) = watched("exec 1>&-; exec sleep 30", None);
        assert_eq!(status.unwrap().signal(), Some(libc::SIGKILL), "it has nothing left to do");
        assert!(took < Duration::from_secs(5));
    }

    #[test]
    fn cancelling_works_after_its_output_has_closed() {
        let (status, _, took) = watched("exec 1>&-; exec sleep 30", Some(Duration::from_millis(50)));
        assert!(status.is_none());
        assert!(took < Duration::from_secs(5));
    }

    #[test]
    fn cancelling_works_while_it_says_nothing() {
        let (status, _, took) = watched("exec sleep 30", Some(Duration::from_millis(50)));
        assert!(status.is_none());
        assert!(took < Duration::from_secs(5));
    }

    #[test]
    fn bytes_that_arent_text_are_skipped_and_it_keeps_listening() {
        let (status, heard, _) = watched("printf '\\377\\376\\n'; echo hello; exit 3", None);
        assert_eq!(status.unwrap().code(), Some(3));
        assert_eq!(heard, [Said::Hello]);
    }

    #[test]
    fn a_line_with_no_end_costs_nothing_and_later_lines_still_count() {
        // Half a gigabyte with no newline, then a real line. Memory is limited so this can't
        // pass by luck.
        let script = "ulimit -v 200000; head -c 500000000 /dev/zero; echo; echo hello; exit 3";
        let (status, heard, _) = watched(script, None);
        assert_eq!(status.unwrap().code(), Some(3));
        assert_eq!(heard, [Said::Hello]);
    }

    #[test]
    fn a_flood_is_cut_down_to_a_steady_rate_and_can_still_be_cancelled() {
        let (status, heard, took) = watched("yes 'frame 0 1 1'", Some(Duration::from_millis(500)));
        assert!(status.is_none());
        assert!(took < Duration::from_secs(5), "{took:?}");
        assert!(!heard.is_empty() && heard.len() < 150, "{} deliveries in half a second", heard.len());
    }

    #[test]
    fn endings_are_told_apart_even_through_bubblewrap() {
        const SANDBOX: i32 = 6;
        let exit = |code: i32| ExitStatus::from_raw(code << 8);
        assert_eq!(ending(exit(128 + libc::SIGSYS), true, SANDBOX), Ending::SandboxStopped, "how bubblewrap reports it");
        assert_eq!(ending(ExitStatus::from_raw(libc::SIGSYS), false, SANDBOX), Ending::SandboxStopped);
        assert_eq!(ending(exit(EXIT_NO_MPV), false, SANDBOX), Ending::NoMpv);
        assert_eq!(ending(exit(EXIT_CANT_PLAY), false, SANDBOX), Ending::PlayerFailed, "not the jail's fault");
        assert_eq!(ending(exit(SANDBOX), false, SANDBOX), Ending::NoSandbox);
        assert_eq!(ending(exit(1), false, SANDBOX), Ending::JailFailed);
        assert_eq!(ending(exit(128 + libc::SIGSEGV), false, SANDBOX), Ending::PlayerFailed, "a crash isn't the jail's fault");
        assert_eq!(ending(exit(0), true, SANDBOX), Ending::Other);
    }
}
