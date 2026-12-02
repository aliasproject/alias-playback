//! A libmpv player: setting it up, telling it what to do, and hearing what it does.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::fd::RawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::ffi::{self, Library};
use crate::options::{self, Options};

/// What went wrong, in libmpv's words where it gave some.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Load(ffi::LoadError),
    /// A libmpv call failed: what was being done, and libmpv's reason.
    Mpv {
        doing: String,
        reason: String,
    },
    /// A name or value had a zero byte in it, which C strings can't hold.
    Nul,
    /// A frame buffer too small for the size asked for, or not aligned as libmpv needs.
    Buffer,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Load(e) => e.fmt(f),
            Self::Mpv { doing, reason } => write!(f, "{doing}: {reason}"),
            Self::Nul => write!(f, "a zero byte in a name or value"),
            Self::Buffer => write!(f, "the frame buffer doesn't fit the size asked for"),
        }
    }
}

impl std::error::Error for Error {}

impl From<ffi::LoadError> for Error {
    fn from(e: ffi::LoadError) -> Self {
        Self::Load(e)
    }
}

/// Something the player did. Property changes arrive once on starting to watch them and then
/// whenever they change, so an app that applies each one is always in step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// A file has been opened. `video` says whether it has a picture to draw: a music file's
    /// cover art counts when cover art is on.
    Loaded {
        video: bool,
    },
    /// The file couldn't be played.
    Failed,
    /// Seconds from the start.
    Position(f64),
    /// Seconds, or 0 while it isn't known.
    Duration(f64),
    Paused(bool),
    /// 0 to 100.
    Volume(f64),
    Muted(bool),
    /// `true` once it has stopped on its last frame, and `false` when it leaves it.
    Ended(bool),
    /// The picture's size or format changed, the first frame included.
    VideoChanged,
    /// Playing again after loading or a seek.
    Restarted,
    /// The picture's width and height as shown, each on its own, or 0 while there's none.
    /// Watched rather than asked for: asking waits on libmpv's core, which a render thread
    /// mustn't do while the core may be waiting for it to draw.
    Width(f64),
    Height(f64),
    /// How the video is being decoded: a hardware decoder's name, such as `nvdec` or `vaapi`,
    /// `software`, or `None` while nothing is decoding.
    Decoder(Option<&'static str>),
    /// Frames dropped by the decoder, and frames the video output showed late.
    DecoderDrops(u64),
    LateFrames(u64),
    /// libmpv turned down something it was asked to do. Requests return before libmpv has
    /// done them, so a refusal comes here.
    Refused(Request),
    /// The answer to `Player::ask` with this id is ready: take it with `Player::answer`.
    Answered(u32),
    /// The player is shutting down.
    Shutdown,
}

/// What a refused request was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Command,
    Load,
    Pause,
    Seek,
    Volume,
    Mute,
}

impl Request {
    const ALL: [Request; 6] = [Request::Command, Request::Load, Request::Pause, Request::Seek, Request::Volume, Request::Mute];
}

/// The number libmpv hands back with a reply. The watched properties use 1 and up. Replies
/// carry a kind in the top 4 bits: a request's has its `Request` below; an `ask`'s has the
/// file's generation (bits 32 to 59) and the caller's id (the low 32).
const TAG_SHIFT: u32 = 60;
const REQUEST: u64 = 1 << TAG_SHIFT;
const ASK: u64 = 2 << TAG_SHIFT;
/// The internal ask for `vid`, which says whether a loaded file has a picture.
const ASK_VIDEO: u64 = 3 << TAG_SHIFT;
const GENERATION_MASK: u64 = (1 << 28) - 1;
/// The most answers kept untaken: beyond this, an answer is dropped and `answer` gives
/// `None`.
const MAX_ANSWERS: usize = 64;

/// The properties every app watches, by the number libmpv hands back with each change.
const WATCHED: &[(&CStr, c_int)] = &[
    (c"time-pos", ffi::FORMAT_DOUBLE),
    (c"duration", ffi::FORMAT_DOUBLE),
    (c"pause", ffi::FORMAT_FLAG),
    (c"volume", ffi::FORMAT_DOUBLE),
    (c"mute", ffi::FORMAT_FLAG),
    (c"eof-reached", ffi::FORMAT_FLAG),
    (c"dwidth", ffi::FORMAT_DOUBLE),
    (c"dheight", ffi::FORMAT_DOUBLE),
    (c"hwdec-current", ffi::FORMAT_STRING),
    (c"frame-drop-count", ffi::FORMAT_DOUBLE),
    (c"vo-delayed-frame-count", ffi::FORMAT_DOUBLE),
];

/// libmpv's decoder names, as names that last: one not listed is still hardware decoding.
fn decoder_name(name: &str) -> &'static str {
    const KNOWN: &[&str] = &["nvdec", "nvdec-copy", "cuda", "cuda-copy", "vaapi", "vaapi-copy", "v4l2m2m", "v4l2m2m-copy", "vulkan", "vulkan-copy", "drm", "drm-copy", "vdpau", "vdpau-copy"];
    match name {
        "" | "no" => "software",
        _ => KNOWN.iter().find(|known| **known == name).copied().unwrap_or("hardware"),
    }
}

type Wakeup = Box<dyn Fn() + Send + Sync>;
type LogSink = Box<dyn Fn(&str, &str) + Send + Sync>;

/// The handle itself. It's destroyed when the last owner goes, so a render context, which
/// holds one, is always freed before it.
pub(crate) struct Core {
    pub(crate) lib: &'static Library,
    pub(crate) handle: ffi::Handle,
    /// Only one thread may wait for events at a time, and an event's data lasts until the
    /// next wait, so waiting and reading happen under this.
    events: Mutex<()>,
    /// Every wakeup callback ever set, kept until the handle is gone, as libmpv may still be
    /// running one when it's replaced. Boxed twice so libmpv's pointer, to the inner box, stays
    /// put when the list grows.
    #[allow(clippy::vec_box)]
    wakeups: Mutex<Vec<Box<Wakeup>>>,
    /// Where libmpv's own log lines go, once asked for: for diagnosing a player that can't
    /// write a log file anywhere, such as a jailed one.
    log: Mutex<Option<LogSink>>,
    /// Answers to `ask`, until they're taken.
    answers: Mutex<HashMap<u32, Option<String>>>,
    /// Counts load requests. An answer asked for before the latest load request is turned
    /// away. Changed only with `answers` locked, so a load and an answer don't interleave.
    generation: AtomicU64,
    /// Whether the file has stopped on its last frame, as last watched, for `play`.
    ended: AtomicBool,
}

// SAFETY: libmpv's client API may be called from any thread, and the one call that mustn't
// run on two at once, waiting for events, is behind `events`.
unsafe impl Send for Core {}
// SAFETY: as above.
unsafe impl Sync for Core {}

impl Drop for Core {
    fn drop(&mut self) {
        // SAFETY: the handle is live and nothing else owns it. Every render context held an
        // `Arc` of this, so they've all been freed. After this, no callback runs.
        unsafe { (self.lib.terminate_destroy)(self.handle) };
    }
}

/// A libmpv player. Cheap to clone: every clone is the same player, and it stops when the
/// last one is dropped.
#[derive(Clone)]
pub struct Player {
    pub(crate) core: Arc<Core>,
}

impl Player {
    /// A player set up with `options` and the colour settings for its path, watching the
    /// properties behind `Event`. Nothing is loaded yet.
    pub fn new(options: &Options) -> Result<Self, Error> {
        let lib = Library::get()?;
        // SAFETY: no preconditions, and the result is checked.
        let handle = unsafe { (lib.create)() };
        if handle.is_null() {
            return Err(Error::Mpv { doing: "starting libmpv".into(), reason: "out of memory".into() });
        }
        let core = Core {
            lib,
            handle,
            events: Mutex::new(()),
            wakeups: Mutex::new(Vec::new()),
            log: Mutex::new(None),
            answers: Mutex::new(HashMap::new()),
            generation: AtomicU64::new(0),
            ended: AtomicBool::new(false),
        };
        for (name, value) in options.pairs() {
            core.set_option(name, value)?;
        }
        // Best effort from here: each of these only matters on a libmpv that has it.
        for (name, value) in options::colour(options.render) {
            let _ = core.set_option(name, value);
        }
        for name in options::BUILT_IN_SCRIPTS {
            let _ = core.set_option(name, "no");
        }
        // SAFETY: a live handle, initialized once.
        let code = unsafe { (lib.initialize)(handle) };
        if code < 0 {
            return Err(Error::Mpv { doing: "starting libmpv".into(), reason: lib.describe(code) });
        }
        for (i, (name, format)) in WATCHED.iter().enumerate() {
            // SAFETY: a live handle, a terminated name and a format libmpv knows.
            let code = unsafe { (lib.observe_property)(handle, i as u64 + 1, name.as_ptr(), *format) };
            if code < 0 {
                return Err(Error::Mpv { doing: format!("watching {}", name.to_string_lossy()), reason: lib.describe(code) });
            }
        }
        Ok(Self { core: Arc::new(core) })
    }

    /// Runs a command, such as `["seek", "5", "relative"]`. Each word is passed as it is,
    /// so a file name needs no quoting.
    ///
    /// Requests (this, loading, pause, seeking, volume and mute) return once libmpv has them,
    /// without waiting for libmpv's core: a thread that draws can't wait on the core, which
    /// may be waiting for it to draw. One libmpv then turns down comes as `Event::Refused`.
    pub fn command(&self, words: &[&[u8]]) -> Result<(), Error> {
        self.request(Request::Command, words)
    }

    fn request(&self, kind: Request, words: &[&[u8]]) -> Result<(), Error> {
        // A new file: answers about the last one, taken or not, are gone, and late ones are
        // turned away.
        if kind == Request::Load {
            let mut answers = self.core.answers.lock().unwrap_or_else(|e| e.into_inner());
            self.core.generation.fetch_add(1, Ordering::Relaxed);
            answers.clear();
        }
        let owned = words.iter().map(|w| CString::new(*w).map_err(|_| Error::Nul)).collect::<Result<Vec<_>, _>>()?;
        let mut pointers: Vec<*const c_char> = owned.iter().map(|w| w.as_ptr()).chain([std::ptr::null()]).collect();
        // SAFETY: a live handle and a null-terminated list of strings that outlive the call;
        // libmpv copies them.
        let code = unsafe { (self.core.lib.command_async)(self.core.handle, REQUEST + kind as u64, pointers.as_mut_ptr()) };
        if code < 0 {
            let doing = words.iter().map(|w| String::from_utf8_lossy(w)).collect::<Vec<_>>().join(" ");
            return Err(Error::Mpv { doing, reason: self.core.lib.describe(code) });
        }
        Ok(())
    }

    /// Asks for a property as text without waiting: `Event::Answered(id)` says the answer is
    /// ready, and `answer(id)` takes it. For a thread that draws, which mustn't wait on
    /// libmpv's core.
    ///
    /// An answer asked for before a later load request is turned away. One asked for after a
    /// load request but before libmpv has opened that file can still be about the last
    /// file: ask about a file once `Event::Loaded` has come.
    pub fn ask(&self, name: &CStr, id: u32) -> Result<(), Error> {
        // SAFETY: a live handle and a terminated name; libmpv copies it.
        let generation = self.core.generation.load(Ordering::Relaxed) & GENERATION_MASK;
        let code = unsafe { (self.core.lib.get_property_async)(self.core.handle, ASK | generation << 32 | u64::from(id), name.as_ptr(), ffi::FORMAT_STRING) };
        self.check(code, name)
    }

    /// The answer to `ask` with `id`, once `Event::Answered(id)` has come: `None` if the
    /// property wasn't available, or it was already taken.
    pub fn answer(&self, id: u32) -> Option<String> {
        self.core.answers.lock().unwrap_or_else(|e| e.into_inner()).remove(&id).flatten()
    }

    /// Opens a file, in place of whatever was playing. Always as a file: a relative path
    /// such as `http://host/x` or `edl://...` is a file of that name in the current folder,
    /// not something for libmpv to fetch or build.
    pub fn load(&self, path: &Path) -> Result<(), Error> {
        self.request(Request::Load, &[b"loadfile", as_file(path).as_os_str().as_bytes()])
    }

    /// Opens a file this process has open, for a player that can't see the file system.
    pub fn load_fd(&self, fd: RawFd) -> Result<(), Error> {
        self.request(Request::Load, &[b"loadfile", format!("fd://{fd}").as_bytes()])
    }

    pub fn set_paused(&self, paused: bool) -> Result<(), Error> {
        self.request(Request::Pause, &[b"set", b"pause", if paused { b"yes" } else { b"no" }])
    }

    /// Plays, from the start if it had stopped on its last frame: what a play button does.
    pub fn play(&self) -> Result<(), Error> {
        // As last watched: asking would wait on the core. Requests run in order, so the
        // seek comes before the unpause.
        if self.core.ended.load(Ordering::Relaxed) {
            self.request(Request::Seek, &[b"seek", b"0", b"absolute"])?;
        }
        self.set_paused(false)
    }

    pub fn seek_by(&self, seconds: f64) -> Result<(), Error> {
        self.request(Request::Seek, &[b"seek", format!("{seconds:.3}").as_bytes(), b"relative"])
    }

    pub fn seek_to(&self, seconds: f64) -> Result<(), Error> {
        self.request(Request::Seek, &[b"seek", format!("{:.3}", seconds.max(0.0)).as_bytes(), b"absolute"])
    }

    /// To a share of the way through, from 0 to 1.
    pub fn seek_to_fraction(&self, fraction: f64) -> Result<(), Error> {
        self.request(Request::Seek, &[b"seek", format!("{:.3}", fraction.clamp(0.0, 1.0) * 100.0).as_bytes(), b"absolute-percent"])
    }

    /// 0 to 100.
    pub fn set_volume(&self, volume: f64) -> Result<(), Error> {
        self.request(Request::Volume, &[b"set", b"volume", format!("{:.3}", volume.clamp(0.0, 100.0)).as_bytes()])
    }

    pub fn set_muted(&self, muted: bool) -> Result<(), Error> {
        self.request(Request::Mute, &[b"set", b"mute", if muted { b"yes" } else { b"no" }])
    }

    /// A property as text, or `None` if it isn't available now. This waits on libmpv's core:
    /// a thread that draws uses `ask` instead.
    pub fn get(&self, name: &CStr) -> Option<String> {
        // SAFETY: a live handle and a terminated name. libmpv's string is copied, then freed
        // as it asks.
        unsafe {
            let raw = (self.core.lib.get_property_string)(self.core.handle, name.as_ptr());
            if raw.is_null() {
                return None;
            }
            let text = CStr::from_ptr(raw).to_string_lossy().into_owned();
            (self.core.lib.free)(raw as *mut c_void);
            Some(text)
        }
    }

    pub fn double(&self, name: &CStr) -> Option<f64> {
        let mut value = 0.0f64;
        // SAFETY: a live handle, and a double for a double.
        let code = unsafe { (self.core.lib.get_property)(self.core.handle, name.as_ptr(), ffi::FORMAT_DOUBLE, &mut value as *mut f64 as *mut c_void) };
        (code >= 0).then_some(value)
    }

    pub fn flag(&self, name: &CStr) -> Option<bool> {
        let mut value: c_int = 0;
        // SAFETY: a live handle, and an int for a flag.
        let code = unsafe { (self.core.lib.get_property)(self.core.handle, name.as_ptr(), ffi::FORMAT_FLAG, &mut value as *mut c_int as *mut c_void) };
        (code >= 0).then_some(value != 0)
    }

    fn check(&self, code: c_int, name: &CStr) -> Result<(), Error> {
        if code < 0 {
            return Err(Error::Mpv { doing: format!("asking for {}", name.to_string_lossy()), reason: self.core.lib.describe(code) });
        }
        Ok(())
    }

    /// Calls `wake` whenever there are events to read, from one of libmpv's threads. It
    /// should only wake the thread that reads them. It replaces any earlier one.
    pub fn on_wakeup(&self, wake: impl Fn() + Send + Sync + 'static) {
        let boxed: Box<Wakeup> = Box::new(Box::new(wake));
        let data = &*boxed as *const Wakeup as *mut c_void;
        let mut wakeups = self.core.wakeups.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a live handle. `data` points into a box kept until the handle is destroyed.
        unsafe { (self.core.lib.set_wakeup_callback)(self.core.handle, Some(call_wakeup), data) };
        wakeups.push(boxed);
    }

    /// Hands libmpv's log lines at `level` and above (`"warn"`, `"info"`, `"v"`) to `sink`, as
    /// its module and text, from the thread that reads events.
    pub fn on_log(&self, level: &CStr, sink: impl Fn(&str, &str) + Send + Sync + 'static) {
        *self.core.log.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(sink));
        // SAFETY: a live handle and a terminated level name.
        unsafe { (self.core.lib.request_log_messages)(self.core.handle, level.as_ptr()) };
    }

    /// The next event if there is one, without waiting.
    pub fn next_event(&self) -> Option<Event> {
        self.wait_event(Duration::ZERO)
    }

    /// The next event, waiting up to `timeout` for one. Events this crate has no use for are
    /// skipped.
    pub fn wait_event(&self, timeout: Duration) -> Option<Event> {
        let _reading = self.core.events.lock().unwrap_or_else(|e| e.into_inner());
        let mut wait = timeout.as_secs_f64();
        loop {
            // SAFETY: a live handle, and only this thread is waiting, by the lock.
            let event = unsafe { &*(self.core.lib.wait_event)(self.core.handle, wait) };
            if event.id == ffi::EVENT_NONE {
                return None;
            }
            // An event was there, so anything after it is already queued.
            wait = 0.0;
            // SAFETY: the event and its data are libmpv's until the next wait, and are only
            // read here, under the lock.
            if let Some(found) = unsafe { self.translate(event) } {
                return Some(found);
            }
        }
    }

    /// # Safety
    /// `event` must be the one libmpv just returned, read before the next wait.
    unsafe fn translate(&self, event: &ffi::Event) -> Option<Event> {
        match event.id {
            ffi::EVENT_SHUTDOWN => Some(Event::Shutdown),
            // Whether it has a picture is asked for without waiting, and `Loaded` comes with
            // the answer.
            ffi::EVENT_FILE_LOADED => {
                // SAFETY: a live handle and a terminated name.
                let generation = self.core.generation.load(Ordering::Relaxed) & GENERATION_MASK;
                let code = unsafe { (self.core.lib.get_property_async)(self.core.handle, ASK_VIDEO | generation << 32, c"vid".as_ptr(), ffi::FORMAT_STRING) };
                (code < 0).then_some(Event::Loaded { video: false })
            }
            ffi::EVENT_GET_PROPERTY_REPLY => {
                // SAFETY: a reply's data is a property struct, as the caller says.
                let text = unsafe { reply_text(event) };
                let mut answers = self.core.answers.lock().unwrap_or_else(|e| e.into_inner());
                // Asked for before the latest load request: about a file that's going.
                if (event.userdata >> 32) & GENERATION_MASK != self.core.generation.load(Ordering::Relaxed) & GENERATION_MASK {
                    return None;
                }
                match event.userdata >> TAG_SHIFT {
                    tag if tag == ASK_VIDEO >> TAG_SHIFT => return Some(Event::Loaded { video: text.is_some_and(|v| v != "no") }),
                    tag if tag == ASK >> TAG_SHIFT => {}
                    _ => return None,
                }
                let id = event.userdata as u32;
                if answers.len() < MAX_ANSWERS || answers.contains_key(&id) {
                    answers.insert(id, text);
                }
                Some(Event::Answered(id))
            }
            ffi::EVENT_COMMAND_REPLY | ffi::EVENT_SET_PROPERTY_REPLY => {
                let kind = (event.userdata >> TAG_SHIFT == REQUEST >> TAG_SHIFT).then(|| Request::ALL.get((event.userdata & 0xff) as usize).copied()).flatten()?;
                (event.error < 0).then_some(Event::Refused(kind))
            }
            ffi::EVENT_END_FILE => {
                // SAFETY: an end-file event's data is an end-file struct, as the caller says.
                let end = unsafe { &*(event.data as *const ffi::EventEndFile) };
                (end.reason == ffi::END_FILE_ERROR).then_some(Event::Failed)
            }
            ffi::EVENT_VIDEO_RECONFIG => Some(Event::VideoChanged),
            ffi::EVENT_LOG_MESSAGE => {
                // SAFETY: a log event's data is a log struct with terminated strings, as the
                // caller says.
                let message = unsafe { &*(event.data as *const ffi::EventLogMessage) };
                if let Some(sink) = self.core.log.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                    let text = |p: *const c_char| if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() };
                    sink(&text(message.prefix), text(message.text).trim_end());
                }
                None
            }
            ffi::EVENT_PLAYBACK_RESTART => Some(Event::Restarted),
            ffi::EVENT_PROPERTY_CHANGE => {
                // SAFETY: a property event's data is a property struct, as the caller says.
                let property = unsafe { &*(event.data as *const ffi::EventProperty) };
                let index = usize::try_from(event.userdata).ok()?.checked_sub(1)?;
                // No data while a property isn't available: no file open, or a file whose
                // length isn't known. The position and duration go back to 0 then, and the end
                // to not reached, so the last file's don't linger. Pause, volume and mute are
                // always available.
                if property.data.is_null() || property.format == ffi::FORMAT_NONE {
                    return match index {
                        0 => Some(Event::Position(0.0)),
                        1 => Some(Event::Duration(0.0)),
                        5 => {
                            self.core.ended.store(false, Ordering::Relaxed);
                            Some(Event::Ended(false))
                        }
                        6 => Some(Event::Width(0.0)),
                        7 => Some(Event::Height(0.0)),
                        8 => Some(Event::Decoder(None)),
                        9 => Some(Event::DecoderDrops(0)),
                        10 => Some(Event::LateFrames(0)),
                        _ => None,
                    };
                }
                let (_, format) = WATCHED.get(index)?;
                if property.format != *format {
                    return None;
                }
                if *format == ffi::FORMAT_STRING {
                    // SAFETY: a string property's data points at a terminated string, libmpv's
                    // until the next wait.
                    let text = unsafe { *(property.data as *const *const c_char) };
                    let name = if text.is_null() { String::new() } else { unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned() };
                    return (index == 8).then(|| Event::Decoder(Some(decoder_name(&name))));
                }
                // SAFETY: the format says what the data is, and it was checked above.
                let (double, flag) = unsafe {
                    match *format {
                        ffi::FORMAT_DOUBLE => (*(property.data as *const f64), false),
                        _ => (0.0, *(property.data as *const c_int) != 0),
                    }
                };
                let number = || double.is_finite().then_some(double.max(0.0));
                match index {
                    0 => number().map(Event::Position),
                    1 => number().map(Event::Duration),
                    2 => Some(Event::Paused(flag)),
                    3 => number().map(|v| Event::Volume(v.min(100.0))),
                    4 => Some(Event::Muted(flag)),
                    5 => {
                        self.core.ended.store(flag, Ordering::Relaxed);
                        Some(Event::Ended(flag))
                    }
                    6 => number().map(Event::Width),
                    7 => number().map(Event::Height),
                    9 => number().map(|n| Event::DecoderDrops(n as u64)),
                    10 => number().map(|n| Event::LateFrames(n as u64)),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// A property reply's value as text: `None` if it failed or the property wasn't available.
///
/// # Safety
/// `event` must be a get-property reply libmpv just returned, read before the next wait.
unsafe fn reply_text(event: &ffi::Event) -> Option<String> {
    if event.error < 0 || event.data.is_null() {
        return None;
    }
    // SAFETY: a reply's data is a property struct; a string's data points at a pointer to a
    // terminated string, libmpv's until the next wait. It's copied here.
    unsafe {
        let property = &*(event.data as *const ffi::EventProperty);
        if property.format != ffi::FORMAT_STRING || property.data.is_null() {
            return None;
        }
        let text = *(property.data as *const *const c_char);
        (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy().into_owned())
    }
}

/// `path`, starting with `/` or `./`, which libmpv only ever reads as a file.
fn as_file(path: &Path) -> std::borrow::Cow<'_, Path> {
    if path.is_absolute() { std::borrow::Cow::Borrowed(path) } else { std::borrow::Cow::Owned(Path::new(".").join(path)) }
}

unsafe extern "C" fn call_wakeup(data: *mut c_void) {
    // SAFETY: `data` is a `Wakeup` that `on_wakeup` keeps alive until the handle is destroyed.
    unsafe { (*(data as *const Wakeup))() };
}

impl Core {
    pub(crate) fn set_option(&self, name: &str, value: &str) -> Result<(), Error> {
        let (cname, cvalue) = (CString::new(name).map_err(|_| Error::Nul)?, CString::new(value).map_err(|_| Error::Nul)?);
        // SAFETY: a live handle that hasn't been initialized, which is when mpv takes options.
        let code = unsafe { (self.lib.set_option_string)(self.handle, cname.as_ptr(), cvalue.as_ptr()) };
        if code < 0 {
            return Err(Error::Mpv { doing: format!("setting {name}={value}"), reason: self.lib.describe(code) });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_always_read_as_a_file() {
        assert_eq!(as_file(Path::new("/v/a.mkv")), Path::new("/v/a.mkv"));
        assert_eq!(as_file(Path::new("http://host/x")).as_os_str(), "./http://host/x");
        assert_eq!(as_file(Path::new("edl://a;b")).as_os_str(), "./edl://a;b");
        assert_eq!(as_file(Path::new("a.mkv")).as_os_str(), "./a.mkv");
    }
}
