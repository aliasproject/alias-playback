//! A real player in another process: this test program runs a copy of itself as the helper,
//! the way an app does, without the jail (bubblewrap needs user namespaces, which CI's
//! containers don't give). It checks what the app sees: frames in shared memory, the state,
//! stopping on the last frame, playing again from the start, sound-only files, and files that
//! won't play.
//!
//! Needs `ffmpeg` to make the clips, and libmpv.

use std::fs::File;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use alias_playback::Options;
use alias_playback::helper::{self, PlayState, Remote, Said};

const HELPER_ARG: &str = "--playback-helper";
const SANDBOX_CODE: i32 = 6;

type Test = (&'static str, fn(&Path));

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some(HELPER_ARG) {
        helper::run(&args[1..], &Options::cpu(), SANDBOX_CODE, || true);
    }
    let tests: [Test; 7] = [
        ("a_video_draws_its_frames_and_stops_on_the_last", a_video_draws_its_frames_and_stops_on_the_last),
        ("play_after_the_end_starts_again", play_after_the_end_starts_again),
        ("a_new_size_redraws_the_frame_even_when_stopped", a_new_size_redraws_the_frame_even_when_stopped),
        ("sound_only_files_say_so_or_play_when_allowed", sound_only_files_say_so_or_play_when_allowed),
        ("a_file_that_isnt_media_cant_play", a_file_that_isnt_media_cant_play),
        ("the_last_files_position_and_duration_dont_linger", the_last_files_position_and_duration_dont_linger),
        ("an_answer_is_for_the_file_it_was_asked_about", an_answer_is_for_the_file_it_was_asked_about),
    ];
    if args.iter().any(|a| a == "--list") {
        for (name, _) in tests {
            println!("{name}: test");
        }
        return ExitCode::SUCCESS;
    }
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let dir = std::env::temp_dir().join(format!("alias-playback-helper-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a temporary folder");
    let mut failed = 0;
    for (name, test) in tests {
        if !filters.is_empty() && !filters.iter().any(|f| name.contains(f.as_str())) {
            continue;
        }
        let dir = dir.clone();
        match std::panic::catch_unwind(move || test(&dir)) {
            Ok(()) => println!("test {name} ... ok"),
            Err(_) => {
                println!("test {name} ... FAILED");
                failed += 1;
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

/// A clip made with FFmpeg from `source`, once per name.
fn clip(dir: &Path, name: &str, source: &[&str]) -> PathBuf {
    let path = dir.join(name);
    if !path.exists() {
        let status = Command::new("ffmpeg").args(["-nostdin", "-v", "error", "-y"]).args(source).arg(&path).status().expect("ffmpeg");
        assert!(status.success(), "ffmpeg made {name}");
    }
    path
}

/// Half a second of one colour, #208080, 10 frames a second, 64x36: about as short as a video
/// gets. Made from its own Y'CbCr (full range, BT.709), as the colour tests do, since FFmpeg's
/// conversion from RGB is a step or two out.
fn video(dir: &Path) -> PathBuf {
    let raw = dir.join("teal.yuv");
    let plane = |v: u8| vec![v; 64 * 36];
    std::fs::write(&raw, [plane(108), plane(139), plane(80)].concat().repeat(5)).expect("write");
    let raw = raw.to_string_lossy().into_owned();
    let tags = ["-color_range", "pc", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709"];
    let source = [&["-f", "rawvideo", "-pix_fmt", "yuv444p", "-s", "64x36", "-r", "10"][..], &tags, &["-i", &raw, "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"], &tags].concat();
    clip(dir, "teal.mp4", &source)
}

fn sound(dir: &Path) -> PathBuf {
    clip(dir, "tone.wav", &["-f", "lavfi", "-i", "sine=f=440:d=0.4"])
}

/// A started player, and everything it says as it says it.
struct Running {
    remote: Remote,
    frames: helper::Frames,
    heard: Receiver<Said>,
    cancel: OwnedFd,
    watcher: Option<std::thread::JoinHandle<Option<std::process::ExitStatus>>>,
}

impl Running {
    fn start(file: &Path, size: (u32, u32), sound: bool) -> Self {
        let mut command = Command::new(std::env::current_exe().expect("own path"));
        command.arg(HELPER_ARG);
        let started = helper::start(command, File::open(file).expect("the clip"), size, sound).unwrap_or_else(|e| panic!("started: {e:?}"));
        let cancel = rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).expect("eventfd");
        let watching = cancel.try_clone().expect("a copy");
        let (tx, heard) = channel();
        let (child, said) = (started.child, started.said);
        let watcher = std::thread::spawn(move || {
            helper::watch(child, said, &watching, |s| {
                let _ = tx.send(s);
            })
        });
        Self { remote: started.remote, frames: started.frames, heard, cancel, watcher: Some(watcher) }
    }

    /// Waits for something `wanted` picks, failing after five seconds.
    fn wait_for<T>(&self, what: &str, mut wanted: impl FnMut(Said) -> Option<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.heard.recv_timeout(left) {
                Ok(said) => {
                    if let Some(found) = wanted(said) {
                        return found;
                    }
                }
                Err(_) => panic!("never heard {what}"),
            }
        }
    }

    fn wait_for_state(&self, what: &str, wanted: impl Fn(&PlayState) -> bool) -> PlayState {
        self.wait_for(what, |s| match s {
            Said::State(state) if wanted(&state) => Some(state),
            _ => None,
        })
    }

    fn wait_for_frame(&self) -> (usize, u32, u32) {
        self.wait_for("a frame", |s| match s {
            Said::Frame { index, w, h } => Some((index, w, h)),
            _ => None,
        })
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = rustix::io::write(&self.cancel, &1u64.to_ne_bytes());
        if let Some(watcher) = self.watcher.take() {
            let _ = watcher.join();
        }
    }
}

fn a_video_draws_its_frames_and_stops_on_the_last(dir: &Path) {
    let mut player = Running::start(&video(dir), (320, 320), false);
    player.wait_for("hello", |s| (s == Said::Hello).then_some(()));
    player.remote.set_paused(false);
    let (index, w, h) = player.wait_for_frame();
    assert_eq!((w, h), (320, 180), "fitted to the size asked for, keeping its shape");
    let middle = player.frames.frame(index, w, h)[(h / 2 * w + w / 2) as usize] & 0xffffff;
    let channels = [(middle >> 16) as i32, (middle >> 8 & 0xff) as i32, (middle & 0xff) as i32];
    for (got, want) in channels.into_iter().zip([0x20, 0x80, 0x80]) {
        assert!((got - want).abs() <= 2, "the middle drew #{middle:06X}, not #208080");
    }
    let ended = player.wait_for_state("the end", |s| s.ended);
    assert!(ended.paused, "stopped, not closed");
    assert!(ended.duration > 0.4 && ended.duration < 0.6, "{ended:?}");
    // Still there to draw from: the player hasn't gone.
    std::thread::sleep(Duration::from_millis(300));
    while let Ok(said) = player.heard.try_recv() {
        assert!(!matches!(said, Said::CantPlay | Said::NoVideo), "{said:?}");
    }
    let _ = player.frames.frame(index, w, h);
}

fn play_after_the_end_starts_again(dir: &Path) {
    let mut player = Running::start(&video(dir), (64, 36), false);
    player.remote.set_paused(false);
    player.wait_for_state("the end", |s| s.ended);
    player.remote.set_paused(false);
    let again = player.wait_for_state("playing again", |s| !s.ended && !s.paused);
    assert!(again.position < 0.3, "from the start: {again:?}");
    player.wait_for_state("the end again", |s| s.ended);
}

fn a_new_size_redraws_the_frame_even_when_stopped(dir: &Path) {
    let mut player = Running::start(&video(dir), (64, 36), false);
    player.remote.set_paused(false);
    player.wait_for_state("the end", |s| s.ended);
    player.remote.set_size(128, 128);
    player.wait_for("a frame at the new size", |s| matches!(s, Said::Frame { w: 128, h: 72, .. }).then_some(()));
}

fn sound_only_files_say_so_or_play_when_allowed(dir: &Path) {
    let tone = sound(dir);
    let refused = Running::start(&tone, (64, 36), false);
    refused.wait_for("no video", |s| (s == Said::NoVideo).then_some(()));
    drop(refused);

    let mut player = Running::start(&tone, (64, 36), true);
    player.wait_for("sound", |s| (s == Said::Sound).then_some(()));
    player.remote.set_paused(false);
    let ended = player.wait_for_state("the end", |s| s.ended);
    assert!(ended.duration > 0.3, "{ended:?}");
}

fn a_file_that_isnt_media_cant_play(dir: &Path) {
    let junk = dir.join("junk.mp4");
    std::fs::write(&junk, b"\0\0\0\x20ftypisom but nothing after it").expect("write");
    let player = Running::start(&junk, (64, 36), false);
    player.wait_for("can't play", |s| (s == Said::CantPlay).then_some(()));
}

/// After a file is closed there's no position, duration or end, and the app hears they're
/// cleared rather than keeping the last file's.
fn the_last_files_position_and_duration_dont_linger(dir: &Path) {
    use alias_playback::{Event, Player, SwRender};
    let player = Player::new(&Options::cpu()).expect("libmpv");
    // libmpv's video output waits for a renderer before it opens a file with a picture.
    let _render = SwRender::new(&player).expect("a renderer");
    let mut duration = 0.0;
    player.load(&video(dir)).expect("load");
    let deadline = Instant::now() + Duration::from_secs(5);
    while duration == 0.0 && Instant::now() < deadline {
        if let Some(Event::Duration(d)) = player.wait_event(Duration::from_millis(50)) {
            duration = d;
        }
    }
    assert!(duration > 0.4, "the clip's duration arrived: {duration}");
    player.set_paused(false).expect("play");
    let deadline = Instant::now() + Duration::from_secs(5);
    while player.wait_event(Duration::from_millis(50)) != Some(Event::Ended(true)) {
        assert!(Instant::now() < deadline, "never reached the end");
    }
    player.command(&[b"stop"]).expect("stop");
    let deadline = Instant::now() + Duration::from_secs(5);
    let (mut duration_cleared, mut end_cleared) = (false, false);
    while !(duration_cleared && end_cleared) {
        assert!(Instant::now() < deadline, "duration back to 0: {duration_cleared}, end cleared: {end_cleared}");
        match player.wait_event(Duration::from_millis(50)) {
            Some(Event::Duration(0.0)) => duration_cleared = true,
            Some(Event::Ended(false)) => end_cleared = true,
            _ => {}
        }
    }
}

/// `ask` answers without waiting, and an answer about one file is never taken for the next:
/// loading another turns late answers away and drops untaken ones.
fn an_answer_is_for_the_file_it_was_asked_about(dir: &Path) {
    use alias_playback::{Event, Player};
    let player = Player::new(&Options::cpu()).expect("libmpv");
    let answered = |id: u32| {
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if player.wait_event(Duration::from_millis(50)) == Some(Event::Answered(id)) {
                return true;
            }
        }
        false
    };
    player.ask(c"volume", 1).expect("ask");
    assert!(answered(1), "an answer came");
    assert!(player.answer(1).is_some_and(|v| v.starts_with("100")), "the volume");
    assert_eq!(player.answer(1), None, "taken once");
    // Asked, then another file loaded before the answer is read: it's turned away.
    player.ask(c"volume", 2).expect("ask");
    player.load(&sound(dir)).expect("load");
    assert!(!answered(2), "a late answer about the last file");
    assert_eq!(player.answer(2), None);
    // Answered but never taken, then a load: dropped.
    player.ask(c"volume", 3).expect("ask");
    assert!(answered(3));
    player.load(&sound(dir)).expect("load");
    assert_eq!(player.answer(3), None, "dropped on load");
}
