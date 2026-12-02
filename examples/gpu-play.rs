//! The GPU helper prototype's measuring app (ALI-2358): plays a file through a GPU helper
//! player, jailed or not, takes its dmabufs as a compositor would (holding the newest frame,
//! giving the one before back), and prints what it cost.
//!
//! ```sh
//! cargo run --release --example gpu-play -- FILE [--jail] [--hwdec] [--size WxH] [--check] [--warm]
//! ```
//!
//! `--warm` starts the helper with no file, waits until it says it's ready, and only then
//! gives it the file: the first frame is timed from then, as if the app had started the
//! player before the user chose a file.
//!
//! `--check` reads the first frame back from its dmabuf and prints the middle pixel, which
//! shows the frames cross the processes whole and in the right colours.

use std::fs::File;
use std::os::fd::OwnedFd;
use std::process::Command;
use std::time::Instant;

use alias_playback::gpu::{Gpu, Plane, first_render_node};
use alias_playback::gpu_helper::{self, SLOTS, Said};
use alias_playback::{Audio, Hwdec, Options, RenderPath, Vendor, jail};

const HELPER_ARG: &str = "--gpu-helper";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some(HELPER_ARG) {
        // The decoding choice, then the size `start` adds.
        let hwdec = match args.get(1).map(String::as_str) {
            Some("nvidia") => Hwdec::For(Vendor::Nvidia),
            Some("amd") => Hwdec::For(Vendor::Amd),
            Some("intel") => Hwdec::For(Vendor::Intel),
            Some("apple") => Hwdec::For(Vendor::Apple),
            Some("other") => Hwdec::For(Vendor::Other),
            _ => Hwdec::Off,
        };
        let options = Options { render: RenderPath::Gpu, hwdec, audio: Audio::Off, cover_art: false, start_paused: true };
        gpu_helper::run(&args[2..], &options, 6, jail::lock_down_gpu_helper);
    }
    let file = args.first().expect("a file to play").clone();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let size = args.iter().position(|a| a == "--size").and_then(|i| args.get(i + 1)).and_then(|s| s.split_once('x')).map_or((1920, 1080), |(w, h)| (w.parse().unwrap(), h.parse().unwrap()));

    let node = first_render_node().expect("a render node");
    let vendor = alias_playback::gpu::vendor(&node);
    let checker = flag("--check").then(|| Gpu::new(node.try_clone().expect("a copy")).expect("OpenGL for the check"));
    let exe = jail::own_exe().expect("own path");
    let mut command = if flag("--jail") {
        let mut command = Command::new("bwrap");
        command.args(jail::gpu_arguments(&exe, vendor, None)).arg(HELPER_ARG);
        command
    } else {
        let mut command = Command::new(&exe);
        command.arg(HELPER_ARG);
        command
    };
    // The card's maker, found at run time: the helper decodes the way that maker's cards do,
    // and its jail lets through only that maker's devices.
    let name = match vendor {
        Vendor::Nvidia => "nvidia",
        Vendor::Amd => "amd",
        Vendor::Intel => "intel",
        Vendor::Apple => "apple",
        Vendor::Other => "other",
    };
    command.arg(if flag("--hwdec") { name } else { "software" });
    let debug = std::env::var_os("GPU_PLAY_DEBUG").is_some();
    let mut start = Instant::now();
    let mut started = if flag("--warm") {
        let started = gpu_helper::start_warm(command, node, size, debug).expect("the helper");
        loop {
            match gpu_helper::receive(&started.socket) {
                Ok(Some((text, _))) if text == "hello" => break,
                Ok(Some(_)) => {}
                _ => panic!("the helper ended while warming up"),
            }
        }
        println!("warm after {:.0} ms", start.elapsed().as_secs_f64() * 1000.0);
        start = Instant::now();
        gpu_helper::load(&started.socket, &File::open(&file).expect("the file")).expect("load");
        started
    } else {
        gpu_helper::start(command, File::open(&file).expect("the file"), node, size, debug).expect("the helper")
    };
    if gpu_helper::send(&started.socket, "play", &[]).is_err() {
        // Gone before it could be told to play: say how it ended.
        println!("the helper ended at once: {:?}", started.child.wait());
        return;
    }
    let mut buffers: [Option<(Said, Vec<OwnedFd>)>; SLOTS] = [None, None, None];
    let (mut frames, mut first_frame, mut shown): (u64, Option<f64>, Option<usize>) = (0, None, None);
    let (mut dropped, mut state, mut decoder) = ((0, 0), None, String::from("?"));
    while let Ok(Some((text, fds))) = gpu_helper::receive(&started.socket) {
        if std::env::var_os("GPU_PLAY_DEBUG").is_some() {
            eprintln!("{:6.0} ms < {text}", start.elapsed().as_secs_f64() * 1000.0);
        }
        match gpu_helper::parse_said(&text) {
            Some(said @ Said::Buffer { slot, .. }) if fds.len() == 1 => buffers[slot] = Some((said, fds)),
            Some(Said::Buffer { .. }) => {}
            Some(Said::Frame { slot }) if buffers[slot].is_some() => {
                frames += 1;
                if first_frame.is_none() {
                    first_frame = Some(start.elapsed().as_secs_f64() * 1000.0);
                    if let (Some(gpu), Some((Said::Buffer { width, height, modifier, stride, offset, .. }, fds))) = (&checker, &buffers[slot]) {
                        let planes = [Plane { fd: fds[0].try_clone().expect("a copy"), stride: *stride, offset: *offset }];
                        let pixels = gpu.read_dmabuf(*width, *height, *modifier, &planes).expect("read back");
                        let middle = pixels[(*height / 2 * *width + *width / 2) as usize];
                        println!("first frame {width}x{height}, modifier {modifier:#x}, middle #{middle:06X}");
                    }
                }
                // A compositor gives the last buffer back once the new one is on screen.
                if let Some(old) = shown.replace(slot) {
                    let _ = gpu_helper::send(&started.socket, &format!("release {old}"), &[]);
                }
            }
            Some(Said::Dropped { decoder, late }) => dropped = (decoder, late),
            Some(Said::Decoder(name)) => decoder = name,
            Some(Said::State(s)) => {
                state = Some(s);
                if s.ended {
                    break;
                }
            }
            Some(Said::CantPlay) | Some(Said::NoVideo) => {
                println!("{text}");
                break;
            }
            _ => {}
        }
    }
    let wall = start.elapsed().as_secs_f64();
    // The helper and anything under it (bubblewrap's own processes when jailed), read from
    // /proc before it goes: a jailed helper isn't this process's child to wait for.
    let (cpu, rss_kb) = usage_below(started.child.id());
    drop(buffers);
    drop(started.socket);
    let status = started.child.wait();
    if state.is_none_or(|s| !s.ended) {
        println!("the helper ended before the clip did: {status:?}");
    }
    let duration = state.map_or(0.0, |s| s.duration);
    println!(
        "{file}: {decoder}, {frames} frames in {wall:.2} s (clip {duration:.2} s), first frame {:.0} ms, dropped {} decoder + {} late, helper CPU {cpu:.2} s, helper peak RSS {} MB",
        first_frame.unwrap_or(f64::NAN),
        dropped.0,
        dropped.1,
        rss_kb / 1024
    );
}

/// CPU seconds and the largest peak RSS (KB) of `pid` and every process below it.
fn usage_below(pid: u32) -> (f64, u64) {
    // SAFETY: a plain query.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    let (mut cpu, mut rss) = (0.0, 0);
    let mut queue = vec![pid];
    while let Some(pid) = queue.pop() {
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            let fields: Vec<&str> = stat.rsplit_once(')').map_or("", |r| r.1).split_whitespace().collect();
            let n = |i: usize| fields.get(i).and_then(|f| f.parse::<f64>().ok()).unwrap_or(0.0);
            // utime, stime, cutime, cstime: fields 14 to 17, here 11 to 14 after the name.
            cpu += (n(11) + n(12) + n(13) + n(14)) / ticks;
        }
        if let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) {
            let hwm = status.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|v| v.trim().trim_end_matches(" kB").parse::<u64>().ok()).unwrap_or(0);
            rss = rss.max(hwm);
        }
        for task in std::fs::read_dir(format!("/proc/{pid}/task")).into_iter().flatten().flatten() {
            if let Ok(children) = std::fs::read_to_string(task.path().join("children")) {
                queue.extend(children.split_whitespace().filter_map(|c| c.parse::<u32>().ok()));
            }
        }
    }
    (cpu, rss)
}
