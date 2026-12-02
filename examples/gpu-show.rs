//! The GPU helper prototype shown on a real compositor (ALI-2358): a window whose frames are
//! the helper's dmabufs, attached through `linux-dmabuf`, given back to the helper when the
//! compositor releases them. Measures what `gpu-play` does, end to end.
//!
//! ```sh
//! WAYLAND_DISPLAY=... cargo run --release --example gpu-show -- FILE [--jail] [--hwdec] [--size WxH]
//! ```
//!
//! Run it in a private headless weston for measuring, never on someone's live session.

use std::fs::File;
use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::process::Command;
use std::sync::mpsc;
use std::time::Instant;

use alias_playback::gpu::first_render_node;
use alias_playback::gpu_helper::{self, SLOTS, Said};
use alias_playback::{Audio, Hwdec, Options, RenderPath, Vendor, jail};
use rustix::event::{PollFd, PollFlags, poll};
use wayland_client::protocol::{wl_buffer, wl_compositor, wl_registry, wl_surface};
use wayland_client::{Connection, Dispatch, QueueHandle, delegate_noop};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{zwp_linux_buffer_params_v1, zwp_linux_dmabuf_v1};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

const HELPER_ARG: &str = "--gpu-helper";

#[derive(Default)]
struct App {
    compositor: Option<wl_compositor::WlCompositor>,
    dmabuf: Option<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1>,
    wm: Option<xdg_wm_base::XdgWmBase>,
    configured: bool,
    released: Vec<usize>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some(HELPER_ARG) {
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
    let size: (u32, u32) =
        args.iter().position(|a| a == "--size").and_then(|i| args.get(i + 1)).and_then(|s| s.split_once('x')).map_or((1920, 1080), |(w, h)| (w.parse().unwrap(), h.parse().unwrap()));
    let start = Instant::now();

    let connection = Connection::connect_to_env().expect("a Wayland compositor");
    let mut queue = connection.new_event_queue();
    let qh = queue.handle();
    connection.display().get_registry(&qh, ());
    let mut app = App::default();
    queue.roundtrip(&mut app).expect("globals");
    let (compositor, dmabuf, wm) = (app.compositor.clone().expect("wl_compositor"), app.dmabuf.clone().expect("linux-dmabuf v3+"), app.wm.clone().expect("xdg_wm_base"));
    let surface = compositor.create_surface(&qh, ());
    let toplevel = wm.get_xdg_surface(&surface, &qh, ()).get_toplevel(&qh, ());
    toplevel.set_title("gpu-show".into());
    surface.commit();
    while !app.configured {
        queue.blocking_dispatch(&mut app).expect("configure");
    }

    let node = first_render_node().expect("a render node");
    let vendor = alias_playback::gpu::vendor(&node);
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
    let started = gpu_helper::start(command, File::open(&file).expect("the file"), node, size, false).expect("the helper");
    let helper_pid = started.child.id();
    let socket = started.socket;
    gpu_helper::send(&socket, "play", &[]).expect("play");

    // The helper's messages, read on their own thread and handed over with a wake-up.
    // `None` once the helper is gone, said or not, so a silent death doesn't hang this.
    let (tx, rx) = mpsc::channel::<Option<(String, Vec<OwnedFd>)>>();
    let (wake_read, wake_write) = rustix::pipe::pipe().expect("pipe");
    let reading = socket.try_clone().expect("a copy");
    std::thread::spawn(move || {
        while let Ok(Some(message)) = gpu_helper::receive(&reading) {
            if tx.send(Some(message)).is_err() {
                break;
            }
            let _ = rustix::io::write(&wake_write, &[1]);
        }
        let _ = tx.send(None);
        let _ = rustix::io::write(&wake_write, &[1]);
    });

    let mut buffers: [Option<wl_buffer::WlBuffer>; SLOTS] = [None, None, None];
    let (mut frames, mut first_frame, mut dropped, mut decoder, mut duration) = (0u64, None, (0, 0), String::from("?"), 0.0);
    let mut done = false;
    let mut scratch = [0u8; 64];
    while !done {
        queue.flush().expect("flush");
        queue.dispatch_pending(&mut app).expect("dispatch");
        for slot in app.released.drain(..) {
            let _ = gpu_helper::send(&socket, &format!("release {slot}"), &[]);
        }
        let read_guard = queue.prepare_read();
        let wayland_fd = read_guard.as_ref().map(|g| g.connection_fd().as_raw_fd());
        let mut fds = vec![PollFd::new(&wake_read, PollFlags::IN)];
        // SAFETY: the connection's descriptor lives as long as the connection.
        let borrowed = wayland_fd.map(|fd| unsafe { std::os::fd::BorrowedFd::borrow_raw(fd) });
        if let Some(fd) = &borrowed {
            fds.push(PollFd::new(fd, PollFlags::IN));
        }
        let _ = poll(&mut fds, None);
        let wayland_ready = fds.get(1).is_some_and(|f| !f.revents().is_empty());
        if let Some(guard) = read_guard {
            if wayland_ready {
                guard.read().ok()
            } else {
                drop(guard);
                None
            };
        }
        let _ = rustix::io::read(&wake_read, &mut scratch);
        for message in rx.try_iter() {
            let Some((text, fds)) = message else {
                done = true;
                break;
            };
            match gpu_helper::parse_said(&text) {
                Some(Said::Buffer { slot, width, height, fourcc, modifier, stride, offset }) if fds.len() == 1 => {
                    let params = dmabuf.create_params(&qh, ());
                    params.add(fds[0].as_fd(), 0, offset, stride, (modifier >> 32) as u32, modifier as u32);
                    let buffer = params.create_immed(width as i32, height as i32, fourcc, zwp_linux_buffer_params_v1::Flags::empty(), &qh, slot);
                    params.destroy();
                    if let Some(old) = buffers[slot].replace(buffer) {
                        old.destroy();
                    }
                }
                Some(Said::Frame { slot }) => {
                    if let Some(buffer) = &buffers[slot] {
                        surface.attach(Some(buffer), 0, 0);
                        surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
                        surface.commit();
                        frames += 1;
                        first_frame.get_or_insert(start.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Some(Said::Dropped { decoder, late }) => dropped = (decoder, late),
                Some(Said::Decoder(name)) => decoder = name,
                Some(Said::State(state)) => {
                    duration = state.duration;
                    done |= state.ended;
                }
                Some(Said::CantPlay | Said::NoVideo) => done = true,
                _ => {}
            }
        }
    }
    let wall = start.elapsed().as_secs_f64();
    let (cpu, rss) = usage_below(helper_pid);
    // SAFETY: a zeroed rusage is valid for this query.
    let mut own: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut own) };
    let own_cpu = own.ru_utime.tv_sec as f64 + own.ru_utime.tv_usec as f64 / 1e6 + own.ru_stime.tv_sec as f64 + own.ru_stime.tv_usec as f64 / 1e6;
    println!(
        "{file}: {decoder}, {frames} frames shown in {wall:.2} s (clip {duration:.2} s), first frame {:.0} ms, dropped {} decoder + {} late, CPU {:.2} s (helper {cpu:.2} + app {own_cpu:.2}), peak RSS helper {} MB + app {} MB",
        first_frame.unwrap_or(f64::NAN),
        dropped.0,
        dropped.1,
        cpu + own_cpu,
        rss / 1024,
        own.ru_maxrss / 1024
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

impl Dispatch<wl_registry::WlRegistry, ()> for App {
    fn event(app: &mut Self, registry: &wl_registry::WlRegistry, event: wl_registry::Event, _: &(), _: &Connection, qh: &QueueHandle<Self>) {
        if let wl_registry::Event::Global { name, interface, version } = event {
            match interface.as_str() {
                "wl_compositor" => app.compositor = Some(registry.bind(name, version.min(4), qh, ())),
                "zwp_linux_dmabuf_v1" if version >= 3 => app.dmabuf = Some(registry.bind(name, 3, qh, ())),
                "xdg_wm_base" => app.wm = Some(registry.bind(name, 1, qh, ())),
                _ => {}
            }
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for App {
    fn event(_: &mut Self, wm: &xdg_wm_base::XdgWmBase, event: xdg_wm_base::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for App {
    fn event(app: &mut Self, surface: &xdg_surface::XdgSurface, event: xdg_surface::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let xdg_surface::Event::Configure { serial } = event {
            surface.ack_configure(serial);
            app.configured = true;
        }
    }
}

impl Dispatch<wl_buffer::WlBuffer, usize> for App {
    fn event(app: &mut Self, _: &wl_buffer::WlBuffer, event: wl_buffer::Event, slot: &usize, _: &Connection, _: &QueueHandle<Self>) {
        if let wl_buffer::Event::Release = event {
            app.released.push(*slot);
        }
    }
}

delegate_noop!(App: ignore wl_compositor::WlCompositor);
delegate_noop!(App: ignore wl_surface::WlSurface);
delegate_noop!(App: ignore xdg_toplevel::XdgToplevel);
delegate_noop!(App: ignore zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1);
delegate_noop!(App: ignore zwp_linux_buffer_params_v1::ZwpLinuxBufferParamsV1);
