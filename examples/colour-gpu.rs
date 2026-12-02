//! The colour tests on a graphics card (ALI-2420): the same clips as `tests/colour.rs`, drawn
//! by libmpv's OpenGL renderer into an off-screen framebuffer and read back, with and without
//! hardware decoding, and by the software renderer with hardware decoding. CI's runners have
//! no graphics card, so this is a bench step, run on the desktop (NVIDIA) and the M1 (Asahi)
//! before a release:
//!
//! ```sh
//! cargo run --release --example colour-gpu [NAME...]
//! ```
//!
//! It needs no window or compositor: OpenGL runs on EGL's device platform, straight on the
//! card. With hardware decoding on, each case says which decoder libmpv actually used, since a
//! card can't decode every lossless clip and falls back to the CPU.

#[path = "../tests/clips/mod.rs"]
mod clips;

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::process::ExitCode;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use alias_playback::{Event, GlRender, Hwdec, Native, Options, Player, RenderPath};
use clips::{HEIGHT, TOLERANCE, WIDTH, cases, check_the_maths, decoder, make_clip, misses, play_cpu};

type EglDisplay = *mut c_void;
type EglFn = *mut c_void;

const EGL_NONE: i32 = 0x3038;
const EGL_SURFACE_TYPE: i32 = 0x3033;
const EGL_PBUFFER_BIT: i32 = 0x0001;
const EGL_RENDERABLE_TYPE: i32 = 0x3040;
const EGL_OPENGL_BIT: i32 = 0x0008;
const EGL_OPENGL_API: u32 = 0x30A2;
const EGL_PLATFORM_DEVICE_EXT: u32 = 0x313F;
const EGL_CONTEXT_MAJOR_VERSION: i32 = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;
const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: i32 = 0x0001;

const GL_FRAMEBUFFER: u32 = 0x8D40;
const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_RGBA8: i32 = 0x8058;
const GL_RGBA: u32 = 0x1908;
const GL_UNSIGNED_BYTE: u32 = 0x1401;
const GL_PACK_ALIGNMENT: u32 = 0x0D05;

static GET_PROC: OnceLock<unsafe extern "C" fn(*const c_char) -> EglFn> = OnceLock::new();

unsafe extern "C" fn get_proc_address(_: *mut c_void, name: *const c_char) -> *mut c_void {
    // SAFETY: set before any renderer exists, and EGL's lookup takes a terminated name.
    unsafe { GET_PROC.get().map_or(std::ptr::null_mut(), |find| find(name)) }
}

/// An OpenGL context with a framebuffer to draw in, current on this thread.
struct Gl {
    fbo: u32,
    bind_framebuffer: unsafe extern "C" fn(u32, u32),
    pixel_store: unsafe extern "C" fn(u32, i32),
    read_pixels: unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, *mut c_void),
    finish: unsafe extern "C" fn(),
    renderer: String,
}

/// Looks up a function by name, as the type it's assigned to.
macro_rules! lookup {
    ($find:expr, $name:literal) => {{
        let found = $find(concat!($name, "\0").as_ptr() as *const c_char);
        if found.is_null() {
            return Err(concat!("no ", $name).to_owned());
        }
        #[allow(clippy::missing_transmute_annotations)]
        std::mem::transmute(found)
    }};
}

impl Gl {
    // SAFETY of everything here: EGL and GL calls with the types from their headers, on one
    // thread, with results checked.
    unsafe fn new() -> Result<Self, String> {
        unsafe {
            let library = libc::dlopen(c"libEGL.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if library.is_null() {
                return Err("no libEGL.so.1".into());
            }
            let dlsym = |name: *const c_char| libc::dlsym(library, name);
            let get_proc: unsafe extern "C" fn(*const c_char) -> EglFn = lookup!(dlsym, "eglGetProcAddress");
            let _ = GET_PROC.set(get_proc);
            let query_devices: unsafe extern "C" fn(i32, *mut EglFn, *mut i32) -> u32 = lookup!(get_proc, "eglQueryDevicesEXT");
            let platform_display: unsafe extern "C" fn(u32, EglFn, *const i32) -> EglDisplay = lookup!(get_proc, "eglGetPlatformDisplayEXT");
            let initialize: unsafe extern "C" fn(EglDisplay, *mut i32, *mut i32) -> u32 = lookup!(dlsym, "eglInitialize");
            let bind_api: unsafe extern "C" fn(u32) -> u32 = lookup!(dlsym, "eglBindAPI");
            let choose_config: unsafe extern "C" fn(EglDisplay, *const i32, *mut EglFn, i32, *mut i32) -> u32 = lookup!(dlsym, "eglChooseConfig");
            let create_context: unsafe extern "C" fn(EglDisplay, EglFn, EglFn, *const i32) -> EglFn = lookup!(dlsym, "eglCreateContext");
            let make_current: unsafe extern "C" fn(EglDisplay, EglFn, EglFn, EglFn) -> u32 = lookup!(dlsym, "eglMakeCurrent");

            let mut devices = [std::ptr::null_mut(); 8];
            let mut count = 0;
            if query_devices(devices.len() as i32, devices.as_mut_ptr(), &mut count) == 0 || count == 0 {
                return Err("EGL found no devices".into());
            }
            // The first device that gives a context: on a desktop with one card, that card.
            let mut context = None;
            for &device in &devices[..count as usize] {
                let display = platform_display(EGL_PLATFORM_DEVICE_EXT, device, [EGL_NONE].as_ptr());
                let (mut major, mut minor) = (0, 0);
                if display.is_null() || initialize(display, &mut major, &mut minor) == 0 || bind_api(EGL_OPENGL_API) == 0 {
                    continue;
                }
                let mut config = std::ptr::null_mut();
                let mut configs = 0;
                let wanted = [EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE];
                if choose_config(display, wanted.as_ptr(), &mut config, 1, &mut configs) == 0 || configs == 0 {
                    continue;
                }
                // A compatibility context first, as most drivers give the newest that way;
                // core 3.3 where they don't.
                let core = [EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE];
                for attributes in [&[EGL_NONE][..], &core[..]] {
                    let made = create_context(display, config, std::ptr::null_mut(), attributes.as_ptr());
                    if !made.is_null() && make_current(display, std::ptr::null_mut(), std::ptr::null_mut(), made) != 0 {
                        context = Some(made);
                        break;
                    }
                }
                if context.is_some() {
                    break;
                }
            }
            if context.is_none() {
                return Err("no EGL device gave an OpenGL context".into());
            }

            let get_string: unsafe extern "C" fn(u32) -> *const c_char = lookup!(get_proc, "glGetString");
            let renderer = get_string(0x1F01);
            let renderer = if renderer.is_null() { "unknown".into() } else { CStr::from_ptr(renderer).to_string_lossy().into_owned() };
            let gen_framebuffers: unsafe extern "C" fn(i32, *mut u32) = lookup!(get_proc, "glGenFramebuffers");
            let bind_framebuffer: unsafe extern "C" fn(u32, u32) = lookup!(get_proc, "glBindFramebuffer");
            let gen_textures: unsafe extern "C" fn(i32, *mut u32) = lookup!(get_proc, "glGenTextures");
            let bind_texture: unsafe extern "C" fn(u32, u32) = lookup!(get_proc, "glBindTexture");
            let tex_image: unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void) = lookup!(get_proc, "glTexImage2D");
            let attach: unsafe extern "C" fn(u32, u32, u32, u32, i32) = lookup!(get_proc, "glFramebufferTexture2D");
            let status: unsafe extern "C" fn(u32) -> u32 = lookup!(get_proc, "glCheckFramebufferStatus");
            let pixel_store: unsafe extern "C" fn(u32, i32) = lookup!(get_proc, "glPixelStorei");
            let (mut fbo, mut texture) = (0, 0);
            gen_framebuffers(1, &mut fbo);
            gen_textures(1, &mut texture);
            bind_texture(GL_TEXTURE_2D, texture);
            tex_image(GL_TEXTURE_2D, 0, GL_RGBA8, WIDTH as i32, HEIGHT as i32, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
            bind_framebuffer(GL_FRAMEBUFFER, fbo);
            attach(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
            if status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
                return Err("the framebuffer isn't complete".into());
            }
            Ok(Self { fbo, bind_framebuffer, pixel_store, read_pixels: lookup!(get_proc, "glReadPixels"), finish: lookup!(get_proc, "glFinish"), renderer })
        }
    }

    /// The framebuffer as `0x00RRGGBB` words, top row first.
    fn read(&self) -> Vec<u32> {
        let mut rgba = vec![0u8; WIDTH * HEIGHT * 4];
        // SAFETY: the context is current, and the buffer fits the framebuffer. libmpv leaves
        // its own state behind, so the framebuffer and packing are set again first.
        unsafe {
            (self.finish)();
            (self.bind_framebuffer)(GL_FRAMEBUFFER, self.fbo);
            (self.pixel_store)(GL_PACK_ALIGNMENT, 1);
            (self.read_pixels)(0, 0, WIDTH as i32, HEIGHT as i32, GL_RGBA, GL_UNSIGNED_BYTE, rgba.as_mut_ptr() as *mut c_void);
        }
        // libmpv draws an off-screen framebuffer with its first row at the top, as read back.
        rgba.as_chunks::<4>().0.iter().map(|p| u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2])).collect()
    }
}

/// The first frame, drawn by the GPU renderer, and the decoder libmpv used.
fn play(gl: &Gl, clip: &Path, hwdec: Hwdec) -> Result<(Vec<u32>, String), String> {
    let options = Options { render: RenderPath::Gpu, hwdec, ..Options::cpu() };
    let player = Player::new(&options).map_err(|e| e.to_string())?;
    // SAFETY: the context is current on this thread for as long as the renderer lives, and the
    // lookup finds its functions.
    let mut render = unsafe { GlRender::new(&player, get_proc_address, std::ptr::null_mut(), Native::None) }.map_err(|e| e.to_string())?;
    // `COLOUR_GPU_LOG=FILE` keeps libmpv's log of the last case run, for a case that fails.
    if let Some(log) = std::env::var_os("COLOUR_GPU_LOG") {
        use std::os::unix::ffi::OsStrExt;
        let _ = player.command(&[b"set", b"log-file", log.as_bytes()]);
    }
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
            // SAFETY: as above, and the framebuffer is the context's, this size.
            unsafe { render.render(gl.fbo as i32, WIDTH as i32, HEIGHT as i32, GL_RGBA8, false) }.map_err(|e| e.to_string())?;
            return Ok((gl.read(), decoder(&player)));
        }
    }
    Err("no frame within 20 seconds".into())
}

fn main() -> ExitCode {
    check_the_maths();
    let filters: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect();
    // SAFETY: this thread keeps the context current until the process ends.
    let gl = match unsafe { Gl::new() } {
        Ok(gl) => gl,
        Err(e) => {
            eprintln!("no OpenGL: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cases: Vec<_> = cases().into_iter().filter(|c| filters.is_empty() || filters.iter().any(|f| c.name().contains(f.as_str()))).collect();
    let dir = std::env::temp_dir().join(format!("alias-playback-colour-gpu-{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("can't make {}: {e}", dir.display());
        return ExitCode::FAILURE;
    }
    let vendor = alias_playback::gpu::first_render_node().map_or(alias_playback::Vendor::Other, |node| alias_playback::gpu::vendor(&node));
    println!("\n{} colour cases, GPU renderer on {} ({vendor:?}), tolerance {TOLERANCE} steps:\n", cases.len(), gl.renderer);
    let (mut failed, mut skipped) = (0, 0);
    for case in &cases {
        let name = case.name();
        let clip = match make_clip(case, &dir) {
            Ok(clip) => clip,
            // This machine's encoder can't make that format (the M1's libx265 is 8-bit only,
            // and FFmpeg quietly makes an 8-bit clip instead): the player wasn't tried, so it
            // hasn't failed, but it isn't a pass either. Anything else, such as no FFmpeg or a
            // clip that doesn't hold what it was made from, is a failure.
            Err(e) if e.starts_with("the clip decodes as") => {
                skipped += 1;
                println!("SKIP  {name}: this machine can't make it: {e}");
                continue;
            }
            Err(e) => {
                failed += 1;
                println!("FAIL  {name}: {e}");
                continue;
            }
        };
        let mut bad = false;
        let mut decoders = Vec::new();
        let mut problems = Vec::new();
        // The GPU renderer with and without hardware decoding, and the software renderer with
        // it, which CI can't try.
        // Hardware decoding the way this card's maker does it, as a jailed player would.
        let hwdec = Hwdec::For(vendor);
        for (mode, render, hwdec) in [("GPU", RenderPath::Gpu, Hwdec::Off), ("GPU hwdec", RenderPath::Gpu, hwdec), ("CPU hwdec", RenderPath::Cpu, hwdec)] {
            let played = match render {
                RenderPath::Gpu => play(&gl, &clip, hwdec),
                RenderPath::Cpu => play_cpu(&clip, (WIDTH, HEIGHT), hwdec, true),
            };
            match played {
                Ok((pixels, decoder)) => {
                    let missed = misses(&pixels, (WIDTH, HEIGHT));
                    bad |= !missed.is_empty();
                    decoders.push(format!("{mode}: {decoder}"));
                    problems.extend(missed.into_iter().map(|m| format!("{mode}: {m}")));
                }
                Err(e) => {
                    bad = true;
                    decoders.push(format!("{mode}: failed"));
                    problems.push(format!("{mode}: {e}"));
                }
            }
        }
        failed += usize::from(bad);
        println!("{}  {name}  ({})", if bad { "FAIL" } else { "ok  " }, decoders.join(", "));
        for problem in problems {
            println!("        {problem}");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("\n{} passed, {failed} failed, {skipped} skipped\n", cases.len() - failed - skipped);
    if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
