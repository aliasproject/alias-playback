//! OpenGL on a graphics card with no window, drawing into dmabufs another process can show.
//!
//! A GPU helper player draws with libmpv's OpenGL renderer into buffers allocated with GBM
//! on the card the app's compositor uses, and hands their dmabufs to the app, which gives
//! them to the compositor through `linux-dmabuf`. The frame never leaves the card, and the
//! player never sees the app's Wayland connection.
//!
//! Everything is looked up at run time, as libmpv is: libgbm, libEGL and the GL functions
//! EGL finds. The types and numbers are from `gbm.h`, `EGL/egl.h`, `EGL/eglext.h` and the
//! GL headers.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

/// `XRGB8888`: what `wl_shm` frames use too, and every compositor takes.
pub const FOURCC_XRGB8888: u32 = u32::from_le_bytes(*b"XR24");
/// The driver's own choice of layout, said without naming one.
pub const MOD_INVALID: u64 = 0x00ff_ffff_ffff_ffff;

const EGL_NONE: i32 = 0x3038;
const EGL_EXTENSIONS: i32 = 0x3055;
const EGL_RENDERABLE_TYPE: i32 = 0x3040;
const EGL_OPENGL_BIT: i32 = 0x0008;
const EGL_SURFACE_TYPE: i32 = 0x3033;
const EGL_OPENGL_API: u32 = 0x30A2;
const EGL_PLATFORM_GBM_KHR: u32 = 0x31D7;
const EGL_LINUX_DMA_BUF_EXT: u32 = 0x3270;
const EGL_WIDTH: i32 = 0x3057;
const EGL_HEIGHT: i32 = 0x3056;
const EGL_LINUX_DRM_FOURCC_EXT: i32 = 0x3271;
const EGL_DMA_BUF_PLANE0_FD_EXT: i32 = 0x3272;
const EGL_DMA_BUF_PLANE0_OFFSET_EXT: i32 = 0x3273;
const EGL_DMA_BUF_PLANE0_PITCH_EXT: i32 = 0x3274;
const EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT: i32 = 0x3443;
const EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT: i32 = 0x3444;
const EGL_CONTEXT_MAJOR_VERSION: i32 = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: i32 = 0x30FB;
const EGL_CONTEXT_OPENGL_PROFILE_MASK: i32 = 0x30FD;

const GBM_BO_USE_RENDERING: u32 = 1 << 2;

const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_FRAMEBUFFER: u32 = 0x8D40;
const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
const GL_RGBA: u32 = 0x1908;
const GL_UNSIGNED_BYTE: u32 = 0x1401;
const GL_PACK_ALIGNMENT: u32 = 0x0D05;
const GL_RENDERER: u32 = 0x1F01;
pub const GL_RGBA8: i32 = 0x8058;

type Ptr = *mut c_void;

#[derive(Clone, Copy)]
struct Gbm {
    create_device: unsafe extern "C" fn(c_int) -> Ptr,
    device_destroy: unsafe extern "C" fn(Ptr),
    bo_create: unsafe extern "C" fn(Ptr, u32, u32, u32, u32) -> Ptr,
    bo_create_with_modifiers2: unsafe extern "C" fn(Ptr, u32, u32, u32, *const u64, u32, u32) -> Ptr,
    bo_destroy: unsafe extern "C" fn(Ptr),
    bo_get_plane_count: unsafe extern "C" fn(Ptr) -> c_int,
    bo_get_fd_for_plane: unsafe extern "C" fn(Ptr, c_int) -> c_int,
    bo_get_stride_for_plane: unsafe extern "C" fn(Ptr, c_int) -> u32,
    bo_get_offset: unsafe extern "C" fn(Ptr, c_int) -> u32,
    bo_get_modifier: unsafe extern "C" fn(Ptr) -> u64,
}

#[derive(Clone, Copy)]
struct Egl {
    get_proc_address: unsafe extern "C" fn(*const c_char) -> Ptr,
    get_platform_display: unsafe extern "C" fn(u32, Ptr, *const isize) -> Ptr,
    initialize: unsafe extern "C" fn(Ptr, *mut i32, *mut i32) -> u32,
    terminate: unsafe extern "C" fn(Ptr) -> u32,
    bind_api: unsafe extern "C" fn(u32) -> u32,
    query_string: unsafe extern "C" fn(Ptr, i32) -> *const c_char,
    choose_config: unsafe extern "C" fn(Ptr, *const i32, *mut Ptr, i32, *mut i32) -> u32,
    create_context: unsafe extern "C" fn(Ptr, Ptr, Ptr, *const i32) -> Ptr,
    destroy_context: unsafe extern "C" fn(Ptr, Ptr) -> u32,
    make_current: unsafe extern "C" fn(Ptr, Ptr, Ptr, Ptr) -> u32,
    create_image: unsafe extern "C" fn(Ptr, Ptr, u32, Ptr, *const i32) -> Ptr,
    query_modifiers: unsafe extern "C" fn(Ptr, i32, i32, *mut u64, *mut u32, *mut i32) -> u32,
    destroy_image: unsafe extern "C" fn(Ptr, Ptr) -> u32,
}

struct Gl {
    gen_textures: unsafe extern "C" fn(i32, *mut u32),
    delete_textures: unsafe extern "C" fn(i32, *const u32),
    bind_texture: unsafe extern "C" fn(u32, u32),
    image_target_texture: unsafe extern "C" fn(u32, Ptr),
    gen_framebuffers: unsafe extern "C" fn(i32, *mut u32),
    delete_framebuffers: unsafe extern "C" fn(i32, *const u32),
    bind_framebuffer: unsafe extern "C" fn(u32, u32),
    framebuffer_texture: unsafe extern "C" fn(u32, u32, u32, u32, i32),
    check_framebuffer: unsafe extern "C" fn(u32) -> u32,
    finish: unsafe extern "C" fn(),
    flush: unsafe extern "C" fn(),
    read_pixels: unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, Ptr),
    pixel_store: unsafe extern "C" fn(u32, i32),
    get_string: unsafe extern "C" fn(u32) -> *const c_char,
}

/// Opens a library for good, or says which.
fn open(name: &CStr) -> Result<Ptr, String> {
    // SAFETY: opening a system library by name. It's never closed.
    let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if library.is_null() { Err(format!("no {}", name.to_string_lossy())) } else { Ok(library) }
}

/// Looks up `$name` with `$find` as the type it's assigned to, or returns an error.
macro_rules! lookup {
    ($find:expr, $name:literal) => {{
        // The finders are closures around dlsym or eglGetProcAddress, given a terminated name.
        let found = $find(concat!($name, "\0").as_ptr() as *const c_char);
        if found.is_null() {
            return Err(concat!("no ", $name).to_owned());
        }
        // SAFETY: the type assigned to is the function's type in its header.
        #[allow(clippy::missing_transmute_annotations)]
        unsafe {
            std::mem::transmute(found)
        }
    }};
}

/// What `Gpu::new` has made so far, released on any early return. Disarmed with `into_parts`
/// once `new` has nothing left that can fail.
struct Setup {
    gbm: Gbm,
    egl: Egl,
    device: Ptr,
    /// Null until `eglInitialize` has succeeded.
    display: Ptr,
    /// Null until a context exists.
    context: Ptr,
}

impl Setup {
    fn into_parts(self) -> (Ptr, Ptr, Ptr) {
        let parts = (self.device, self.display, self.context);
        std::mem::forget(self);
        parts
    }
}

impl Drop for Setup {
    fn drop(&mut self) {
        // SAFETY: whatever of this device, display and context was made, released once, in
        // the reverse order of making.
        unsafe {
            if !self.display.is_null() {
                (self.egl.make_current)(self.display, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
                if !self.context.is_null() {
                    (self.egl.destroy_context)(self.display, self.context);
                }
                (self.egl.terminate)(self.display);
            }
            (self.gbm.device_destroy)(self.device);
        }
    }
}

/// A card, with an OpenGL context current on the thread that made it.
pub struct Gpu {
    gbm: Gbm,
    egl: Egl,
    gl: Gl,
    device: Ptr,
    display: Ptr,
    context: Ptr,
    /// The render node, kept open for the device's life.
    _node: OwnedFd,
    pub renderer: String,
}

/// One plane of a dmabuf, as `linux-dmabuf` takes it.
#[derive(Debug)]
pub struct Plane {
    pub fd: OwnedFd,
    pub stride: u32,
    pub offset: u32,
}

/// A buffer libmpv draws into: the GBM buffer, its dmabuf planes, and the framebuffer on it.
pub struct Target {
    pub width: u32,
    pub height: u32,
    pub fourcc: u32,
    pub modifier: u64,
    pub planes: Vec<Plane>,
    pub fbo: u32,
    texture: u32,
    image: Ptr,
    bo: Ptr,
}

impl Gpu {
    /// OpenGL on the card behind `node`, a DRM render node such as `/dev/dri/renderD128`,
    /// made current on this thread. Stays on this thread: it isn't `Send`.
    pub fn new(node: OwnedFd) -> Result<Self, String> {
        let gbm_lib = open(c"libgbm.so.1")?;
        let egl_lib = open(c"libEGL.so.1")?;
        // SAFETY (all three finders): lookups in libraries kept open, by terminated name.
        let gbm_sym = |name: *const c_char| unsafe { libc::dlsym(gbm_lib, name) };
        let egl_sym = |name: *const c_char| unsafe { libc::dlsym(egl_lib, name) };
        let gbm = Gbm {
            create_device: lookup!(gbm_sym, "gbm_create_device"),
            device_destroy: lookup!(gbm_sym, "gbm_device_destroy"),
            bo_create: lookup!(gbm_sym, "gbm_bo_create"),
            bo_create_with_modifiers2: lookup!(gbm_sym, "gbm_bo_create_with_modifiers2"),
            bo_destroy: lookup!(gbm_sym, "gbm_bo_destroy"),
            bo_get_plane_count: lookup!(gbm_sym, "gbm_bo_get_plane_count"),
            bo_get_fd_for_plane: lookup!(gbm_sym, "gbm_bo_get_fd_for_plane"),
            bo_get_stride_for_plane: lookup!(gbm_sym, "gbm_bo_get_stride_for_plane"),
            bo_get_offset: lookup!(gbm_sym, "gbm_bo_get_offset"),
            bo_get_modifier: lookup!(gbm_sym, "gbm_bo_get_modifier"),
        };
        let get_proc_address: unsafe extern "C" fn(*const c_char) -> Ptr = lookup!(egl_sym, "eglGetProcAddress");
        let proc = |name: *const c_char| unsafe { get_proc_address(name) };
        let egl = Egl {
            get_proc_address,
            get_platform_display: lookup!(egl_sym, "eglGetPlatformDisplay"),
            initialize: lookup!(egl_sym, "eglInitialize"),
            terminate: lookup!(egl_sym, "eglTerminate"),
            bind_api: lookup!(egl_sym, "eglBindAPI"),
            query_string: lookup!(egl_sym, "eglQueryString"),
            choose_config: lookup!(egl_sym, "eglChooseConfig"),
            create_context: lookup!(egl_sym, "eglCreateContext"),
            destroy_context: lookup!(egl_sym, "eglDestroyContext"),
            make_current: lookup!(egl_sym, "eglMakeCurrent"),
            create_image: lookup!(proc, "eglCreateImageKHR"),
            destroy_image: lookup!(proc, "eglDestroyImageKHR"),
            query_modifiers: lookup!(proc, "eglQueryDmaBufModifiersEXT"),
        };
        // SAFETY of the block: EGL and GBM calls with their headers' types, results checked.
        // `setup` frees what's made if a step fails, here or in the lookups below.
        let mut setup = unsafe {
            let device = (gbm.create_device)(node.as_raw_fd());
            if device.is_null() {
                return Err("GBM can't open the card".into());
            }
            Setup { gbm, egl, device, display: std::ptr::null_mut(), context: std::ptr::null_mut() }
        };
        // SAFETY of the block: as above.
        unsafe {
            let display = (egl.get_platform_display)(EGL_PLATFORM_GBM_KHR, setup.device, [EGL_NONE as isize].as_ptr());
            let (mut major, mut minor) = (0, 0);
            if display.is_null() || (egl.initialize)(display, &mut major, &mut minor) == 0 {
                return Err("EGL can't use the card".into());
            }
            setup.display = display;
            let extensions = CStr::from_ptr((egl.query_string)(display, EGL_EXTENSIONS)).to_string_lossy().into_owned();
            for needed in ["EGL_EXT_image_dma_buf_import", "EGL_EXT_image_dma_buf_import_modifiers", "EGL_KHR_surfaceless_context"] {
                if !extensions.split(' ').any(|e| e == needed) {
                    return Err(format!("EGL lacks {needed}"));
                }
            }
            (egl.bind_api)(EGL_OPENGL_API);
            let mut config: Ptr = std::ptr::null_mut();
            let mut count = 0;
            let wanted = [EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_SURFACE_TYPE, 0, EGL_NONE];
            if (egl.choose_config)(display, wanted.as_ptr(), &mut config, 1, &mut count) == 0 || count == 0 {
                return Err("EGL has no OpenGL config".into());
            }
            // The newest compatibility context the driver gives, or core 3.3.
            let core = [EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3, EGL_CONTEXT_OPENGL_PROFILE_MASK, 1, EGL_NONE];
            let mut context = std::ptr::null_mut();
            for attributes in [&[EGL_NONE][..], &core[..]] {
                context = (egl.create_context)(display, config, std::ptr::null_mut(), attributes.as_ptr());
                if !context.is_null() {
                    break;
                }
            }
            if context.is_null() {
                return Err("EGL won't make an OpenGL context".into());
            }
            setup.context = context;
            if (egl.make_current)(display, std::ptr::null_mut(), std::ptr::null_mut(), context) == 0 {
                return Err("EGL won't make an OpenGL context".into());
            }
        }
        let gl = Gl {
            gen_textures: lookup!(proc, "glGenTextures"),
            delete_textures: lookup!(proc, "glDeleteTextures"),
            bind_texture: lookup!(proc, "glBindTexture"),
            image_target_texture: lookup!(proc, "glEGLImageTargetTexture2DOES"),
            gen_framebuffers: lookup!(proc, "glGenFramebuffers"),
            delete_framebuffers: lookup!(proc, "glDeleteFramebuffers"),
            bind_framebuffer: lookup!(proc, "glBindFramebuffer"),
            framebuffer_texture: lookup!(proc, "glFramebufferTexture2D"),
            check_framebuffer: lookup!(proc, "glCheckFramebufferStatus"),
            finish: lookup!(proc, "glFinish"),
            flush: lookup!(proc, "glFlush"),
            read_pixels: lookup!(proc, "glReadPixels"),
            pixel_store: lookup!(proc, "glPixelStorei"),
            get_string: lookup!(proc, "glGetString"),
        };
        // SAFETY: the context is current.
        let renderer = unsafe {
            let name = (gl.get_string)(GL_RENDERER);
            if name.is_null() { "unknown".into() } else { CStr::from_ptr(name).to_string_lossy().into_owned() }
        };
        let (device, display, context) = setup.into_parts();
        Ok(Self { gbm, egl, gl, device, display, context, _node: node, renderer })
    }

    /// For libmpv's OpenGL renderer: looks up GL functions in this context.
    pub fn proc_address(&self) -> (crate::ffi::GetProcAddress, *mut c_void) {
        (find_proc, self.egl.get_proc_address as *mut c_void)
    }

    /// A buffer `width` by `height` in `XRGB8888`, in one of `modifiers` (the compositor's,
    /// for this format), or in the driver's own layout if the list is empty.
    pub fn target(&self, width: u32, height: u32, modifiers: &[u64]) -> Result<Target, String> {
        // Only layouts OpenGL can draw into, not just sample from, and of those the
        // compositor's if it said.
        let drawable = self.drawable_modifiers();
        let mut usable: Vec<u64> = if modifiers.is_empty() { drawable } else { modifiers.iter().copied().filter(|m| drawable.contains(m)).collect() };
        // SAFETY of the block: GBM, EGL and GL calls on a live device and current context,
        // with results checked and everything made here freed on failure or in `drop_target`.
        unsafe {
            // One plane only, for now: a layout with a second (a compression plane, as Intel's
            // CCS layouts have) is left out and GBM asked again.
            let bo = loop {
                let bo = if usable.is_empty() {
                    (self.gbm.bo_create)(self.device, width, height, FOURCC_XRGB8888, GBM_BO_USE_RENDERING)
                } else {
                    (self.gbm.bo_create_with_modifiers2)(self.device, width, height, FOURCC_XRGB8888, usable.as_ptr(), usable.len() as u32, GBM_BO_USE_RENDERING)
                };
                if bo.is_null() {
                    return Err(format!("GBM won't make a {width}x{height} buffer"));
                }
                if (self.gbm.bo_get_plane_count)(bo) <= 1 || usable.is_empty() {
                    break bo;
                }
                let taken = (self.gbm.bo_get_modifier)(bo);
                (self.gbm.bo_destroy)(bo);
                usable.retain(|m| *m != taken);
            };
            let modifier = (self.gbm.bo_get_modifier)(bo);
            let mut planes = Vec::new();
            for plane in 0..(self.gbm.bo_get_plane_count)(bo).max(1) {
                let fd = (self.gbm.bo_get_fd_for_plane)(bo, plane);
                if fd < 0 {
                    (self.gbm.bo_destroy)(bo);
                    return Err("GBM won't export the buffer".into());
                }
                planes.push(Plane { fd: OwnedFd::from_raw_fd(fd), stride: (self.gbm.bo_get_stride_for_plane)(bo, plane), offset: (self.gbm.bo_get_offset)(bo, plane) });
            }
            let image = self.import(width, height, modifier, &planes);
            if image.is_null() {
                (self.gbm.bo_destroy)(bo);
                return Err("EGL won't take the buffer".into());
            }
            let (mut texture, mut fbo) = (0, 0);
            (self.gl.gen_textures)(1, &mut texture);
            (self.gl.bind_texture)(GL_TEXTURE_2D, texture);
            (self.gl.image_target_texture)(GL_TEXTURE_2D, image);
            (self.gl.gen_framebuffers)(1, &mut fbo);
            (self.gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (self.gl.framebuffer_texture)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
            let complete = (self.gl.check_framebuffer)(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
            let target = Target { width, height, fourcc: FOURCC_XRGB8888, modifier, planes, fbo, texture, image, bo };
            if !complete {
                self.drop_target(target);
                return Err("the buffer can't be drawn into".into());
            }
            Ok(target)
        }
    }

    /// The layouts of `XRGB8888` OpenGL on this card can draw into.
    pub fn drawable_modifiers(&self) -> Vec<u64> {
        // SAFETY: a live display; the arrays are sized to the count asked for.
        unsafe {
            let mut count = 0;
            if (self.egl.query_modifiers)(self.display, FOURCC_XRGB8888 as i32, 0, std::ptr::null_mut(), std::ptr::null_mut(), &mut count) == 0 || count <= 0 {
                return Vec::new();
            }
            let (mut modifiers, mut external) = (vec![0u64; count as usize], vec![0u32; count as usize]);
            (self.egl.query_modifiers)(self.display, FOURCC_XRGB8888 as i32, count, modifiers.as_mut_ptr(), external.as_mut_ptr(), &mut count);
            modifiers.into_iter().zip(external).take(count as usize).filter(|(_, external)| *external == 0).map(|(m, _)| m).collect()
        }
    }

    /// An EGL image of a dmabuf's first plane (`XRGB8888` has one).
    ///
    /// # Safety
    /// The context must be current, and `planes` a live dmabuf of that size and layout.
    unsafe fn import(&self, width: u32, height: u32, modifier: u64, planes: &[Plane]) -> Ptr {
        let plane = &planes[0];
        let mut attributes = vec![
            EGL_WIDTH,
            width as i32,
            EGL_HEIGHT,
            height as i32,
            EGL_LINUX_DRM_FOURCC_EXT,
            FOURCC_XRGB8888 as i32,
            EGL_DMA_BUF_PLANE0_FD_EXT,
            plane.fd.as_raw_fd(),
            EGL_DMA_BUF_PLANE0_OFFSET_EXT,
            plane.offset as i32,
            EGL_DMA_BUF_PLANE0_PITCH_EXT,
            plane.stride as i32,
        ];
        if modifier != MOD_INVALID {
            attributes.extend([EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT, modifier as u32 as i32, EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT, (modifier >> 32) as u32 as i32]);
        }
        attributes.push(EGL_NONE);
        // SAFETY: as the caller says; EGL takes its own reference to the dmabuf.
        unsafe { (self.egl.create_image)(self.display, std::ptr::null_mut(), EGL_LINUX_DMA_BUF_EXT, std::ptr::null_mut(), attributes.as_ptr()) }
    }

    pub fn drop_target(&self, target: Target) {
        // SAFETY: the target's own objects, made by this context, freed once.
        unsafe {
            (self.gl.delete_framebuffers)(1, &target.fbo);
            (self.gl.delete_textures)(1, &target.texture);
            (self.egl.destroy_image)(self.display, target.image);
            (self.gbm.bo_destroy)(target.bo);
        }
    }

    /// Waits until everything drawn so far is in memory, so a frame is whole before another
    /// process shows it.
    pub fn finish(&self) {
        // SAFETY: the context is current.
        unsafe { (self.gl.finish)() };
    }

    pub fn flush(&self) {
        // SAFETY: the context is current.
        unsafe { (self.gl.flush)() };
    }

    /// A dmabuf another process made, as `0x00RRGGBB` words, top row first: how the app's side
    /// checks what it was given.
    pub fn read_dmabuf(&self, width: u32, height: u32, modifier: u64, planes: &[Plane]) -> Result<Vec<u32>, String> {
        // SAFETY: the context is current, the attributes describe the dmabuf as sent, and the
        // read fits the buffer.
        unsafe {
            let image = self.import(width, height, modifier, planes);
            if image.is_null() {
                return Err("EGL won't take the dmabuf".into());
            }
            let (mut texture, mut fbo) = (0, 0);
            (self.gl.gen_textures)(1, &mut texture);
            (self.gl.bind_texture)(GL_TEXTURE_2D, texture);
            (self.gl.image_target_texture)(GL_TEXTURE_2D, image);
            (self.gl.gen_framebuffers)(1, &mut fbo);
            (self.gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (self.gl.framebuffer_texture)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
            // An incomplete framebuffer reads nothing, and the zeroed buffer would pass for black.
            let complete = (self.gl.check_framebuffer)(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
            let mut rgba = vec![0u8; width as usize * height as usize * 4];
            if complete {
                (self.gl.pixel_store)(GL_PACK_ALIGNMENT, 1);
                (self.gl.read_pixels)(0, 0, width as i32, height as i32, GL_RGBA, GL_UNSIGNED_BYTE, rgba.as_mut_ptr() as Ptr);
            }
            (self.gl.delete_framebuffers)(1, &fbo);
            (self.gl.delete_textures)(1, &texture);
            (self.egl.destroy_image)(self.display, image);
            if !complete {
                return Err("the dmabuf can't be read from".into());
            }
            Ok(rgba.as_chunks::<4>().0.iter().map(|p| u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2])).collect())
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: this context and display, made by `new`, released once.
        unsafe {
            (self.egl.make_current)(self.display, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            (self.egl.destroy_context)(self.display, self.context);
            (self.egl.terminate)(self.display);
            (self.gbm.device_destroy)(self.device);
        }
    }
}

unsafe extern "C" fn find_proc(get_proc_address: *mut c_void, name: *const c_char) -> *mut c_void {
    // SAFETY: `get_proc_address` is EGL's lookup, passed by `Gpu::proc_address`.
    unsafe {
        let find: unsafe extern "C" fn(*const c_char) -> Ptr = std::mem::transmute(get_proc_address);
        find(name)
    }
}

/// Opens the first render node there is, for when the app has no compositor to ask.
pub fn first_render_node() -> Result<OwnedFd, String> {
    for n in 128..192 {
        let path = format!("/dev/dri/renderD{n}");
        if let Ok(file) = std::fs::OpenOptions::new().read(true).write(true).open(&path) {
            return Ok(file.into());
        }
    }
    Err("no render node".into())
}

/// The same card's node opened again: a file description of its own, so GEM buffer handles
/// made through it are its own too. Each driver on a card needs one: handles belong to the
/// open file, so two drivers sharing one alias each other's buffers, and when one closes a
/// handle, the other's buffer is gone with it. libmpv's VA-API decoder and OpenGL (Mesa) are
/// two such drivers on Intel and AMD. Only the node's own name under /dev/dri is tried.
pub fn reopen(node: &OwnedFd) -> Option<OwnedFd> {
    let rdev = |fd: RawFd| {
        // SAFETY: a zeroed stat is valid, and the descriptor is live.
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        (unsafe { libc::fstat(fd, &mut stat) } == 0 && stat.st_mode & libc::S_IFMT == libc::S_IFCHR).then_some(stat.st_rdev)
    };
    let device = rdev(node.as_raw_fd())?;
    let minor = libc::minor(device);
    let path = if minor >= 128 { format!("/dev/dri/renderD{minor}") } else { format!("/dev/dri/card{minor}") };
    let file: OwnedFd = std::fs::OpenOptions::new().read(true).write(true).open(path).ok()?.into();
    (rdev(file.as_raw_fd()) == Some(device)).then_some(file)
}

/// Who made the card behind a render node, from /sys.
pub fn vendor(node: &OwnedFd) -> crate::options::Vendor {
    // SAFETY: a zeroed stat is valid, and the descriptor is live.
    let mut stat: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(node.as_raw_fd(), &mut stat) } != 0 {
        return crate::options::Vendor::Other;
    }
    let (major, minor) = (libc::major(stat.st_rdev), libc::minor(stat.st_rdev));
    let device = format!("/sys/dev/char/{major}:{minor}/device");
    let pci = std::fs::read_to_string(format!("{device}/vendor")).ok().and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok());
    let driver = std::fs::read_link(format!("{device}/driver")).ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_default();
    crate::options::Vendor::from_sys(pci, &driver)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file description of its own: status flags set on one don't show on the other.
    /// Skipped with no card (CI).
    #[test]
    fn a_reopened_node_is_the_same_card_opened_again() {
        let Ok(node) = first_render_node() else {
            eprintln!("skipped: no render node here");
            return;
        };
        let again = reopen(&node).expect("opened again");
        assert_ne!(node.as_raw_fd(), again.as_raw_fd());
        // SAFETY: plain fcntl calls on live descriptors.
        unsafe {
            let flags = libc::fcntl(node.as_raw_fd(), libc::F_GETFL);
            assert_eq!(libc::fcntl(node.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK), 0);
            assert_eq!(libc::fcntl(again.as_raw_fd(), libc::F_GETFL) & libc::O_NONBLOCK, 0, "a description of its own, not a dup");
        }
        let not_a_card: OwnedFd = std::fs::File::open("/dev/null").unwrap().into();
        assert!(reopen(&not_a_card).is_none(), "/dev/null is a character device, but not this card");
    }

    /// Needs a graphics card, so it's left out of CI: `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn a_target_is_one_dmabuf_plane_that_draws() {
        let gpu = Gpu::new(first_render_node().unwrap()).unwrap();
        let target = gpu.target(1920, 1080, &[]).unwrap();
        assert_eq!(target.planes.len(), 1, "{:?}", target.planes);
        assert!(target.planes[0].stride >= 1920 * 4);
        println!("modifier {:#x}, drawable {:x?}", target.modifier, gpu.drawable_modifiers());
        gpu.drop_target(target);
    }
}
