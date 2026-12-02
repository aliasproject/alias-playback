//! Drawing a player's frames: on the CPU into memory, or with OpenGL into a framebuffer.

use std::ffi::{c_int, c_void};
use std::sync::{Arc, Mutex};

use crate::ffi::{self, GetProcAddress};
use crate::player::{Core, Error, Player};

type Update = Box<dyn Fn() + Send + Sync>;

/// What both renderers share: the context, the player it draws, and its callbacks.
struct Context {
    core: Arc<Core>,
    handle: ffi::Handle,
    /// Every update callback ever set, kept until the context is freed, as libmpv may still
    /// be running one when it's replaced. Boxed twice so libmpv's pointer, to the inner box,
    /// stays put when the list grows.
    #[allow(clippy::vec_box)]
    updates: Mutex<Vec<Box<Update>>>,
}

impl Context {
    fn create(player: &Player, params: &mut [ffi::RenderParam]) -> Result<Self, Error> {
        debug_assert_eq!(params.last().map(|p| p.kind), Some(ffi::RENDER_INVALID));
        let core = player.core.clone();
        let mut handle: ffi::Handle = std::ptr::null_mut();
        // SAFETY: a live player and a list that ends as the API asks, whose data outlives the
        // call.
        let code = unsafe { (core.lib.render_create)(&mut handle, core.handle, params.as_mut_ptr()) };
        if code < 0 || handle.is_null() {
            return Err(Error::Mpv { doing: "starting the renderer".into(), reason: core.lib.describe(code) });
        }
        Ok(Self { core, handle, updates: Mutex::new(Vec::new()) })
    }

    fn on_update(&self, update: impl Fn() + Send + Sync + 'static) {
        let boxed: Box<Update> = Box::new(Box::new(update));
        let data = &*boxed as *const Update as *mut c_void;
        let mut updates = self.updates.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a live context. `data` points into a box kept until the context is freed.
        unsafe { (self.core.lib.render_set_update_callback)(self.handle, Some(call_update), data) };
        updates.push(boxed);
    }

    fn new_frame(&self) -> bool {
        // SAFETY: a live context.
        unsafe { (self.core.lib.render_update)(self.handle) & ffi::RENDER_UPDATE_FRAME != 0 }
    }

    fn render(&self, params: &mut [ffi::RenderParam]) -> Result<(), Error> {
        debug_assert_eq!(params.last().map(|p| p.kind), Some(ffi::RENDER_INVALID));
        // SAFETY: a live context and a list that ends as the API asks. The callers check what
        // the data points at.
        let code = unsafe { (self.core.lib.render)(self.handle, params.as_mut_ptr()) };
        if code < 0 {
            return Err(Error::Mpv { doing: "drawing a frame".into(), reason: self.core.lib.describe(code) });
        }
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: a live context, freed once. After this no update callback runs, and the
        // player it holds is destroyed only after it.
        unsafe { (self.core.lib.render_free)(self.handle) };
    }
}

// SAFETY: libmpv's render API may be used from any one thread at a time, and every method
// here takes `&mut self` except the callback setter and the update check, which libmpv allows
// from any thread.
unsafe impl Send for Context {}

unsafe extern "C" fn call_update(data: *mut c_void) {
    // SAFETY: `data` is an `Update` kept alive until the context is freed.
    unsafe { (*(data as *const Update))() };
}

/// The pixel layouts the software renderer draws, four bytes a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwFormat {
    /// Blue, green, red, then a byte to ignore: Wayland's `XRGB8888` on a little-endian
    /// machine, so a frame can go straight into a `wl_shm` buffer.
    Bgr0,
    /// Red, green, blue, then a byte to ignore.
    Rgb0,
}

impl SwFormat {
    fn name(self) -> &'static std::ffi::CStr {
        match self {
            Self::Bgr0 => c"bgr0",
            Self::Rgb0 => c"rgb0",
        }
    }
}

/// libmpv's software renderer. Slower than the GPU one, but it needs no graphics card and its
/// frames can be handed between processes as plain memory, which is how a jailed player works.
pub struct SwRender {
    context: Context,
}

impl SwRender {
    pub fn new(player: &Player) -> Result<Self, Error> {
        let mut params = [ffi::RenderParam { kind: ffi::RENDER_API_TYPE, data: c"sw".as_ptr() as *mut c_void }, ffi::RenderParam { kind: ffi::RENDER_INVALID, data: std::ptr::null_mut() }];
        Ok(Self { context: Context::create(player, &mut params)? })
    }

    /// Calls `update` from one of libmpv's threads when there's something new to draw. It
    /// should only wake the thread that draws. It replaces any earlier one.
    pub fn on_update(&self, update: impl Fn() + Send + Sync + 'static) {
        self.context.on_update(update);
    }

    /// Whether there's a new frame to draw since this was last asked. Ask before every
    /// `render`, as libmpv expects.
    pub fn new_frame(&self) -> bool {
        self.context.new_frame()
    }

    /// Draws the current frame into `pixels`, scaled to fit `width` by `height` and
    /// letterboxed in black. `stride` is the bytes from one row to the next.
    pub fn render(&mut self, width: u32, height: u32, stride: usize, format: SwFormat, pixels: &mut [u8]) -> Result<(), Error> {
        if !fits(width, height, stride, pixels) {
            return Err(Error::Buffer);
        }
        let mut size = [width as c_int, height as c_int];
        let mut stride = stride;
        let mut params = [
            ffi::RenderParam { kind: ffi::RENDER_SW_SIZE, data: size.as_mut_ptr() as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_SW_FORMAT, data: format.name().as_ptr() as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_SW_STRIDE, data: &mut stride as *mut usize as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_SW_POINTER, data: pixels.as_mut_ptr() as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_INVALID, data: std::ptr::null_mut() },
        ];
        // libmpv writes every byte from the pointer to `stride * height`, padding included,
        // which `fits` checked is inside `pixels`.
        self.context.render(&mut params)
    }
}

/// Whether libmpv can draw a `width` by `height` frame into `pixels` with `stride`: it
/// writes `stride * height` bytes, and needs rows and the start aligned to whole pixels.
fn fits(width: u32, height: u32, stride: usize, pixels: &[u8]) -> bool {
    let row = width as usize * 4;
    width > 0
        && height > 0
        && width <= c_int::MAX as u32
        && height <= c_int::MAX as u32
        && stride >= row
        && stride.is_multiple_of(4)
        && (pixels.as_ptr() as usize).is_multiple_of(4)
        && stride.checked_mul(height as usize).is_some_and(|bytes| bytes <= pixels.len())
}

/// What libmpv's OpenGL renderer may use for hardware decoding besides OpenGL itself.
#[derive(Clone, Copy, Debug)]
pub enum Native {
    None,
    /// The app's live `wl_display`.
    Wayland(*mut c_void),
    /// A DRM render node, for a player with no display connection, such as a GPU helper.
    RenderNode(std::os::fd::RawFd),
}

/// libmpv's OpenGL renderer. The app owns the GL context, and makes it current on the
/// thread that creates, uses and drops this, which is why it can't move to another thread.
pub struct GlRender {
    context: Context,
    /// Not `Send`: freeing it needs its OpenGL context current, which is only known on the
    /// thread that made it.
    _same_thread: std::marker::PhantomData<*const ()>,
}

impl GlRender {
    /// # Safety
    /// An OpenGL context must be current on this thread, and stay current whenever this is
    /// used or dropped. `get_proc_address` must find that context's functions given
    /// `proc_context`. `native` must be live for as long as this is; it's what lets libmpv
    /// decode on the card without copying frames back (NVDEC needs nothing).
    pub unsafe fn new(player: &Player, get_proc_address: GetProcAddress, proc_context: *mut c_void, native: Native) -> Result<Self, Error> {
        let mut init = ffi::OpenGlInitParams { get_proc_address: Some(get_proc_address), get_proc_address_ctx: proc_context };
        let mut params = vec![
            ffi::RenderParam { kind: ffi::RENDER_API_TYPE, data: c"opengl".as_ptr() as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_OPENGL_INIT_PARAMS, data: &mut init as *mut _ as *mut c_void },
        ];
        let mut drm = ffi::OpenGlDrmParamsV2 { fd: -1, crtc_id: 0, connector_id: 0, atomic_request_ptr: std::ptr::null_mut(), render_fd: -1 };
        match native {
            Native::None => {}
            Native::Wayland(display) => params.push(ffi::RenderParam { kind: ffi::RENDER_WL_DISPLAY, data: display }),
            Native::RenderNode(fd) => {
                drm.render_fd = fd;
                params.push(ffi::RenderParam { kind: ffi::RENDER_DRM_DISPLAY_V2, data: &mut drm as *mut _ as *mut c_void });
            }
        }
        params.push(ffi::RenderParam { kind: ffi::RENDER_INVALID, data: std::ptr::null_mut() });
        Ok(Self { context: Context::create(player, &mut params)?, _same_thread: std::marker::PhantomData })
    }

    /// As for `SwRender::on_update`.
    pub fn on_update(&self, update: impl Fn() + Send + Sync + 'static) {
        self.context.on_update(update);
    }

    pub fn new_frame(&self) -> bool {
        self.context.new_frame()
    }

    /// Draws the current frame into framebuffer `fbo` (0 for the window's own), `width` by
    /// `height`. `internal_format` is the framebuffer's, such as `GL_RGBA8`, or 0 if unknown.
    /// `flip_y` for a framebuffer whose rows run bottom to top, as the window's own does.
    ///
    /// # Safety
    /// The context this was made with must be current, and `fbo` must be one of its
    /// framebuffers of that size.
    pub unsafe fn render(&mut self, fbo: i32, width: i32, height: i32, internal_format: i32, flip_y: bool) -> Result<(), Error> {
        let mut target = ffi::OpenGlFbo { fbo, w: width, h: height, internal_format };
        let mut flip: c_int = c_int::from(flip_y);
        let mut params = [
            ffi::RenderParam { kind: ffi::RENDER_OPENGL_FBO, data: &mut target as *mut _ as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_FLIP_Y, data: &mut flip as *mut c_int as *mut c_void },
            ffi::RenderParam { kind: ffi::RENDER_INVALID, data: std::ptr::null_mut() },
        ];
        self.context.render(&mut params)
    }

    /// Tells libmpv a frame reached the screen, which it uses for timing. Optional.
    pub fn report_swap(&self) {
        // SAFETY: a live context.
        unsafe { (self.context.core.lib.render_report_swap)(self.context.handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_buffer_has_to_hold_every_row_with_its_padding() {
        let buffer = vec![0u32; 64];
        let bytes: &[u8] = bytemuck_bytes(&buffer);
        assert!(fits(8, 8, 32, bytes));
        assert!(!fits(8, 9, 32, bytes), "one row too many");
        assert!(!fits(9, 8, 32, bytes), "a row wider than its stride");
        assert!(!fits(8, 4, 34, bytes), "a stride that isn't whole pixels");
        assert!(!fits(0, 8, 32, bytes));
        assert!(!fits(8, 0, 32, bytes));
        assert!(!fits(4, 4, usize::MAX / 2, bytes), "a stride that overflows");
        assert!(!fits(4, 4, 16, &bytes[1..]), "a start that isn't aligned");
    }

    fn bytemuck_bytes(words: &[u32]) -> &[u8] {
        // SAFETY: any u32s are valid bytes, and the length covers exactly those words.
        unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }
    }
}
