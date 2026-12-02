//! libmpv's C API: the calls this crate makes, looked up at run time.
//!
//! The library is opened with `dlopen` rather than linked, so an app that uses this crate
//! still starts on a system without libmpv and only loses playback. It also lets a jailed
//! helper load libmpv before its sandbox goes on. The types and numbers come from libmpv's
//! stable public headers (`mpv/client.h`, `mpv/render.h`), client API 2.x.

use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
use std::sync::OnceLock;

pub type Handle = *mut c_void;
pub type Callback = unsafe extern "C" fn(*mut c_void);
pub type GetProcAddress = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;

#[repr(C)]
pub struct Event {
    pub id: c_int,
    pub error: c_int,
    pub userdata: u64,
    pub data: *mut c_void,
}

#[repr(C)]
pub struct EventProperty {
    pub name: *const c_char,
    pub format: c_int,
    pub data: *mut c_void,
}

/// The start of `mpv_event_end_file`. Later fields exist, but only these two are read.
#[repr(C)]
pub struct EventEndFile {
    pub reason: c_int,
    pub error: c_int,
}

#[repr(C)]
pub struct RenderParam {
    pub kind: c_int,
    pub data: *mut c_void,
}

#[repr(C)]
pub struct OpenGlInitParams {
    pub get_proc_address: Option<GetProcAddress>,
    pub get_proc_address_ctx: *mut c_void,
}

#[repr(C)]
pub struct OpenGlFbo {
    pub fbo: c_int,
    pub w: c_int,
    pub h: c_int,
    pub internal_format: c_int,
}

/// `mpv_opengl_drm_params_v2`. Only `render_fd` is used here: it lets libmpv's VA-API
/// decoding share frames with OpenGL with no display connection at all.
#[repr(C)]
pub struct OpenGlDrmParamsV2 {
    pub fd: c_int,
    pub crtc_id: c_int,
    pub connector_id: c_int,
    pub atomic_request_ptr: *mut c_void,
    pub render_fd: c_int,
}

pub const FORMAT_NONE: c_int = 0;
pub const FORMAT_STRING: c_int = 1;
pub const FORMAT_FLAG: c_int = 3;
pub const FORMAT_DOUBLE: c_int = 5;

pub const EVENT_NONE: c_int = 0;
pub const EVENT_SHUTDOWN: c_int = 1;
pub const EVENT_GET_PROPERTY_REPLY: c_int = 3;
pub const EVENT_SET_PROPERTY_REPLY: c_int = 4;
pub const EVENT_COMMAND_REPLY: c_int = 5;
pub const EVENT_END_FILE: c_int = 7;
pub const EVENT_FILE_LOADED: c_int = 8;
pub const EVENT_VIDEO_RECONFIG: c_int = 17;
pub const EVENT_PLAYBACK_RESTART: c_int = 21;
pub const EVENT_PROPERTY_CHANGE: c_int = 22;
pub const EVENT_LOG_MESSAGE: c_int = 2;

#[repr(C)]
pub struct EventLogMessage {
    pub prefix: *const c_char,
    pub level: *const c_char,
    pub text: *const c_char,
    pub log_level: c_int,
}

pub const END_FILE_ERROR: c_int = 4;

pub const RENDER_INVALID: c_int = 0;
pub const RENDER_API_TYPE: c_int = 1;
pub const RENDER_OPENGL_INIT_PARAMS: c_int = 2;
pub const RENDER_OPENGL_FBO: c_int = 3;
pub const RENDER_FLIP_Y: c_int = 4;
pub const RENDER_WL_DISPLAY: c_int = 9;
pub const RENDER_DRM_DISPLAY_V2: c_int = 16;
pub const RENDER_SW_SIZE: c_int = 17;
pub const RENDER_SW_FORMAT: c_int = 18;
pub const RENDER_SW_STRIDE: c_int = 19;
pub const RENDER_SW_POINTER: c_int = 20;

pub const RENDER_UPDATE_FRAME: u64 = 1;

/// The only major version of the client API whose layout this file matches.
const API_MAJOR: c_ulong = 2;

/// Why libmpv couldn't be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoadError {
    /// `libmpv.so.2` isn't installed.
    Missing,
    /// It's there, but its client API isn't 2.x.
    WrongVersion(u32, u32),
    /// It's there, but lacks a function this crate calls.
    MissingFunction(&'static str),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => write!(f, "libmpv isn't installed"),
            Self::WrongVersion(major, minor) => write!(f, "libmpv's client API is {major}.{minor}, and {API_MAJOR}.x is needed"),
            Self::MissingFunction(name) => write!(f, "libmpv has no {name}"),
        }
    }
}

impl std::error::Error for LoadError {}

pub struct Library {
    pub create: unsafe extern "C" fn() -> Handle,
    pub initialize: unsafe extern "C" fn(Handle) -> c_int,
    pub terminate_destroy: unsafe extern "C" fn(Handle),
    pub error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    pub set_option_string: unsafe extern "C" fn(Handle, *const c_char, *const c_char) -> c_int,
    pub command: unsafe extern "C" fn(Handle, *mut *const c_char) -> c_int,
    pub command_async: unsafe extern "C" fn(Handle, u64, *mut *const c_char) -> c_int,
    pub set_property_async: unsafe extern "C" fn(Handle, u64, *const c_char, c_int, *mut c_void) -> c_int,
    pub get_property_async: unsafe extern "C" fn(Handle, u64, *const c_char, c_int) -> c_int,
    pub set_property: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_void) -> c_int,
    pub get_property: unsafe extern "C" fn(Handle, *const c_char, c_int, *mut c_void) -> c_int,
    pub get_property_string: unsafe extern "C" fn(Handle, *const c_char) -> *mut c_char,
    pub free: unsafe extern "C" fn(*mut c_void),
    pub observe_property: unsafe extern "C" fn(Handle, u64, *const c_char, c_int) -> c_int,
    pub wait_event: unsafe extern "C" fn(Handle, f64) -> *mut Event,
    pub set_wakeup_callback: unsafe extern "C" fn(Handle, Option<Callback>, *mut c_void),
    pub render_create: unsafe extern "C" fn(*mut Handle, Handle, *mut RenderParam) -> c_int,
    pub render_set_update_callback: unsafe extern "C" fn(Handle, Option<Callback>, *mut c_void),
    pub render_update: unsafe extern "C" fn(Handle) -> u64,
    pub render: unsafe extern "C" fn(Handle, *mut RenderParam) -> c_int,
    pub render_report_swap: unsafe extern "C" fn(Handle),
    pub render_free: unsafe extern "C" fn(Handle),
    pub request_log_messages: unsafe extern "C" fn(Handle, *const c_char) -> c_int,
}

// SAFETY: a table of function pointers into a library that stays loaded for the process.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

static LIBRARY: OnceLock<Result<Library, LoadError>> = OnceLock::new();

impl Library {
    /// libmpv, opened the first time it's asked for and kept for the life of the process.
    pub fn get() -> Result<&'static Library, LoadError> {
        LIBRARY.get_or_init(Self::open).as_ref().map_err(Clone::clone)
    }

    // Each lookup's type comes from the field it fills, which is the point of the struct.
    #[allow(clippy::missing_transmute_annotations)]
    fn open() -> Result<Self, LoadError> {
        // SAFETY: opening a system library by its versioned name. It's never closed, so the
        // pointers below stay good.
        let library = unsafe { libc::dlopen(c"libmpv.so.2".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if library.is_null() {
            return Err(LoadError::Missing);
        }
        macro_rules! sym {
            ($name:literal) => {{
                // SAFETY: looking up a name in the library opened above.
                let found = unsafe { libc::dlsym(library, concat!($name, "\0").as_ptr() as *const c_char) };
                if found.is_null() {
                    return Err(LoadError::MissingFunction($name));
                }
                // SAFETY: the field's type is the function's type in libmpv's public headers.
                unsafe { std::mem::transmute(found) }
            }};
        }
        let version: unsafe extern "C" fn() -> c_ulong = sym!("mpv_client_api_version");
        // SAFETY: takes nothing and returns a number.
        let version = unsafe { version() };
        if version >> 16 != API_MAJOR {
            return Err(LoadError::WrongVersion((version >> 16) as u32, (version & 0xffff) as u32));
        }
        Ok(Self {
            create: sym!("mpv_create"),
            initialize: sym!("mpv_initialize"),
            terminate_destroy: sym!("mpv_terminate_destroy"),
            error_string: sym!("mpv_error_string"),
            set_option_string: sym!("mpv_set_option_string"),
            command: sym!("mpv_command"),
            command_async: sym!("mpv_command_async"),
            set_property_async: sym!("mpv_set_property_async"),
            get_property_async: sym!("mpv_get_property_async"),
            set_property: sym!("mpv_set_property"),
            get_property: sym!("mpv_get_property"),
            get_property_string: sym!("mpv_get_property_string"),
            free: sym!("mpv_free"),
            observe_property: sym!("mpv_observe_property"),
            wait_event: sym!("mpv_wait_event"),
            set_wakeup_callback: sym!("mpv_set_wakeup_callback"),
            render_create: sym!("mpv_render_context_create"),
            render_set_update_callback: sym!("mpv_render_context_set_update_callback"),
            render_update: sym!("mpv_render_context_update"),
            render: sym!("mpv_render_context_render"),
            render_report_swap: sym!("mpv_render_context_report_swap"),
            render_free: sym!("mpv_render_context_free"),
            request_log_messages: sym!("mpv_request_log_messages"),
        })
    }

    /// libmpv's own words for an error code.
    pub fn describe(&self, code: c_int) -> String {
        // SAFETY: returns a static string for any code, unknown ones included.
        let text = unsafe { (self.error_string)(code) };
        if text.is_null() {
            return format!("error {code}");
        }
        // SAFETY: a static, terminated string, as above.
        unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
    }
}
