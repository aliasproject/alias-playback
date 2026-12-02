//! libmpv playback for Alias Project's apps: Alias View, Gannet and Nitrate.
//!
//! - [`Player`]: one libmpv player, set up from [`Options`], with the events every app needs
//!   (position, duration, pause, volume, mute, end).
//! - [`SwRender`] and [`GlRender`]: drawing its frames on the CPU into memory, or with OpenGL.
//! - [`options::colour`]: the colour settings for each way of drawing, in one place, proved
//!   by the colour tests in `tests/colour.rs`.
//! - [`helper`] and [`jail`]: a player in another process, jailed, with frames in shared
//!   memory, for files nobody has vouched for.
//!
//! Every app behaves the same where it should: a video stops on its last frame instead of
//! closing, and nothing of the user's own mpv setup is read.
//!
//! libmpv is opened at run time, so an app using this starts without it and only loses
//! playback.

pub mod ffi;
pub mod gpu;
pub mod gpu_helper;
pub mod helper;
pub mod jail;
pub mod options;
pub mod player;
pub mod render;

pub use options::{Audio, Hwdec, Options, RenderPath, Vendor};
pub use player::{Error, Event, Player};
pub use render::{GlRender, Native, SwFormat, SwRender};
