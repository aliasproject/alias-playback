//! The bubblewrap jail a helper player runs in: no home, no network, no other processes,
//! read-only system files, and only the descriptors `helper::start` hands it. An app adds a
//! seccomp filter of its own inside, through `helper::run`'s `lock_down`.
//!
//! What this doesn't stop: code that took over the player can read the one file and system
//! files, draw into its frames, and use the sound socket. A sound server normally lets its
//! clients record too, so with sound on that can include the microphone.

use std::ffi::OsStr;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The jail every player gets, whatever the file: each bubblewrap option with its values.
pub const RULES: &[(&str, &[&str])] = &[
    // The process: alone, without privileges, and gone when the app is.
    ("--unshare-all", &[]),
    ("--cap-drop", &["ALL"]),
    ("--new-session", &[]),
    ("--die-with-parent", &[]),
    // System files, read-only. No /proc: /proc/self/mem would write to code pages without
    // asking for executable memory.
    ("--ro-bind", &["/usr", "/usr"]),
    ("--symlink", &["usr/bin", "/bin"]),
    ("--symlink", &["usr/lib", "/lib"]),
    ("--symlink", &["usr/lib", "/lib64"]),
    // Finding libraries without this works, but searches every folder for each one.
    ("--ro-bind-try", &["/etc/ld.so.cache", "/etc/ld.so.cache"]),
    ("--dev", &["/dev"]),
    ("--tmpfs", &["/tmp"]),
    // An environment with nothing of the user's in it.
    ("--clearenv", &[]),
    ("--setenv", &["HOME", "/tmp"]),
    ("--setenv", &["LC_ALL", "C"]),
];

/// Where the app's own program and the sound socket appear inside the jail.
pub const JAILED_SELF: &str = "/playback-helper";
const JAILED_SOUND: &str = "/sound-server";

/// bubblewrap's arguments for running `executable` jailed, up to and including the program
/// to run. The helper's own arguments go after.
pub fn arguments(executable: &Path, sound_socket: Option<&Path>) -> Vec<String> {
    let mut args = Vec::new();
    let mut rule = |option: &str, values: &[&str]| {
        args.push(option.to_owned());
        args.extend(values.iter().map(|value| (*value).to_owned()));
    };
    for (option, values) in RULES {
        rule(option, values);
    }
    rule("--ro-bind", &[&executable.to_string_lossy(), JAILED_SELF]);
    if let Some(socket) = sound_socket {
        rule("--ro-bind", &[&socket.to_string_lossy(), JAILED_SOUND]);
        rule("--setenv", &["PULSE_SERVER", &format!("unix:{JAILED_SOUND}")]);
    }
    rule("--", &[JAILED_SELF]);
    args
}

/// bubblewrap's arguments for a GPU helper: the jail every player gets, plus the graphics
/// card's device files, which drawing and decoding on it need. That's the drivers' attack
/// surface too, which Mike accepted for this (2026-12-02).
pub fn gpu_arguments(executable: &Path) -> Vec<String> {
    let mut args = arguments(executable, None);
    let run = args.len() - 2;
    let mut devices = vec!["--dev-bind".to_owned(), "/dev/dri".to_owned(), "/dev/dri".to_owned()];
    // NVIDIA's driver has its own device files beside the DRM ones.
    for name in ["nvidiactl", "nvidia0", "nvidia-modeset", "nvidia-uvm", "nvidia-uvm-tools"] {
        devices.extend(["--dev-bind-try".to_owned(), format!("/dev/{name}"), format!("/dev/{name}")]);
    }
    // Drivers find the card's details in /sys.
    devices.extend(["--ro-bind".to_owned(), "/sys".to_owned(), "/sys".to_owned()]);
    // NVIDIA's decoder (CUDA) won't start without /proc. The jail leaves /proc out because
    // writing /proc/self/mem changes code without asking for executable memory; with it in,
    // the helper's Landlock rules refuse opening anything outside /dev for writing.
    if Path::new("/dev/nvidiactl").exists() {
        devices.extend(["--proc".to_owned(), "/proc".to_owned()]);
    }
    args.splice(run..run, devices);
    args
}

/// The command that runs this program jailed with `helper_arg`, ready for `helper::start`.
/// With `sound`, the session's PulseAudio socket goes in too, if there is one.
pub fn command(helper_arg: &str, sound: bool) -> std::io::Result<Command> {
    let mut command = Command::new("bwrap");
    let socket = if sound { sound_socket() } else { None };
    command.args(arguments(&own_exe()?, socket.as_deref())).arg(helper_arg);
    Ok(command)
}

/// The session's sound server, where PulseAudio clients look for it. PipeWire serves this
/// socket too.
pub fn sound_socket() -> Option<PathBuf> {
    let runtime_dir = PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR")?);
    Some(runtime_dir.join("pulse/native")).filter(|path| path.exists())
}

/// This program's file, to bind into the jail and start again as a helper. After a package
/// upgrade replaces the running file, `current_exe` names ".../app (deleted)": the new file
/// at the same path is used then. With no file there (the app was removed while running),
/// this fails. `/proc/self/exe` can't stand in: bubblewrap would resolve it in its own
/// process, and bind itself.
pub fn own_exe() -> std::io::Result<PathBuf> {
    undeleted(std::env::current_exe()?).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "this program's file was removed while it ran"))
}

fn undeleted(exe: PathBuf) -> Option<PathBuf> {
    let Some(path) = exe.as_os_str().as_bytes().strip_suffix(b" (deleted)").map(|b| Path::new(OsStr::from_bytes(b))) else { return Some(exe) };
    path.is_file().then(|| path.to_path_buf())
}

/// Lets this process open files for writing only under `allowed` from now on, with Landlock.
/// For a GPU helper, whose jail has /proc for NVIDIA's decoder: `/proc/self/mem` can't be
/// opened for writing, so code can't be changed through it, while the card's device files
/// under /dev still can. Returns false if the kernel has no Landlock or refuses.
pub fn forbid_writes_outside(allowed: &[&Path]) -> bool {
    const CREATE_RULESET: libc::c_long = 444;
    const ADD_RULE: libc::c_long = 445;
    const RESTRICT_SELF: libc::c_long = 446;
    const RULE_PATH_BENEATH: libc::c_int = 1;
    const ACCESS_WRITE_FILE: u64 = 1 << 1;
    const ACCESS_TRUNCATE: u64 = 1 << 14;
    #[repr(C)]
    struct Ruleset {
        handled_access_fs: u64,
    }
    #[repr(C, packed)]
    struct PathBeneath {
        allowed_access: u64,
        parent_fd: i32,
    }
    // Truncating is writing too, from Landlock ABI 3; older kernels handle only the first.
    // SAFETY: asking for the ABI version, with no ruleset.
    let abi = unsafe { libc::syscall(CREATE_RULESET, std::ptr::null::<Ruleset>(), 0usize, 1u32) };
    if abi < 1 {
        return false;
    }
    let handled = if abi >= 3 { ACCESS_WRITE_FILE | ACCESS_TRUNCATE } else { ACCESS_WRITE_FILE };
    let ruleset = Ruleset { handled_access_fs: handled };
    // SAFETY: a valid ruleset of the size given.
    let fd = unsafe { libc::syscall(CREATE_RULESET, &ruleset as *const Ruleset, size_of::<Ruleset>(), 0u32) };
    if fd < 0 {
        return false;
    }
    // SAFETY: a new descriptor, owned here.
    let ruleset_fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(fd as i32) };
    for path in allowed {
        let Ok(dir) = std::fs::File::open(path) else { continue };
        let rule = PathBeneath { allowed_access: handled, parent_fd: dir.as_raw_fd() };
        // SAFETY: a live ruleset and a valid rule.
        if unsafe { libc::syscall(ADD_RULE, ruleset_fd.as_raw_fd(), RULE_PATH_BENEATH, &rule as *const PathBeneath, 0u32) } != 0 {
            return false;
        }
    }
    // SAFETY: plain integers and a live ruleset. No new privileges is what Landlock asks for.
    unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && libc::syscall(RESTRICT_SELF, ruleset_fd.as_raw_fd(), 0u32) == 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jail_shows_what_it_should_and_no_more() {
        let words = arguments(Path::new("/opt/app"), None);
        let text = words.join(" ");
        assert!(text.contains("--unshare-all") && text.contains("--die-with-parent") && text.contains("--clearenv") && text.contains("--cap-drop ALL"));
        assert!(text.contains("--ro-bind /opt/app /playback-helper"));
        assert!(!text.contains("PULSE_SERVER"), "no socket, no sound");
        assert!(!text.contains(" /home") && !text.contains("/run/user") && !text.contains("/proc"));
        assert_eq!(words.last().unwrap(), JAILED_SELF);
        let position = |word: &str| words.iter().position(|w| w == word).unwrap();
        assert!(position("--clearenv") < position("--setenv"), "clearing the environment after setting it would undo it");
        let with_sound = arguments(Path::new("/opt/app"), Some(Path::new("/run/user/1000/pulse/native"))).join(" ");
        assert!(with_sound.contains("--ro-bind /run/user/1000/pulse/native /sound-server"));
        assert!(with_sound.contains("--setenv PULSE_SERVER unix:/sound-server"));
    }

    #[test]
    fn an_upgraded_program_is_started_from_its_new_file_and_a_removed_one_not_at_all() {
        let dir = std::env::temp_dir().join(format!("alias-playback-exe-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let new = dir.join("app");
        std::fs::write(&new, b"").unwrap();
        assert_eq!(undeleted(dir.join("app (deleted)")), Some(new.clone()));
        assert_eq!(undeleted(dir.join("gone (deleted)")), None, "no new file: nothing bubblewrap can bind");
        assert_eq!(undeleted(new.clone()), Some(new));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// In a child process, as Landlock can't be lifted once on.
    #[test]
    fn after_landlock_proc_self_mem_cant_be_written_but_dev_can() {
        // SAFETY: the child only makes system calls and exits.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            let on = forbid_writes_outside(&[Path::new("/dev")]);
            let mem = std::fs::OpenOptions::new().write(true).open("/proc/self/mem").is_err();
            let null = std::fs::OpenOptions::new().write(true).open("/dev/null").is_ok();
            let tmp = std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(std::env::temp_dir().join(format!("landlock-{}", std::process::id()))).is_err();
            // SAFETY: leaving the forked child without running the parent's destructors.
            unsafe { libc::_exit(i32::from(on) | i32::from(mem) << 1 | i32::from(null) << 2 | i32::from(tmp) << 3) };
        }
        let mut status = 0;
        // SAFETY: waiting for our own child.
        unsafe { libc::waitpid(pid, &mut status, 0) };
        let bits = libc::WEXITSTATUS(status);
        assert_eq!(bits & 1, 1, "Landlock went on");
        assert_eq!(bits & 2, 2, "/proc/self/mem refused for writing");
        assert_eq!(bits & 4, 4, "/dev/null still writable");
        assert_eq!(bits & 8, 8, "nothing else writable");
    }
}
