//! The bubblewrap jail a helper player runs in: no home, no network, no other processes,
//! read-only system files, and only the descriptors `helper::start` hands it. An app adds a
//! seccomp filter of its own inside, through `helper::run`'s `lock_down`.
//!
//! What this doesn't stop: code that took over the player can read the one file and system
//! files, draw into its frames, and use the sound socket. A sound server normally lets its
//! clients record too, so with sound on that can include the microphone.

use std::ffi::OsStr;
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
}
