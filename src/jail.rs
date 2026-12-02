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
    // Debian's alternatives: some libraries are links through here (libblas, which libmpv
    // needs there). Links only, no settings.
    ("--ro-bind-try", &["/etc/alternatives", "/etc/alternatives"]),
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
        // Debian and Fedora keep the 64-bit loader in /usr/lib64 (or a link there); Arch keeps
        // everything in /usr/lib. Point /lib64 at whichever this system has.
        if *values == ["usr/lib", "/lib64"] && Path::new("/usr/lib64").is_dir() {
            rule(option, &["usr/lib64", "/lib64"]);
            continue;
        }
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

/// bubblewrap's arguments for a GPU helper on a card made by `vendor`: the jail every player
/// gets, plus that card's device files, which drawing and decoding on it need, and nothing
/// for any other maker. That's the drivers' attack surface too, which Mike accepted for this
/// (2026-12-02).
///
/// With `sound_socket` (see [`sound_socket`]), the session's PulseAudio socket goes in
/// read-only, as for the CPU helper, and the player should use `Audio::Pulse`. PipeWire's own
/// socket is never bound: its clients reach every stream, screen casts and cameras included.
pub fn gpu_arguments(executable: &Path, vendor: crate::options::Vendor, sound_socket: Option<&Path>) -> Vec<String> {
    let mut args = arguments(executable, sound_socket);
    let run = args.len() - 2;
    // A user namespace of the jail's own. The helper's seccomp filter (`forbid_memory_writes`)
    // keeps it from making another inside: one would give back the privileges the jail drops,
    // enough to mount a procfs of its own and reach /proc/self/mem with no /proc granted.
    // bubblewrap's `--disable-userns` would do the same, but it writes
    // /proc/sys/user/max_user_namespaces, which is read-only in an LXC container, so the jail
    // wouldn't start in one.
    let mut grants = vec!["--unshare-user".to_owned()];
    grants.extend(["--dev-bind".to_owned(), "/dev/dri".to_owned(), "/dev/dri".to_owned()]);
    // Drivers find the card's details in /sys.
    grants.extend(["--ro-bind".to_owned(), "/sys".to_owned(), "/sys".to_owned()]);
    if vendor == crate::options::Vendor::Nvidia {
        // NVIDIA's driver has its own device files beside the DRM ones.
        for name in ["nvidiactl", "nvidia0", "nvidia-modeset", "nvidia-uvm", "nvidia-uvm-tools"] {
            grants.extend(["--dev-bind-try".to_owned(), format!("/dev/{name}"), format!("/dev/{name}")]);
        }
        // NVDEC (CUDA) won't start without /proc. It's a fresh one for the jail's own process
        // namespace (`--unshare-all` includes PIDs), so it shows only the jail. The helper's
        // `lock_down_gpu_helper` keeps /proc/self/mem from being written.
        grants.extend(["--proc".to_owned(), "/proc".to_owned()]);
    }
    args.splice(run..run, grants);
    args
}

/// What a GPU helper's `lock_down` should do, before it has any other threads (Landlock
/// applies to the calling thread and the ones it starts later, not to those already running): Landlock lets it open files for writing only
/// under /dev, and seccomp refuses the system calls that write another process's or its own
/// memory from outside (`ptrace`, `process_vm_writev` and their kin). With /proc in the jail
/// for NVIDIA, that keeps code from being changed through /proc/self/mem or those calls.
///
/// Landlock is required only when the jail has /proc (NVIDIA), which is what it guards. Some
/// kernels leave Landlock out (Proxmox's, for one); without /proc the helper still runs there,
/// with Landlock tried and the seccomp filter required.
pub fn lock_down_gpu_helper() -> bool {
    let landlock = forbid_writes_outside(&[Path::new("/dev")]);
    let needs_landlock = Path::new("/proc/self/mem").exists();
    (landlock || !needs_landlock) && forbid_memory_writes()
}

/// A seccomp filter that refuses, with `EPERM`, the system calls that reach into a process's
/// memory (`ptrace`, `process_vm_readv`, `process_vm_writev`, `pidfd_getfd`, `kcmp`) and those
/// that make or join namespaces or mount (`mount` and the newer mount API, `umount2`,
/// `unshare`, `setns`, `pivot_root`, and `clone` with any `CLONE_NEW*` flag). `clone3` gets `ENOSYS`, as under
/// Flatpak: its flags are in memory, where seccomp can't look, and libc then falls back to
/// `clone`. On x86-64, x32 system calls are refused too, as they'd get past the numbers here.
/// Everything else is allowed: libmpv and the drivers need a lot.
pub fn forbid_memory_writes() -> bool {
    #[cfg(target_arch = "x86_64")]
    const ARCH: u32 = 0xC000_003E;
    #[cfg(target_arch = "aarch64")]
    const ARCH: u32 = 0xC000_00B7;
    const LD_W_ABS: u16 = 0x20;
    const JEQ_K: u16 = 0x15;
    const JGE_K: u16 = 0x35;
    const JSET_K: u16 = 0x45;
    const RET_K: u16 = 0x06;
    const ALLOW: u32 = 0x7fff_0000;
    const KILL: u32 = 0x8000_0000;
    const ERRNO: u32 = 0x0005_0000;
    const NR: u32 = 0;
    const ARCH_OFFSET: u32 = 4;
    // The low half of the first argument, `clone`'s flags, on a little-endian machine.
    const ARG0_LOW: u32 = 16;
    // x32's system calls share x86-64's architecture number, with this bit set.
    const X32_BIT: u32 = 0x4000_0000;
    let x32 = cfg!(target_arch = "x86_64");
    // Every namespace `clone` can make. CLONE_NEWTIME is left out: in `clone` that bit is part
    // of the exit signal, and only `unshare` and `clone3` take it, which are refused whole.
    const NEW_NAMESPACES: u32 = (libc::CLONE_NEWNS | libc::CLONE_NEWCGROUP | libc::CLONE_NEWUTS | libc::CLONE_NEWIPC | libc::CLONE_NEWUSER | libc::CLONE_NEWPID | libc::CLONE_NEWNET) as u32;
    // Writing a process's memory from outside, and the ways to a filesystem of one's own
    // (a procfs with /proc/self/mem in it), as Gannet's player filter refuses.
    let refused = [
        libc::SYS_ptrace,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_pidfd_getfd,
        libc::SYS_kcmp,
        libc::SYS_mount,
        libc::SYS_umount2,
        libc::SYS_unshare,
        libc::SYS_setns,
        libc::SYS_pivot_root,
        // The newer mount API, which makes a filesystem (a procfs too) with no `mount` call.
        libc::SYS_fsopen,
        libc::SYS_fsconfig,
        libc::SYS_fsmount,
        libc::SYS_fspick,
        libc::SYS_move_mount,
        libc::SYS_open_tree,
        libc::SYS_mount_setattr,
        // open_tree_attr (Linux 6.15), which libc doesn't name yet: the same number on x86-64
        // and aarch64, as every call from 424 on is.
        467,
    ];
    let stmt = |code: u16, k: u32| libc::sock_filter { code, jt: 0, jf: 0, k };
    let jump = |code: u16, k: u32, jt: usize, jf: usize| libc::sock_filter { code, jt: jt as u8, jf: jf as u8, k };
    let mut program = vec![stmt(LD_W_ABS, ARCH_OFFSET), jump(JEQ_K, ARCH, 1, 0), stmt(RET_K, KILL), stmt(LD_W_ABS, NR)];
    // The checks, then the endings they jump to: allow, ENOSYS, clone's flags, and EPERM.
    let checks = usize::from(x32) + refused.len() + 2;
    let allow = program.len() + checks;
    let (no_such_call, clone_flags, eperm) = (allow + 1, allow + 2, allow + 5);
    // A jump's targets count from the instruction after it.
    let to = |target: usize, from: usize| target - from - 1;
    if x32 {
        let at = program.len();
        program.push(jump(JGE_K, X32_BIT, to(eperm, at), 0));
    }
    for call in refused {
        let at = program.len();
        program.push(jump(JEQ_K, call as u32, to(eperm, at), 0));
    }
    let at = program.len();
    program.push(jump(JEQ_K, libc::SYS_clone3 as u32, to(no_such_call, at), 0));
    let at = program.len();
    program.push(jump(JEQ_K, libc::SYS_clone as u32, to(clone_flags, at), 0));
    debug_assert_eq!(program.len(), allow);
    program.push(stmt(RET_K, ALLOW));
    program.push(stmt(RET_K, ERRNO | libc::ENOSYS as u32));
    program.push(stmt(LD_W_ABS, ARG0_LOW));
    program.push(jump(JSET_K, NEW_NAMESPACES, 1, 0));
    program.push(stmt(RET_K, ALLOW));
    debug_assert_eq!(program.len(), eperm);
    program.push(stmt(RET_K, ERRNO | libc::EPERM as u32));
    let filter = libc::sock_fprog { len: program.len() as u16, filter: program.as_mut_ptr() };
    // Every thread the process already has gets it too (TSYNC), not just this one.
    const SET_MODE_FILTER: libc::c_ulong = 1;
    const FILTER_FLAG_TSYNC: libc::c_ulong = 1;
    // SAFETY: no new privileges, as seccomp asks of an unprivileged process, and a valid
    // program that outlives the call; the kernel copies it.
    unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && libc::syscall(libc::SYS_seccomp, SET_MODE_FILTER, FILTER_FLAG_TSYNC, &filter as *const libc::sock_fprog) == 0 }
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

    #[test]
    fn only_nvidia_gets_proc_and_its_devices() {
        use crate::options::Vendor;
        for vendor in [Vendor::Nvidia, Vendor::Amd, Vendor::Intel, Vendor::Apple, Vendor::Other] {
            let text = gpu_arguments(Path::new("/opt/app"), vendor, None).join(" ");
            let nvidia = vendor == Vendor::Nvidia;
            assert_eq!(text.contains("--proc /proc"), nvidia, "{vendor:?}");
            assert_eq!(text.contains("/dev/nvidia"), nvidia, "{vendor:?}");
            assert!(text.contains("--dev-bind /dev/dri /dev/dri") && text.contains("--unshare-all"), "{vendor:?}");
            assert!(text.contains("--unshare-user") && !text.contains("--disable-userns"), "--disable-userns can't start in an LXC container");
            assert!(!text.contains("/dev/video"), "no camera or other V4L2 devices");
            assert!(text.ends_with("-- /playback-helper"), "{vendor:?}");
            assert!(!text.contains("PULSE_SERVER") && !text.contains("pipewire"), "no socket, no sound");
            let with_sound = gpu_arguments(Path::new("/opt/app"), vendor, Some(Path::new("/run/user/1000/pulse/native"))).join(" ");
            assert!(with_sound.contains("--ro-bind /run/user/1000/pulse/native /sound-server") && with_sound.contains("--setenv PULSE_SERVER unix:/sound-server"), "{vendor:?}");
            assert!(with_sound.contains("--unshare-user") && with_sound.ends_with("-- /playback-helper"), "sound loosens nothing else: {vendor:?}");
            assert_eq!(
                with_sound.replace(" --ro-bind /run/user/1000/pulse/native /sound-server --setenv PULSE_SERVER unix:/sound-server", ""),
                text,
                "sound adds the socket and nothing else: {vendor:?}"
            );
            assert!(!with_sound.contains("pipewire-0"), "PipeWire's own socket is never bound");
        }
    }

    /// The GPU jail with the helper's filter on, with this test program standing in for the
    /// helper: `in_the_gpu_jail` below runs inside it. Skipped where bubblewrap or user
    /// namespaces aren't available (CI's containers), as it says.
    #[test]
    fn the_gpu_jail_cant_make_a_user_namespace() {
        let can_jail = Command::new("bwrap").args(["--unshare-user", "--ro-bind", "/", "/", "true"]).status().is_ok_and(|s| s.success());
        // The GPU jail binds /dev/dri, so it can't start where there's no card (CI).
        if !can_jail || !Path::new("/usr/bin/unshare").exists() || !Path::new("/dev/dri").is_dir() {
            eprintln!("skipped: no bubblewrap with user namespaces, or no /dev/dri, here");
            return;
        }
        // With sound too: the sound socket's bind loosens nothing. A plain file stands in for
        // the socket, as bubblewrap binds any file.
        let socket = std::env::temp_dir().join(format!("alias-playback-sound-{}", std::process::id()));
        std::fs::write(&socket, b"").unwrap();
        for sound in [None, Some(socket.as_path())] {
            let args = gpu_arguments(&std::env::current_exe().expect("own path"), crate::options::Vendor::Other, sound);
            let inside = Command::new("bwrap").args(&args).args(["--ignored", "--exact", "jail::tests::in_the_gpu_jail", "--test-threads=1", "--nocapture"]).output().expect("bubblewrap");
            let said = String::from_utf8_lossy(&inside.stdout);
            assert!(inside.status.success() && said.contains("1 passed"), "inside the jail, sound {sound:?}:\n{said}{}", String::from_utf8_lossy(&inside.stderr));
        }
        std::fs::remove_file(socket).unwrap();
    }

    /// Run inside the GPU jail by `the_gpu_jail_cant_make_a_user_namespace`. The jail alone lets
    /// a user namespace be made (since it can't use `--disable-userns`); the filter stops it,
    /// whichever way it's asked for.
    #[test]
    #[ignore = "runs inside the GPU jail, from the_gpu_jail_cant_make_a_user_namespace"]
    fn in_the_gpu_jail() {
        assert!(Path::new(JAILED_SELF).exists(), "only inside the jail");
        let unshare_user = || Command::new("/usr/bin/unshare").args(["--user", "true"]).status().expect("unshare").success();
        assert!(unshare_user(), "before the filter, the jail itself allows a user namespace");
        assert!(forbid_memory_writes(), "the filter went on");
        assert!(!unshare_user(), "unshare --user refused");
        let errno = || std::io::Error::last_os_error().raw_os_error();
        // SAFETY: clone with no stack works as fork does; a child, if the call isn't refused,
        // leaves at once.
        let cloned = unsafe { libc::syscall(libc::SYS_clone, (libc::CLONE_NEWUSER | libc::SIGCHLD) as libc::c_ulong, 0usize, 0usize, 0usize, 0usize) };
        if cloned == 0 {
            // SAFETY: leaving the child without running the parent's destructors.
            unsafe { libc::_exit(0) };
        }
        assert!(cloned == -1 && errno() == Some(libc::EPERM), "clone with CLONE_NEWUSER refused");
        // struct clone_args: flags, pidfd, child_tid, parent_tid, exit_signal, stack,
        // stack_size, tls.
        let mut clone_args = [0u64; 8];
        clone_args[0] = libc::CLONE_NEWUSER as u64;
        clone_args[4] = libc::SIGCHLD as u64;
        // SAFETY: a valid clone_args of the size given; a child leaves at once, as above.
        let cloned = unsafe { libc::syscall(libc::SYS_clone3, clone_args.as_ptr(), size_of_val(&clone_args)) };
        if cloned == 0 {
            // SAFETY: as above.
            unsafe { libc::_exit(0) };
        }
        assert!(cloned == -1 && errno() == Some(libc::ENOSYS), "clone3 says it doesn't exist");
        // libc falls back from clone3 to clone, so new processes and threads still start.
        assert!(Command::new("/usr/bin/true").status().expect("true").success(), "processes still start");
        assert!(std::thread::spawn(|| 1).join().is_ok(), "threads still start");
    }

    /// In a child process, as seccomp can't be lifted once on.
    #[test]
    fn after_the_filter_memory_writing_calls_are_refused() {
        // SAFETY: the child only makes system calls and exits.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            let on = forbid_memory_writes();
            let errno = || std::io::Error::last_os_error().raw_os_error();
            // SAFETY: calls that must fail; their arguments are never used if refused.
            let ptrace = unsafe { libc::ptrace(libc::PTRACE_TRACEME, 0, 0, 0) } == -1 && errno() == Some(libc::EPERM);
            let mut byte = 0u8;
            let local = libc::iovec { iov_base: &mut byte as *mut u8 as *mut _, iov_len: 1 };
            let remote = libc::iovec { iov_base: &mut byte as *mut u8 as *mut _, iov_len: 1 };
            // SAFETY: as above; writing this process's own byte to itself if it weren't refused.
            let vm_write = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) } == -1 && errno() == Some(libc::EPERM);
            // SAFETY: calls that must be refused before they do anything.
            let unshare = unsafe { libc::unshare(libc::CLONE_NEWUSER) } == -1 && errno() == Some(libc::EPERM);
            // SAFETY: as unshare; a child, if the call isn't refused, leaves at once.
            let cloned = unsafe { libc::syscall(libc::SYS_clone, (libc::CLONE_NEWNET | libc::SIGCHLD) as libc::c_ulong, 0usize, 0usize, 0usize, 0usize) };
            if cloned == 0 {
                // SAFETY: leaving the child without running the parent's destructors.
                unsafe { libc::_exit(0) };
            }
            let unshare = unshare && cloned == -1 && errno() == Some(libc::EPERM);
            let mount = unsafe { libc::mount(c"none".as_ptr(), c"/".as_ptr(), c"tmpfs".as_ptr(), 0, std::ptr::null()) } == -1 && errno() == Some(libc::EPERM);
            let still_works = unsafe { libc::getpid() } > 0 && unshare && mount;
            // SAFETY: leaving the forked child without running the parent's destructors.
            unsafe { libc::_exit(i32::from(on) | i32::from(ptrace) << 1 | i32::from(vm_write) << 2 | i32::from(still_works) << 3) };
        }
        let mut status = 0;
        // SAFETY: waiting for our own child.
        unsafe { libc::waitpid(pid, &mut status, 0) };
        let bits = libc::WEXITSTATUS(status);
        assert_eq!(bits & 1, 1, "the filter went on");
        assert_eq!(bits & 2, 2, "ptrace refused");
        assert_eq!(bits & 4, 4, "process_vm_writev refused");
        assert_eq!(bits & 8, 8, "unshare, clone with CLONE_NEWNET and mount refused, and other calls still allowed");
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
