//! The colour tests (ALI-2420): the clips in `clips/mod.rs`, played through libmpv's software
//! renderer exactly as the apps set it up. A clip passes when every pixel inside every patch
//! lands within two steps per channel of the colour it was made from. This is the renderer
//! CI can run: it needs no graphics card. The GPU renderer's run is `examples/colour-gpu.rs`.
//!
//! Each clip is drawn at its own size and at half size, as a window would shrink it, and once
//! more without the crate's colour settings, for the record of what they change.
//!
//! Not yet covered: HDR (PQ, HLG), which tone-maps by design and needs its own reference, and
//! real screen recordings checked against screenshots.
//!
//! Needs `ffmpeg` and `ffprobe` with libx264, libx265, libvpx and libaom, and libmpv.
//! `cargo test --test colour -- --list` names the cases; a name after `--` runs the cases
//! whose names contain it.

mod clips;

use std::process::ExitCode;

use alias_playback::Hwdec;
use clips::{Case, HEIGHT, TOLERANCE, WIDTH, cases, check_the_maths, make_clip, misses, play_cpu};

fn main() -> ExitCode {
    check_the_maths();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cases = cases();
    if args.iter().any(|a| a == "--list") {
        for case in &cases {
            println!("{}: test", case.name());
        }
        return ExitCode::SUCCESS;
    }
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let cases: Vec<Case> = cases.into_iter().filter(|c| filters.is_empty() || filters.iter().any(|f| c.name().contains(f.as_str()))).collect();
    let dir = std::env::temp_dir().join(format!("alias-playback-colour-{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("can't make {}: {e}", dir.display());
        return ExitCode::FAILURE;
    }
    println!("\n{} colour cases, software renderer, tolerance {TOLERANCE} steps:\n", cases.len());
    let mut failed = 0;
    for case in &cases {
        let name = case.name();
        let result = make_clip(case, &dir).and_then(|clip| {
            let mut problems = Vec::new();
            // At its own size, and shrunk as a window would draw it.
            for size in [(WIDTH, HEIGHT), (WIDTH / 2, HEIGHT / 2)] {
                let (drawn, _) = play_cpu(&clip, size, Hwdec::Off, true)?;
                problems.extend(misses(&drawn, size).into_iter().map(|m| format!("at {}x{}: {m}", size.0, size.1)));
            }
            // Without the colour settings, for the record: what they're there for.
            let unfixed = misses(&play_cpu(&clip, (WIDTH, HEIGHT), Hwdec::Off, false)?.0, (WIDTH, HEIGHT));
            Ok((problems, unfixed))
        });
        match result {
            Ok((problems, unfixed)) if problems.is_empty() => {
                let note = if unfixed.is_empty() { String::new() } else { format!("  (without the colour settings: {})", unfixed.join("; ")) };
                println!("ok    {name}{note}");
            }
            Ok((problems, _)) => {
                failed += 1;
                println!("FAIL  {name}");
                for problem in problems {
                    println!("        {problem}");
                }
            }
            Err(e) => {
                failed += 1;
                println!("FAIL  {name}: {e}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("\n{} passed, {failed} failed\n", cases.len() - failed);
    if failed == 0 { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
