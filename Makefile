.PHONY: check colour-gpu

check:
	cargo fmt --check
	cargo clippy --all-targets --locked -- -D warnings
	cargo test --locked

# The colour tests on a graphics card. CI has none, so this is a bench step on the desktop
# and the M1 before a release.
colour-gpu:
	cargo run --release --locked --example colour-gpu
