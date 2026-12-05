# Windows and WSL development

Windows remains a development environment, not a newly supported runtime or
release-performance target. WSL is useful for Linux tools and build/test
iteration; neither WSL nor ARM emulation replaces the two controlled native
Linux qualification hosts required by `docs/V2.md`.

## Install without an automatic restart

Run from an administrator PowerShell after checking the current installation:

```powershell
wsl --status
wsl --list --verbose
wsl --install --no-distribution --enable-wsl1 --web-download
```

If Windows reports a restart is required, save work and restart manually when
convenient. Do not assume a successful installer exit means Linux can run before
the optional component is active. No repository script restarts Windows or
changes firmware, hypervisor configuration or existing distributions.

On a machine without virtualization or nested virtualization, finish setup
after the restart with WSL 1:

```powershell
wsl --install --distribution Ubuntu-24.04 --web-download --no-launch --version 1
wsl --list --verbose
wsl --distribution Ubuntu-24.04
```

The first interactive launch creates the Linux user. On a virtualization-capable
machine WSL 2 can be selected instead; enabling nested virtualization may require
the Windows host's infrastructure owner. Do not enable it by weakening security
settings. Keep Linux development checkouts in the distribution's Linux filesystem
when practical, install the repository-pinned Rust 1.85 toolchain, and use the
normal locked Cargo and Python test commands.

## Linux development checks

Install build dependencies from PowerShell without changing the distribution's
default user:

```powershell
wsl --distribution Ubuntu-24.04 --user root --exec apt-get update
wsl --distribution Ubuntu-24.04 --user root --exec apt-get install -y --no-install-recommends build-essential pkg-config curl ca-certificates
```

In the Ubuntu shell, install the pinned toolchain for that Linux user and clone
the development checkout into the Linux filesystem:

```sh
curl --proto '=https' --tlsv1.2 --fail --location https://sh.rustup.rs -o /tmp/rustup-init.sh
sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain 1.85.0
. "$HOME/.cargo/env"
rustup component add --toolchain 1.85.0 rustfmt clippy
git clone https://github.com/jacxishipping/JXAI4.git "$HOME/JXAI4"
cd "$HOME/JXAI4"
export CARGO_BUILD_JOBS=2
cargo check --workspace --all-targets --features rci-bench/v2 --locked
cargo fmt --all --check
cargo clippy --workspace --all-targets --features rci-bench/v2 --locked -- -D warnings
cargo test --workspace --features rci-bench/v2 --locked
python3 -m unittest discover -s scripts -p 'test_*.py'
cargo build --workspace --release --features rci-bench/v2 --locked
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --locked
```

These commands do not download model weights. Tests requiring external qualified
checkpoints remain ignored unless their documented fixtures are provisioned;
passing the development suite is not model qualification. WSL results must stay
separate from native release evidence even when every development check passes.

## Qualification boundary

An x86-64 Windows machine cannot supply native ARM64 evidence. A 32 GiB/four-core
host cannot meet the 64 GiB/eight-physical-core gate by changing WSL limits.
Do not register WSL as `rci-v2-qualified`, fabricate CPU topology/governor records,
accept noisy results, or weaken admission limits to make a run appear qualified.
Provision the real native hosts separately and keep their measurements isolated
from ordinary CI and development workloads.
