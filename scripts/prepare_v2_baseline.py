"""Build an external benchmark adapter without modifying the v1 source tree."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "bac79680ae7049f9cc230726d975fe25ef29f07e"


def prepare(baseline, output):
    baseline, output = baseline.resolve(), output.resolve()
    revision = subprocess.check_output(["git", "-C", str(baseline), "rev-parse", "HEAD"], text=True).strip()
    if revision != BASELINE:
        raise ValueError("Baseline must be the accepted v1.0.0 commit")
    dirty = subprocess.check_output(["git", "-C", str(baseline), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError("Baseline checkout must be unchanged and clean")
    if output == baseline or baseline in output.parents:
        raise ValueError("Adapter must live outside the baseline checkout")
    output.mkdir(parents=True, exist_ok=False)
    dependencies = {name: {"path": (baseline / "crates" / name).as_posix()}
                    for name in ("rci-bench", "rci-runtime", "rci-hardware")}
    dependencies.update({"serde_json": "1", "sha2": "0.10"})
    manifest = '[package]\nname = "rci-v1-prefill-adapter"\nversion = "0.0.0"\nedition = "2024"\nrust-version = "1.85"\n\n[workspace]\n\n[features]\nv2 = []\n\n[dependencies]\n'
    for name, value in dependencies.items():
        if isinstance(value, dict):
            manifest += f'{name} = {{ path = {json.dumps(value["path"])} }}\n'
        else:
            manifest += f'{name} = {json.dumps(value)}\n'
    manifest += '\n[profile.release]\nopt-level = 3\nlto = "thin"\ncodegen-units = 1\npanic = "unwind"\n'
    (output / "Cargo.toml").write_text(manifest, encoding="utf-8")
    (output / "src").mkdir()
    (output / "src/main.rs").write_text('include!("v2-prefill.rs");\n', encoding="utf-8")
    shutil.copyfile(ROOT / "crates/rci-bench/examples/v2-prefill.rs", output / "src/v2-prefill.rs")
    lock = (baseline / "Cargo.lock").read_text(encoding="utf-8")
    lock += '\n[[package]]\nname = "rci-v1-prefill-adapter"\nversion = "0.0.0"\ndependencies = ["rci-bench", "rci-hardware", "rci-runtime", "serde_json", "sha2"]\n'
    (output / "Cargo.lock").write_text(lock, encoding="utf-8")
    subprocess.run(["cargo", "metadata", "--format-version", "1", "--manifest-path", str(output / "Cargo.toml")],
                   check=True, stdout=subprocess.DEVNULL)
    original = tomllib.loads((baseline / "Cargo.lock").read_text(encoding="utf-8"))
    resolved = tomllib.loads((output / "Cargo.lock").read_text(encoding="utf-8"))
    pinned = {(entry["name"], entry["version"], entry.get("source")): entry.get("checksum")
              for entry in original["package"] if entry.get("source")}
    for entry in resolved["package"]:
        if entry.get("source"):
            identity = (entry["name"], entry["version"], entry["source"])
            if identity not in pinned or pinned[identity] != entry.get("checksum"):
                raise ValueError("Adapter resolution changed a pinned external dependency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    arguments = parser.parse_args()
    prepare(arguments.baseline_root, arguments.output_directory)
