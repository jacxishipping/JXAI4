"""Freeze four derived GGUF identities from explicitly supplied F32 Qwen conversions."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

PATTERN = [9707, 11, 358, 1079, 264, 1602, 315, 279, 1817, 13, 198, 785, 3482, 374, 220, 16]
BASELINE = "bac79680ae7049f9cc230726d975fe25ef29f07e"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision(value):
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("An exact lowercase 40-character commit is required")
    return value


def prepare(args):
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = []
    for size, source, source_revision in (("1.5b", args.small_f32, args.small_revision), ("7b", args.large_f32, args.large_revision)):
        source = source.resolve()
        original_hash = digest(source)
        for format_name in ("Q4_0", "Q8_0"):
            identity = f"qwen2.5-{size}-instruct-v2-{format_name.lower()}"
            destination = output / f"{identity}.gguf"
            command = [str(args.quantizer.resolve()), "--pure", str(source), str(destination), format_name, "1"]
            completed = subprocess.run(command, capture_output=True, text=True, check=True)
            (output / f"{identity}.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
            checkpoints.append({"id": identity, "size": size, "format": format_name,
                                "file_name": destination.name, "file_len": destination.stat().st_size,
                                "sha256": digest(destination), "source_f32_sha256": original_hash,
                                "source_repository": f"Qwen/Qwen2.5-{size.upper()}-Instruct",
                                "source_revision": source_revision, "conversion_command": command})
        if digest(source) != original_hash:
            raise ValueError("Source conversion changed while preparing corpus")
    prompts = []
    for count in (512, 2048):
        ids = [PATTERN[index % len(PATTERN)] for index in range(count)]
        prompts.append({"tokens": count, "ids": ids, "sha256": hashlib.sha256(b"".join(token.to_bytes(4, "little") for token in ids)).hexdigest()})
    manifest = {"schema_version": 1, "qualification_status": "pending",
                "baseline_commit": BASELINE, "reference_revision": args.reference_revision,
                "quantizer_sha256": digest(args.quantizer), "checkpoints": checkpoints, "prompts": prompts,
                "numerical_tolerance": {"absolute": 3e-5, "relative": 3e-5},
                "context_tokens": 4096, "chunk_tokens": 256, "block_tokens": 256}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-f32", type=Path, required=True)
    parser.add_argument("--large-f32", type=Path, required=True)
    parser.add_argument("--small-revision", type=revision, required=True)
    parser.add_argument("--large-revision", type=revision, required=True)
    parser.add_argument("--reference-revision", type=revision, required=True)
    parser.add_argument("--quantizer", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    prepare(parser.parse_args())
