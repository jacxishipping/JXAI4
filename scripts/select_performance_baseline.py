"""Select an exact, explicitly sourced baseline, including imported root commits."""
import argparse
import json
from pathlib import Path
import re
import subprocess


def select_baseline(requested, requested_repository, repository, parent,
                    bootstrap, bootstrap_repository):
    for name in (repository, bootstrap_repository, requested_repository):
        if name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", name):
            raise ValueError("A GitHub owner/repository name is required")
    if not repository or not bootstrap_repository:
        raise ValueError("Candidate and bootstrap repositories are required")
    if not re.fullmatch(r"[0-9a-f]{40}", bootstrap) or bootstrap == "0" * 40:
        raise ValueError("An exact qualified bootstrap SHA is required")
    explicit = bool(requested and requested != "0" * 40)
    if requested_repository and not explicit:
        raise ValueError("A repository override requires an explicit baseline SHA")
    selected = requested if explicit else parent
    fallback = not selected
    if fallback:
        selected = bootstrap
    if not re.fullmatch(r"[0-9a-f]{40}", selected) or selected == "0" * 40:
        raise ValueError("An exact lowercase 40-character baseline SHA is required")
    return {"sha": selected,
            "repository": bootstrap_repository if fallback else requested_repository or repository,
            "qualified_bootstrap": bootstrap if fallback else "",
            "reason": ("Imported root has no parent; explicit historical bootstrap selected."
                       if fallback else "Requested event/manual baseline or candidate parent.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--requested-base", default="")
    parser.add_argument("--requested-repository", default="")
    parser.add_argument("--repository", required=True)
    parser.add_argument("--github-output", type=Path, required=True)
    args = parser.parse_args()
    parent = subprocess.run(["git", "-C", str(args.candidate_root), "rev-parse",
                             "--verify", "HEAD^"], capture_output=True, text=True)
    config = args.candidate_root / ".github"
    result = select_baseline(args.requested_base, args.requested_repository,
                             args.repository, parent.stdout.strip() if parent.returncode == 0 else "",
                             (config / "performance-baseline.txt").read_text().strip(),
                             (config / "performance-baseline-repository.txt").read_text().strip())
    with args.github_output.open("a") as stream:
        for name, value in result.items():
            stream.write(f"{name}={value}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
