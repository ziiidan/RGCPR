#!/usr/bin/env python3
from __future__ import annotations

import pathlib
import re
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".bash",
    ".cfg",
    ".ini",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
REQUIRED = {
    "README.md",
    "RELEASE_SCOPE.md",
    "LICENSE",
    "CITATION.cff",
    "requirements.txt",
    "run_rgcp.py",
    "scripts/run_rgcp.sh",
    "scripts/run_noniid_ablation.sh",
    "scripts/run_causal_writeback_stress.sh",
    "rgcpr/semantic_prompt/bundle_repair.py",
    "rgcpr/semantic_prompt/cache.py",
    "rgcpr/semantic_prompt/image_learner.py",
    "rgcpr/semantic_prompt/image_simulator.py",
    "rgcpr/semantic_prompt/receiver_guided.py",
}
FORBIDDEN_DIR_PREFIXES = ("outputs", "analysis", "data", "figures")
FORBIDDEN_SUFFIXES = {
    ".ckpt",
    ".csv",
    ".jpeg",
    ".jpg",
    ".npz",
    ".pdf",
    ".png",
    ".pt",
    ".pth",
    ".tar",
    ".zip",
}
FORBIDDEN_NAMES = {
    ".env",
    "credentials",
    "credentials.json",
    "id_rsa",
    "id_ed25519",
}
MACOS_HOME_PATTERN = "/" + "Users" + r"/[^/\s]+/"
SERVER_HOME_PATTERN = "/" + "home" + r"/(?:project/)?[^/\s]+/"
FORBIDDEN_PATTERNS = {
    "macOS home path": re.compile(MACOS_HOME_PATTERN),
    "server home path": re.compile(SERVER_HOME_PATTERN),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    paths = [p for p in ROOT.rglob("*") if ".git" not in p.relative_to(ROOT).parts]
    directories = [path for path in paths if path.is_dir()]
    files = [path for path in paths if path.is_file()]
    relative_files = {path.relative_to(ROOT).as_posix() for path in files}

    missing = sorted(REQUIRED - relative_files)
    if missing:
        fail("missing required files: " + ", ".join(missing))

    for path in directories:
        relative = path.relative_to(ROOT)
        if any(part.startswith(FORBIDDEN_DIR_PREFIXES) for part in relative.parts):
            fail(f"forbidden artifact directory: {relative}")
        if path.name == "__pycache__":
            fail(f"generated local artifact: {relative}")

    for path in files:
        relative = path.relative_to(ROOT)
        if path.name in FORBIDDEN_NAMES:
            fail(f"credential-like file: {relative}")
        if any(
            part.startswith(FORBIDDEN_DIR_PREFIXES)
            for part in relative.parts[:-1]
        ):
            fail(f"forbidden artifact directory: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            fail(f"forbidden artifact type: {relative}")
        if "__pycache__" in relative.parts or path.name == ".DS_Store":
            fail(f"generated local artifact: {relative}")
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != "LICENSE":
            continue
        text = path.read_text(encoding="utf-8")
        for label, pattern in FORBIDDEN_PATTERNS.items():
            if pattern.search(text):
                fail(f"{label} found in {relative}")

    print(
        "PASS: public core-code release contains no datasets, results, "
        "figures, model weights, archives, absolute user paths, or email addresses"
    )


if __name__ == "__main__":
    main()
