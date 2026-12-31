#!/usr/bin/env python3
"""Write LICENSE-CRATES: the licences of all packages of other people that are compiled into the wheel.

Run this after Cargo.lock has changed. `--check` only says whether the file is right. It needs cargo, which downloads
the packages that are missing.
"""

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTICES = ROOT / "LICENSE-CRATES"

# The files with the text that counts, by the licence that a package names.
FILES = {
    "MIT": ["LICENSE"],
    "MIT OR Apache-2.0": ["LICENSE-MIT"],
    "Apache-2.0 OR MIT": ["LICENSE-MIT"],
    "MIT/Apache-2.0": ["LICENSE"],
    "Apache-2.0": ["LICENSE"],
    "BSD-3-Clause": ["LICENSE"],
    "bzip2-1.0.6": ["LICENSE"],
}
# Two packages bring a library in C along, which has a licence of its own, and others have another name for the file.
MORE = {
    "libdeflate-sys": ["LICENSE", "libdeflate/COPYING"],
    "saphyr-parser": ["LICENSE"],
    "snap": ["COPYING"],
    "twox-hash": ["LICENSE.txt"],
    "windows-link": ["license-mit"],
    "windows-sys": ["license-mit"],
    "zstd-sys": ["LICENSE", "LICENSE.BSD-3-Clause", "zstd/LICENSE"],
}

ABOUT = """\
These packages of other people are compiled into the library of torchpulsar's wheel. Rust's standard library is a part of
it too, under the same licence as libc below (MIT), from the same authors.
"""


def cargo(*args: str) -> str:
    return subprocess.run(["cargo", *args, "--locked"], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout


def packages() -> list[dict]:
    """What the module needs when it runs, on any platform."""
    tree = cargo(
        *("tree", "--package=torchpulsar-module", "--edges=normal,no-proc-macro", "--target=all"),
        *("--prefix=none", "--format={p}"),
    )
    linked = {tuple(line.split()[:2]) for line in tree.splitlines() if line}
    packages = json.loads(cargo("metadata", "--format-version=1"))["packages"]
    return sorted((p for p in packages if (p["name"], f"v{p['version']}") in linked), key=lambda p: p["name"])


def notices() -> str:
    text, needed = ABOUT, packages()
    for package in needed:
        if not (package["source"] or "").startswith("registry+"):
            continue
        name, licence = package["name"], package["license"]
        files = MORE.get(name) or FILES.get(licence)
        if files is None:
            raise SystemExit(f"{name} has the licence {licence}. If the wheel can have it, add it to FILES.")
        folder = Path(package["manifest_path"]).parent
        text += f"\n{'=' * 78}\n{name} {package['version']} ({licence})\n{package['repository']}\n"
        for file in files:
            text += f"{'-' * 78}\n\n{(folder / file).read_text(encoding='utf-8').strip()}\n\n"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="write nothing")
    text = notices()
    if not parser.parse_args().check:
        NOTICES.write_text(text, encoding="utf-8")
    elif not NOTICES.is_file() or NOTICES.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{NOTICES} is out of date: run python module/licences.py")


if __name__ == "__main__":
    main()
