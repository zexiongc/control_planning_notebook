#!/usr/bin/env python3
"""Download third-party MuJoCo models (pinned commit). Notebooks run offline afterward."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MENAGERIE_DIR = REPO_ROOT / "models" / "menagerie"
# Pin to a specific mujoco_menagerie commit for reproducibility.
MENAGERIE_COMMIT = "f47b84b020b4c17978dac20a9b3ad5e83a9b67e6"
MENAGERIE_ZIP_URL = (
    f"https://github.com/google-deepmind/mujoco_menagerie/archive/{MENAGERIE_COMMIT}.zip"
)
PANDA_SUBDIR = "franka_emika_panda"
MANIFEST_PATH = MENAGERIE_DIR / "DOWNLOAD_MANIFEST.json"


def _download(url: str) -> bytes:
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def download_panda(force: bool = False) -> Path:
    target = MENAGERIE_DIR / PANDA_SUBDIR
    if target.exists() and not force:
        print(f"Already present: {target}")
        return target

    MENAGERIE_DIR.mkdir(parents=True, exist_ok=True)
    raw = _download(MENAGERIE_ZIP_URL)
    digest = hashlib.sha256(raw).hexdigest()
    print(f"SHA256: {digest}")

    tmp = MENAGERIE_DIR / "_tmp_extract"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        zf.extractall(tmp)

    matches = list(tmp.glob(f"*/{PANDA_SUBDIR}"))
    if not matches:
        raise RuntimeError(f"Could not find {PANDA_SUBDIR} inside menagerie archive")
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(matches[0]), str(target))
    shutil.rmtree(tmp)

    # Copy LICENSE if present at robot folder or parent
    manifest = {
        "name": "franka_emika_panda",
        "upstream_url": "https://github.com/google-deepmind/mujoco_menagerie",
        "commit": MENAGERIE_COMMIT,
        "license": "Apache-2.0 (see LICENSE in robot folder)",
        "sha256_archive": digest,
        "local_modifications": (
            "None to MJCF files. Notebooks freeze a subset of joints in code."
        ),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Installed Panda model to {target}")
    print(f"Wrote {MANIFEST_PATH}")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()
    try:
        download_panda(force=args.force)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            "You can still run most notebooks. Chapter 04 arm demo will fall back "
            "to models/simple/planar_arm_2dof.xml.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
