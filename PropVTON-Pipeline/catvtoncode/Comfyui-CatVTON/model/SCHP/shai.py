"""Small manual directory listing helper for SCHP datasets."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_root", nargs="?", default=os.environ.get("SCHP_IMAGE_ROOT", "data/YOOX-Images"))
    args = parser.parse_args()
    root_path = Path(args.image_root)
    if not root_path.is_dir():
        parser.error(f"image directory does not exist: {root_path}")
    for root, _dirs, files in os.walk(root_path):
        for filename in files:
            if filename.lower().endswith(".jpg"):
                print(Path(root) / filename)


if __name__ == "__main__":
    main()
