"""Materialize audited handoffs and derive protected masks and official sleeve measurements."""
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from bamnet import masks
from bamnet.official_dataset import garment_labels, protected_from_official, read_labels, read_pose


def copy_member(archive: ZipFile, name: str, destination: Path) -> None:
    content: bytes = archive.read(name)
    if destination.exists():
        if destination.read_bytes() != content:
            raise FileExistsError(f"Existing official input differs from the handoff: path={destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)


def main() -> None:
    handoff: Path = Path("person2_person3 outputs")
    root: Path = Path("data/derived")
    prefix: str = "PropVTON_Shared_Handoff/Person_1_BAMNet/"
    with ZipFile(handoff / "PropVTON_Shared_Handoff.zip") as archive:
        for name in archive.namelist():
            relative: str = name.removeprefix(prefix)
            if name.startswith(prefix) and re.fullmatch(r"(train|test)/(automasker_M0|densepose|schp/lip|schp/atr)/\d{5}_00\.png", relative):
                copy_member(archive, name, root / relative)
    for split in ("train", "test"):
        with ZipFile(handoff / f"derived_{split}.zip") as archive:
            for name in archive.namelist():
                if re.fullmatch(rf"{split}/(dwpose/\d{{5}}_00\.json|skeleton/\d{{5}}_00\.png)", name):
                    copy_member(archive, name, root / name)
    sleeves: dict[str, float] = {}
    for split in ("train", "test"):
        ids: list[str] = sorted(path.stem for path in (Path("data/VITON-HD") / split / "image").glob("*.jpg")
                                if not path.name.startswith("._"))
        for number, person_id in enumerate(ids, start=1):
            lip: NDArray[np.uint8] = read_labels(root / split / "schp/lip" / f"{person_id}.png", 19)
            densepose: NDArray[np.uint8] = read_labels(root / split / "densepose" / f"{person_id}.png", 24)
            protected: NDArray[np.uint8] = protected_from_official(lip, densepose)
            destination: Path = root / split / "protected_P" / f"{person_id}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                existing: NDArray[np.uint8] = read_labels(destination, 255)
                if not np.array_equal(existing, protected * 255):
                    raise FileExistsError(f"Protected mask differs from the derived official mask: path={destination}")
            else:
                Image.fromarray(protected * 255).save(destination)
            pose: NDArray[np.float32] = read_pose(root / split / "dwpose" / f"{person_id}.json")
            fraction: float | None = masks.measure_sleeve_fraction(garment_labels(lip), pose)
            if fraction is None:
                raise ValueError(f"Cannot measure official garment sleeves: split={split}, person_id={person_id}")
            sleeves[person_id] = fraction
            if number % 1000 == 0:
                print(json.dumps({"split": split, "prepared": number, "total": len(ids)}), flush=True)
    Path("configs/garment_sleeves_official.json").write_text(json.dumps(sleeves, sort_keys=True) + "\n")
    print(json.dumps({"prepared_garments": len(sleeves)}), flush=True)


if __name__ == "__main__":
    main()
