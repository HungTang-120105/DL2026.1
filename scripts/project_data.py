"""Restore CET's small pinned graph inputs without rewriting the source manifest."""

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from acquire import SOURCES, get
from r10_common import file_hash

from dga.data import prepare


def run():
    manifest = json.loads(Path("data/SOURCES.json").read_text())
    portable = json.loads(Path("checkpoints/cet_seed111.json").read_text())
    required = {
        p: h for p, h in portable["prediction_sources"].items() if p.startswith("data/processed/")
    }
    if all(Path(p).exists() and file_hash(p) == h for p, h in required.items()):
        print("CET graph inputs already match pinned checksums")
        return
    repo, commit = SOURCES["GDAs-OT"]
    raw = Path("data/raw/gdas_ot")
    for name in ["DO_data", "GO_data", "HumanNet_data", "Dis2Gene"]:
        path = Path(f"external/GDAs-OT/data/{name}.zip")
        get(repo, commit, f"data/{name}.zip", path, manifest[path.as_posix()]["sha256"])
        with zipfile.ZipFile(path) as archive:
            if any(
                ".." in Path(item.filename).parts or Path(item.filename).is_absolute()
                for item in archive.infolist()
            ):
                raise ValueError("Unsafe archive member")
            archive.extractall(raw)
    destination = Path(portable["data"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="cet_prepare_") as temporary:
        prepare(raw, temporary)
        for path, expected in required.items():
            generated = Path(temporary) / Path(path).name
            if file_hash(generated) != expected:
                raise ValueError(
                    "Rebuilt input differs from pinned matrix; use recorded dependency versions: "
                    + path
                )
        destination.mkdir(exist_ok=True)
        for path in Path(temporary).iterdir():
            target = destination / path.name
            if target.exists() and file_hash(target) != file_hash(path):
                raise ValueError("Refuse replacing an existing different input: " + str(target))
            if not target.exists():
                shutil.copyfile(path, target)
    print("CET graph inputs rebuilt and verified; data/SOURCES.json unchanged")


if __name__ == "__main__":
    run()
