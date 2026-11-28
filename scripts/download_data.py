"""Pobiera zdjęcia teł do treningu patcha i dzieli je na trening / walidację.

- COCO val2017 (ok. 815 MB, 5000 zdjęć): codzienne sceny z ludźmi, krzesłami, stołami, laptopami...
  4500 do treningu, 500 do walidacji.
- Places365, zbiór walidacyjny 256x256 (ok. 525 MB): wybrane kategorie pomieszczeń typowych dla uczelni
  (sale, korytarze, biura, biblioteki, laboratoria...), po 100 zdjęć na kategorię: 80 do treningu, 20 do walidacji.

Wynik (domyślnie data/backgrounds):
  coco/train, coco/val, places/train/<kategoria>, places/val/<kategoria>
"""
import argparse
import shutil
import tarfile
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

COCO_URL = "http://images.cocodataset.org/zips/val2017.zip"
PLACES_URL = "https://data.csail.mit.edu/places/places365/val_256.tar"
PLACES_FILELIST_URL = "https://data.csail.mit.edu/places/places365/filelist_places365-standard.tar"

PLACES_CATEGORIES = [
    "/a/art_studio", "/a/atrium/public", "/a/auditorium", "/b/biology_laboratory", "/b/bookstore",
    "/c/cafeteria", "/c/campus", "/c/classroom", "/c/computer_room", "/c/conference_center",
    "/c/conference_room", "/c/corridor", "/d/dining_hall", "/e/elevator/door", "/e/elevator_lobby",
    "/f/food_court", "/g/gymnasium/indoor", "/h/home_office", "/l/lecture_room", "/l/library/indoor",
    "/l/lobby", "/l/locker_room", "/o/office", "/o/office_building", "/o/office_cubicles",
    "/p/physics_laboratory", "/r/reception", "/s/science_museum", "/s/server_room", "/s/stage/indoor",
    "/s/staircase", "/w/waiting_room",
]
PLACES_TRAIN_PER_CLASS = 80
COCO_VAL = 500


def download(url: str, path: Path) -> Path:
    if path.exists():
        return path
    part = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(part, "wb") as file:
        total = int(response.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=path.name) as bar:
            while chunk := response.read(1 << 20):
                file.write(chunk)
                bar.update(len(chunk))
    part.rename(path)
    return path


def prepare_coco(out: Path, cache: Path) -> None:
    if (out / "coco/val").exists():
        print("COCO: już gotowe")
        return
    archive = download(COCO_URL, cache / "val2017.zip")
    with zipfile.ZipFile(archive) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".jpg"))
        for i, name in enumerate(tqdm(names, desc="COCO: rozpakowywanie")):
            split = "val" if i >= len(names) - COCO_VAL else "train"
            target = out / "coco" / split / Path(name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"COCO: {len(names) - COCO_VAL} trening, {COCO_VAL} walidacja")


def prepare_places(out: Path, cache: Path) -> None:
    if (out / "places/val").exists():
        print("Places365: już gotowe")
        return
    with tarfile.open(download(PLACES_FILELIST_URL, cache / "filelist_places365-standard.tar")) as tar:
        categories = tar.extractfile("categories_places365.txt").read().decode().split("\n")
        val_list = tar.extractfile("places365_val.txt").read().decode().split("\n")
    index_to_name = {int(line.split()[1]): line.split()[0] for line in categories if line.strip()}
    wanted = {index for index, name in index_to_name.items() if name in PLACES_CATEGORIES}
    missing = set(PLACES_CATEGORIES) - {index_to_name[i] for i in wanted}
    if missing:
        raise SystemExit(f"nieznane kategorie Places365: {missing}")

    files_by_class = defaultdict(list)
    for line in val_list:
        if line.strip():
            file_name, index = line.split()
            if int(index) in wanted:
                files_by_class[int(index)].append(file_name)
    destination = {}
    for index, files in files_by_class.items():
        folder = index_to_name[index].strip("/").split("/", 1)[1].replace("/", "_")
        for i, file_name in enumerate(sorted(files)):
            split = "train" if i < PLACES_TRAIN_PER_CLASS else "val"
            destination[file_name] = out / "places" / split / folder / file_name

    with tarfile.open(download(PLACES_URL, cache / "val_256.tar")) as tar:
        for member in tqdm(tar, desc="Places365: rozpakowywanie wybranych kategorii"):
            target = destination.get(Path(member.name).name)
            if target is not None and member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    for split in ("train", "val"):
        print(f"Places365 {split}: {sum(1 for _ in (out / 'places' / split).rglob('*.jpg'))} zdjęć")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/backgrounds", help="katalog docelowy")
    parser.add_argument("--keep-archives", action="store_true", help="nie usuwaj pobranych archiwów")
    args = parser.parse_args()

    out = Path(args.out)
    cache = out / "_archives"
    cache.mkdir(parents=True, exist_ok=True)
    prepare_places(out, cache)
    prepare_coco(out, cache)
    if not args.keep_archives:
        shutil.rmtree(cache)


if __name__ == "__main__":
    main()
