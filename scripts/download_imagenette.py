"""Pobiera Imagenette (wersja 320 px, ok. 330 MB) do data/imagenette2-320.

Imagenette (fast.ai) to 10 klas z ImageNet; nie ma wśród nich klasy "toaster", więc każdy obraz jest dobrym tłem.
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", help="katalog docelowy")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "imagenette2-320"
    if (target / "train").exists() and (target / "val").exists():
        print(f"już pobrane: {target}")
        return

    archive = out / "imagenette2-320.tgz"
    if not archive.exists():
        with urllib.request.urlopen(URL) as response, open(archive.with_suffix(".part"), "wb") as file:
            total = int(response.headers.get("Content-Length", 0))
            with tqdm(total=total, unit="B", unit_scale=True, desc="pobieranie") as bar:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
                    bar.update(len(chunk))
        archive.with_suffix(".part").rename(archive)

    print("rozpakowywanie...")
    with tarfile.open(archive) as tar:
        tar.extractall(out, filter="data")
    archive.unlink()
    for split in ("train", "val"):
        print(f"{split}: {sum(1 for _ in (target / split).rglob('*.JPEG'))} obrazów")


if __name__ == "__main__":
    main()
