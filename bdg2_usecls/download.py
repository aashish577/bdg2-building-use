"""Download the two BDG2 files this project needs and verify their checksums."""
import hashlib
import shutil
import urllib.request
from pathlib import Path

from . import config


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(temporary, "wb") as out:
        shutil.copyfileobj(response, out)
    temporary.replace(destination)


def ensure_data(data_dir: Path = config.DATA_DIR, verify: bool = True) -> Path:
    """Download metadata.csv and raw electricity.csv if they are missing.

    Files already present are re-used. A checksum mismatch raises an error,
    because it usually means a Git LFS pointer (a 130-byte text file) was
    saved instead of the data.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in config.DATA_FILES.items():
        path = data_dir / name
        if not path.exists():
            print(f"Downloading {name} ...")
            download_file(spec["url"], path)
        if verify:
            actual = sha256_of(path)
            if actual != spec["sha256"]:
                raise RuntimeError(
                    f"{path} has SHA-256 {actual}, expected {spec['sha256']}. "
                    "Delete the file and download it again."
                )
        print(f"OK  {name}  ({path.stat().st_size / 1e6:.1f} MB)")
    return data_dir


if __name__ == "__main__":
    ensure_data()
