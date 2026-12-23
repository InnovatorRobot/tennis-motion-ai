"""THETIS: 55 players, shadow swings, one front camera (Gourgari et al., CVPR Workshops 2013).

The videos are mirrored, so right-handers look left-handed. No licence is stated, so never
commit the videos or anything extracted from them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..config import find_root
from ..schema import Clip
from .base import DATASETS, Dataset

URL = "https://github.com/THETIS-dataset/dataset"
# folder -> stroke
FOLDERS = {
    "forehand_flat": "forehand",
    "forehand_openstands": "forehand",
    "backhand": "backhand",
    "backhand2hands": "backhand",
    "flat_service": "serve",
}
FIRST_EXPERT = 32
# Checked by eye, for every player. In these videos the racket is in the right hand as you see it,
# in all others in the left hand. The videos are mirrored, so these players are left-handers.
RIGHT_IN_VIDEO = {5, 7, 8, 19, 24, 46, 48, 52}
# The serves of these two are filed under each other's number, as clothes and racket hand show.
SWAPPED_SERVES = {18: 19, 19: 18}


@DATASETS.register("thetis")
class Thetis(Dataset):
    def __init__(self, root: str = "data/thetis", folders: list[str] | None = None) -> None:
        self.root = find_root() / root
        self.folders = folders or list(FOLDERS)
        if unknown := set(self.folders) - set(FOLDERS):
            raise ValueError(f"Unknown THETIS folders: {sorted(unknown)}")

    def clips(self) -> list[Clip]:
        names = [
            f"{folder}/{f.name}"
            for folder in FOLDERS
            for f in sorted((self.root / "VIDEO_RGB" / folder).glob("*.avi"))
        ]
        listing = self.root / "clips.txt"  # enough to train from cached poses, without videos
        if not names and listing.exists():
            names = listing.read_text().split()
        out = []
        for name in names:
            folder, file = name.split("/")
            if folder not in self.folders:
                continue
            stem = Path(file).stem
            number = int(stem.split("_")[0][1:])
            if FOLDERS[folder] == "serve":
                number = SWAPPED_SERVES.get(number, number)
            out.append(
                Clip(
                    id=f"{folder}__{stem}",
                    video=self.root / "VIDEO_RGB" / folder / file,
                    stroke=FOLDERS[folder],
                    player=f"p{number}",
                    expert=number >= FIRST_EXPERT,
                    group=folder,
                    hands={"backhand": 1, "backhand2hands": 2}.get(folder),
                    hand="right" if number in RIGHT_IN_VIDEO else "left",
                )
            )
        if not out:
            raise FileNotFoundError(f"No THETIS clips in {self.root}. Run: tmotion download")
        return sorted(out, key=lambda c: c.id)

    def download(self) -> None:
        """Fetch only the folders we use (about 1.6 GB)."""

        def git(*args: str) -> None:
            subprocess.run(["git", "-C", str(self.root), *args], check=True)

        if not (self.root / ".git").exists():
            self.root.parent.mkdir(parents=True, exist_ok=True)
            flags = ["--filter=blob:none", "--no-checkout", "--depth=1"]
            subprocess.run(["git", "clone", *flags, URL, str(self.root)], check=True)
        git("sparse-checkout", "set", *(f"VIDEO_RGB/{f}" for f in self.folders))
        git("checkout")
