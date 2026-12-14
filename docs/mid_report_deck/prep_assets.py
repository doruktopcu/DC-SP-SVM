"""Slide assets derived from figures/ (crops only; the source figures are not changed)."""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets"


def main():
    OUT.mkdir(exist_ok=True)
    im = Image.open(ROOT / "figures" / "spsvm_prelim3_resid_map.png")
    w, h = im.size
    im.crop((int(w * 0.665), int(h * 0.055), w, h)).save(OUT / "final_map_panel.png")
    print("final_map_panel.png", im.size, "->", Image.open(OUT / "final_map_panel.png").size)


if __name__ == "__main__":
    main()
