"""Download every Google Fonts family for a script, with real bold and heavy weights.

  python fetch_fonts.py armenian --out ~/.local/share/fonts/google

FreeType draws only the default weight of a variable font, so each one is also cut into
fixed weights. Heavy type is what shop signs use and what every recognizer here has been
weakest at.
"""

import argparse
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

import script as scripts

INDEX = "https://fonts.google.com/metadata/fonts"
RAW = "https://raw.githubusercontent.com/google/fonts/main"
WEIGHTS = (400, 700, 900)


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def families(subsets: tuple[str, ...]) -> list[str]:
    text = get(INDEX).decode("utf-8")
    index = json.loads(text[text.index("{"):])["familyMetadataList"]
    return sorted(f["family"] for f in index if set(subsets) & set(f["subsets"]))


def fetch(family: str, out: str) -> int:
    """Number of font files written."""
    slug = re.sub(r"[^a-z0-9]", "", family.lower())
    for licence in ("ofl", "apache", "ufl"):
        base = f"{RAW}/{licence}/{slug}"
        try:
            metadata = get(f"{base}/METADATA.pb").decode("utf-8")
            break
        except urllib.error.HTTPError as err:
            if err.code != 404:
                raise
    else:
        print(f"  {family}: not in the google/fonts repository, skipped")
        return 0
    written = 0
    for name in sorted(set(re.findall(r'^\s*filename: "([^"]+\.ttf)"', metadata, re.M))):
        if "Italic" in name:
            continue
        data = get(f"{base}/{urllib.parse.quote(name)}")
        stem = re.sub(r"\[.*\]", "", name.removesuffix(".ttf"))
        font = TTFont(io.BytesIO(data))
        axes = {a.axisTag: a for a in font["fvar"].axes} if "fvar" in font else {}
        if "wght" not in axes:
            with open(os.path.join(out, name), "wb") as f:
                f.write(data)
            written += 1
            continue
        weight = axes["wght"]
        for value in sorted({min(max(w, weight.minValue), weight.maxValue) for w in WEIGHTS}):
            place = {tag: axis.defaultValue for tag, axis in axes.items()} | {"wght": value}
            fixed = instancer.instantiateVariableFont(TTFont(io.BytesIO(data)), place)
            fixed.save(os.path.join(out, f"{stem}-w{int(value)}.ttf"))
            written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    script = scripts.load(args.script)
    os.makedirs(args.out, exist_ok=True)
    names = families(script.google_fonts)
    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(lambda name: fetch(name, args.out), names))
    print(f"{script.name}: {sum(counts)} files from {sum(map(bool, counts))} of {len(names)} Google Fonts families -> {args.out}")


if __name__ == "__main__":
    main()
