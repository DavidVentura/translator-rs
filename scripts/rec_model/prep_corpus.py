"""Download a script's corpus and keep the lines written in its characters.

  python prep_corpus.py georgian --out data/georgian_corpus.txt

Sources are named in the script definition. Leipzig files are already split into sentences.
Wikipedia dumps are for scripts Leipzig does not cover, or when it is down.
"""

import argparse
import bz2
import html
import os
import re
import tarfile
import urllib.request
from collections.abc import Iterator

import script as scripts

LEIPZIG = "https://downloads.wortschatz-leipzig.de/corpora/{}.tar.gz"
WIKI = "https://dumps.wikimedia.org/{0}wiki/latest/{0}wiki-latest-pages-articles.xml.bz2"

# Enough text for a corpus without reading all of a large Wikipedia.
WIKI_LINES = 400_000

_BLOCKS = re.compile(r"<!--.*?-->|<ref[^>/]*/>|<ref.*?</ref>|<(math|gallery|code|timeline|table|syntaxhighlight).*?</\1>", re.S)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}|\{\|[^{}]*\|\}", re.S)
_LINK = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]")
_MEDIA = re.compile(r"\[\[[^\[\]|:]+:[^\[\]]*\]\]")
_URL = re.compile(r"\[?https?://[^\s\]]*([^\]\n]*)\]?")


def fetch(url: str, path: str) -> None:
    if not os.path.exists(path):
        print(f"downloading {url}", flush=True)
        # Wikimedia refuses Python's default agent.
        request = urllib.request.Request(url, headers={"User-Agent": "rec-corpus/1.0"})
        with urllib.request.urlopen(request, timeout=60) as src, open(path + ".part", "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        os.rename(path + ".part", path)


def leipzig(name: str, work: str) -> Iterator[str]:
    path = os.path.join(work, name + ".tar.gz")
    fetch(LEIPZIG.format(name), path)
    with tarfile.open(path) as tar:
        for member in tar:
            if member.name.endswith("-sentences.txt"):
                for line in tar.extractfile(member):
                    yield line.decode("utf-8").rstrip("\n").split("\t", 1)[-1]


def wikitext_to_lines(text: str) -> Iterator[str]:
    text = _BLOCKS.sub(" ", html.unescape(text))
    for pattern in (_TEMPLATE, _LINK):  # innermost first
        while True:
            shorter = pattern.sub("" if pattern is _TEMPLATE else r"\1", _MEDIA.sub("", text))
            if shorter == text:
                break
            text = shorter
    text = re.sub(r"<[^>]*>|'{2,}|__\w+__", "", _URL.sub(r"\1", text))
    for line in text.split("\n"):
        if not line.startswith(("=", "|", "!", "{", "}")):
            yield line.lstrip("*#:; ")


def wiki(language: str, work: str, sentence_end: str) -> Iterator[str]:
    path = os.path.join(work, f"{language}wiki.xml.bz2")
    fetch(WIKI.format(language), path)
    split = re.compile(rf"(?<=[.!?{re.escape(sentence_end)}])\s+")
    page: list[str] | None = None
    with bz2.open(path, "rt", encoding="utf-8") as dump:
        for line in dump:
            if "<text" in line:
                page = []
                line = line[line.index("<text"):].split(">", 1)[1]
            if page is None:
                continue
            page.append(line.split("</text>")[0])
            if "</text>" in line:
                # Twice, because the dump escapes the escapes already in the wikitext.
                for paragraph in wikitext_to_lines(html.unescape("".join(page))):
                    yield from split.split(paragraph)
                page = None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", nargs="+", help="use these sources instead of the script's own")
    ap.add_argument("--work-dir", default="/tmp/rec_corpora")
    args = ap.parse_args()

    script = scripts.load(args.script)
    os.makedirs(args.work_dir, exist_ok=True)
    out: dict[str, None] = {}
    for source in args.corpus or script.corpus:
        kind, name = source.split(":", 1)
        lines = {"leipzig": leipzig, "wiki": wiki}[kind](
            name, args.work_dir, *((script.sentence_end,) if kind == "wiki" else ())
        )
        before, read = len(out), 0
        for line in lines:
            read += 1
            cleaned = script.clean(line)
            # A line without the script's own letters is left over from markup or a citation.
            if cleaned and (kind == "leipzig" or any(m.owns(c) for c in cleaned for m in script.members)):
                out[cleaned] = None
            if kind == "wiki" and len(out) - before >= WIKI_LINES:
                break
        print(f"{source}: kept {len(out) - before} of {read} lines")
        if len(out) == before:
            raise SystemExit(f"{source}: nothing usable")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {len(out)} lines -> {args.out}")


if __name__ == "__main__":
    main()
