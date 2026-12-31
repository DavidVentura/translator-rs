"""Turn a script's raw corpus into the training corpus plus the matching keys.txt. One pass,
so the text the generator reads and the classes the model trains on cannot drift apart.

  1. trim    - a character becomes a class if the script always keeps it, or if the corpus
               has it at least --min-count times. Lines with any other character go. This
               prunes archaic letters and unused parts of a block.
  2. balance - a merged script's members are cut to the smallest one's line count, so a
               corpus-heavy member does not dominate.
  3. fill    - every class is lifted to its target count, from real excerpts first and
               `Text.placed` for what the corpus does not have.

  python build_corpus.py georgian --raw data/georgian_corpus.txt \\
      --out-corpus data/georgian_corpus.bal.txt --out-keys paddle/georgian_latin_dict.txt
"""

import argparse
import collections
import os
import random

import script as scripts


def keep(script: scripts.Script, raw: list[str], min_count: int) -> tuple[frozenset, list[str]]:
    """The model's classes and the lines written entirely in them."""
    always = script.always & script.charset
    counts = collections.Counter(ch for line in raw for ch in line)
    kept = always | {ch for ch in script.charset if counts[ch] >= min_count}
    while True:
        lines = [line for line in raw if set(line) <= kept | {" "}]
        # Dropping lines can take a character's last example with it.
        seen = set().union(*map(set, lines)) if lines else set()
        gone = kept - always - seen
        if not gone:
            return frozenset(kept - {" "}), lines
        kept = kept - gone


def balance(script: scripts.Script, lines: list[str], rng: random.Random) -> tuple[list[str], dict]:
    if len(script.members) == 1:
        return list(lines), {script.name: len(lines)}
    buckets: dict[str | None, list[str]] = collections.defaultdict(list)
    for line in lines:
        buckets[script.member_of(line)].append(line)
    latin = buckets.pop(None, [])
    missing = {m.name for m in script.members} - set(buckets)
    if missing:
        raise SystemExit(f"{script.name}: no corpus lines for {sorted(missing)}")
    size = min(map(len, buckets.values()))
    out = [line for member in buckets.values() for line in rng.sample(member, size)]
    out += rng.sample(latin, min(len(latin), size))
    return out, {name: len(member) for name, member in buckets.items()}


def fill(
    script: scripts.Script, lines: list[str], kept: frozenset, floor: int, rng: random.Random
) -> tuple[list[str], list[str]]:
    target = dict.fromkeys(kept, floor)
    if script.caps:
        target |= {up: script.caps.target for up in script.capitals if up in kept & script.always}
    text = scripts.Text(script, lines, kept)
    count = collections.Counter(ch for line in lines for ch in line)
    real: dict[str, None] = {}
    placed: list[str] = []
    # Rarest first, recounting after every line: a line brings many characters, so this
    # pays off much of the tail for free.
    for glyph in sorted(kept, key=lambda g: (count[g], g)):
        if count[glyph] >= target[glyph]:
            continue
        for line in text.excerpts(glyph, rng):
            if count[glyph] >= target[glyph]:
                break
            if line not in real:
                real[line] = None
                count.update(line)
        while count[glyph] < target[glyph]:
            line = text.placed(glyph, rng)
            if glyph not in line or not set(line) <= kept | {" "}:
                raise SystemExit(f"{script.name}: placing {glyph!r} gave {line!r}")
            placed.append(line)
            count.update(line)
    return list(real), placed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--raw", required=True, help="cleaned corpus from prep_corpus.py")
    ap.add_argument("--out-corpus", required=True)
    ap.add_argument("--out-keys", required=True, help="the model's class list, for training and inference")
    ap.add_argument("--min-count", type=int, default=10)
    ap.add_argument("--floor", type=int, default=300, help="fewest examples of any class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    script = scripts.load(args.script)
    rng = random.Random(args.seed)
    with open(args.raw, encoding="utf-8") as f:
        raw = [line for line in f.read().split("\n") if line.strip()]

    kept, trimmed = keep(script, raw, args.min_count)
    lines, per_member = balance(script, trimmed, rng)
    real, placed = fill(script, lines, kept, args.floor, rng)
    out = lines + real + placed
    rng.shuffle(out)

    for path, rows in ((args.out_corpus, out), (args.out_keys, sorted(kept))):  # no space: use_space_char adds it
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    print(f"lines: raw {len(raw)}, trimmed {len(trimmed)}, balanced {len(lines)}, out {len(out)}")
    print(f"added: {len(real)} real excerpts, {len(placed)} placed ({100 * (len(real) + len(placed)) / len(out):.1f}% of the corpus)")
    print(f"classes: {len(kept)} of {len(script.charset - {' '})} candidates")
    print(f"lines per member before balancing: {per_member}")


if __name__ == "__main__":
    main()
