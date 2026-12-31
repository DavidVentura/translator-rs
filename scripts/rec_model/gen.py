"""Synthetic text-line strips for PP-OCRv6 rec fine-tuning.

  python gen.py georgian --out /tmp/geo --n 2000 --corpus georgian_corpus.bal.txt --dict georgian_latin_dict.txt
  python gen.py georgian --inspect ...   # a sheet of strips with their labels, to look over
  python gen.py georgian --check ...     # only test that every kind of line can be drawn
"""

import argparse
import os
import random

import recgen
import script as scripts


def check(script: scripts.Script, spec: recgen.Spec, text: scripts.Text) -> None:
    """Fail if some kind of line cannot be drawn. Sampling skips such lines silently, so a
    font gap would otherwise show up only as a model that never saw, say, a price."""
    rng = random.Random(0)
    failed = []
    for member in script.members:
        if left_out := script.unlisted_fonts(member):
            print(f"{member.name}: installed but not listed under a style, so not used: {', '.join(left_out)}")
        text.check_lookalikes(member)
    for member in text.lines:
        for kind, extra in (
            ("alone", ""), ("Latin", "WiFi"), ("digits", "2025"), ("address", text.address(rng)),
            *((f"price in {mark}", text.price(rng, mark)) for mark in text.currency),
        ):
            for capitals in (False, True) if script.caps else (False,):
                drawn = 0
                for _ in range(20):
                    line = f"{text.word(rng, member)} {extra}".strip()
                    if capitals:
                        line = script.upper(line)
                    drawn += recgen.plan_runs(line, spec, rng) is not None
                if drawn < 20:
                    failed.append(f"{member}, {'capitals, ' if capitals else ''}{kind}: {drawn}/20")
    if failed:
        raise SystemExit("cannot draw:\n  " + "\n  ".join(failed) + "\nInstall fonts covering these.")
    print(f"{script.name}: every kind of line can be drawn ({len(spec.fonts)} fonts, {len(spec.font_remap)} remapped)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script")
    ap.add_argument("--corpus", required=True, help="from build_corpus.py")
    ap.add_argument("--dict", required=True, help="keys.txt, the model's output classes")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--neg-frac", type=float, default=0.0)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not (args.out or args.check):
        ap.error("--out is required")

    script = scripts.load(args.script)
    with open(args.dict, encoding="utf-8") as f:
        vocab = frozenset(f.read().split("\n")) - {""}
    with open(args.corpus, encoding="utf-8") as f:
        corpus = [line for line in f.read().split("\n") if line]
    spec = scripts.make_spec(script, corpus, vocab)

    if args.check:
        check(script, spec, scripts.Text(script, corpus, vocab))
    elif args.inspect:
        rng = random.Random(args.seed)
        got, errs = [], []
        while len(got) < args.n:
            strip = recgen.sample_safe(rng, spec, args.neg_frac, errs)
            if strip:
                got.append(strip)
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, "inspect.png")
        recgen.write_inspect_sheet(got, path, scripts.to_visual if script.rtl else lambda s: s, spec)
        print(f"wrote {path} ({len(got)} samples)")
    else:
        recgen.write_dataset(spec, args.out, args.n, args.seed, args.prefix, args.neg_frac)


if __name__ == "__main__":
    main()
