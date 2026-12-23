"""Generate the in-context rule datasets.

A prompt is one complete in-context example of a rule followed by a second, token-disjoint instance of the
same rule with its last token removed; the removed token is the target. For the default ABA/ABB task:

    ABA:  A1 B1 A1 A2 B2 -> A2
    ABB:  A1 B1 B1 A2 B2 -> B2

Each row of the dataset is the prompt and its target as one space-separated string ("tok_7 tok_3 tok_7 tok_9
tok_1 tok_9"). Rules are chosen uniformly. Tokens are tok_1 ... tok_V; token index i below means tok_{i+1}.

The four experimental manipulations of the paper are all produced by this script:

    vocabulary size       --vocab_size V
    training-set size     --n_train N
    number of rules       --ten_rules            (ten length-5 rules instead of ABA/ABB)
    role-token bias       --bias_frac f          (a fraction f of the vocabulary can only fill one role)

With --bias_frac f > 0 the first floor(f*V/2) token indices can only fill role A, the next floor(f*V/2) only
role B, and the rest either role. Three test splits are written in addition to train/validation:

    test_standard            no role restriction at all (every token can fill every role)
    test_reversed            the two role-exclusive sets are swapped; shared tokens are still allowed
    test_reversed_exclusive  every token comes from the swapped role-exclusive sets (needs floor(f*V/2) >= 2)

Only test_reversed_exclusive is purely out-of-distribution when f < 1, because test_reversed still contains
prompts made of shared tokens only.

Validation and test prompts that also occur in the training split are resampled when the task has enough
distinct prompts to allow it; otherwise the overlap is reported.

Example:
    python generate_data.py --vocab_size 10000 --n_train 2000000 --n_val 2000 --seed 0 --out data/vocab10000
"""
import argparse
import json
import os

import numpy as np
from datasets import Dataset, DatasetDict

TWO_RULES = ["ABA", "ABB"]
TEN_RULES = ["ABABA", "ABABB", "ABCBA", "ABCBB", "ABCCC", "AAABA", "AAABB", "AABAA", "AABAB", "AABBA"]


def role_pools(vocab_size, bias_frac, roles, mode="train"):
    """Token indices allowed for each role.

    mode: "train" (role r may use its own exclusive block and the shared tokens), "reversed" (the exclusive
    blocks are shifted by one role), "reversed_exclusive" (shifted blocks only, no shared tokens).
    """
    k = len(roles)
    n_each = int(bias_frac * vocab_size / k)
    exclusive = [np.arange(i * n_each, (i + 1) * n_each) for i in range(k)]
    shared = np.arange(k * n_each, vocab_size)
    if mode != "train":
        exclusive = exclusive[1:] + exclusive[:1]
    if mode == "reversed_exclusive":
        return {r: exclusive[i] for i, r in enumerate(roles)}
    return {r: np.concatenate([exclusive[i], shared]) for i, r in enumerate(roles)}


def sample_distinct(pools, n, rng):
    """n rows with one token per pool; tokens within a row are distinct.

    Column j is uniform over pools[j] minus the tokens already drawn for the row, i.e. the roles are filled
    one after another without replacement.
    """
    out = np.empty((n, len(pools)), dtype=np.int64)
    for j, pool in enumerate(pools):
        col = pool[rng.integers(0, len(pool), size=n)]
        for _ in range(1000):
            clash = (out[:, :j] == col[:, None]).any(axis=1)
            if not clash.any():
                break
            col[clash] = pool[rng.integers(0, len(pool), size=int(clash.sum()))]
        else:
            raise RuntimeError("could not draw distinct tokens: a role pool is too small "
                               "(lower --bias_frac or raise --vocab_size)")
        out[:, j] = col
    return out


def generate_rows(n, rules, vocab_size, bias_frac, mode, rng):
    """n prompt strings (context followed by target)."""
    names = np.array([f"tok_{i}" for i in range(1, vocab_size + 1)], dtype=object)
    all_roles = sorted(set("".join(rules)))
    pools = role_pools(vocab_size, bias_frac, all_roles, mode)
    which = rng.integers(0, len(rules), size=n)
    rows = np.empty(n, dtype=object)
    for r, rule in enumerate(rules):
        idx = np.flatnonzero(which == r)
        roles = list(dict.fromkeys(rule))  # roles in order of first appearance
        k = len(roles)
        # in-context example roles first, then query roles; all 2k tokens distinct
        toks = sample_distinct([pools[x] for x in roles] * 2, len(idx), rng)
        slots = [roles.index(c) for c in rule]
        ids = np.concatenate([toks[:, slots], toks[:, [k + s for s in slots]]], axis=1)
        rows[idx] = [" ".join(row) for row in names[ids]]
    return rows


def generate_split(n, rules, vocab_size, bias_frac, mode, rng, exclude=None, name=""):
    rows = generate_rows(n, rules, vocab_size, bias_frac, mode, rng)
    if exclude is not None and n:
        for _ in range(20):
            dup = np.fromiter((r in exclude for r in rows), dtype=bool, count=n)
            if not dup.any():
                break
            rows[dup] = generate_rows(int(dup.sum()), rules, vocab_size, bias_frac, mode, rng)
        else:
            dup = np.fromiter((r in exclude for r in rows), dtype=bool, count=n)
            if dup.any():
                print(f"  note: {int(dup.sum())}/{n} {name} prompts also occur in train "
                      f"(the task has too few distinct prompts to avoid this)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (a datasets.DatasetDict saved to disk)")
    ap.add_argument("--vocab_size", type=int, default=10000)
    ap.add_argument("--n_train", type=int, default=2_000_000)
    ap.add_argument("--n_val", type=int, default=2_000)
    ap.add_argument("--n_test", type=int, default=5_000, help="size of each test split (only with --bias_frac > 0)")
    ap.add_argument("--rules", nargs="+", default=TWO_RULES, help="rule patterns over the letters A, B, C, ...")
    ap.add_argument("--ten_rules", action="store_true", help="use the ten length-5 rules of the paper")
    ap.add_argument("--bias_frac", type=float, default=0.0, help="fraction of the vocabulary that is role-exclusive")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rules = TEN_RULES if args.ten_rules else args.rules
    for rule in rules:
        if rule[-1] not in rule[:-1]:
            raise ValueError(f"rule {rule}: the last symbol must repeat an earlier one, otherwise the target is undetermined")
    if not 0.0 <= args.bias_frac <= 1.0:
        raise ValueError("--bias_frac must be in [0, 1]")

    def rng(i):
        return np.random.default_rng([args.seed, i])

    print(f"rules={rules} vocab={args.vocab_size} bias_frac={args.bias_frac} seed={args.seed}")
    train = generate_split(args.n_train, rules, args.vocab_size, args.bias_frac, "train", rng(0))
    seen = set(train.tolist())
    splits = {"train": train,
              "validation": generate_split(args.n_val, rules, args.vocab_size, args.bias_frac, "train", rng(1),
                                           exclude=seen, name="validation")}
    if args.bias_frac > 0:
        splits["test_standard"] = generate_split(args.n_test, rules, args.vocab_size, 0.0, "train", rng(2),
                                                 exclude=seen, name="test_standard")
        splits["test_reversed"] = generate_split(args.n_test, rules, args.vocab_size, args.bias_frac, "reversed",
                                                 rng(3), exclude=seen, name="test_reversed")
        n_roles = len(set("".join(rules)))
        if int(args.bias_frac * args.vocab_size / n_roles) >= 2:
            splits["test_reversed_exclusive"] = generate_split(
                args.n_test, rules, args.vocab_size, args.bias_frac, "reversed_exclusive", rng(4),
                exclude=seen, name="test_reversed_exclusive")

    os.makedirs(args.out, exist_ok=True)
    DatasetDict({k: Dataset.from_dict({"text": v.tolist()}) for k, v in splits.items()}).save_to_disk(args.out)
    manifest = {"rules": rules, "vocab_size": args.vocab_size, "bias_frac": args.bias_frac, "seed": args.seed,
                "n_distinct_train": len(seen), **{f"n_{k}": len(v) for k, v in splits.items()}}
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    for k, v in splits.items():
        print(f"{k:>24}: {v[0]}")


if __name__ == "__main__":
    main()
