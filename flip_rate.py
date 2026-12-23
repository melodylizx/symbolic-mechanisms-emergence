"""Concept intervention and flip rate.

For two rules that differ only in the last token of the in-context example (ABA vs ABB, or ABABA vs ABABB):

1. Role vectors. Run 2n prompts of each rule and average the model state after every layer at one position.
   The two prompt sets are built from the same tokens (each token quadruple is used in both orders, so the
   two sets contain the same tokens at every position); their means therefore differ only in the rule.
2. Intervention. On a test prompt of one rule, add (mean of the other rule - mean of its own rule) to the
   model state at that position after every layer. The tokens are not changed.
3. Flip. The prompt flips if the prediction after the intervention equals the answer the other rule would
   give for that prompt. The flip rate is the fraction of flipped prompts among the test prompts the model
   answered correctly before the intervention.

Sites: for the attention models, `role_position` is the last token of the in-context example (position 2 for
ABA/ABB, position 4 for ABABA/ABABB) and `final_position` is the last token of the prompt. The pure MLP has no
per-position stream after its first block, so its only site is `whole_state`: the full hidden vector.

Every result also contains `flip_rate_all_prompts` (same numerator, all test prompts as denominator) and
`changed_rate` (the prediction merely differs from the original answer; among correctly answered prompts).

For models trained with --bias_frac f > 0, role vectors and the `standard` test prompts respect the training
role assignment; `reversed` and `reversed_exclusive` test prompts swap the role-exclusive token sets (see
generate_data.py).

Examples:
    python flip_rate.py --checkpoint runs/v10000_s0/checkpoint-200000 --out results/v10000_s0.json
    python flip_rate.py --all_checkpoints runs/rules10_s0 --rules ABABA ABABB --out results/rules10_s0.json
    python flip_rate.py --arch pure_mlp --checkpoint runs/mlp_s0/checkpoint-208334
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from generate_data import role_pools, sample_distinct
from models import ARCHS, load_model, residual_blocks
from tokenizer import load_vocab


class FlipRateTest:
    def __init__(self, arch, checkpoint, rules=("ABA", "ABB"), bias_frac=0.0, vocab_size=None, device=None,
                 batch_size=256):
        r1, r2 = rules
        if not (len(r1) == len(r2) and r1[:-1] == r2[:-1] and r1[-1] != r2[-1] and set(r1 + r2) == {"A", "B"}):
            raise ValueError("--rules must be two A/B patterns that differ only in their last symbol")
        self.arch, self.rules, self.bias_frac, self.batch_size = arch, (r1, r2), bias_frac, batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(arch, checkpoint).to(self.device)
        self.blocks = residual_blocks(arch, self.model)
        self.n_layers = len(self.blocks)

        # token ids exactly as the model was trained with them
        vocab = load_vocab(checkpoint, self.model.get_input_embeddings().weight.shape[0], vocab_size)
        self.vocab_size = sum(1 for t in vocab if t.startswith("tok_"))
        self.tok_ids = torch.tensor([vocab[f"tok_{i}"] for i in range(1, self.vocab_size + 1)])
        self.pad_id = vocab.get("<pad>", 0)

        L = len(r1)
        self.n_ctx = 2 * L - 1
        if arch == "pure_mlp":
            self.sites = {"whole_state": None}
        else:
            self.sites = {"role_position": L - 1, "final_position": 2 * L - 2}

    # ---- prompts ---------------------------------------------------------------------------------------

    def sample_quads(self, n, mode, rng):
        """n rows (a1, b1, a2, b2) of distinct token indices, drawn from the role pools of `mode`."""
        pools = role_pools(self.vocab_size, self.bias_frac, ["A", "B"], mode)
        return sample_distinct([pools["A"], pools["B"]] * 2, n, rng)

    def build(self, rule, quads):
        """Context token indices [n, n_ctx], the correct answer and the other rule's answer."""
        demo = [0 if c == "A" else 1 for c in rule]
        query = [2 if c == "A" else 3 for c in rule]
        ctx = quads[:, demo + query[:-1]]
        answer = quads[:, query[-1]]
        opposite = quads[:, 5 - query[-1]]  # the other member of (a2, b2)
        return ctx, answer, opposite

    def test_quads(self, n, mode, rng):
        quads = np.empty((0, 4), dtype=np.int64)
        for _ in range(50):
            quads = np.unique(np.concatenate([quads, self.sample_quads(n, mode, rng)]), axis=0)
            if len(quads) >= n:
                break
        return quads[rng.permutation(len(quads))[:n]]

    # ---- model -----------------------------------------------------------------------------------------

    def _input_ids(self, ctx):
        ids = self.tok_ids[torch.as_tensor(ctx)]
        if self.arch == "pure_mlp":  # fixed-length input
            pad = torch.full((ids.shape[0], self.model.seq_len - ids.shape[1]), self.pad_id, dtype=ids.dtype)
            ids = torch.cat([ids, pad], dim=1)
        return ids.to(self.device)

    @torch.no_grad()
    def _forward(self, ctx, hook_fn=None):
        """Predicted token index (in 0..V-1, or -1 for a non-vocabulary token) for every prompt."""
        handles = [b.register_forward_hook(hook_fn(l)) for l, b in enumerate(self.blocks)] if hook_fn else []
        preds = []
        try:
            for i in range(0, len(ctx), self.batch_size):
                out = self.model(input_ids=self._input_ids(ctx[i:i + self.batch_size]))
                logits = out.logits if hasattr(out, "logits") else out
                preds.append(logits[:, self.n_ctx - 1, :].argmax(-1).cpu())
        finally:
            for h in handles:
                h.remove()
        pred_ids = torch.cat(preds)
        lookup = torch.full((int(max(self.tok_ids.max(), pred_ids.max())) + 1,), -1, dtype=torch.long)
        lookup[self.tok_ids] = torch.arange(self.vocab_size)
        return lookup[pred_ids].numpy()

    def predict(self, ctx):
        return self._forward(ctx)

    def predict_with_intervention(self, ctx, deltas, pos):
        """Add deltas[l] to the state after layer l (at position `pos`, or to the whole vector if pos is None)."""
        def hook_fn(layer):
            def hook(module, inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                d = deltas[layer].to(h.device, h.dtype)
                h = h.clone()
                if pos is None:
                    h += d
                else:
                    h[:, pos, :] += d
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
            return hook
        return self._forward(ctx, hook_fn)

    @torch.no_grad()
    def mean_states(self, ctx):
        """{site: [n_layers, d]} mean state after every layer over the prompts in ctx."""
        sums = {s: [0.0] * self.n_layers for s in self.sites}

        def hook_fn(layer):
            def hook(module, inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                for s, pos in self.sites.items():
                    x = h if pos is None else h[:, pos, :]
                    sums[s][layer] = sums[s][layer] + x.double().sum(0).cpu()
            return hook
        self._forward(ctx, hook_fn)
        return {s: torch.stack(v) / len(ctx) for s, v in sums.items()}

    # ---- experiment ------------------------------------------------------------------------------------

    def role_vectors(self, n_pairs, rng):
        """{site: [n_layers, d]} = mean state under rule 2 minus mean state under rule 1."""
        if self.bias_frac > 0:
            # a role-exclusive token cannot be moved to the other role, so draw 2n quadruples instead
            quads = self.sample_quads(2 * n_pairs, "train", rng)
        else:
            quads = self.sample_quads(n_pairs, "train", rng)
            quads = np.concatenate([quads, quads[:, [1, 0, 3, 2]]])  # every quadruple in both orders
        m1 = self.mean_states(self.build(self.rules[0], quads)[0])
        m2 = self.mean_states(self.build(self.rules[1], quads)[0])
        return {s: (m2[s] - m1[s]).float() for s in self.sites}

    def run(self, n_pairs=500, n_test=200, seed=0):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        vectors = self.role_vectors(n_pairs, rng)

        modes = {"standard": "train"}
        if self.bias_frac > 0:
            modes["reversed"] = "reversed"
            if int(self.bias_frac * self.vocab_size / 2) >= 2:
                modes["reversed_exclusive"] = "reversed_exclusive"

        results = {}
        for cond, mode in modes.items():
            base_correct, base_opposite, flipped, changed = [], [], {s: [] for s in self.sites}, {s: [] for s in self.sites}
            for k, rule in enumerate(self.rules):
                ctx, answer, opposite = self.build(rule, self.test_quads(n_test, mode, rng))
                pred = self.predict(ctx)
                base_correct.append(pred == answer)
                base_opposite.append(pred == opposite)
                sign = 1.0 if k == 0 else -1.0  # rule 1 prompts are pushed towards rule 2 and vice versa
                for s, pos in self.sites.items():
                    new = self.predict_with_intervention(ctx, sign * vectors[s], pos)
                    flipped[s].append(new == opposite)
                    changed[s].append(new != answer)
            correct = np.concatenate(base_correct)
            n, n_correct = len(correct), int(correct.sum())
            res = {"n_prompts": n, "n_correct": n_correct, "baseline_accuracy": n_correct / n,
                   "baseline_opposite_rate": float(np.concatenate(base_opposite).mean())}
            for s in self.sites:
                f, c = np.concatenate(flipped[s]), np.concatenate(changed[s])
                res[s] = {"flip_rate": float((f & correct).sum() / n_correct) if n_correct else None,
                          "flip_rate_all_prompts": float(f.mean()),
                          "changed_rate": float((c & correct).sum() / n_correct) if n_correct else None}
            results[cond] = res
        return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="transformer", choices=ARCHS)
    ap.add_argument("--checkpoint", nargs="+", default=[], help="checkpoint directory (one or more)")
    ap.add_argument("--all_checkpoints", default=None, help="run directory; every checkpoint-* inside is analysed")
    ap.add_argument("--rules", nargs=2, default=["ABA", "ABB"], help="the two rules; ABABA ABABB for the ten-rule models")
    ap.add_argument("--bias_frac", type=float, default=0.0, help="role-exclusive fraction the model was trained with")
    ap.add_argument("--n_pairs", type=int, default=500, help="token quadruples for the role vectors (2n prompts per rule)")
    ap.add_argument("--n_test", type=int, default=200, help="test prompts per rule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--vocab_size", type=int, default=None, help="only needed for checkpoints saved without vocab.json")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="write the results to this JSON file")
    args = ap.parse_args()

    checkpoints = list(args.checkpoint)
    if args.all_checkpoints:
        found = glob.glob(os.path.join(args.all_checkpoints, "checkpoint-*"))
        checkpoints += sorted(found, key=lambda p: int(p.rsplit("-", 1)[1]))
    if not checkpoints:
        ap.error("give --checkpoint or --all_checkpoints")

    all_results = []
    for ckpt in checkpoints:
        test = FlipRateTest(args.arch, ckpt, args.rules, args.bias_frac, args.vocab_size, args.device, args.batch_size)
        res = test.run(args.n_pairs, args.n_test, args.seed)
        all_results.append({"checkpoint": ckpt, "arch": args.arch, "rules": args.rules, "bias_frac": args.bias_frac,
                            "n_pairs": args.n_pairs, "seed": args.seed, "results": res})
        for cond, r in res.items():
            sites = "  ".join(f"{s}: flip {r[s]['flip_rate']}" for s in test.sites)
            print(f"{ckpt} [{cond}] accuracy {r['baseline_accuracy']:.3f}  {sites}", flush=True)
        del test
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as f:
                json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
