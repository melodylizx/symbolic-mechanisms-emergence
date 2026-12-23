# Data Diversity Drives the Emergence of Symbolic Mechanisms Supporting Abstract Reasoning

Code for the paper. It covers the full pipeline: generating the in-context rule datasets, training the
models, and measuring the symbolic mechanism with the concept intervention (flip rate).

```
generate_data.py   datasets for all data-diversity manipulations
tokenizer.py       whitespace tokenizer over tok_1 ... tok_V
models.py          the five architectures
train.py           training (HuggingFace Trainer)
flip_rate.py       concept intervention and flip rate
scripts/experiments.sh   the commands and settings of each experiment
```

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.x, `transformers` 4.56.2 and `datasets` 5.0.1.

## Task

A prompt is one complete in-context example of a rule followed by a second instance of the same rule, on
different tokens, with its last token missing. The model predicts the missing token.

| Rule | Prompt | Target |
|------|--------|--------|
| ABA  | `A1 B1 A1 A2 B2` | `A2` |
| ABB  | `A1 B1 B1 A2 B2` | `B2` |

The four tokens are distinct and drawn from a vocabulary `tok_1 ... tok_V`, so token identity carries no
information about the rule. Only the target token is supervised.

## Pipeline

**1. Data.** One script produces every manipulation of the paper:

```bash
python generate_data.py --vocab_size 10000 --n_train 2000000 --n_val 2000 --seed 0 --out data/vocab10000
```

| Manipulation | Flag |
|--------------|------|
| Vocabulary size | `--vocab_size V` |
| Number of training prompts | `--n_train N` |
| Number of rules | `--ten_rules` (ten length-5 rules: ABABA, ABABB, ABCBA, ABCBB, ABCCC, AAABA, AAABB, AABAA, AABAB, AABBA) |
| Role-token bias | `--bias_frac f` (the first `floor(f*V/2)` tokens only fill role A, the next `floor(f*V/2)` only role B) |

With `--bias_frac f > 0` the dataset also contains `test_standard` (no role restriction), `test_reversed`
(the two role-exclusive sets are swapped) and `test_reversed_exclusive` (swapped, and no shared tokens).
Generation is seeded, and validation/test prompts never repeat training prompts unless the task is too small
to avoid it (this is reported).

**2. Training.**

```bash
python train.py --arch transformer --data_dir data/vocab10000 --vocab_size 10000 --output_dir runs/vocab10000/seed0 \
    --do_train --do_eval --max_steps 200000 --per_device_train_batch_size 24 --learning_rate 1e-4 \
    --lr_scheduler_type cosine --warmup_ratio 0.1 --fp16 --eval_strategy steps --eval_steps 250 \
    --save_strategy no --report_to none --seed 0
```

`--arch` selects the model:

| `--arch` | Model |
|----------|-------|
| `transformer` | GPT-2 small (12 layers, 12 heads, width 768), randomly initialised |
| `unshared_positions` | the same, but every token position has its own feed-forward weights |
| `shared_qkv` | the same, but one projection serves as query, key and value |
| `mlp_attention` | the same, but attention scores come from a small MLP on (query, key) instead of a dot product |
| `pure_mlp` | residual MLP on the flattened sequence (16 positions x 64 dimensions, 4 blocks), no attention |

`eval_accuracy` is the accuracy on the target token. Test splits, when present, are evaluated at the end of
training. Every checkpoint contains `vocab.json`, the token-to-id map the analysis code relies on.

**3. Intervention.**

```bash
python flip_rate.py --checkpoint runs/vocab10000/seed0/checkpoint-200000 --out results/vocab10000_seed0.json
```

For every layer, the *role vector* is the difference between the mean model state at one position over ABB
prompts and over ABA prompts built from the same tokens (`--n_pairs` token quadruples, each used in both
orders). On a test prompt the role vector of the other rule is added at that position after every layer; the
tokens stay unchanged. A prompt *flips* if the model then outputs exactly the answer of the other rule.
`flip_rate` is the fraction of flipped prompts among those the model answered correctly beforehand.

Two sites are tested for the attention models: `role_position` (the last token of the in-context example,
where the two rules differ) and `final_position` (the last token of the prompt). The pure MLP has a single
site, `whole_state`, because it has no per-position stream. The output also reports `flip_rate_all_prompts`
(all test prompts in the denominator) and `changed_rate` (the prediction changes at all).

Use `--all_checkpoints RUN_DIR` for a training-time course, `--rules ABABA ABABB` for the ten-rule models and
`--bias_frac f` for models trained with role-token bias (adds the `reversed` and `reversed_exclusive`
conditions).

## Experiments

`scripts/experiments.sh` lists the exact settings of each experiment:

```bash
bash scripts/experiments.sh vocab_size 42        # also: training_samples, rules, role_bias, architectures
```
