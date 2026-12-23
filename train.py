"""Train a model on an in-context rule dataset produced by generate_data.py.

Only the target (the last token of every row) is supervised. All standard HuggingFace TrainingArguments are
accepted (--learning_rate, --max_steps, --fp16, --seed, ...); see scripts/ for the settings used in the paper.

Example:
    python train.py --arch transformer --data_dir data/vocab10000 --vocab_size 10000 --output_dir runs/v10000_s0 \
        --do_train --do_eval --max_steps 200000 --per_device_train_batch_size 24 --learning_rate 1e-4 \
        --lr_scheduler_type cosine --warmup_ratio 0.1 --fp16 --eval_strategy steps --eval_steps 250 \
        --save_strategy no --early_stop --seed 0

Checkpointing: with --save_strategy no (recommended) checkpoints are written every --dense_save_steps steps
until validation accuracy has stayed at or above --flatline_accuracy for --flatline_patience evaluations (or
until --dense_until_step), and every --sparse_save_steps steps afterwards. Any other --save_strategy uses the
normal Trainer behaviour.
"""
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import load_from_disk
from safetensors.torch import save_model as save_tied_model
from transformers import HfArgumentParser, PreTrainedModel, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from models import ARCHS, MAX_SEQ_LEN, build_model, load_model
from tokenizer import PatternTokenizer, load_vocab

logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    arch: str = field(default="transformer", metadata={"help": "One of: " + ", ".join(ARCHS)})
    vocab_size: int = field(default=10000, metadata={"help": "Number of tokens tok_1 ... tok_V in the dataset."})
    config_overrides: Optional[str] = field(
        default=None, metadata={"help": "GPT-2 config overrides for the attention models, e.g. 'n_layer=4,n_head=4'."})
    model_path: Optional[str] = field(
        default=None, metadata={"help": "Checkpoint to load instead of a fresh model (e.g. to evaluate it)."})
    mlp_n_embd: int = field(default=64, metadata={"help": "pure_mlp: embedding width per position."})
    mlp_n_layers: int = field(default=4, metadata={"help": "pure_mlp: number of residual blocks."})
    mlp_hidden_mult: float = field(default=2.0, metadata={"help": "pure_mlp: hidden width / flattened input width."})
    mlp_dropout: float = field(default=0.1, metadata={"help": "pure_mlp: dropout."})


@dataclass
class DataArguments:
    data_dir: str = field(default=None, metadata={"help": "Dataset directory written by generate_data.py."})
    max_train_samples: Optional[int] = field(default=None)
    max_eval_samples: Optional[int] = field(default=None)
    preprocessing_num_workers: Optional[int] = field(default=None)


@dataclass
class CheckpointArguments:
    dense_save_steps: int = field(default=250, metadata={"help": "Save interval before accuracy has plateaued."})
    sparse_save_steps: int = field(default=2000, metadata={"help": "Save interval after accuracy has plateaued."})
    flatline_accuracy: float = field(default=0.999, metadata={"help": "Validation accuracy counted as plateaued."})
    flatline_patience: int = field(default=5, metadata={"help": "Consecutive evaluations required for the plateau."})
    dense_until_step: int = field(default=0, metadata={"help": "If > 0, switch to sparse saving at this step regardless."})
    early_stop: bool = field(default=False, metadata={
        "help": "Stop once validation accuracy is >= early_stop_accuracy for early_stop_patience evaluations."})
    early_stop_accuracy: float = field(default=0.999)
    early_stop_patience: int = field(default=5)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def make_encoder(vocab, arch):
    """Rows "context ... target" -> input_ids / attention_mask / labels, padded to MAX_SEQ_LEN.

    Attention models are causal and trained with the usual shifted loss: the target is appended to the input
    and is the only labelled position, so it is predicted from the last context position.
    The pure MLP is not causal: the target is left out of the input, and the label sits on the last context
    position (unshifted loss).
    """
    pad = vocab["<pad>"]
    causal = arch != "pure_mlp"

    def encode(examples):
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for text in examples["text"]:
            tokens = text.split()
            try:
                ids = [vocab[t] for t in tokens]
            except KeyError as e:
                raise ValueError(f"token {e} is not in the vocabulary; is --vocab_size too small for this dataset?")
            context, target = ids[:-1], ids[-1]
            if causal:
                inputs = context + [target]
                labels = [-100] * len(context) + [target]
            else:
                inputs = context
                labels = [-100] * (len(context) - 1) + [target]
            if len(inputs) > MAX_SEQ_LEN:
                raise ValueError(f"prompt of {len(inputs)} tokens exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}")
            n_pad = MAX_SEQ_LEN - len(inputs)
            out["input_ids"].append(inputs + [pad] * n_pad)
            out["attention_mask"].append([1] * len(inputs) + [0] * n_pad)
            out["labels"].append(labels + [-100] * (MAX_SEQ_LEN - len(labels)))
        return out

    return encode


def collate(features):
    return {k: torch.tensor([f[k] for f in features], dtype=torch.long)
            for k in ("input_ids", "attention_mask", "labels")}


# -----------------------------------------------------------------------------
# Metric
# -----------------------------------------------------------------------------

def make_compute_metrics(arch):
    """Accuracy on the target token.

    For the causal models the logits at position p predict the token at position p + 1, so the prediction for
    a label at position p is read at position p - 1. The pure MLP is trained unshifted.
    """
    shift = 0 if arch == "pure_mlp" else 1

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if preds.ndim == 3:
            preds = preds.argmax(-1)
        if shift:
            preds, labels = preds[:, :-shift], labels[:, shift:]
        mask = labels != -100
        correct = int((preds[mask] == labels[mask]).sum())
        total = int(mask.sum())
        return {"accuracy": correct / max(total, 1), "correct": correct, "total": total}

    return compute_metrics


def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


# -----------------------------------------------------------------------------
# Callbacks
# -----------------------------------------------------------------------------

class AdaptiveSaveCallback(TrainerCallback):
    """Dense checkpoints while accuracy is changing, sparse ones after it has plateaued."""

    def __init__(self, dense_save_steps, sparse_save_steps, flatline_accuracy, flatline_patience, dense_until_step=0):
        self.dense_save_steps = dense_save_steps
        self.sparse_save_steps = sparse_save_steps
        self.flatline_accuracy = flatline_accuracy
        self.flatline_patience = flatline_patience
        self.dense_until_step = dense_until_step
        self.consecutive = 0
        self.flatlined = False
        self.last_saved_step = -1

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        acc = (metrics or {}).get("eval_accuracy")
        if acc is not None:
            if acc >= self.flatline_accuracy:
                self.consecutive += 1
            else:
                self.consecutive = 0
                self.flatlined = False
            if self.consecutive >= self.flatline_patience:
                self.flatlined = True
        if self.dense_until_step and state.global_step >= self.dense_until_step:
            self.flatlined = True
        interval = self.sparse_save_steps if self.flatlined else self.dense_save_steps
        if state.global_step != self.last_saved_step and state.global_step % interval == 0:
            control.should_save = True
            self.last_saved_step = state.global_step
        return control


class EarlyStopCallback(TrainerCallback):
    """Stop once validation accuracy has stayed at or above `threshold` for `patience` evaluations."""

    def __init__(self, threshold=0.999, patience=5):
        self.threshold = threshold
        self.patience = patience
        self.consecutive = 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        acc = (metrics or {}).get("eval_accuracy")
        if acc is None:
            return control
        self.consecutive = self.consecutive + 1 if acc >= self.threshold else 0
        if self.consecutive >= self.patience:
            logger.info(f"early stop at step {state.global_step}: accuracy >= {self.threshold} "
                        f"for {self.patience} evaluations")
            control.should_training_stop = True
        return control


# -----------------------------------------------------------------------------
# Trainer
# -----------------------------------------------------------------------------

class RuleTrainer(Trainer):
    """Trainer that can also save the two models that are plain nn.Modules (unshared_positions, pure_mlp).

    Their input and output embeddings share one tensor, which safetensors.save_file refuses to write;
    safetensors.save_model stores the shared tensor once. The vocabulary is saved next to every checkpoint,
    because the analysis code reads token ids from it.
    """

    def __init__(self, *args, vocab=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.vocab = vocab

    def _save(self, output_dir=None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        if isinstance(self.model, PreTrainedModel):
            super()._save(output_dir, state_dict)
        else:
            save_tied_model(self.model, os.path.join(output_dir, "model.safetensors"))
            self.model.config.save_pretrained(output_dir)
            torch.save(self.args, os.path.join(output_dir, "training_args.bin"))
        with open(os.path.join(output_dir, "vocab.json"), "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, indent=2)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments, CheckpointArguments))
    model_args, data_args, training_args, ckpt_args = parser.parse_args_into_dataclasses()
    if model_args.arch not in ARCHS:
        raise ValueError(f"--arch must be one of {ARCHS}")
    if data_args.data_dir is None:
        raise ValueError("--data_dir is required")

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout)])
    logger.setLevel(training_args.get_process_log_level())

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir) and training_args.do_train and not training_args.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
            raise ValueError("output_dir exists and is not empty; pass --overwrite_output_dir")

    set_seed(training_args.seed)

    # model and vocabulary
    if model_args.model_path:
        model = load_model(model_args.arch, model_args.model_path)
        vocab = load_vocab(model_args.model_path, model.get_input_embeddings().weight.shape[0], model_args.vocab_size)
    else:
        tokenizer = PatternTokenizer(vocab_size=model_args.vocab_size)
        vocab = tokenizer.get_vocab()
        model = build_model(model_args.arch, vocab_rows=len(vocab), pad_id=tokenizer.pad_token_id,
                            bos_id=tokenizer.bos_token_id, eos_id=tokenizer.eos_token_id,
                            config_overrides=model_args.config_overrides, mlp_n_embd=model_args.mlp_n_embd,
                            mlp_n_layers=model_args.mlp_n_layers, mlp_hidden_mult=model_args.mlp_hidden_mult,
                            mlp_dropout=model_args.mlp_dropout)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"arch={model_args.arch}  parameters={n_params / 1e6:.2f}M  vocabulary rows={len(vocab)}")

    # data
    raw = load_from_disk(data_args.data_dir)
    if not training_args.do_train:
        del raw["train"]
    encoded = raw.map(make_encoder(vocab, model_args.arch), batched=True, remove_columns=["text"],
                      num_proc=data_args.preprocessing_num_workers, desc="Encoding")
    train_dataset = encoded["train"] if training_args.do_train else None
    eval_dataset = encoded["validation"] if training_args.do_eval else None
    if train_dataset is not None and data_args.max_train_samples:
        train_dataset = train_dataset.select(range(data_args.max_train_samples))
    if eval_dataset is not None and data_args.max_eval_samples:
        eval_dataset = eval_dataset.select(range(data_args.max_eval_samples))

    callbacks = []
    if training_args.save_strategy == "no":
        callbacks.append(AdaptiveSaveCallback(ckpt_args.dense_save_steps, ckpt_args.sparse_save_steps,
                                              ckpt_args.flatline_accuracy, ckpt_args.flatline_patience,
                                              ckpt_args.dense_until_step))
    if ckpt_args.early_stop:
        callbacks.append(EarlyStopCallback(ckpt_args.early_stop_accuracy, ckpt_args.early_stop_patience))

    trainer = RuleTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate,
        compute_metrics=make_compute_metrics(model_args.arch),
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
        vocab=vocab,
    )

    if training_args.do_train:
        result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint or last_checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", result.metrics)
        trainer.save_metrics("train", result.metrics)
        trainer.save_state()

    if training_args.do_eval:
        # validation, plus every test split the dataset has (the role-bias datasets have three)
        for split in ["validation"] + sorted(s for s in encoded if s.startswith("test")):
            ds = eval_dataset if split == "validation" else encoded[split]
            prefix = "eval" if split == "validation" else split
            metrics = trainer.evaluate(eval_dataset=ds, metric_key_prefix=prefix)
            trainer.log_metrics(prefix, metrics)
            trainer.save_metrics(prefix, metrics)


if __name__ == "__main__":
    main()
