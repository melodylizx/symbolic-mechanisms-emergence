"""Whitespace tokenizer over the synthetic vocabulary tok_1 ... tok_V."""
import json
import os
from typing import Dict, List, Optional

from transformers import PreTrainedTokenizer

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<sep>"]


class PatternTokenizer(PreTrainedTokenizer):
    """Ids 0-4 are the special tokens above; tok_i has id i + 4.

    None of the special tokens occurs in a prompt; <pad> only fills the batch to a fixed length.
    """

    def __init__(self, vocab_size: int = 10000, **kwargs):
        self.pattern_tokens = [f"tok_{i}" for i in range(1, vocab_size + 1)]
        self._vocab: Dict[str, int] = {t: i for i, t in enumerate(SPECIAL_TOKENS + self.pattern_tokens)}
        self._ids_to_tokens: Dict[int, str] = {i: t for t, i in self._vocab.items()}
        for name in ("pad_token", "unk_token", "bos_token", "eos_token", "sep_token"):
            kwargs.pop(name, None)
        super().__init__(pad_token="<pad>", unk_token="<unk>", bos_token="<bos>", eos_token="<eos>",
                         sep_token="<sep>", **kwargs)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> Dict[str, int]:
        return self._vocab.copy()

    def _tokenize(self, text: str, **kwargs) -> List[str]:
        return text.split()

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, self._vocab["<unk>"])

    def _convert_id_to_token(self, index: int) -> str:
        return self._ids_to_tokens.get(index, "<unk>")

    def convert_tokens_to_string(self, tokens: List[str]) -> str:
        return " ".join(tokens)

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return token_ids_0

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None):
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, (filename_prefix + "-" if filename_prefix else "") + "vocab.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._vocab, f, indent=2)
        return (path,)


def load_vocab(checkpoint_dir: str, n_embedding_rows: Optional[int] = None,
               vocab_size: Optional[int] = None) -> Dict[str, int]:
    """Token -> id map of a trained model, read from the vocab.json saved with it.

    The analysis code must use the ids the model was trained with, so the map is always taken from the
    checkpoint (or the run directory above it). If no vocab.json was saved, the map is rebuilt from the size
    of the embedding matrix and --vocab_size: the first (rows - vocab_size) ids are special tokens.
    """
    for d in (checkpoint_dir, os.path.dirname(os.path.abspath(checkpoint_dir))):
        path = os.path.join(d, "vocab.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    if n_embedding_rows is None or vocab_size is None:
        raise FileNotFoundError(f"no vocab.json in or above {checkpoint_dir}; pass --vocab_size to rebuild the mapping")
    n_special = n_embedding_rows - vocab_size
    if not 0 <= n_special <= len(SPECIAL_TOKENS):
        raise ValueError(f"embedding has {n_embedding_rows} rows, which does not fit vocab_size={vocab_size}")
    return {t: i for i, t in enumerate(SPECIAL_TOKENS[:n_special] + [f"tok_{i}" for i in range(1, vocab_size + 1)])}
