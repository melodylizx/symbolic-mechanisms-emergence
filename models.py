"""Architectures used in the paper.

transformer         standard GPT-2 (transformers.GPT2LMHeadModel)
unshared_positions  GPT-2 whose feed-forward weights are separate for every token position
shared_qkv          GPT-2 whose attention uses one projection as query, key and value
mlp_attention       GPT-2 whose attention scores come from a small MLP instead of a dot product
pure_mlp            residual MLP over the flattened sequence, no attention
"""
import math
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel, GPT2PreTrainedModel, PretrainedConfig, PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPastAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
)
from transformers.models.gpt2.modeling_gpt2 import GPT2Attention

ARCHS = ("transformer", "unshared_positions", "shared_qkv", "mlp_attention", "pure_mlp")
MAX_SEQ_LEN = 16  # every prompt is padded to this length; the pure MLP flattens exactly this many positions

# -----------------------------------------------------------------------------
# No positional weight sharing
# -----------------------------------------------------------------------------

class PositionSpecificMLP(nn.Module):
    """
    Position-unshared feed-forward network.

    Each of the `max_seq_len` positions owns its own (c_fc, c_proj) weight pair.
    Forward pass uses batched einsum — no Python loop over positions.
    """

    def __init__(self, max_seq_len: int, n_embd: int, n_inner: int, resid_pdrop: float = 0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.n_embd = n_embd
        self.n_inner = n_inner

        # Position-specific weights stored as 3-D parameter tensors
        # Shape: [max_seq_len, in_features, out_features]
        self.W_fc   = nn.Parameter(torch.empty(max_seq_len, n_embd,  n_inner))
        self.b_fc   = nn.Parameter(torch.zeros(max_seq_len, n_inner))
        self.W_proj = nn.Parameter(torch.empty(max_seq_len, n_inner, n_embd))
        self.b_proj = nn.Parameter(torch.zeros(max_seq_len, n_embd))

        self.act     = nn.GELU()
        self.dropout = nn.Dropout(resid_pdrop)

        # Initialise like GPT-2 (normal, std=0.02)
        nn.init.normal_(self.W_fc,   std=0.02)
        nn.init.normal_(self.W_proj, std=0.02)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [batch, seq_len, n_embd]
        Returns:
            [batch, seq_len, n_embd]
        """
        batch_size, seq_len, _ = hidden_states.shape
        s = min(seq_len, self.max_seq_len)

        h = hidden_states[:, :s, :]                         # [B, s, E]
        W_fc   = self.W_fc[:s]                              # [s, E, I]
        b_fc   = self.b_fc[:s]                              # [s, I]
        W_proj = self.W_proj[:s]                            # [s, I, E]
        b_proj = self.b_proj[:s]                            # [s, E]

        # Up-projection:  [B, s, I]
        h2 = torch.einsum("bse, sei -> bsi", h, W_fc) + b_fc.unsqueeze(0)
        h2 = self.act(h2)

        # Down-projection: [B, s, E]
        out = torch.einsum("bsi, sie -> bse", h2, W_proj) + b_proj.unsqueeze(0)
        out = self.dropout(out)

        # If seq_len > max_seq_len, pass remaining positions through a zero MLP
        # (they will still be updated by attention; this is a design choice)
        if seq_len > s:
            out = torch.cat([out, torch.zeros(batch_size, seq_len - s, self.n_embd,
                                              device=hidden_states.device,
                                              dtype=hidden_states.dtype)], dim=1)
        return out

    def extra_repr(self) -> str:
        return (f"max_seq_len={self.max_seq_len}, n_embd={self.n_embd}, "
                f"n_inner={self.n_inner}")


class PositionUnsharedGPT2Block(nn.Module):
    """
    GPT-2 transformer block with a position-unshared MLP.
    Attention weights remain shared across positions.
    """

    def __init__(self, config: GPT2Config, max_seq_len: int, layer_idx: int):
        super().__init__()
        hidden_size = config.hidden_size
        n_inner     = config.n_inner if config.n_inner is not None else 4 * hidden_size

        # Reuse GPT-2's attention implementation (shared weights)
        self.ln_1 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
        self.attn = GPT2Attention(config=config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)

        # Position-unshared MLP
        self.mlp = PositionSpecificMLP(
            max_seq_len=max_seq_len,
            n_embd=hidden_size,
            n_inner=n_inner,
            resid_pdrop=config.resid_pdrop,
        )

    def forward(
        self,
        hidden_states,
        layer_past=None,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        use_cache=False,
        output_attentions=False,
    ):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)

        attn_outputs = self.attn(
            hidden_states,
            layer_past=layer_past,
            attention_mask=attention_mask,
            head_mask=head_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        attn_output = attn_outputs[0]
        outputs     = attn_outputs[1:]

        hidden_states = attn_output + residual

        residual      = hidden_states
        hidden_states = self.ln_2(hidden_states)
        mlp_out       = self.mlp(hidden_states)
        hidden_states = mlp_out + residual

        if use_cache:
            return (hidden_states,) + outputs
        return (hidden_states,) + outputs[1:]


class PositionUnsharedGPT2Model(nn.Module):
    """
    Full GPT-2-style language model with position-unshared MLP blocks.

    Keeps: token embeddings, position embeddings, attention (shared).
    Replaces: shared MLP → per-position MLP in every transformer block.
    """

    def __init__(self, config: GPT2Config, max_seq_len: int):
        super().__init__()
        self.config    = config
        self.max_seq_len = max_seq_len

        self.wte    = nn.Embedding(config.vocab_size, config.hidden_size)
        self.wpe    = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.drop   = nn.Dropout(config.embd_pdrop)
        self.h      = nn.ModuleList([
            PositionUnsharedGPT2Block(config, max_seq_len, layer_idx=i)
            for i in range(config.num_hidden_layers)
        ])
        self.ln_f   = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)

        # LM head (tied to token embeddings, GPT-2 style)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight   # weight tying

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # As in GPT-2, scale every projection that writes to the residual stream by 1/sqrt(2 * n_layer).
        n_layer = self.config.num_hidden_layers
        scale = 1.0 / (2 * n_layer) ** 0.5
        for block in self.h:
            with torch.no_grad():
                block.attn.c_proj.weight.mul_(scale)
                block.mlp.W_proj.mul_(scale)

    def get_input_embeddings(self):
        return self.wte

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        device     = input_ids.device
        batch_size, seq_len = input_ids.shape

        position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
        hidden_states = self.wte(input_ids) + self.wpe(position_ids)
        hidden_states = self.drop(hidden_states)

        # Causal mask
        causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        causal_mask = torch.triu(causal_mask, diagonal=1)
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)   # [1,1,S,S]

        if attention_mask is not None:
            # additive padding mask, [B,1,1,S]
            pad_mask = torch.zeros_like(attention_mask, dtype=causal_mask.dtype)
            pad_mask = pad_mask.masked_fill(attention_mask == 0, float("-inf"))
            pad_mask = pad_mask.unsqueeze(1).unsqueeze(2)
            causal_mask = causal_mask + pad_mask

        for block in self.h:
            outputs       = block(hidden_states, attention_mask=causal_mask)
            hidden_states = outputs[0]

        hidden_states = self.ln_f(hidden_states)
        logits        = self.lm_head(hidden_states)   # [B, S, V]

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.CrossEntropyLoss()(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
        )


# -----------------------------------------------------------------------------
# Shared Q/K/V
# -----------------------------------------------------------------------------

class SharedQKVAttention(nn.Module):
    """
    Causal self-attention where Q, K, and V are all the *same* vector.

    A single linear projection (shared_proj) maps each hidden state h to a
    single transformed vector s.  That vector s is then used simultaneously
    as the query, key, and value for every head:

        s  = h @ shared_proj.T          # (B, T, n_embd)
        Q  = K = V = split_heads(s)     # each (B, n_head, T, head_dim)

    Because Q == K, the raw attention logits reduce to a pure dot-product
    similarity matrix of the shared projections, which is always symmetric
    before the causal mask is applied.
    """

    def __init__(self, config: GPT2Config):
        super().__init__()

        self.n_head   = config.n_head
        self.n_embd   = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

        # One weight matrix replaces the three separate Q / K / V projections.
        self.shared_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

        # Output projection maps the attended value back to the residual stream.
        self.out_proj = nn.Linear(self.n_embd, self.n_embd, bias=True)

        self.attn_dropout  = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

        # Causal mask — same convention as GPT-2
        max_pos = config.max_position_embeddings
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(max_pos, max_pos, dtype=torch.bool))
            .view(1, 1, max_pos, max_pos),
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, n_embd) → (B, n_head, T, head_dim)"""
        B, T, _ = x.size()
        return x.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n_head, T, head_dim) → (B, T, n_embd)"""
        B, _, T, _ = x.size()
        return x.transpose(1, 2).contiguous().view(B, T, self.n_embd)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, ...]:

        B, T, _ = hidden_states.size()

        # shared projection → one vector used as Q, K, and V simultaneously
        shared = self.shared_proj(hidden_states)   # (B, T, n_embd)
        q = self._split_heads(shared)              # (B, n_head, T, head_dim)
        k = q                                      # same tensor — Q == K == V
        v = q

        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / scale  # (B, n_head, T, T)

        # Causal mask
        attn_weights = attn_weights.masked_fill(
            ~self.causal_mask[:, :, :T, :T], float("-inf")
        )

        # Optional additive attention mask from the trainer (padding, etc.)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        if head_mask is not None:
            attn_weights = attn_weights * head_mask

        attn_output = torch.matmul(attn_weights, v)   # (B, n_head, T, head_dim)
        attn_output = self._merge_heads(attn_output)  # (B, T, n_embd)
        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        outputs = (attn_output,)
        if output_attentions:
            outputs += (attn_weights,)
        return outputs


# ---------------------------------------------------------------------------
# TRANSFORMER BLOCK WITH SHARED QKV ATTENTION
# ---------------------------------------------------------------------------

class SharedQKVBlock(nn.Module):
    """
    Standard GPT-2 transformer block with SharedQKVAttention replacing
    the conventional multi-head self-attention layer.
    """

    def __init__(self, config: GPT2Config):
        super().__init__()
        inner_dim = config.n_inner if config.n_inner is not None else 4 * config.n_embd

        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = SharedQKVAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp  = nn.Sequential(
            nn.Linear(config.n_embd, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, config.n_embd),
            nn.Dropout(config.resid_pdrop),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, ...]:

        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        attn_outputs = self.attn(
            hidden_states,
            attention_mask=attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
        )
        hidden_states = attn_outputs[0] + residual

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states) + residual

        outputs = (hidden_states,)
        if output_attentions:
            outputs += attn_outputs[1:]
        return outputs


# ---------------------------------------------------------------------------
# BACKBONE: SHARED QKV GPT-2 (no LM head)
# ---------------------------------------------------------------------------

class SharedQKVGPT2Model(PreTrainedModel):
    """
    GPT-2 backbone where every attention layer uses a single shared_proj
    matrix instead of separate Q / K / V projections.
    """
    config_class = GPT2Config

    def __init__(self, config: GPT2Config):
        super().__init__(config)

        self.embed_dim = config.n_embd
        self.wte  = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe  = nn.Embedding(config.max_position_embeddings, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h    = nn.ModuleList([SharedQKVBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)

        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> BaseModelOutputWithPastAndCrossAttentions:

        output_attentions    = output_attentions    if output_attentions    is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        return_dict          = return_dict          if return_dict          is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Provide input_ids or inputs_embeds, not both.")
        if input_ids is not None:
            input_shape = input_ids.size()
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("Provide input_ids or inputs_embeds.")

        device = input_ids.device if input_ids is not None else inputs_embeds.device
        B, T = input_shape

        if position_ids is None:
            position_ids = torch.arange(T, dtype=torch.long, device=device).unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = self.drop(inputs_embeds + position_embeds)

        # Convert boolean attention mask to additive float mask
        if attention_mask is not None:
            additive_mask = (1.0 - attention_mask[:, None, None, :].float()) * -1e4
        else:
            additive_mask = None

        head_mask = self.get_head_mask(head_mask, self.config.n_layer)

        all_hidden_states = () if output_hidden_states else None
        all_attentions    = () if output_attentions    else None

        for i, block in enumerate(self.h):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            block_outputs = block(
                hidden_states,
                attention_mask=additive_mask,
                head_mask=head_mask[i],
                output_attentions=output_attentions,
            )
            hidden_states = block_outputs[0]

            if output_attentions:
                all_attentions += (block_outputs[1],)

        hidden_states = self.ln_f(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


# ---------------------------------------------------------------------------
# FULL MODEL: SHARED QKV GPT-2 WITH LM HEAD
# ---------------------------------------------------------------------------

class SharedQKVGPT2LMHeadModel(PreTrainedModel, GenerationMixin):
    """
    Language-model head on top of SharedQKVGPT2Model.
    Drop-in replacement for GPT2LMHeadModel.

    Inherits GenerationMixin explicitly so that .generate() works across
    all Transformers versions (required from v4.50+ where PreTrainedModel
    no longer inherits GenerationMixin by default).

    _tied_weights_keys tells save_pretrained that lm_head.weight is
    intentionally tied to transformer.wte.weight, so safetensors saves
    only one copy and re-ties on load.
    """
    config_class = GPT2Config
    _keys_to_ignore_on_load_missing = ["lm_head.weight"]
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.transformer = SharedQKVGPT2Model(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # post_init calls tie_weights(), which points lm_head.weight → wte.weight
        self.post_init()

    # ── embedding accessors (required by tie_weights / PreTrainedModel) ──────

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, new_embeddings):
        self.transformer.wte = new_embeddings

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> CausalLMOutputWithCrossAttentions:

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = transformer_outputs.last_hidden_state  # (B, T, n_embd)
        logits = self.lm_head(hidden_states)                   # (B, T, vocab_size)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )


# -----------------------------------------------------------------------------
# MLP attention
# -----------------------------------------------------------------------------

class MLPAttentionScorer(nn.Module):
    """
    Replaces the dot-product similarity Q·Kᵀ with a small two-layer MLP.

    For every (query position, key position) pair the scorer receives the
    concatenation [q ; k]  ∈ ℝ^{2·head_dim}  and produces a single scalar
    attention logit:

        score(q, k) = W₂ · GELU(W₁ · [q ; k] + b₁) + b₂

    where  W₁ ∈ ℝ^{H × 2D},  W₂ ∈ ℝ^{1 × H},  H = head_dim (hidden size).

    The MLP weights are shared across all (q-pos, k-pos) pairs but are
    *separate* for each attention head.
    """

    def __init__(self, head_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim is not None else head_dim
        self.fc1 = nn.Linear(2 * head_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: (batch, n_heads, seq_q, head_dim)
            k: (batch, n_heads, seq_k, head_dim)

        Returns:
            scores: (batch, n_heads, seq_q, seq_k)  — raw (pre-softmax) logits
        """
        B, H, Sq, D = q.shape
        Sk = k.shape[2]

        # Broadcast both tensors to (B, H, Sq, Sk, D) then concatenate.
        q_exp = q.unsqueeze(3).expand(B, H, Sq, Sk, D)   # (B, H, Sq, Sk, D)
        k_exp = k.unsqueeze(2).expand(B, H, Sq, Sk, D)   # (B, H, Sq, Sk, D)

        qk = torch.cat([q_exp, k_exp], dim=-1)            # (B, H, Sq, Sk, 2D)

        # Apply the two-layer MLP to every pair simultaneously.
        h = F.gelu(self.fc1(qk))                          # (B, H, Sq, Sk, hidden)
        scores = self.fc2(h).squeeze(-1)                   # (B, H, Sq, Sk)

        return scores


class MLPGPT2Attention(nn.Module):
    """
    GPT-2-style multi-head causal self-attention with the dot-product
    replaced by MLPAttentionScorer (one scorer instance per head).
    """

    def __init__(self, config: GPT2Config, layer_idx: int = 0):
        super().__init__()

        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        assert self.embed_dim % self.num_heads == 0, (
            "embed_dim must be divisible by num_attention_heads"
        )
        self.head_dim = self.embed_dim // self.num_heads

        # Standard Q, K, V projections (packed into one matrix as in GPT-2)
        self.c_attn = nn.Linear(self.embed_dim, 3 * self.embed_dim)
        self.c_proj = nn.Linear(self.embed_dim, self.embed_dim)

        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

        # One MLP scorer per head — they are independent and learn head-specific
        # notions of relevance.
        _scorer_hidden = getattr(config, "scorer_hidden_dim", None)
        self.mlp_scorers = nn.ModuleList(
            [MLPAttentionScorer(self.head_dim, hidden_dim=_scorer_hidden)
             for _ in range(self.num_heads)]
        )

        self.layer_idx = layer_idx

        # Causal mask — large enough for any sequence the model will see.
        max_positions = config.max_position_embeddings
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(max_positions, max_positions, dtype=torch.bool)).view(
                1, 1, max_positions, max_positions
            ),
            persistent=False,
        )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, E) → (B, n_heads, T, head_dim)"""
        B, T, E = x.shape
        x = x.view(B, T, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, n_heads, T, head_dim) → (B, T, E)"""
        B, H, T, D = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(B, T, H * D)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, ...]] = None,
        head_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ) -> Tuple:
        # ── Project to Q, K, V ──────────────────────────────────────────────
        qkv = self.c_attn(hidden_states)              # (B, T, 3·E)
        q, k, v = qkv.split(self.embed_dim, dim=-1)

        q = self._split_heads(q)                      # (B, H, T, D)
        k = self._split_heads(k)
        v = self._split_heads(v)

        if layer_past is not None:
            past_k, past_v = layer_past
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present = (k, v) if use_cache else None

        Sq, Sk = q.shape[2], k.shape[2]

        # ── Compute attention scores via per-head MLP ─────────────────────
        # Run each head's scorer on its slice, then stack back together.
        head_scores = torch.stack(
            [
                self.mlp_scorers[h](
                    q[:, h : h + 1, :, :],   # (B, 1, Sq, D)
                    k[:, h : h + 1, :, :],   # (B, 1, Sk, D)
                )                             # → (B, 1, Sq, Sk)
                for h in range(self.num_heads)
            ],
            dim=1,
        ).squeeze(2)                          # (B, H, Sq, Sk)

        # ── Causal mask ──────────────────────────────────────────────────────
        causal_mask = self.bias[:, :, Sk - Sq : Sk, :Sk]          # (1,1,Sq,Sk)
        head_scores = head_scores.masked_fill(~causal_mask, float("-inf"))

        if attention_mask is not None:
            # attention_mask expected shape: (B, 1, 1, Sk) with 0 / -inf values
            head_scores = head_scores + attention_mask

        # ── Softmax + dropout ────────────────────────────────────────────────
        attn_weights = F.softmax(head_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)              # (B, H, Sq, Sk)

        if head_mask is not None:
            attn_weights = attn_weights * head_mask

        # ── Weighted sum over values ─────────────────────────────────────────
        attn_output = attn_weights @ v                              # (B, H, Sq, D)
        attn_output = self._merge_heads(attn_output)               # (B, Sq, E)
        attn_output = self.c_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        outputs = (attn_output, present)
        if output_attentions:
            outputs += (attn_weights,)

        return outputs


class MLPGPT2MLP(nn.Module):
    """Standard GPT-2 feed-forward block (unchanged)."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        embed_dim = config.hidden_size
        inner_dim = config.n_inner if config.n_inner is not None else 4 * embed_dim
        self.c_fc = nn.Linear(embed_dim, inner_dim)
        self.c_proj = nn.Linear(inner_dim, embed_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))


class MLPGPT2Block(nn.Module):
    """GPT-2 transformer block using MLPGPT2Attention instead of the original."""

    def __init__(self, config: GPT2Config, layer_idx: int = 0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.attn = MLPGPT2Attention(config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = MLPGPT2MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, ...]] = None,
        head_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
    ) -> Tuple:
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        attn_outputs = self.attn(
            hidden_states,
            attention_mask=attention_mask,
            layer_past=layer_past,
            head_mask=head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
        attn_output = attn_outputs[0]
        outputs = attn_outputs[1:]          # (present,) and optionally (attn_weights,)

        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)

        if use_cache:
            outputs = (hidden_states,) + outputs
        else:
            outputs = (hidden_states,) + outputs[1:]

        return outputs


class MLPGPT2Model(GPT2PreTrainedModel):
    """
    GPT-2 backbone where every attention layer uses MLPAttentionScorer
    instead of the classical scaled dot product.
    """

    def __init__(self, config: GPT2Config):
        super().__init__(config)

        self.embed_dim = config.hidden_size
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.max_position_embeddings, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(
            [MLPGPT2Block(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)

        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, new_embeddings):
        self.wte = new_embeddings

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> BaseModelOutputWithPastAndCrossAttentions:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Specify either input_ids or inputs_embeds, not both.")
        if input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("Provide input_ids or inputs_embeds.")

        batch_size = input_shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        past_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        seq_length = input_shape[-1]

        position_ids = torch.arange(
            past_length, seq_length + past_length, dtype=torch.long, device=device
        ).unsqueeze(0)

        # Build 4-D additive causal attention mask from the padding mask.
        if attention_mask is not None:
            # attention_mask: (B, T) with 1=attend, 0=ignore
            attn_mask_4d = attention_mask[:, None, None, :]        # (B,1,1,T)
            attn_mask_4d = (1.0 - attn_mask_4d.float()) * torch.finfo(torch.float32).min
        else:
            attn_mask_4d = None

        if inputs_embeds is None:
            inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = self.drop(inputs_embeds + position_embeds)

        past_key_values = past_key_values or (None,) * len(self.h)
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        presents = () if use_cache else None

        for i, (block, layer_past) in enumerate(zip(self.h, past_key_values)):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            outputs = block(
                hidden_states,
                attention_mask=attn_mask_4d,
                layer_past=layer_past,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )
            hidden_states = outputs[0]
            if use_cache:
                presents += (outputs[1],)
            if output_attentions:
                all_self_attentions += (outputs[2 if use_cache else 1],)

        hidden_states = self.ln_f(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=presents,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )


class MLPGPT2LMHeadModel(GPT2PreTrainedModel, GenerationMixin):
    """
    GPT-2 language-model head on top of MLPGPT2Model.
    Drop-in replacement for GPT2LMHeadModel.
    """

    _keys_to_ignore_on_load_missing = ["lm_head.weight"]

    # Declare the embedding↔lm_head weight tying explicitly so that
    # save_pretrained (safetensors) knows this sharing is intentional and
    # doesn't raise a RuntimeError about mismatching shared tensors.
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: GPT2Config):
        super().__init__(config)
        self.transformer = MLPGPT2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie weights (embedding ↔ lm_head) as in standard GPT-2.
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_input_embeddings(self):
        return self.transformer.wte

    def set_input_embeddings(self, new_embeddings):
        self.transformer.wte = new_embeddings

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
        if past_key_values is not None:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": kwargs.get("attention_mask"),
        }

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> CausalLMOutputWithCrossAttentions:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift so that token t predicts token t+1.
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
        )


# -----------------------------------------------------------------------------
# Pure MLP
# -----------------------------------------------------------------------------

class MLPOnlyBlock(nn.Module):
    """Single fully-connected layer operating on the flattened sequence."""

    def __init__(self, flat_dim: int, hidden_dim: int, dropout: float = 0.1, residual: bool = True):
        super().__init__()
        self.fc1  = nn.Linear(flat_dim, hidden_dim)
        self.act  = nn.GELU()
        self.fc2  = nn.Linear(hidden_dim, flat_dim)
        self.drop = nn.Dropout(dropout)
        self.ln   = nn.LayerNorm(flat_dim)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(self.act(self.fc1(self.ln(x)))))
        return x + h if self.residual else h


class MLPOnlyModel(nn.Module):
    """
    Pure MLP sequence model — no attention whatsoever.

    Token and position embeddings are summed, flattened over the sequence into one vector, and passed through
    residual MLP blocks. Logits are read from the slice of the final vector that belongs to each position.
    The model is not causal, so the target token must never be part of the input.
    """

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        n_embd: int = 64,
        n_layers: int = 4,
        hidden_mult: float = 2.0,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: int = 3,
    ):
        super().__init__()
        self.vocab_size   = vocab_size
        self.seq_len      = seq_len
        self.n_embd       = n_embd
        self.pad_token_id = pad_token_id

        # minimal config object, required by the HuggingFace Trainer
        self.config = PretrainedConfig(
            vocab_size    = vocab_size,
            pad_token_id  = pad_token_id,
            bos_token_id  = bos_token_id,
            eos_token_id  = eos_token_id,
        )

        flat_dim   = seq_len * n_embd
        hidden_dim = int(hidden_mult * flat_dim)

        self.embed     = nn.Embedding(vocab_size, n_embd, padding_idx=pad_token_id)
        self.pos_embed = nn.Embedding(seq_len, n_embd)
        self.drop      = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            MLPOnlyBlock(flat_dim, hidden_dim, dropout, residual=True)
            for _ in range(n_layers)
        ])

        self.ln_f    = nn.LayerNorm(flat_dim)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Tie lm_head weights to embedding
        self.lm_head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_input_embeddings(self):
        return self.embed

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithCrossAttentions:
        B, S = input_ids.shape
        device = input_ids.device

        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        x = self.drop(self.embed(input_ids) + self.pos_embed(pos_ids))  # [B, S, E]
        x = x.view(B, -1)  # [B, S*E]

        for block in self.blocks:
            x = block(x)

        x      = self.ln_f(x)                    # [B, S*E]
        x      = x.view(B, S, self.n_embd)        # [B, S, E]
        logits = self.lm_head(x)                  # [B, S, V]

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, self.vocab_size),
                labels.view(-1),
            )

        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits)


# -----------------------------------------------------------------------------
# Construction and loading
# -----------------------------------------------------------------------------

def _gpt2_config(vocab_rows: int, pad_id: int = 0, bos_id: int = 2, eos_id: int = 3,
                 config_overrides: Optional[str] = None) -> GPT2Config:
    """GPT-2-small configuration (12 layers, 12 heads, width 768) over a custom vocabulary."""
    config = GPT2Config(vocab_size=vocab_rows, pad_token_id=pad_id, bos_token_id=bos_id, eos_token_id=eos_id)
    if config_overrides:
        config.update_from_string(config_overrides)
        config.vocab_size = vocab_rows
    return config


def build_model(arch: str, vocab_rows: int, pad_id: int = 0, bos_id: int = 2, eos_id: int = 3,
                config_overrides: Optional[str] = None, mlp_n_embd: int = 64, mlp_n_layers: int = 4,
                mlp_hidden_mult: float = 2.0, mlp_dropout: float = 0.1) -> nn.Module:
    """A freshly initialised model. `vocab_rows` counts the special tokens as well."""
    if arch == "pure_mlp":
        return MLPOnlyModel(vocab_size=vocab_rows, seq_len=MAX_SEQ_LEN, n_embd=mlp_n_embd, n_layers=mlp_n_layers,
                            hidden_mult=mlp_hidden_mult, dropout=mlp_dropout, pad_token_id=pad_id,
                            bos_token_id=bos_id, eos_token_id=eos_id)
    config = _gpt2_config(vocab_rows, pad_id, bos_id, eos_id, config_overrides)
    if arch == "transformer":
        return GPT2LMHeadModel(config)
    if arch == "shared_qkv":
        return SharedQKVGPT2LMHeadModel(config)
    if arch == "mlp_attention":
        return MLPGPT2LMHeadModel(config)
    if arch == "unshared_positions":
        # the block builds GPT2Attention directly, so the attention implementation has to be set by hand
        config._attn_implementation = "eager"
        return PositionUnsharedGPT2Model(config=config, max_seq_len=MAX_SEQ_LEN)
    raise ValueError(f"unknown architecture {arch!r}; choose from {ARCHS}")


def _read_state_dict(checkpoint_dir: str) -> dict:
    st = os.path.join(checkpoint_dir, "model.safetensors")
    if os.path.isfile(st):
        from safetensors.torch import load_file
        return load_file(st)
    return torch.load(os.path.join(checkpoint_dir, "pytorch_model.bin"), map_location="cpu")


def _load_tied(model: nn.Module, state: dict, tied: Tuple[str, str]) -> None:
    """Load a state dict in which one of two tied (shared) weights may have been dropped when saving."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or not set(missing) <= set(tied) or set(missing) == set(tied):
        raise RuntimeError(f"checkpoint does not match the model: missing={missing} unexpected={unexpected}")


def load_model(arch: str, checkpoint_dir: str) -> nn.Module:
    """Load a trained model of the given architecture in float32, in eval mode."""
    if arch == "transformer":
        model = GPT2LMHeadModel.from_pretrained(checkpoint_dir)
    elif arch == "shared_qkv":
        model = SharedQKVGPT2LMHeadModel.from_pretrained(checkpoint_dir)
    elif arch == "mlp_attention":
        model = MLPGPT2LMHeadModel.from_pretrained(checkpoint_dir)
    elif arch == "unshared_positions":
        state = _read_state_dict(checkpoint_dir)
        rows = state["wte.weight" if "wte.weight" in state else "lm_head.weight"].shape[0]
        if os.path.isfile(os.path.join(checkpoint_dir, "config.json")):
            config = GPT2Config.from_pretrained(checkpoint_dir)
        else:
            config = _gpt2_config(rows)
        config._attn_implementation = "eager"
        model = PositionUnsharedGPT2Model(config=config, max_seq_len=state["h.0.mlp.W_fc"].shape[0])
        _load_tied(model, state, ("wte.weight", "lm_head.weight"))
    elif arch == "pure_mlp":
        state = _read_state_dict(checkpoint_dir)
        emb = state["embed.weight" if "embed.weight" in state else "lm_head.weight"]
        seq_len = state["pos_embed.weight"].shape[0]
        hidden, flat = state["blocks.0.fc1.weight"].shape
        n_layers = len({k.split(".")[1] for k in state if k.startswith("blocks.")})
        model = MLPOnlyModel(vocab_size=emb.shape[0], seq_len=seq_len, n_embd=emb.shape[1], n_layers=n_layers,
                             hidden_mult=hidden / flat)
        _load_tied(model, state, ("embed.weight", "lm_head.weight"))
    else:
        raise ValueError(f"unknown architecture {arch!r}; choose from {ARCHS}")
    return model.float().eval()


def residual_blocks(arch: str, model: nn.Module) -> nn.ModuleList:
    """The modules whose outputs are the model state after each layer (the intervention sites)."""
    if arch == "pure_mlp":
        return model.blocks
    if arch == "unshared_positions":
        return model.h
    return model.transformer.h
