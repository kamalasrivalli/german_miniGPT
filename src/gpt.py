import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Configuration
# ============================================================

VOCAB_SIZE = 16_000
MAX_SEQ_LEN = 512

D_MODEL = 256
NUM_LAYERS = 4
NUM_HEADS = 4


# ============================================================
# RoPE
# ============================================================

def apply_rope(q, k, start_pos=0):

    _, _, seq_len, head_dim = q.shape

    device = q.device

    theta = 10_000.0

    freqs = 1.0 / (
        theta ** (
            torch.arange(
                0,
                head_dim,
                2,
                device=device,
                dtype=torch.float32,
            )
            / head_dim
        )
    )

    positions = torch.arange(
        start_pos,
        start_pos + seq_len,
        device=device,
        dtype=torch.float32,
    )

    angles = torch.outer(
        positions,
        freqs,
    )

    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]

    def rotate(x):

        x1 = x[..., ::2]
        x2 = x[..., 1::2]

        return torch.stack(
            (-x2, x1),
            dim=-1,
        ).flatten(-2)

    q = q.float()
    k = k.float()

    q_rotated = (
        q
        * cos.repeat_interleave(2, dim=-1)
        + rotate(q)
        * sin.repeat_interleave(2, dim=-1)
    )

    k_rotated = (
        k
        * cos.repeat_interleave(2, dim=-1)
        + rotate(k)
        * sin.repeat_interleave(2, dim=-1)
    )

    return q_rotated.to(q.dtype), k_rotated.to(k.dtype)


# ============================================================
# Transformer Block
# ============================================================

class TransformerBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.norm1 = nn.LayerNorm(D_MODEL)

        self.q_proj = nn.Linear(
            D_MODEL,
            D_MODEL,
            bias=False,
        )

        self.k_proj = nn.Linear(
            D_MODEL,
            D_MODEL,
            bias=False,
        )

        self.v_proj = nn.Linear(
            D_MODEL,
            D_MODEL,
            bias=False,
        )

        self.out_proj = nn.Linear(
            D_MODEL,
            D_MODEL,
            bias=False,
        )

        self.norm2 = nn.LayerNorm(D_MODEL)

        self.fc1 = nn.Linear(
            D_MODEL,
            4 * D_MODEL,
        )

        self.fc2 = nn.Linear(
            4 * D_MODEL,
            D_MODEL,
        )


    def forward(
        self,
        x,
        past_kv=None,
        use_cache=False,
    ):

        # ----------------------------------------------------
        # Attention
        # ----------------------------------------------------

        residual = x

        x = self.norm1(x)

        batch, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        head_dim = D_MODEL // NUM_HEADS

        q = q.view(
            batch,
            seq_len,
            NUM_HEADS,
            head_dim,
        ).transpose(1, 2)

        k = k.view(
            batch,
            seq_len,
            NUM_HEADS,
            head_dim,
        ).transpose(1, 2)

        v = v.view(
            batch,
            seq_len,
            NUM_HEADS,
            head_dim,
        ).transpose(1, 2)


        # ----------------------------------------------------
        # Position of current tokens
        # ----------------------------------------------------

        past_length = 0

        if past_kv is not None:

            past_k, past_v = past_kv

            past_length = past_k.size(2)


        # ----------------------------------------------------
        # RoPE
        # ----------------------------------------------------

        q, k = apply_rope(
            q,
            k,
            start_pos=past_length,
        )


        # ----------------------------------------------------
        # KV cache
        # ----------------------------------------------------

        if past_kv is not None:

            k = torch.cat(
                [past_k, k],
                dim=2,
            )

            v = torch.cat(
                [past_v, v],
                dim=2,
            )


        new_kv = None

        if use_cache:

            new_kv = (
                k,
                v,
            )


        # ----------------------------------------------------
        # Attention
        # ----------------------------------------------------

        if past_length == 0:

            attention_output = (
                F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    is_causal=True,
                )
            )

        else:

            # During cached generation only the newest
            # token is queried against all previous K/V.

            attention_output = (
                F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    is_causal=False,
                )
            )


        attention_output = (
            attention_output
            .transpose(1, 2)
            .contiguous()
            .view(
                batch,
                seq_len,
                D_MODEL,
            )
        )

        x = residual + self.out_proj(
            attention_output
        )


        # ----------------------------------------------------
        # Feed-forward
        # ----------------------------------------------------

        residual = x

        x = self.norm2(x)

        x = self.fc1(x)

        x = F.gelu(x)

        x = self.fc2(x)

        x = residual + x

        return x, new_kv


# ============================================================
# GPT
# ============================================================

class GPT(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(
            VOCAB_SIZE,
            D_MODEL,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock()
                for _ in range(NUM_LAYERS)
            ]
        )

        self.final_norm = nn.LayerNorm(
            D_MODEL
        )

        self.output_layer = nn.Linear(
            D_MODEL,
            VOCAB_SIZE,
            bias=False,
        )

        # Weight tying

        self.output_layer.weight = (
            self.token_embedding.weight
        )

        # GPT-style initialization

        self.apply(
            self._init_weights
        )


    def _init_weights(self, module):

        if isinstance(
            module,
            nn.Linear
        ):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:

                torch.nn.init.zeros_(
                    module.bias
                )

        elif isinstance(
            module,
            nn.Embedding
        ):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )


    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,
        input_ids,
        past_kvs=None,
        use_cache=False,
    ):

        x = self.token_embedding(
            input_ids
        )

        if past_kvs is None:

            past_kvs = [
                None
                for _ in self.blocks
            ]

        new_kvs = []

        for block, past_kv in zip(
            self.blocks,
            past_kvs,
        ):

            x, new_kv = block(
                x,
                past_kv=past_kv,
                use_cache=use_cache,
            )

            new_kvs.append(
                new_kv
            )

        x = self.final_norm(x)

        logits = self.output_layer(x)

        if use_cache:

            return logits, new_kvs

        return logits


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":

    model = GPT()

    input_ids = torch.randint(
        0,
        VOCAB_SIZE,
        (2, 128),
    )

    logits = model(
        input_ids
    )

    print(
        "Input:",
        input_ids.shape,
    )

    print(
        "Logits:",
        logits.shape,
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Parameters: "
        f"{parameters:,}"
    )