import torch.nn as nn
import torch

class MultimodalSelfAttnBlock(nn.Module):
    def __init__(self, input_size: int, num_heads: int = 8, dropout: float = 0.1):
        super(MultimodalSelfAttnBlock, self).__init__()

        self.self_attn: nn.MultiheadAttention = nn.MultiheadAttention(
            embed_dim=input_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1: nn.LayerNorm = nn.LayerNorm(input_size)

        self.ffn = nn.Sequential(*[
            nn.Linear(input_size, input_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_size * 4, input_size)
        ])
        self.norm2: nn.LayerNorm = nn.LayerNorm(input_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: [B, S] with 1=present, 0=absent. nn.MultiheadAttention's
        # key_padding_mask expects True=ignore, so invert.
        key_padding_mask = (mask == 0)
        attn_output, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(attn_output + x)

        ffn_output = self.ffn(x)
        x = self.norm2(ffn_output + x)

        return x