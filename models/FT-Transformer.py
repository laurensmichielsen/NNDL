import torch
from torch import nn

class FTTransformer(nn.Module):
    output_type = "logits"

    def __init__(
        self,
        input_dim,
        output_dim,
        token_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        # Each feature has its own learned tokenizer.
        self.feature_weight = nn.Parameter(torch.empty(input_dim, token_dim))
        self.feature_bias = nn.Parameter(torch.zeros(input_dim, token_dim))
        nn.init.xavier_uniform_(self.feature_weight)

        # A learned token used to summarize the row for classification.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, token_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.output_layer = nn.Linear(token_dim, output_dim)

    def forward(self, x):
        # x: (batch_size, input_dim)

        # Convert each scalar feature into a vector.
        # tokens: (batch_size, input_dim, token_dim)
        tokens = x.unsqueeze(-1) * self.feature_weight + self.feature_bias

        # Add one classification token per row.
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls_tokens, tokens], dim=1)

        # Features within each row attend to one another.
        tokens = self.transformer(tokens)

        # Use the classification token to predict the class.
        cls_output = tokens[:, 0, :]
        return self.output_layer(cls_output)
