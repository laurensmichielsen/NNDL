from torch import nn


class MLP(nn.Module):
    def __init__(self, num_hidden_layers, input_dim, output_dim, hidden_layer_size, dropout=0.1):
        super(MLP, self).__init__()
        self.hidden_layers = num_hidden_layers
        if num_hidden_layers <= 0:
            raise ValueError('num_hidden_layers should be a positive integer')

        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_layer_size))
        self.layers.append(nn.ReLU())
        self.layers.append(nn.Dropout(dropout))

        for _ in range(num_hidden_layers - 1):
            self.layers.append(nn.Linear(hidden_layer_size, hidden_layer_size))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))

        self.layers.append(nn.Linear(hidden_layer_size, output_dim))
        self.layers.append(nn.LogSoftmax(dim=1))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x