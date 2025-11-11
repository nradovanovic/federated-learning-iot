import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 4, 
                 num_heads: int = 8, dropout: float = 0.1, activation: str = "gelu"):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation=activation,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation=activation,
            batch_first=True
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        
        self.pos_encoder = PositionalEncoding(hidden_dim)
        
    def forward(self, x):
        original_shape = x.shape
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        encoded = self.encoder(x)
        
        decoded = self.decoder(encoded)
        
        output = self.output_projection(decoded)

        if len(original_shape) == 2:
            output = output.squeeze(1)
        
        return output
    
    def encode(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        encoded = self.encoder(x)
        return encoded
    
    def get_reconstruction_error(self, x):
        reconstructed = self.forward(x)
        if len(x.shape) == 2:
            error = torch.mean((x - reconstructed) ** 2, dim=1)
        else:
            error = torch.mean((x - reconstructed) ** 2, dim=-1)
            if len(error.shape) > 1:
                error = torch.mean(error, dim=1)
        return error


class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3):
        super().__init__()
        layers = []
        dims = [input_dim] + [hidden_dim // (2 ** i) for i in range(num_layers)]
        
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.ReLU())
        
        self.encoder = nn.Sequential(*layers)
        
        decoder_layers = []
        for i in range(len(dims) - 1, 0, -1):
            decoder_layers.append(nn.Linear(dims[i], dims[i-1]))
            if i > 1:
                decoder_layers.append(nn.ReLU())
        
        self.decoder = nn.Sequential(*decoder_layers)
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded
    
    def get_reconstruction_error(self, x):
        reconstructed = self.forward(x)
        error = torch.mean((x - reconstructed) ** 2, dim=1)
        return error


def create_model(config: dict, device: torch.device) -> nn.Module:
    architecture = config['model']['architecture']
    input_dim = config['model']['input_dim']
    
    if architecture == "transformer_autoencoder":
        model = TransformerAutoencoder(
            input_dim=input_dim,
            hidden_dim=config['model']['hidden_dim'],
            num_layers=config['model']['num_layers'],
            num_heads=config['model']['num_heads'],
            dropout=config['model']['dropout'],
            activation=config['model']['activation']
        )
    elif architecture == "simple_autoencoder":
        model = SimpleAutoencoder(
            input_dim=input_dim,
            hidden_dim=config['model']['hidden_dim'],
            num_layers=config['model']['num_layers']
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    
    return model.to(device)

