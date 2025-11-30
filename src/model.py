## model.py ##

import math
import json
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
import joblib

import config as config

HORIZON = config.HORIZON
DEVICE = config.DEVICE


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding from 'Attention Is All You Need' paper."""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # register_buffer: không cần gradient, nhưng cần save/load cùng model
        self.register_buffer('pe', pe.unsqueeze(0).transpose(0, 1))

    def forward(self, x):
        # transformer expects (seq, batch, feat), nhưng ta dùng batch_first
        x = x.permute(1, 0, 2)
        x = x + self.pe[:x.size(0), :]
        x = x.permute(1, 0, 2)
        return self.dropout(x)


class GATCNNTransformer(nn.Module):
    """
    Hybrid architecture: GAT (spatial) -> CNN (local temporal) -> Transformer (global temporal)
    Input shape: (batch, seq_len, num_nodes, num_features)
    Output shape: (batch, horizon, num_nodes, num_pollutants)
    """
    
    def __init__(self, num_features, d_model, n_heads, num_layers,
                 dropout, num_nodes, num_pollutants):
        super().__init__()
        self.num_nodes = num_nodes
        self.d_model = d_model

        self.input_proj = nn.Linear(num_features, d_model)
        
        # concat=False: average attention heads thay vì concatenate
        self.gat = GATConv(
            in_channels=d_model,
            out_channels=d_model,
            heads=n_heads,
            dropout=dropout,
            concat=False
        )
        self.bn_gat = nn.BatchNorm1d(d_model)
        
        # kernel=3, padding=1: giữ nguyên seq_len sau conv
        self.temporal_cnn = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1
        )
        self.bn_cnn = nn.BatchNorm1d(d_model)
        self.relu = nn.ReLU()
        
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, HORIZON * num_pollutants)

    def forward(self, src, edge_index):
        batch_size, seq_len, _, _ = src.shape
        src = self.input_proj(src)

        ## Spatial: GAT ##
        # flatten tất cả nodes từ mọi batch & timestep để GAT xử lý cùng lúc
        x_reshaped = src.reshape(-1, self.d_model)
        num_graphs = batch_size * seq_len
        node_offsets = torch.arange(0, num_graphs, device=edge_index.device) * self.num_nodes

        # edge_index cần offset cho mỗi graph trong batch
        # vd: graph 0 có nodes 0-30, graph 1 có nodes 31-61, ...
        if edge_index.numel() > 0:
            edge_offsets = node_offsets.repeat_interleave(edge_index.size(1))
            batched_edge_index = edge_index.repeat(1, num_graphs) + edge_offsets
        else:
            batched_edge_index = torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

        gat_out = self.gat(x_reshaped, batched_edge_index)
        gat_out = self.bn_gat(gat_out)
        x = gat_out.reshape(batch_size, seq_len, self.num_nodes, self.d_model)

        ## Local Temporal: CNN 1D ##
        # Conv1d cần (batch, channels, seq_len), nên reshape phù hợp
        x = x.permute(0, 2, 3, 1)  # (B, N, F, T)
        x_reshaped_for_cnn = x.reshape(batch_size * self.num_nodes, self.d_model, seq_len)
        cnn_out = self.temporal_cnn(x_reshaped_for_cnn)
        bn_out = self.bn_cnn(cnn_out)
        x = self.relu(bn_out)
        x = x.reshape(batch_size, self.num_nodes, self.d_model, seq_len)
        x = x.permute(0, 3, 1, 2)  # (B, T, N, F)

        ## Global Temporal: Transformer ##
        # xử lý mỗi node như 1 sequence riêng biệt
        x = x.permute(0, 2, 1, 3).reshape(batch_size * self.num_nodes, seq_len, self.d_model)
        x = self.pos_encoder(x)
        temporal_out = self.transformer_encoder(x)
        
        # lấy hidden state của timestep cuối làm representation
        decoder_input = temporal_out[:, -1, :]
        output = self.output_proj(decoder_input)
        output = output.reshape(batch_size, self.num_nodes, HORIZON, -1)

        return output.permute(0, 2, 1, 3)  # (B, H, N, pollutants)


class Predictor:
    """Wrapper class for inference, handles device transfer and eval mode."""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

    def predict(self, input_tensor, edge_index):
        with torch.no_grad():  # disable gradient for faster inference
            input_tensor = input_tensor.to(self.device)
            edge_index = edge_index.to(self.device)
            output_scaled = self.model(input_tensor, edge_index)
            return output_scaled.cpu().numpy()


def load_artifacts():
    """Load all pretrained artifacts needed for inference."""
    print("Loading artifacts...")

    label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
    num_nodes = len(label_encoder.classes_)
    print(f"  LabelEncoder loaded. Num stations: {num_nodes}")

    with open(config.ALL_FEATURES_PATH, 'r') as f:
        all_feature_cols = json.load(f)['features']
    num_features = len(all_feature_cols)
    print(f"  Features loaded: {num_features}")

    feature_scaler = joblib.load(config.SCALER_FEATURE_PATH)
    pollutant_scaler = joblib.load(config.SCALER_POLLUTANT_PATH)
    print("  Scalers loaded.")

    with open(config.COORDS_MAP_PATH, 'r') as f:
        coords_map = json.load(f)
    print("  CoordsMap loaded.")

    num_pollutants = len(config.POLLUTANT_COLS)

    model_instance = GATCNNTransformer(
        num_features=num_features,
        d_model=config.D_MODEL,
        n_heads=config.N_HEADS,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
        num_nodes=num_nodes,
        num_pollutants=num_pollutants
    )
    # weights_only=True: security best practice, chỉ load tensor weights
    model_instance.load_state_dict(
        torch.load(config.MODEL_PATH, map_location=DEVICE, weights_only=True)
    )
    model_instance.to(DEVICE)
    print(f"  Model loaded on {DEVICE}.")

    predictor_instance = Predictor(model_instance, DEVICE)
    print("Done.")

    return {
        "predictor": predictor_instance,
        "feature_scaler": feature_scaler,
        "pollutant_scaler": pollutant_scaler,
        "label_encoder": label_encoder,
        "coords_map": coords_map,
        "all_feature_cols": all_feature_cols,
        "num_nodes": num_nodes,
        "num_features": num_features
    }