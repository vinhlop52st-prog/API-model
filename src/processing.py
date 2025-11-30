## processing.py ##

import numpy as np
import pandas as pd
import torch

import config as config


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance between two points on Earth."""
    R = 6371  # Earth radius in km
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def create_features(df):
    """
    Create lag and rolling features from raw pollutant data.
    Note: shift(24) creates NaN for first 24 rows per station,
          caller must provide extra rows to compensate.
    """
    df_out = df.copy()
    df_out[config.DATETIME_COL] = pd.to_datetime(df_out[config.DATETIME_COL])
    df_out = df_out.sort_values(by=[config.LOCATION_COL, config.DATETIME_COL])

    for col in config.POLLUTANT_COLS:
        df_out[config.LOCATION_COL] = df_out[config.LOCATION_COL].astype(str)

        # lag 24h: giá trị của cùng giờ ngày hôm trước
        df_out[f'{col}_lag_24h'] = df_out.groupby(config.LOCATION_COL)[col].shift(24)

        # rolling stats: capture short-term trends
        # reset_index needed because groupby+rolling returns MultiIndex
        df_out[f'{col}_roll_mean_3h'] = (
            df_out.groupby(config.LOCATION_COL)[col]
            .rolling(window=3, min_periods=1).mean()
            .reset_index(level=0, drop=True)
        )
        df_out[f'{col}_roll_std_3h'] = (
            df_out.groupby(config.LOCATION_COL)[col]
            .rolling(window=3, min_periods=1).std()
            .reset_index(level=0, drop=True)
        )

    return df_out


def build_edge_index(coords_map, label_encoder, max_dist_km, device):
    """
    Build graph edges based on spatial distance between stations.
    Two stations are connected if distance <= max_dist_km.
    Returns edge_index in COO format for PyG.
    """
    print(f"  Building adjacency matrix (threshold={max_dist_km}km)...")
    rows, cols = [], []
    num_edges = 0
    num_nodes = len(label_encoder.classes_)

    node_ids = label_encoder.classes_
    node_indices = label_encoder.transform(node_ids)

    # O(N^2) but N is small (~31 stations), so acceptable
    for i_idx in node_indices:
        for j_idx in node_indices:
            if i_idx == j_idx:
                continue

            loc_i = label_encoder.inverse_transform([i_idx])[0]
            loc_j = label_encoder.inverse_transform([j_idx])[0]
            coords_i = coords_map[loc_i]
            coords_j = coords_map[loc_j]

            dist = haversine_distance(
                coords_i['lat'], coords_i['lon'],
                coords_j['lat'], coords_j['lon']
            )

            if dist <= max_dist_km:
                rows.append(i_idx)
                cols.append(j_idx)
                num_edges += 1

    # COO format: [[source nodes], [target nodes]]
    edge_index = torch.tensor([rows, cols], dtype=torch.long, device=device)
    print(f"  Graph created: {num_nodes} nodes, {num_edges} edges.")
    return edge_index


def transform_to_array(df, label_encoder, all_feature_cols, num_nodes, num_features):
    """
    Transform DataFrame to 3D array for model input.
    Output shape: (T, N, F) where T=timesteps, N=nodes, F=features
    """
    df_proc = df.copy()
    df_proc['location_id_encoded'] = label_encoder.transform(
        df_proc[config.LOCATION_COL].astype(str)
    )

    # pivot: rows=time, columns=(feature, node) -> easy to reshape later
    pivot_df = df_proc.pivot_table(
        index=config.DATETIME_COL,
        columns='location_id_encoded',
        values=all_feature_cols
    )

    # ensure consistent column order across runs
    pivot_df = pivot_df.reindex(columns=all_feature_cols, level=0)
    sorted_node_indices = sorted(range(num_nodes))
    pivot_df = pivot_df.reindex(columns=sorted_node_indices, level=1)
    
    # ffill + bfill: handle any remaining NaN from pivot
    pivot_df = pivot_df.ffill().bfill()

    T = len(pivot_df)
    if T != config.HISTORY:
        raise ValueError(
            f"Data has T={T}, but model requires HISTORY={config.HISTORY}"
        )

    # reshape: pivot gives (T, F*N) -> need (T, N, F)
    data_array = pivot_df.values.reshape(T, num_features, num_nodes).transpose(0, 2, 1)
    return data_array


def scale_input_data(data_array, feature_scaler, num_features):
    """Scale features using pretrained scaler. Scaler expects 2D input."""
    T, N, F = data_array.shape
    # flatten to 2D for sklearn scaler, then reshape back
    data_reshaped = data_array.reshape(-1, num_features)
    data_scaled = feature_scaler.transform(data_reshaped)
    return data_scaled.reshape(T, N, F)


def inverse_transform_output(scaled_data, pollutant_scaler):
    """Convert model output back to original scale."""
    s = scaled_data.shape
    # same reshape trick: flatten -> inverse -> reshape
    return pollutant_scaler.inverse_transform(scaled_data.reshape(-1, s[-1])).reshape(s)