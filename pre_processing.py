# -*- coding: utf-8 -*-
"""Handles data normalization and segmentation into windows."""

import numpy as np
import config
from collections import Counter

def normalize_data_by_channel(data):
    print("--- Normalizing Data (Z-score per channel) ---")
    mean_channels = np.mean(data, axis=1, keepdims=True)
    std_channels = np.std(data, axis=1, keepdims=True)
    
    # Impedir divisão por zero
    std_channels[std_channels == 0] = 1
    
    normalized_data = (data - mean_channels) / std_channels
    
    # Verificação para NaN ou Inf
    if np.any(np.isnan(normalized_data)) or np.any(np.isinf(normalized_data)):
        print("Aviso: Normalização resultou em NaN ou Inf nos dados. Verifique os dados brutos.")
    
    print(f"Normalization complete. Data shape: {normalized_data.shape}")
    return normalized_data


def segment_data_and_labels(data, labels, window_samples, overlap_percent, no_event_label, min_event_ratio, current_event_type=None):
    """
    Segments data and labels into overlapping windows.

    Args:
        data (np.ndarray): Normalized data array (n_channels, n_times).
        labels (np.ndarray): Label vector (n_times,).
        window_samples (int): Number of samples per window.
        overlap_percent (float): Percentage of overlap between windows (0.0 a 0.9).
        no_event_label (int): O rótulo que representa a ausência de evento.
        min_event_ratio (float): Proporção mínima de amostras de evento em uma janela para ser considerada uma janela de evento.
        current_event_type (str, optional): Tipo de evento atual para lógica específica de rótulos.

    Returns:
        tuple: (X_windows, y_windows) onde
            - X_windows shape: (n_windows, window_samples, n_channels)
            - y_windows shape: (n_windows,)
    """
    print(f"--- Segmenting Data and Labels ---")
    print(f"Window size: {window_samples} samples, Overlap: {overlap_percent*100}%")

    n_channels, total_samples = data.shape
    if labels.shape[0] != total_samples:
        print(f"Erro: Incompatibilidade de comprimento entre dados ({total_samples}) e etiquetas ({labels.shape[0]}).")
        return None, None

    step = int(window_samples * (1 - overlap_percent))
    if step <= 0:
        print("Aviso: Step calculado é <= 0. Ajustando para 1.")
        step = 1

    X_windows = []
    y_windows = []

    for i in range(0, total_samples - window_samples + 1, step):
        end_index = i + window_samples
        current_window_data = data[:, i:end_index].T
        current_window_labels = labels[i:end_index]

        # Determinar o rótulo dominante para a janela
        label_counts = Counter(current_window_labels)
        dominant_label = -1 # Valor inicial inválido

        # Para eventos (não estágios do sono), prioriza eventos sobre 'No Event'
        if current_event_type != "sleep_staging":
            event_labels_in_window = [lbl for lbl in label_counts if lbl != no_event_label]
            
            if event_labels_in_window:
                dominant_event_label = max(event_labels_in_window, key=label_counts.get)
                event_ratio = label_counts[dominant_event_label] / window_samples
                
                if event_ratio >= min_event_ratio:
                    dominant_label = dominant_event_label
                else:
                    dominant_label = no_event_label
            else:
                dominant_label = no_event_label
        else: # Para estagiação do sono, o rótulo dominante é simplesmente o mais frequente
            if label_counts:
                dominant_label = max(label_counts, key=label_counts.get)
            else:
                dominant_label = no_event_label # Fallback para o rótulo de não-evento/Wake

        X_windows.append(current_window_data)
        y_windows.append(dominant_label)

    X_windows = np.array(X_windows, dtype=np.float32)
    y_windows = np.array(y_windows, dtype=np.int64)

    print(f"Segmentation complete. Created {len(X_windows)} windows.")
    print(f"  Shape X: {X_windows.shape}")
    print(f"  Shape y: {y_windows.shape}")
    return X_windows, y_windows

# Testes de exemplo no __main__ mantidos como estavam, chamando normalize_data_by_channel
if __name__ == "__main__":
    n_channels_test = 3
    sfreq_test = config.COMMON_FREQ_RESPIRATORY # Usando a freq respiratória para o teste
    duration_test = 60
    total_samples_test = int(duration_test * sfreq_test)

    dummy_data = np.random.randn(n_channels_test, total_samples_test)
    dummy_data[1, :] = 5.0
    dummy_labels = np.zeros(total_samples_test, dtype=np.int32)
    dummy_labels[int(total_samples_test*0.2):int(total_samples_test*0.2 + 100)] = 1
    dummy_labels[int(total_samples_test*0.6):int(total_samples_test*0.6 + 100)] = 2

    print("--- Testando normalize_data_by_channel --- ")
    normalized_test_data = normalize_data_by_channel(dummy_data)
    print(f"  Mean per channel (após norm): {np.mean(normalized_test_data, axis=1)}")
    print(f"  Std dev per channel (após norm): {np.std(normalized_test_data, axis=1)}")

    print("\n--- Testando segment_data_and_labels --- ")
    window_samples_test = int(config.WINDOW_SECONDS_RESPIRATORY * sfreq_test) # Usando a janela respiratória
    overlap_test = config.OVERLAP_PERCENT
    min_event_ratio_test = config.MIN_EVENT_RATIO

    # Teste para respiratory_events
    X_segmented_resp, y_segmented_resp = segment_data_and_labels(
        normalized_test_data, 
        dummy_labels, 
        window_samples_test, 
        overlap_test,
        config.NO_EVENT_LABEL_RESPIRATORY, # Passando no_event_label
        min_event_ratio_test,
        current_event_type="respiratory_events"
    )
    if X_segmented_resp is not None and y_segmented_resp is not None:
        print("\n--- Teste preprocessing.py (Respiratório) concluído com sucesso --- ")
        print(f"  Formato X segmentado: {X_segmented_resp.shape}")
        print(f"  Formato y segmentado: {y_segmented_resp.shape}")
        unique_labels, counts = np.unique(y_segmented_resp, return_counts=True)
        print("  Distribuição das etiquetas:")
        for label_int, count in zip(unique_labels, counts):
            print(f"    - {label_int}: {count} amostras")
    else:
        print("\n--- Teste preprocessing.py (Respiratório) falhou --- ")

    # Teste para sleep_staging
    dummy_labels_sleep = np.random.randint(0, 5, total_samples_test) # 0-4 para estágios do sono
    X_segmented_sleep, y_segmented_sleep = segment_data_and_labels(
        normalized_test_data, 
        dummy_labels_sleep, 
        window_samples_test, 
        overlap_test,
        config.SLEEP_STAGE_MAPPING["Wake"], # Passando no_event_label
        min_event_ratio_test,
        current_event_type="sleep_staging"
    )
    if X_segmented_sleep is not None and y_segmented_sleep is not None:
        print("\n--- Teste preprocessing.py (Estagiação do Sono) concluído com sucesso --- ")
        print(f"  Formato X segmentado: {X_segmented_sleep.shape}")
        print(f"  Formato y segmentado: {y_segmented_sleep.shape}")
        unique_labels, counts = np.unique(y_segmented_sleep, return_counts=True)
        print("  Distribuição das etiquetas:")
        for label_int, count in zip(unique_labels, counts):
            print(f"    - {label_int}: {count} amostras")
    else:
        print("\n--- Teste preprocessing.py (Estagiação do Sono) falhou --- ")

    # Teste para Arousal
    dummy_labels_arousal = np.zeros(total_samples_test, dtype=np.int32)
    dummy_labels_arousal[int(total_samples_test*0.3):int(total_samples_test*0.3 + 50)] = 0 # Arousal
    X_segmented_arousal, y_segmented_arousal = segment_data_and_labels(
        normalized_test_data, 
        dummy_labels_arousal, 
        window_samples_test, 
        overlap_test,
        config.NO_EVENT_LABEL_AROUSAL, # Passando no_event_label
        min_event_ratio_test,
        current_event_type="arousal"
    )
    if X_segmented_arousal is not None and y_segmented_arousal is not None:
        print("\n--- Teste preprocessing.py (Arousal) concluído com sucesso --- ")
        print(f"  Formato X segmentado: {X_segmented_arousal.shape}")
        print(f"  Formato y segmentado: {y_segmented_arousal.shape}")
        unique_labels, counts = np.unique(y_segmented_arousal, return_counts=True)
        print("  Distribuição das etiquetas:")
        for label_int, count in zip(unique_labels, counts):
            print(f"    - {label_int}: {count} amostras")
    else:
        print("\n--- Teste preprocessing.py (Arousal) falhou --- ")



