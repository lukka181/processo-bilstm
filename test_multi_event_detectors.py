import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

import config # Usar o novo arquivo de configuração
from data_loader import load_edf_file
from pre_processing import normalize_data_by_channel, segment_data_and_labels
from model import CNN_BiLSTM_Classifier
from event_detector import EventDispatcher
from label_generator import create_labels_from_annotations

def test_event_model(event_type, edf_path, rml_path):
    """Testa um modelo específico para um tipo de evento"""
    print(f"\n=== TESTANDO MODELO PARA {event_type.upper()} ===")

    event_config = config.EVENT_CONFIGS[event_type]
    model_path = config.get_model_path(event_type)

    if not os.path.exists(model_path):
        print(f"❌ Modelo para {event_type} não encontrado em {model_path}. Pulando teste.")
        return

    # 1. Carregar e Pré-processar Dados
    print(f"--- Carregando e Pré-processando Dados para {event_type} ---")

    mne_raw_object, sfreq, raw_channels_data = load_edf_file(
        edf_path, event_config["channel_map"], event_config["common_freq"],
        event_config["l_freq"], event_config["h_freq"]
    )
    if mne_raw_object is None:
        print(f"❌ Falha ao carregar arquivo EDF para {event_type}. Pulando teste.")
        return

    raw_data_array = mne_raw_object.get_data().astype(np.float32)

    # Lógica de criação de rótulos dependente do tipo de evento
    if event_type in ["respiratory_events", "sleep_staging"]:
        labels_full = create_labels_from_annotations(
            rml_path, mne_raw_object.n_times, sfreq,
            event_config["class_map"], event_config["no_event_label"]
        )
    else:
        sleep_stage_labels = None
        if event_type == "arousal":
            sleep_stage_labels = np.random.choice(list(config.SLEEP_STAGE_MAPPING.values()), mne_raw_object.n_times)
        
        sfreq_map_dispatcher = {
            "eeg": config.COMMON_FREQ_AROUSAL,
            "emg_plm": config.COMMON_FREQ_PLM,
            "emg_bruxism": config.COMMON_FREQ_BRUXISM_EMG,
            "audio_bruxism": config.COMMON_FREQ_BRUXISM_AUDIO,
            "ecg": config.COMMON_FREQ_CARDIAC,
            "audio_snore": config.COMMON_FREQ_SNORE_AUDIO,
            "flow_snore": config.COMMON_FREQ_SNORE_FLOW,
            "spo2": config.COMMON_FREQ_DESATURATION
        }
        event_dispatcher = EventDispatcher(sfreq_map_dispatcher)

        data_channels_for_dispatcher = {}
        for key in event_config["channel_map"].keys():
            if key in raw_channels_data:
                data_channels_for_dispatcher[key] = raw_channels_data[key]
            else:
                print(f"Aviso: Canal interno {key} não encontrado para {event_type}. Pulando arquivo.")
                return

        detection_results = event_dispatcher.detect_events(
            event_type, data_channels_for_dispatcher, sleep_stage_labels
        )
        labels_full = event_dispatcher.create_labels(
            event_type, mne_raw_object.n_times, detection_results
        )

    if labels_full.size == 0:
        print(f"Nenhum label válido para {event_type}. Pulando teste.")
        return

    normalized_data = normalize_data_by_channel(raw_data_array)
    window_samples = int(event_config["window_seconds"] * sfreq)

    X_file, y_file = segment_data_and_labels(
        normalized_data, labels_full, window_samples, config.OVERLAP_PERCENT, config.MIN_EVENT_RATIO
    )

    if not X_file.size > 0:
        print(f"Nenhum segmento de dados válido para {event_type}. Pulando teste.")
        return

    # 2. Carregar Modelo e Fazer Inferência
    print(f"--- Carregando Modelo e Realizando Inferência para {event_type} ---")
    input_channels = X_file.shape[2]

    model = CNN_BiLSTM_Classifier(
        input_size=input_channels,
        cnn_channels=config.CNN_CHANNELS,
        kernel_size=config.CNN_KERNEL_SIZE,
        lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
        lstm_layers=config.LSTM_LAYERS,
        num_classes=event_config["num_classes"],
        dropout=config.DROPOUT_RATE
    )
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # Preparar dados para inferência
    X_tensor = torch.tensor(X_file, dtype=torch.float32)
    y_true = y_file

    with torch.no_grad():
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs, 1)
        y_pred = predicted.cpu().numpy()

    # 3. Avaliar Resultados
    print(f"--- Avaliando Resultados para {event_type} ---")
    report = classification_report(
        y_true, y_pred,
        labels=list(event_config["class_map"].values()),
        target_names=list(event_config["class_map"].keys()),
        zero_division=0
    )
    print(f"Relatório de Classificação para {event_type}:\n{report}")

    # Salvar relatório de teste
    test_results_path = os.path.join(config.RESULTS_DIR, event_type, f"{event_type}_test_results.txt")
    with open(test_results_path, 'w') as f:
        f.write(f"Relatório de Classificação para {event_type}:\n")
        f.write(report)
    print(f"Resultados do teste salvos em {test_results_path}")

def main():
    print("=== INICIANDO TESTE DE MODELOS MULTI-EVENTO ===")

    edf_file = config.ORIGINAL_FILES[0][0] # Pega o primeiro arquivo EDF da lista
    rml_file = config.ORIGINAL_FILES[0][1] # Pega o primeiro arquivo RML da lista

    # Lista de todos os tipos de eventos suportados
    event_types = config.SUPPORTED_EVENT_TYPES

    for event_type in event_types:
        test_event_model(event_type, edf_file, rml_file)

    print("=== TESTE DE MODELOS MULTI-EVENTO CONCLUÍDO ===")

if __name__ == "__main__":
    main()