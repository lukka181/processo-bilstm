import numpy as np
import mne
import os
import random
from scipy.signal import butter, lfilter
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

import config
from data_loader import load_edf_file
from label_generator import ImprovedLabelGenerator
from pre_processing import normalize_data_by_channel, segment_data_and_labels
from event_detector import EventDispatcher # Importar o novo despachante de eventos

def generate_augmented_data_files(
    original_files,
    output_dir,
    channel_mapping,
    common_freq,
    l_freq,
    h_freq,
    window_seconds,
    overlap_percent,
    class_mapping,
    no_event_label,
    min_event_ratio,
    noise_level,
    scale_factor_range,
    augmentation_factors_per_class,
    num_augmented_files,
    target_augmented_duration_sec,
    no_event_ratio,
    current_event_type,
    simulate_data # Novo argumento
):
    """
    Gera arquivos EDF e RML aumentados a partir de dados originais.
    """
    print(f"--- Gerando {num_augmented_files} arquivos aumentados em {output_dir} ---")

    all_X_original = []
    all_y_original = []
    
    # Inicializar EventDispatcher com as frequências de amostragem apropriadas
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

    # Carregar e processar todos os dados originais para ter um pool de segmentos
    if not simulate_data:
        for edf_path, rml_path in original_files:
            print(f"[DEBUG] Processando arquivo original: {edf_path}")
            
            processed_data, sfreq, raw_channels_data = load_edf_file(
                edf_path, channel_mapping, common_freq, l_freq, h_freq
            )
            if processed_data is None:
                print(f"Aviso: Não foi possível carregar e pré-processar o EDF {edf_path}. Pulando.")
                continue
            
            n_times = processed_data.shape[1]
            
            print(f"[DEBUG] raw_data shape: {processed_data.shape}, sfreq: {sfreq}")
            event_config_for_label_gen = {
                'class_map': class_mapping,
                'no_event_label': no_event_label
            }
            label_generator = ImprovedLabelGenerator(event_config_for_label_gen)
            
            # Criar janelas de tempo para os rótulos
            total_samples_edf = processed_data.shape[1]
            window_samples = int(window_seconds * common_freq)
            step_size = int(window_samples * (1 - overlap_percent))
            
            windows = []
            for i in range(0, total_samples_edf - window_samples + 1, step_size):
                windows.append((i / common_freq, (i + window_samples) / common_freq))
            
            if current_event_type == "sleep_staging":
                events_or_stages = label_generator.parse_rml_sleep_stages(rml_path)
            else:
                events_or_stages = label_generator.parse_rml_events(rml_path)
            labels_full = label_generator.generate_labels_for_windows(
                windows, events_or_stages, min_overlap_ratio=min_event_ratio
            )
            # Ajustar o tamanho dos rótulos para corresponder ao raw_data
            labels_full_expanded = np.full(total_samples_edf, no_event_label, dtype=int)
            for idx, (win_start_sec, win_end_sec) in enumerate(windows):
                start_sample = int(win_start_sec * common_freq)
                end_sample = int(win_end_sec * common_freq)
                if idx < len(labels_full):
                    labels_full_expanded[start_sample:end_sample] = labels_full[idx]

            normalized_data = normalize_data_by_channel(processed_data)
            window_samples = int(window_seconds * common_freq)

            X_file, y_file = segment_data_and_labels(
                normalized_data, labels_full_expanded, window_samples, overlap_percent, no_event_label, min_event_ratio, current_event_type
            )
            if X_file is None or X_file.size == 0:
                print(f"Aviso: Nenhum segmento válido extraído do arquivo {edf_path}. Pulando.")
                continue

            all_X_original.append(X_file)
            all_y_original.append(y_file)
    else:
        print("--- Gerando dados simulados (SIMULATE_DATA é True) ---")
        # Criar dados simulados com características mais realistas
        simulated_duration_seconds = 3600  # 1 hora de dados simulados
        simulated_n_times = int(simulated_duration_seconds * common_freq)
        
        simulated_raw_channels_data = {}
        for internal_key, edf_channel_name in channel_mapping.items():
            # Gerar sinal base (e.g., ruído branco filtrado ou ondas senoidais)
            base_signal = np.random.randn(simulated_n_times).astype(np.float32) * 0.1 # Ruído base
            
            # Adicionar componentes de frequência típicos para EEG/ECG/etc.
            if "EEG" in edf_channel_name.upper():
                # Exemplo: adicionar ondas alfa (8-12 Hz) e teta (4-7 Hz)
                t = np.linspace(0, simulated_duration_seconds, simulated_n_times, endpoint=False)
                alpha_wave = 0.5 * np.sin(2 * np.pi * 10 * t) # 10 Hz
                theta_wave = 0.3 * np.sin(2 * np.pi * 6 * t)  # 6 Hz
                base_signal += alpha_wave + theta_wave
            elif "ECG" in edf_channel_name.upper():
                # Simular picos de ECG
                heart_rate_bpm = 70
                beats_per_second = heart_rate_bpm / 60
                beat_interval_samples = int(common_freq / beats_per_second)
                for k in range(0, simulated_n_times, beat_interval_samples):
                    if k + 5 < simulated_n_times:
                        base_signal[k:k+5] += np.array([0, 1, 0.5, 0.2, 0]) * 5.0 # Simples pico QRS
            # Adicionar mais lógica para outros tipos de canais (EMG, EOG, etc.)

            simulated_raw_channels_data[internal_key] = base_signal

        # Gerar rótulos simulados de forma mais inteligente
        # Se for um evento, tentar simular a ocorrência de eventos
        if current_event_type in config.EVENT_CONFIGS:
            num_classes = config.EVENT_CONFIGS[current_event_type]["num_classes"]
            # Gerar rótulos com uma distribuição mais realista, talvez com alguns eventos esparsos
            labels_full = np.full(simulated_n_times, no_event_label, dtype=int)
            
            # Simular alguns eventos aleatórios
            event_duration_samples = int(window_seconds * common_freq)
            num_simulated_events = int(simulated_n_times / (common_freq * 60 * 5)) # Um evento a cada 5 minutos, por exemplo
            
            for _ in range(num_simulated_events):
                start_sample = np.random.randint(0, simulated_n_times - event_duration_samples)
                event_class_id = np.random.randint(0, num_classes) # Escolhe uma classe aleatória
                if event_class_id == no_event_label and num_classes > 1: # Evita gerar 'NoEvent' como evento principal
                    event_class_id = np.random.randint(1, num_classes)
                
                labels_full[start_sample : start_sample + event_duration_samples] = event_class_id
        else:
            # Fallback para rótulos aleatórios se o tipo de evento não estiver configurado
            labels_full = np.random.randint(0, 2, simulated_n_times) # Apenas 0 ou 1

        if labels_full.size == 0:
            print(f"Nenhum label simulado válido para {current_event_type}. Pulando.")
            return

        simulated_normalized_data = normalize_data_by_channel(np.array(list(simulated_raw_channels_data.values())))
        window_samples = int(window_seconds * common_freq)

        X_file, y_file = segment_data_and_labels(
            simulated_normalized_data,
            labels_full,
            window_samples,
            overlap_percent,
            no_event_label,
            min_event_ratio,
            current_event_type
        )
        if X_file is None or X_file.size == 0:
            print(f"Nenhum segmento simulado válido criado para {current_event_type}. Pulando.")
            return

        all_X_original.append(X_file)
        all_y_original.append(y_file)

    if not all_X_original:
        print(f"Não há dados originais suficientes para gerar dados aumentados para {current_event_type}.")
        return

    X_original_concat = np.concatenate(all_X_original, axis=0)
    y_original_concat = np.concatenate(all_y_original, axis=0)
    print(f"[DEBUG] X_original_concat shape: {X_original_concat.shape}, y_original_concat shape: {y_original_concat.shape}")

    # Contar ocorrências de cada classe
    class_counts = Counter(y_original_concat)
    print(f"Contagem de classes nos dados originais: {class_counts}")

    # Identificar classes de eventos (não 'NoEvent')
    event_classes = [label for label, count in class_counts.items() if label != no_event_label]
    if not event_classes:
        print(f"Nenhuma classe de evento encontrada nos dados originais para {current_event_type}. Não é possível aumentar.")
        return

    # Calcular o número de segmentos a serem gerados para cada classe de evento
    target_segments_per_class = {}
    for event_class in event_classes:
        if event_class in augmentation_factors_per_class:
            target_segments_per_class[event_class] = class_counts[event_class] * augmentation_factors_per_class[event_class]
        else:
            target_segments_per_class[event_class] = class_counts[event_class] # Não aumentar se não especificado
    
    # Garantir que o diretório de saída exista
    os.makedirs(output_dir, exist_ok=True)

    # Gerar arquivos aumentados
    for i in range(num_augmented_files):
        augmented_X_segments = []
        augmented_y_labels = []

        # Para cada classe de evento, selecione segmentos aleatoriamente e aplique aumento
        for event_class in event_classes:
            class_indices = np.where(y_original_concat == event_class)[0]
            if len(class_indices) == 0:
                continue

            num_to_generate = int(target_segments_per_class[event_class] / num_augmented_files) # Distribuir entre os arquivos
            if num_to_generate == 0 and class_counts[event_class] > 0: # Garante que pelo menos um seja gerado se houver original
                num_to_generate = 1

            selected_indices = np.random.choice(class_indices, size=num_to_generate, replace=True)
            
            for idx in selected_indices:
                segment = X_original_concat[idx]
                label = y_original_concat[idx]

                # Aplicar aumento de dados (ruído e escalonamento)
                augmented_segment = add_noise(segment, noise_level)
                augmented_segment = scale_amplitude(augmented_segment, scale_factor_range)
                
                augmented_X_segments.append(augmented_segment)
                augmented_y_labels.append(label)
        
        # Adicionar segmentos 'NoEvent' para balancear
        no_event_indices = np.where(y_original_concat == no_event_label)[0]
        if len(no_event_indices) > 0:
            num_no_event_to_add = int(len(augmented_X_segments) * no_event_ratio)
            if num_no_event_to_add > 0:
                selected_no_event_indices = np.random.choice(no_event_indices, size=min(num_no_event_to_add, len(no_event_indices)), replace=True)
                for idx in selected_no_event_indices:
                    augmented_X_segments.append(X_original_concat[idx])
                    augmented_y_labels.append(y_original_concat[idx])

        if not augmented_X_segments:
            print(f"Aviso: Nenhum segmento gerado para o arquivo aumentado {i+1}. Pulando.")
            continue

        # Converter para array numpy
        augmented_X = np.array(augmented_X_segments)
        augmented_y = np.array(augmented_y_labels)

        # Reconstruir um sinal contínuo e anotações para o arquivo EDF/RML
        if augmented_X.shape[0] > 0:
            num_channels = augmented_X.shape[2]
            samples_per_segment = augmented_X.shape[1]
            
            ch_names = list(channel_mapping.values())
            ch_types = [get_channel_type(ch) for ch in ch_names]

            info = mne.create_info(ch_names=ch_names, sfreq=common_freq, ch_types=ch_types)
            
            data_to_save = np.concatenate(augmented_X, axis=0).reshape(-1, num_channels).T
            data_to_save = data_to_save.astype(np.float64)

            raw_augmented = mne.io.RawArray(data_to_save, info, verbose=False)

            augmented_edf_path = os.path.join(output_dir, f"augmented_file_{i+1}.edf")
            raw_augmented.export(augmented_edf_path, overwrite=True, verbose=False)

            augmented_rml_path = os.path.join(output_dir, f"augmented_file_{i+1}.rml")
            create_synthetic_rml(augmented_y, augmented_rml_path, common_freq, window_seconds, class_mapping, no_event_label)

def add_noise(segment, noise_level):
    noise = np.random.randn(*segment.shape) * noise_level * np.std(segment)
    return segment + noise

def scale_amplitude(segment, scale_factor_range):
    scale_factor = np.random.uniform(scale_factor_range[0], scale_factor_range[1])
    return segment * scale_factor

def extract_segments(data, labels, window_samples, overlap_percent):
    """Extrai segmentos de dados e rótulos com sobreposição.

    Args:
        data (np.array): Dados de entrada (canais, amostras).
        labels (np.array): Rótulos correspondentes (amostras).
        window_samples (int): Número de amostras por janela.
        overlap_percent (float): Porcentagem de sobreposição entre janelas (0.0 a 1.0).

    Returns:
        tuple: (X_segments, y_labels) ou (None, None) se não houver segmentos.
    """
    step_size = int(window_samples * (1 - overlap_percent))
    if step_size <= 0:
        raise ValueError("Step size must be greater than 0. Adjust window_samples or overlap_percent.")

    X_segments = []
    y_labels = []

    num_samples = data.shape[1]
    num_channels = data.shape[0]

    for i in range(0, num_samples - window_samples + 1, step_size):
        segment_data = data[:, i:i + window_samples]
        segment_labels = labels[i:i + window_samples]

        # Redimensionar para (window_samples, num_channels)
        X_segments.append(segment_data.T)  # Transpor para (amostras, canais)
        
        # O rótulo dominante será o rótulo da janela
        # Se houver um evento, o rótulo da janela será o rótulo do evento
        # Caso contrário, será o rótulo de 'NoEvent'
        unique_labels, counts = np.unique(segment_labels, return_counts=True)
        dominant_label = unique_labels[np.argmax(counts)]
        y_labels.append(dominant_label)

    if not X_segments:
        return None, None

    return np.array(X_segments), np.array(y_labels)

def balance_segments_uniformly(X, y, class_map, no_event_label, no_event_ratio):
    """Balanceia os segmentos de dados para que a proporção de 'NoEvent' seja controlada e
    tenta balancear as classes de evento usando oversampling/undersampling.

    Args:
        X (np.array): Segmentos de dados.
        y (np.array): Rótulos dos segmentos.
        class_map (dict): Mapeamento de classes.
        no_event_label (int): O rótulo numérico para 'NoEvent'.
        no_event_ratio (float): Proporção desejada de segmentos 'NoEvent' em relação aos segmentos de evento.

    Returns:
        tuple: (X_balanced, y_balanced) com os segmentos balanceados.
    """
    event_indices = np.where(y != no_event_label)[0]
    no_event_indices = np.where(y == no_event_label)[0]

    num_event_segments = len(event_indices)
    
    # 1. Balancear a proporção de 'NoEvent'
    num_no_event_to_keep = int(num_event_segments * no_event_ratio)
    if num_no_event_to_keep > len(no_event_indices):
        num_no_event_to_keep = len(no_event_indices)

    if num_no_event_to_keep > 0:
        selected_no_event_indices = np.random.choice(no_event_indices, size=num_no_event_to_keep, replace=False)
    else:
        selected_no_event_indices = np.array([])

    # 2. Balancear as classes de evento (excluindo 'NoEvent')
    X_event = X[event_indices]
    y_event = y[event_indices]

    class_counts_event = Counter(y_event)
    if not class_counts_event:
        print("Aviso: Nenhuma classe de evento encontrada para balanceamento.")
        # Se não houver eventos, apenas retorna os segmentos 'NoEvent' selecionados
        if selected_no_event_indices.size > 0:
            return X[selected_no_event_indices], y[selected_no_event_indices]
        else:
            return np.array([]), np.array([])

    max_event_count = max(class_counts_event.values())
    
    balanced_X_event = []
    balanced_y_event = []

    for cls_id in class_counts_event:
        cls_indices = np.where(y_event == cls_id)[0]
        current_count = len(cls_indices)

        if current_count < max_event_count:
            # Oversampling para classes minoritárias
            num_to_add = max_event_count - current_count
            # Use replace=True para permitir amostragem com reposição
            oversampled_indices = np.random.choice(cls_indices, size=num_to_add, replace=True)
            balanced_X_event.append(X_event[cls_indices])
            balanced_y_event.append(y_event[cls_indices])
            balanced_X_event.append(X_event[oversampled_indices])
            balanced_y_event.append(y_event[oversampled_indices])
        else:
            # Undersampling para classes majoritárias (se necessário, ou apenas manter)
            # Por enquanto, vamos manter todas as amostras da classe majoritária
            # Uma estratégia mais avançada poderia fazer undersampling aqui
            balanced_X_event.append(X_event[cls_indices])
            balanced_y_event.append(y_event[cls_indices])

    if balanced_X_event:
        X_event_balanced = np.concatenate(balanced_X_event, axis=0)
        y_event_balanced = np.concatenate(balanced_y_event, axis=0)
    else:
        X_event_balanced = np.array([])
        y_event_balanced = np.array([])

    # Combinar os segmentos de evento balanceados com os segmentos 'NoEvent' selecionados
    if selected_no_event_indices.size > 0 and X_event_balanced.size > 0:
        X_balanced = np.concatenate((X_event_balanced, X[selected_no_event_indices]), axis=0)
        y_balanced = np.concatenate((y_event_balanced, y[selected_no_event_indices]), axis=0)
    elif X_event_balanced.size > 0:
        X_balanced = X_event_balanced
        y_balanced = y_event_balanced
    elif selected_no_event_indices.size > 0:
        X_balanced = X[selected_no_event_indices]
        y_balanced = y[selected_no_event_indices]
    else:
        X_balanced = np.array([])
        y_balanced = np.array([])

    np.random.shuffle(X_balanced) # Embaralhar para evitar viés de ordem
    np.random.shuffle(y_balanced) # Embaralhar para evitar viés de ordem

    return X_balanced, y_balanced

def get_channel_type(channel_name):
    """Determina o tipo de canal MNE com base no nome do canal.
    Isso é uma simplificação e pode precisar ser expandido para mais tipos de canais.
    """
    if "EEG" in channel_name.upper():
        return "eeg"
    elif "EOG" in channel_name.upper():
        return "eog"
    elif "EMG" in channel_name.upper():
        return "emg"
    elif "ECG" in channel_name.upper():
        return "ecg"
    elif "RESP" in channel_name.upper() or "FLOW" in channel_name.upper():
        return "resp"
    elif "SPO2" in channel_name.upper() or "SAT" in channel_name.upper():
        return "misc" # SPO2 é geralmente tratado como miscelânea ou custom
    elif "SNOR" in channel_name.upper() or "AUDIO" in channel_name.upper():
        return "misc"
    else:
        return "misc" # Tipo padrão para outros canais

def create_synthetic_rml(labels_array, rml_output_path, common_freq, window_seconds, class_mapping, no_event_label):
    """
    Cria um arquivo RML sintético a partir de um array de rótulos de segmentos.
    Esta função assume que cada rótulo no labels_array corresponde a uma janela de `window_seconds`.
    """
    ns = {"ps": "http://www.respironics.com/PatientStudy.xsd"}
    root = ET.Element("PatientStudy", xmlns=ns["ps"])
    events_elem = ET.SubElement(root, "Events")

    inv_class_mapping = {v: k for k, v in class_mapping.items()}

    # Heurística para Family a partir do nome de classe
    def family_for(name: str) -> str:
        name_low = name.lower()
        if any(x in name_low for x in ["apnea", "hypopnea"]):
            return "Respiratory"
        if "desaturation" in name_low:
            return "SpO2"
        if "arousal" in name_low:
            return "Neuro"
        if name_low in ["wake", "nonrem1", "nonrem2", "nonrem3", "rem"]:
            return "Sleep"
        if "leg" in name_low or "plm" in name_low:
            return "Limb"
        if "brux" in name_low:
            return "EMG"
        if "snore" in name_low:
            return "Nasal"
        if any(x in name_low for x in ["tachy", "brady", "pause", "arrhythm"]):
            return "Cardiac"
        return "Synthetic"

    current_time_sec = 0.0
    for i, label_id in enumerate(labels_array):
        if label_id != no_event_label:
            event_name = inv_class_mapping.get(label_id, f"UnknownEvent_{label_id}")
            fam = family_for(event_name)
            # Type deve ser o nome mapeado (sem espaços), tal como vem no RML real
            event_type = event_name
            event_elem = ET.SubElement(events_elem, "Event",
                                       Family=fam,
                                       Type=event_type,
                                       Start=str(current_time_sec),
                                       Duration=str(window_seconds))
        current_time_sec += window_seconds

    tree = ET.ElementTree(root)
    tree.write(rml_output_path, encoding="utf-8", xml_declaration=True)
    print(f"Arquivo RML sintético salvo em: {rml_output_path}")


# Exemplo de uso (mantido do original)
if __name__ == "__main__":
    # Exemplo de uso da função balance_segments_uniformly
    X_dummy = np.random.rand(1000, 10, 5) # 1000 segmentos, 10 amostras, 5 canais
    y_dummy = np.random.randint(0, 5, 1000) # 5 classes, incluindo 'NoEvent'
    
    # Simular um cenário desbalanceado
    y_dummy[100:800] = 0 # Muitos 'NoEvent'
    y_dummy[800:900] = 1 # Classe 1 minoritária
    y_dummy[900:950] = 2 # Classe 2 ainda mais minoritária
    y_dummy[950:975] = 3 # Classe 3
    y_dummy[975:1000] = 4 # Classe 4

    class_map_dummy = {"NoEvent":0, "Event1":1, "Event2":2, "Event3":3, "Event4":4}
    no_event_label_dummy = 0
    no_event_ratio_dummy = 0.5 # Deseja 50% de NoEvent em relação aos eventos

    print("\n--- Antes do balanceamento ---")
    print(Counter(y_dummy))

    X_balanced_dummy, y_balanced_dummy = balance_segments_uniformly(
        X_dummy, y_dummy, class_map_dummy, no_event_label_dummy, no_event_ratio_dummy
    )

    print("\n--- Depois do balanceamento ---")
    print(Counter(y_balanced_dummy))
    print(f"Shape X balanceado: {X_balanced_dummy.shape}")
    print(f"Shape y balanceado: {y_balanced_dummy.shape}")

    # Teste para create_synthetic_rml
    test_labels = np.array([1, 0, 2, 0, 1, 3, 0, 0, 4])
    test_class_map = {"NoEvent":0, "Apnea":1, "Hypopnea":2, "Snore":3, "Arousal":4}
    test_no_event_label = 0
    test_output_rml = "synthetic_test.rml"
    test_common_freq = 100
    test_window_seconds = 0.5

    create_synthetic_rml(test_labels, test_output_rml, test_common_freq, test_window_seconds, test_class_map, test_no_event_label)
    print(f"Verifique o arquivo {test_output_rml} para o RML sintético.")
