### main.py ###
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import config
from data_loader import load_edf_file
from label_generator import create_labels_from_annotations
from pre_processing import normalize_data_by_channel, segment_data_and_labels
from data_builder import generate_augmented_data_files, extract_segments, balance_segments_uniformly
from model import CNN_BiLSTM_Classifier
from event_detector import EventDispatcher # Importar o novo despachante de eventos

def main():
    print("--- Iniciando o Pipeline ---")

    # 1. Gerar Dados Aumentados
    print("--- Gerando Dados Aumentados ---")
    
    # Definir configurações com base no ACTIVE_ANALYSIS
    if config.ACTIVE_ANALYSIS == "respiratory_events":
        channel_map = config.RESPIRATORY_CHANNELS
        common_freq = config.COMMON_FREQ_RESPIRATORY
        l_freq = config.LOW_FREQ_FILTER_RESPIRATORY
        h_freq = config.HIGH_FREQ_FILTER_RESPIRATORY
        window_seconds = config.WINDOW_SECONDS_RESPIRATORY
        class_map = config.RESPIRATORY_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_RESPIRATORY
        num_classes = config.NUM_CLASSES_RESPIRATORY
        class_names = list(config.RESPIRATORY_EVENT_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "sleep_staging":
        channel_map = config.SLEEP_STAGING_CHANNELS
        common_freq = config.COMMON_FREQ_SLEEP
        l_freq = config.LOW_FREQ_FILTER_SLEEP
        h_freq = config.HIGH_FREQ_FILTER_SLEEP
        window_seconds = config.WINDOW_SECONDS_SLEEP
        class_map = config.SLEEP_STAGE_MAPPING
        no_event_label = config.SLEEP_STAGE_MAPPING["Wake"]
        num_classes = config.NUM_CLASSES_SLEEP
        class_names = list(config.SLEEP_STAGE_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "arousal":
        channel_map = config.AROUSAL_CHANNELS
        common_freq = config.COMMON_FREQ_AROUSAL
        l_freq = config.LOW_FREQ_FILTER_AROUSAL_EEG # Usar filtro EEG para arousals
        h_freq = config.HIGH_FREQ_FILTER_AROUSAL_EEG # Usar filtro EEG para arousals
        window_seconds = config.WINDOW_SECONDS_AROUSAL
        class_map = config.AROUSAL_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_AROUSAL
        num_classes = config.NUM_CLASSES_AROUSAL
        class_names = list(config.AROUSAL_EVENT_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "plm":
        channel_map = config.PLM_CHANNELS
        common_freq = config.COMMON_FREQ_PLM
        l_freq = config.LOW_FREQ_FILTER_PLM_EMG
        h_freq = config.HIGH_FREQ_FILTER_PLM_EMG
        window_seconds = config.WINDOW_SECONDS_PLM
        class_map = config.PLM_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_PLM
        num_classes = config.NUM_CLASSES_PLM
        class_names = list(config.PLM_EVENT_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "bruxism":
        channel_map = config.BRUXISM_CHANNELS
        common_freq = config.COMMON_FREQ_BRUXISM_EMG # Usar freq EMG para janelamento
        l_freq = config.LOW_FREQ_FILTER_BRUXISM_EMG
        h_freq = config.HIGH_FREQ_FILTER_BRUXISM_EMG
        window_seconds = config.WINDOW_SECONDS_BRUXISM
        class_map = config.BRUXISM_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_BRUXISM
        num_classes = config.NUM_CLASSES_BRUXISM
        class_names = list(config.BRUXISM_EVENT_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "cardiac":
        channel_map = config.CARDIAC_CHANNELS
        common_freq = config.COMMON_FREQ_CARDIAC
        l_freq = config.LOW_FREQ_FILTER_CARDIAC_ECG
        h_freq = config.HIGH_FREQ_FILTER_CARDIAC_ECG
        window_seconds = config.WINDOW_SECONDS_CARDIAC
        class_map = config.CARDIAC_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_CARDIAC
        num_classes = config.NUM_CLASSES_CARDIAC
        class_names = list(config.CARDIAC_EVENT_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "snore":
        channel_map = config.SNORE_CHANNELS
        common_freq = config.COMMON_FREQ_SNORE_AUDIO # Usar freq audio para janelamento
        l_freq = config.LOW_FREQ_FILTER_SNORE_AUDIO
        h_freq = config.HIGH_FREQ_FILTER_SNORE_AUDIO
        window_seconds = config.WINDOW_SECONDS_SNORE
        class_map = config.SNORE_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_SNORE
        num_classes = config.NUM_CLASSES_SNORE
        class_names = list(config.SNORE_EVENT_MAPPING.keys())
    elif config.ACTIVE_ANALYSIS == "desaturation":
        channel_map = config.DESATURATION_CHANNELS
        common_freq = config.COMMON_FREQ_DESATURATION
        l_freq = config.LOW_FREQ_FILTER_DESATURATION_SPO2
        h_freq = config.HIGH_FREQ_FILTER_DESATURATION_SPO2
        window_seconds = config.WINDOW_SECONDS_DESATURATION
        class_map = config.DESATURATION_EVENT_MAPPING
        no_event_label = config.NO_EVENT_LABEL_DESATURATION
        num_classes = config.NUM_CLASSES_DESATURATION
        class_names = list(config.DESATURATION_EVENT_MAPPING.keys())
    else:
        raise ValueError("ACTIVE_ANALYSIS inválido no config.py")

    generate_augmented_data_files(
        config.ORIGINAL_FILES,
        config.AUGMENTED_DATA_DIR,
        channel_map,
        common_freq,
        l_freq,
        h_freq,
        window_seconds,
        config.OVERLAP_PERCENT,
        class_map,
        no_event_label,
        config.MIN_EVENT_RATIO,
        config.NOISE_LEVEL,
        config.SCALE_FACTOR_RANGE,
        config.AUGMENTATION_FACTORS_PER_CLASS,
        config.NUM_AUGMENTED_FILES,
        config.TARGET_AUGMENTED_DURATION_SEC,
        config.NO_EVENT_RATIO
    )
    print("Dados Aumentados Gerados.")

        # 2. Carregar e Pré-processar Dados (Originais e Aumentados) em batches
    print("--- Carregando e Pré-processando Dados em Batches ---")

    # Lista para armazenar os caminhos de todos os arquivos (originais e aumentados)
    all_edf_rml_paths = config.ORIGINAL_FILES + [
        (os.path.join(config.AUGMENTED_DATA_DIR, f"augmented_file_{i+1}.edf"),
         os.path.join(config.AUGMENTED_DATA_DIR, f"augmented_file_{i+1}.rml"))
        for i in range(config.NUM_AUGMENTED_FILES)
    ]

    # Inicializar listas para armazenar os segmentos de dados e rótulos
    all_X_segments = []
    all_y_labels = []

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

    if config.SIMULATE_DATA:
        print("--- SIMULANDO DADOS PARA TREINAMENTO E VALIDAÇÃO ---")
        # Simular dados para um período de tempo razoável, por exemplo, 1 hora
        simulated_duration_seconds = 3600 # 1 hora
        simulated_n_times = int(simulated_duration_seconds * common_freq)
        
        # Criar dados simulados para cada canal no channel_map
        simulated_raw_channels_data = {}
        for key, edf_channel_name in channel_map.items():
            # Simular dados com ruído aleatório
            simulated_raw_channels_data[key] = np.random.randn(simulated_n_times).astype(np.float32)
            # Adicionar um pequeno offset para simular valores mais realistas para alguns canais
            if "spo2" in key.lower():
                simulated_raw_channels_data[key] = 95 + (simulated_raw_channels_data[key] * 2)
            elif "ecg" in key.lower():
                simulated_raw_channels_data[key] = simulated_raw_channels_data[key] * 100
            elif "emg" in key.lower():
                simulated_raw_channels_data[key] = np.abs(simulated_raw_channels_data[key] * 50)
            elif "eeg" in key.lower():
                simulated_raw_channels_data[key] = simulated_raw_channels_data[key] * 75
            elif "flow" in key.lower():
                simulated_raw_channels_data[key] = simulated_raw_channels_data[key] * 5
            elif "snore" in key.lower():
                simulated_raw_channels_data[key] = np.abs(simulated_raw_channels_data[key] * 10)
        # Simular labels_full para o tipo de análise ativo
        if config.ACTIVE_ANALYSIS in ["respiratory_events", "sleep_staging"]:
            # Para esses, ainda precisamos de um rml_path para create_labels_from_annotations
            # Como estamos simulando, vamos criar um array de labels aleatórios para o propósito de teste
            labels_full = np.random.randint(0, num_classes, simulated_n_times)
        else:
            sleep_stage_labels = None
            if config.ACTIVE_ANALYSIS == "arousal":
                sleep_stage_labels = np.random.choice(list(config.SLEEP_STAGE_MAPPING.values()), simulated_n_times)
            
            detection_results = event_dispatcher.detect_events(
                config.ACTIVE_ANALYSIS, simulated_raw_channels_data, sleep_stage_labels
            )
            labels_full = event_dispatcher.create_labels(
                config.ACTIVE_ANALYSIS, simulated_n_times, detection_results
            )

        if labels_full.size == 0:
            print("Nenhum label simulado válido para treinamento encontrado. Encerrando.")
            return

        # Normalizar dados simulados
        simulated_normalized_data = normalize_data_by_channel(np.array(list(simulated_raw_channels_data.values())))
        window_samples = int(window_seconds * common_freq)

        X_file, y_file = segment_data_and_labels(
            simulated_normalized_data, labels_full, window_samples, config.OVERLAP_PERCENT, config.MIN_EVENT_RATIO
        )

        all_X_segments.append(X_file)
        all_y_labels.append(y_file)

    else:
        for edf_path, rml_path in all_edf_rml_paths:
            print(f"--- Processando arquivo: {edf_path} ---")
            
            mne_raw_object, sfreq, raw_channels_data = load_edf_file(edf_path, channel_map, common_freq, l_freq, h_freq)
            if mne_raw_object is None:
                continue

            # Extrai o array de dados NumPy do objeto MNE.
            raw_data_array = mne_raw_object.get_data().astype(np.float32)

            # Usa .n_times para obter o número total de amostras para a criação de rótulos.
            # A lógica de criação de rótulos agora depende do ACTIVE_ANALYSIS
            if config.ACTIVE_ANALYSIS in ["respiratory_events", "sleep_staging"]:
                labels_full = create_labels_from_annotations(rml_path, mne_raw_object.n_times, sfreq, class_map, no_event_label)
            else:
                # Para os novos eventos, usar o EventDispatcher para gerar os rótulos
                # É necessário passar os dados dos canais relevantes para o detector
                # e, se for arousal, os estágios do sono (simulados ou carregados)
                # Por simplicidade, para este exemplo, vamos simular sleep_stage_labels se necessário
                sleep_stage_labels = None # Placeholder
                if config.ACTIVE_ANALYSIS == "arousal":
                    # Em um cenário real, sleep_stage_labels viria de uma estagiação prévia
                    # Aqui, vamos simular um array de estágios do sono para o exemplo
                    sleep_stage_labels = np.random.choice(list(config.SLEEP_STAGE_MAPPING.values()), mne_raw_object.n_times)
                
                # Preparar data_channels para o dispatcher
                data_channels_for_dispatcher = {}
                for key in channel_map.keys(): # Iterar sobre as chaves internas
                    if key in raw_channels_data:
                        data_channels_for_dispatcher[key] = raw_channels_data[key]
                    else:
                        print(f"Aviso: Canal interno {key} não encontrado no raw_channels_data para {config.ACTIVE_ANALYSIS}. Pulando este arquivo.")
                        labels_full = np.array([]) # Força pular o arquivo se um canal essencial estiver faltando
                        break # Sai do loop for key
                if labels_full.size == 0: # Verifica se o break foi acionado
                    continue # Pula para o próximo arquivo EDF/RML

                detection_results = event_dispatcher.detect_events(
                    config.ACTIVE_ANALYSIS, data_channels_for_dispatcher, sleep_stage_labels
                )
                labels_full = event_dispatcher.create_labels(
                    config.ACTIVE_ANALYSIS, mne_raw_object.n_times, detection_results
                )
            # Usa o \'raw_data_array\' para as operações seguintes.
            normalized_data = normalize_data_by_channel(raw_data_array)
            window_samples = int(window_seconds * sfreq)

            X_file, y_file = segment_data_and_labels(
                normalized_data, labels_full, window_samples, config.OVERLAP_PERCENT, config.MIN_EVENT_RATIO
            )

            all_X_segments.append(X_file)
            all_y_labels.append(y_file)

            # Liberar a memória do objeto raw do MNE assim que os dados forem extraídos
            del mne_raw_object
            del raw_data_array
            import gc
            gc.collect()


    if not all_X_segments:
        print("Nenhum dado válido para treinamento encontrado. Encerrando.")
        return

    X_combined = np.concatenate(all_X_segments, axis=0)
    y_combined = np.concatenate(all_y_labels, axis=0)
    print(f"Total de segmentos extraídos: {len(X_combined)}")

    # 3. Balancear Dados
    print("--- Balanceando Dados ---")
    X_balanced, y_balanced = balance_segments_uniformly(
        X_combined, y_combined, class_map, no_event_label, config.NO_EVENT_RATIO
    )
    print(f"Total de segmentos balanceados: {len(X_balanced)}")

    # 4. Preparar Dados para Treinamento
    print(f"Shape dos dados de entrada do modelo: {X_balanced.shape}")
    print(f"Shape dos rótulos: {y_balanced.shape}")

    # Dividir os dados em conjuntos de treinamento e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced, test_size=config.TRAIN_VAL_SPLIT_RATIO, random_state=42
    )

    # Criar DataLoaders para treinamento e avaliação
    train_dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)

    test_dataset = torch.utils.data.TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # 5. Inicializar e Treinar o Modelo
    print("--- Inicializando e Treinando o Modelo ---")
    input_channels = X_train.shape[2] # Usar X_train para obter o número de canais
    
    model = CNN_BiLSTM_Classifier(
        input_size=input_channels,
        cnn_channels=config.CNN_CHANNELS,
        kernel_size=config.CNN_KERNEL_SIZE,
        lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
        lstm_layers=config.LSTM_LAYERS,
        num_classes=num_classes,
        dropout=config.DROPOUT_RATE
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)

    best_loss = float("inf")

    for epoch in range(config.NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS}, Loss: {avg_train_loss:.4f}")

        # Salvar o melhor modelo
        if avg_train_loss < best_loss:
            best_loss = avg_train_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"Modelo salvo em {config.MODEL_SAVE_PATH} com Loss: {best_loss:.4f}")

    # 6. Avaliar o Modelo
    print("--- Avaliando o Modelo ---")
    model.eval()
    all_predictions = []
    all_true_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_predictions.extend(predicted.numpy())
            all_true_labels.extend(labels.numpy())

    # Ajustar labels presentes nos dados de teste
    all_labels_in_report = np.unique(np.concatenate([all_true_labels, all_predictions]))
    report = classification_report(
        all_true_labels,
        all_predictions,
        labels=all_labels_in_report,
        target_names=[class_names[i] for i in all_labels_in_report],
        zero_division=0
    )
    print("Relatório de Classificação:\n", report)

    with open(config.RESULTS_PATH, "w") as f:
        f.write(report)
    print(f"Resultados salvos em {config.RESULTS_PATH}")

    print("--- Pipeline Concluído ---")

if __name__ == "__main__":
    main()

### config.py ###

import os

# --- General Settings ---
# Define qual análise está ativa: "respiratory_events", "sleep_staging", "arousal", "plm", "bruxism", "cardiac", "snore", "desaturation"
ACTIVE_ANALYSIS = 'cardiac'  # Pode ser "respiratory_events", "sleep_staging", ou os novos eventos
SIMULATE_DATA = True # Definir como True para simular dados e evitar problemas de memória com arquivos grandes

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
AUGMENTED_DATA_DIR = os.path.join(DATA_DIR, "augmented_data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Garante que os diretórios existam
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(AUGMENTED_DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Original files - usando caminhos do sandbox
# Para execução no sandbox, os arquivos devem estar em /home/ubuntu/upload/
ORIGINAL_FILES = [
    ("C:\\Users\\luizf\\OneDrive\\Documentos\\processo bilstm\\dados\\exame_2\\00001302-200219.edf",
    "C:\\Users\\luizf\\OneDrive\\Documentos\\processo bilstm\\dados\\exame_2\\00001302-200219.rml")
]

# Augmented data settings
NUM_AUGMENTED_FILES = 0  # Gerar 2 arquivos aumentados
TARGET_AUGMENTED_DURATION_SEC = 60  # Duração alvo de cada arquivo aumentado em segundos (10 minutos para teste)

# --- Preprocessing Settings ---
# Frequências de amostragem comuns
COMMON_FREQ_RESPIRATORY = 25  # Hz
COMMON_FREQ_SLEEP = 128       # Hz
COMMON_FREQ_AROUSAL = 128     # Hz
COMMON_FREQ_PLM = 128         # Hz
COMMON_FREQ_BRUXISM_EMG = 128 # Hz
COMMON_FREQ_BRUXISM_AUDIO = 1000 # Hz
COMMON_FREQ_CARDIAC = 250     # Hz
COMMON_FREQ_SNORE_AUDIO = 1000 # Hz
COMMON_FREQ_SNORE_FLOW = 25   # Hz
COMMON_FREQ_DESATURATION = 10 # Hz

# Filtros passa-banda
LOW_FREQ_FILTER_RESPIRATORY = 0.5  # Hz
HIGH_FREQ_FILTER_RESPIRATORY = 10.0  # Hz

LOW_FREQ_FILTER_SLEEP = 0.3  # Hz
HIGH_FREQ_FILTER_SLEEP = 30.0  # Hz

LOW_FREQ_FILTER_AROUSAL_EEG = 0.3 # Hz
HIGH_FREQ_FILTER_AROUSAL_EEG = 30.0 # Hz
LOW_FREQ_FILTER_AROUSAL_EMG = 10.0 # Hz
HIGH_FREQ_FILTER_AROUSAL_EMG = 100.0 # Hz

LOW_FREQ_FILTER_PLM_EMG = 10.0 # Hz
HIGH_FREQ_FILTER_PLM_EMG = 100.0 # Hz

LOW_FREQ_FILTER_BRUXISM_EMG = 10.0 # Hz
HIGH_FREQ_FILTER_BRUXISM_EMG = 100.0 # Hz
LOW_FREQ_FILTER_BRUXISM_AUDIO = 50.0 # Hz
HIGH_FREQ_FILTER_BRUXISM_AUDIO = 2000.0 # Hz

LOW_FREQ_FILTER_CARDIAC_ECG = 0.5 # Hz
HIGH_FREQ_FILTER_CARDIAC_ECG = 40.0 # Hz

LOW_FREQ_FILTER_SNORE_AUDIO = 50.0 # Hz
HIGH_FREQ_FILTER_SNORE_AUDIO = 450.0 # Hz

LOW_FREQ_FILTER_DESATURATION_SPO2 = 0.05 # Hz
HIGH_FREQ_FILTER_DESATURATION_SPO2 = 1.0 # Hz

# Janelamento
WINDOW_SECONDS_RESPIRATORY = 30  # segundos
WINDOW_SECONDS_SLEEP = 30        # segundos (época padrão para estagiação do sono)
WINDOW_SECONDS_AROUSAL = 3      # segundos (2-10 segundos, AASM)
WINDOW_SECONDS_PLM = 2          # segundos (0.5-10 segundos, AASM)
WINDOW_SECONDS_BRUXISM = 2      # segundos (0.25-2 segundos fásico, >2 segundos tônico)
WINDOW_SECONDS_CARDIAC = 10     # segundos (para capturar bradicardia/taquicardia)
WINDOW_SECONDS_SNORE = 2        # segundos (0.3-2 segundos)
WINDOW_SECONDS_DESATURATION = 10 # segundos (min 10 segundos)

OVERLAP_PERCENT = 0.4            # Porcentagem de sobreposição entre janelas (0.0 a 1.0)

# --- Channel Mappings (baseado na inspeção do EDF) ---
# Canais para detecção de eventos respiratórios
RESPIRATORY_CHANNELS = {
    "flow": "Flow Patient-0", 
    "effort_tho": "Effort THO", 
    "effort_abd": "Effort ABD", 
    "spo2": "SpO2",
}

# Canais para estagiação do sono
SLEEP_STAGING_CHANNELS = {
    "eeg_f3": "EEG F3-A2", 
    "eeg_c4": "EEG C4-A1", 
    "eog_loc": "EOG LOC-A2", 
    "eog_roc": "EOG ROC-A2", 
    "emg_chin": "EMG Chin"
}

# Novos canais para eventos adicionais
AROUSAL_CHANNELS = {
    "eeg_c3": "EEG C3-A2", 
    "eeg_c4": "EEG C4-A1", 
    "emg_chin": "EMG Chin",
    "eog_loc": "EOG LOC-A2",
    "eog_roc": "EOG ROC-A2"
}

PLM_CHANNELS = {
    "emg_leg1": "Leg 1", 
    "emg_leg2": "Leg 2",
    "eeg_c3": "EEG C3-A2", # Para correlacionar com arousals
}

BRUXISM_CHANNELS = {
    "emg_chin": "EMG Chin", # Pode ser usado como proxy para masseter/temporal se não houver canais dedicados
    "snore_mic": "Snore-0" # Para sons de bruxismo
}

CARDIAC_CHANNELS = {
    "ecg": "ECG II", 
    "rr": "RR"
}

SNORE_CHANNELS = {
    "snore_mic": "Snore-0", 
    "flow": "Flow Patient-0"
}

DESATURATION_CHANNELS = {
    "spo2": "SpO2", 
    "pulserate": "PulseRate"
}

# --- Class Mappings ---
# Eventos Respiratórios
RESPIRATORY_EVENT_MAPPING = {
    "ObstructiveApnea": 0,
    "CentralApnea": 1,
    "MixedApnea": 2,
    "ObstructiveHypopnea": 3,
    "RelativeDesaturation": 4,
    "NoEvent": 5
}
NO_EVENT_LABEL_RESPIRATORY = RESPIRATORY_EVENT_MAPPING["NoEvent"]
NUM_CLASSES_RESPIRATORY = len(RESPIRATORY_EVENT_MAPPING)

# Estágios do Sono
SLEEP_STAGE_MAPPING = {
    "Wake": 0, 
    "NonREM1": 1, 
    "NonREM2": 2, 
    "NonREM3": 3, 
    "REM": 4
}
NUM_CLASSES_SLEEP = len(SLEEP_STAGE_MAPPING) # Número de classes de estágios
NO_EVENT_LABEL_SLEEP = SLEEP_STAGE_MAPPING["Wake"]

# Novos mapeamentos de classes para eventos adicionais
AROUSAL_EVENT_MAPPING = {
    "Arousal": 0,
    "NoArousal": 1
}
NO_EVENT_LABEL_AROUSAL = AROUSAL_EVENT_MAPPING["NoArousal"]
NUM_CLASSES_AROUSAL = len(AROUSAL_EVENT_MAPPING)

PLM_EVENT_MAPPING = {
    "LegMovement": 0,
    "PLMS": 1, # Periodic Limb Movement Syndrome (series of movements)
    "NoPLM": 2
}
NO_EVENT_LABEL_PLM = PLM_EVENT_MAPPING["NoPLM"]
NUM_CLASSES_PLM = len(PLM_EVENT_MAPPING)

BRUXISM_EVENT_MAPPING = {
    "Bruxism": 0,
    "NoBruxism": 1
}
NO_EVENT_LABEL_BRUXISM = BRUXISM_EVENT_MAPPING["NoBruxism"]
NUM_CLASSES_BRUXISM = len(BRUXISM_EVENT_MAPPING)

CARDIAC_EVENT_MAPPING = {
    "Bradycardia": 0,
    "Tachycardia": 1,
    "SinusPause": 2,
    "Arrhythmia": 3,
    "NoCardiacEvent": 4
}
NO_EVENT_LABEL_CARDIAC = CARDIAC_EVENT_MAPPING["NoCardiacEvent"]
NUM_CLASSES_CARDIAC = len(CARDIAC_EVENT_MAPPING)

SNORE_EVENT_MAPPING = {
    "Snore": 0,
    "NoSnore": 1
}
NO_EVENT_LABEL_SNORE = SNORE_EVENT_MAPPING["NoSnore"]
NUM_CLASSES_SNORE = len(SNORE_EVENT_MAPPING)

DESATURATION_EVENT_MAPPING = {
    "Desaturation": 0,
    "NoDesaturation": 1
}
NO_EVENT_LABEL_DESATURATION = DESATURATION_EVENT_MAPPING["NoDesaturation"]
NUM_CLASSES_DESATURATION = len(DESATURATION_EVENT_MAPPING)

# --- Model Settings ---
# Parâmetros gerais do modelo CNN-BiLSTM
CNN_CHANNELS = 64
CNN_KERNEL_SIZE = 5
LSTM_HIDDEN_SIZE = 128
LSTM_LAYERS = 2
DROPOUT_RATE = 0.5

# --- Training Settings ---
BATCH_SIZE = 8
LEARNING_RATE = 0.001
NUM_EPOCHS = 2  # Aumentado para teste
WEIGHT_DECAY = 1e-5  # Regularização L2
TRAIN_VAL_SPLIT_RATIO = 0.1  # Proporção de divisão teste (90% treino, 10% teste)

# --- Data Augmentation Parameters ---
NOISE_LEVEL = 0.05  # Porcentagem do desvio padrão do sinal
SCALE_FACTOR_RANGE = (0.8, 1.2)  # Faixa para escalonamento da amplitude do sinal

# Fatores de aumento por classe (ajustar conforme necessário para balanceamento)
AUGMENTATION_FACTORS_PER_CLASS = {
    "ObstructiveApnea": 2,
    "CentralApnea": 2,
    "MixedApnea": 2,
    "ObstructiveHypopnea": 3,
    "RelativeDesaturation": 2,
    "Wake": 1,
    "NonREM1": 2,
    "NonREM2": 1,
    "NonREM3": 2,
    "REM": 2,
    "Arousal": 5, # Exemplo de fator de aumento para Arousal
    "LegMovement": 5,
    "PLMS": 10,
    "Bruxism": 5,
    "Bradycardia": 5,
    "Tachycardia": 5,
    "SinusPause": 10,
    "Arrhythmia": 5,
    "Snore": 3,
    "Desaturation": 3
}

MIN_EVENT_RATIO = 0.1  # Proporção mínima de amostras de evento em uma janela para ser considerada uma janela de evento
NO_EVENT_RATIO = 1.0  # Proporção de segmentos sem evento para segmentos com evento no balanceamento

# --- Output Settings ---
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "C:\\Users\\luizf\\OneDrive\\Documentos\\processo bilstm\\modelos\\best_model.pth")
RESULTS_PATH = os.path.join(RESULTS_DIR, "C:\\Users\\luizf\\OneDrive\\Documentos\\processo bilstm\\resultados\\results.txt")


### data_builder.py ###

import numpy as np
import mne
import os
import random
from scipy.signal import butter, lfilter
from collections import Counter, defaultdict
import xml.etree.ElementTree as ET

import config
from data_loader import load_edf_file
from label_generator import create_labels_from_annotations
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
    no_event_ratio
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
    for edf_path, rml_path in original_files:
        print(f"[DEBUG] Processando arquivo original: {edf_path}")
        
        mne_raw_object, sfreq, raw_channels_data = load_edf_file(
            edf_path, channel_mapping, common_freq, l_freq, h_freq
        )
        if mne_raw_object is None:
            print(f"Aviso: Não foi possível carregar e pré-processar o EDF {edf_path}. Pulando.")
            continue
        
        raw_data_array = mne_raw_object.get_data()
        
        print(f"[DEBUG] raw_data shape: {raw_data_array.shape}, sfreq: {sfreq}")

        # A lógica de criação de rótulos agora depende do ACTIVE_ANALYSIS
        if config.ACTIVE_ANALYSIS in ["respiratory_events", "sleep_staging"]:
            labels_full = create_labels_from_annotations(rml_path, mne_raw_object.n_times, sfreq, class_mapping, no_event_label)
        else:
            # Para os novos eventos, usar o EventDispatcher para gerar os rótulos
            sleep_stage_labels = None # Placeholder
            if config.ACTIVE_ANALYSIS == "arousal":
                # Em um cenário real, sleep_stage_labels viria de uma estagiação prévia
                # Aqui, vamos simular um array de estágios do sono para o exemplo
                sleep_stage_labels = np.random.choice(list(config.SLEEP_STAGE_MAPPING.values()), mne_raw_object.n_times)
            
            # Preparar data_channels para o dispatcher
            data_channels_for_dispatcher = {}
            for key, edf_channel_name in channel_mapping.items(): # Iterar sobre as chaves internas
                if key in raw_channels_data:
                    data_channels_for_dispatcher[key] = raw_channels_data[key]
                else:
                    print(f"Aviso: Canal interno {key} (originalmente {edf_channel_name}) não encontrado no raw_channels_data para {config.ACTIVE_ANALYSIS}.")
                    continue # Ou lidar com isso de forma mais robusta

            detection_results = event_dispatcher.detect_events(
                config.ACTIVE_ANALYSIS, data_channels_for_dispatcher, sleep_stage_labels
            )
            labels_full = event_dispatcher.create_labels(
                config.ACTIVE_ANALYSIS, mne_raw_object.n_times, detection_results
            )

        if labels_full.size == 0:
            print(f"Aviso: Falha ao gerar rótulos para {rml_path}. Pulando.")
            continue

        normalized_data = normalize_data_by_channel(raw_data_array)
        window_samples = int(window_seconds * sfreq)

        X_file, y_file = segment_data_and_labels(
            normalized_data, labels_full, window_samples, overlap_percent, min_event_ratio
        )

        if X_file is None or X_file.size == 0:
            print(f"Aviso: Nenhum segmento válido extraído do arquivo {edf_path}. Pulando.")
            continue
        
        all_X_original.append(X_file)
        all_y_original.append(y_file)

    if not all_X_original:
        print("Nenhum dado original válido para aumento. Encerrando geração de dados aumentados.")
        return

    X_original_concat = np.concatenate(all_X_original, axis=0)
    y_original_concat = np.concatenate(all_y_original, axis=0)
    print(f"[DEBUG] X_original_concat shape: {X_original_concat.shape}, y_original_concat shape: {y_original_concat.shape}")

    # Balancear os segmentos originais para criar um pool balanceado para aumento
    X_balanced_pool, y_balanced_pool = balance_segments_uniformly(
        X_original_concat, y_original_concat, class_mapping, no_event_label, no_event_ratio
    )
    print(f"[DEBUG] X_balanced_pool shape após balanceamento: {X_balanced_pool.shape}, y_balanced_pool shape: {y_balanced_pool.shape}")

    # Mapeamento inverso para nomes de classes
    inv_class_mapping = {v: k for k, v in class_mapping.items()}
    # Adicionar mapeamentos para os novos eventos
    if config.ACTIVE_ANALYSIS == "respiratory_events":
        inv_class_mapping[config.NO_EVENT_LABEL_RESPIRATORY] = "No Event"
    elif config.ACTIVE_ANALYSIS == "sleep_staging":
        inv_class_mapping[config.SLEEP_STAGE_MAPPING["Wake"]] = "Wake"
    elif config.ACTIVE_ANALYSIS == "arousal":
        inv_class_mapping[config.NO_EVENT_LABEL_AROUSAL] = "NoArousal"
    elif config.ACTIVE_ANALYSIS == "plm":
        inv_class_mapping[config.NO_EVENT_LABEL_PLM] = "NoPLM"
    elif config.ACTIVE_ANALYSIS == "bruxism":
        inv_class_mapping[config.NO_EVENT_LABEL_BRUXISM] = "NoBruxism"
    elif config.ACTIVE_ANALYSIS == "cardiac":
        inv_class_mapping[config.NO_EVENT_LABEL_CARDIAC] = "NoCardiacEvent"
    elif config.ACTIVE_ANALYSIS == "snore":
        inv_class_mapping[config.NO_EVENT_LABEL_SNORE] = "NoSnore"
    elif config.ACTIVE_ANALYSIS == "desaturation":
        inv_class_mapping[config.NO_EVENT_LABEL_DESATURATION] = "NoDesaturation"

    # Gerar arquivos aumentados
    for i in range(num_augmented_files):
        print(f"[DEBUG] Iniciando geração do arquivo aumentado {i+1}/{num_augmented_files}...")
        augmented_data_list = []
        augmented_labels_list = []
        current_time_sec = 0
        target_samples = int(target_augmented_duration_sec * common_freq)
        window_samples = int(window_seconds * common_freq)

        print(f"[DEBUG] Iniciando loop de geração de segmentos para arquivo {i+1}. target_augmented_duration_sec: {target_augmented_duration_sec}")
        while current_time_sec < target_augmented_duration_sec:
            print(f"[DEBUG] current_time_sec: {current_time_sec}, len(augmented_data): {len(augmented_data_list)}")
            # Selecionar um segmento aleatório do pool balanceado
            idx = random.randint(0, len(X_balanced_pool) - 1)
            segment = X_balanced_pool[idx]
            segment_label = y_balanced_pool[idx]
            
            # Aplicar aumento de dados (ruído e escala)
            segment_augmented = segment + np.random.normal(0, noise_level * np.std(segment), segment.shape)
            scale_factor = random.uniform(scale_factor_range[0], scale_factor_range[1])
            segment_augmented = segment_augmented * scale_factor

            # Adicionar o segmento aumentado à lista
            augmented_data_list.append(segment_augmented)
            augmented_labels_list.append(segment_label)
            current_time_sec += window_seconds # Avança pelo tamanho da janela
            print(f"[DEBUG] Segmento adicionado. len(augmented_data): {len(augmented_data_list)}, current_time_sec: {current_time_sec}")

        # Concatenar os segmentos para formar o sinal completo do arquivo aumentado
        # A transposição deve ser feita após o ajuste de tamanho para evitar problemas
        final_augmented_data_temp = np.concatenate(augmented_data_list, axis=0)
        final_augmented_labels = np.array(augmented_labels_list) # Rótulos por janela
        print(f"[DEBUG] final_augmented_data_temp shape antes do truncamento/padding: {final_augmented_data_temp.shape}")

        # Ajustar o tamanho final para target_samples
        # O shape esperado é (n_channels, n_samples)
        n_channels = final_augmented_data_temp.shape[1] # Número de canais
        current_samples = final_augmented_data_temp.shape[0] * window_samples # Total de amostras concatenadas

        # Se a duração total dos segmentos concatenados for maior que a duração alvo
        if current_samples > target_samples:
            # Calcular quantos segmentos completos cabem na duração alvo
            num_segments_to_keep = target_samples // window_samples
            final_augmented_data_temp = final_augmented_data_temp[:num_segments_to_keep]
            final_augmented_labels = final_augmented_labels[:num_segments_to_keep]
            current_samples = num_segments_to_keep * window_samples

        # Agora, concatenar e transpor para (n_channels, n_samples)
        final_augmented_data = final_augmented_data_temp.reshape(-1, n_channels).T

        if final_augmented_data.shape[1] < target_samples:
            padding_needed = target_samples - final_augmented_data.shape[1]
            final_augmented_data = np.pad(final_augmented_data, ((0, 0), (0, padding_needed)), mode='constant')
        
        print(f"[DEBUG] final_augmented_data shape após ajuste: {final_augmented_data.shape}")
        print(f"[DEBUG] expected_samples: {target_samples}")

        # Mapeamento de ch_types para MNE
        mne_ch_types = []
        for ch_key in channel_mapping.keys():
            if "eeg" in ch_key.lower():
                mne_ch_types.append("eeg")
            elif "eog" in ch_key.lower():
                mne_ch_types.append("eog")
            elif "emg" in ch_key.lower():
                mne_ch_types.append("emg")
            elif "flow" in ch_key.lower() or "effort" in ch_key.lower() or "spo2" in ch_key.lower() or "snore" in ch_key.lower() or "ecg" in ch_key.lower() or "rr" in ch_key.lower() or "pulserate" in ch_key.lower():
                mne_ch_types.append("misc") 
            else:
                mne_ch_types.append("misc") # Default

        # Criar objeto MNE Raw a partir dos dados aumentados
        info = mne.create_info(ch_names=list(channel_mapping.values()), sfreq=common_freq, ch_types=mne_ch_types)
        augmented_raw = mne.io.RawArray(final_augmented_data, info)

        # Salvar o arquivo EDF aumentado
        output_edf_path = os.path.join(output_dir, f"augmented_file_{i+1}.edf")
        # Ajustar physical_range para um valor que caiba no campo de 8 caracteres
        # Uma faixa de -1000 a 1000 ou -5000 a 5000 geralmente é suficiente para sinais biológicos
        augmented_raw.export(output_edf_path, physical_range=(-5000, 5000), overwrite=True, verbose=False)

        # Criar arquivo RML para os dados aumentados
        output_rml_path = os.path.join(output_dir, f"augmented_file_{i+1}.rml")
        root = ET.Element("PatientStudy", xmlns="http://www.respironics.com/PatientStudy.xsd" )
        scoring_data = ET.SubElement(root, "ScoringData")

        # Lógica para escrever anotações no RML com base no ACTIVE_ANALYSIS
        if config.ACTIVE_ANALYSIS == "respiratory_events":
            events_element = ET.SubElement(scoring_data, "Events")
            for j, label_id in enumerate(final_augmented_labels):
                event_type = inv_class_mapping.get(label_id, "Unknown")
                if event_type != "No Event": # Não adiciona \'No Event\' como anotação explícita
                    start_sec = j * window_seconds
                    duration_sec = window_seconds
                    ET.SubElement(events_element, "Event", Type=event_type, Start=str(start_sec), Duration=str(duration_sec))
        
        elif config.ACTIVE_ANALYSIS == "sleep_staging":
            user_staging = ET.SubElement(ET.SubElement(scoring_data, "StagingData"), "UserStaging")
            neuro_adult_aasm = ET.SubElement(user_staging, "NeuroAdultAASMStaging")
            for j, label_id in enumerate(final_augmented_labels):
                stage_type = inv_class_mapping.get(label_id, "Unknown")
                start_sec = j * window_seconds
                duration_sec = window_seconds # Estágios do sono são geralmente épocas de 30s
                ET.SubElement(neuro_adult_aasm, "Stage", Type=stage_type, Start=str(start_sec), Duration=str(duration_sec))
        
        # Para os novos eventos, não criamos anotações RML diretamente aqui,
        # pois os rótulos são gerados dinamicamente pelos detectores.
        # O foco do aumento de dados é gerar os sinais brutos com as características
        # dos eventos, e os rótulos serão gerados no main.py usando o EventDispatcher.

        tree = ET.ElementTree(root)
        tree.write(output_rml_path, encoding="utf-8", xml_declaration=True)
        print(f"Arquivo aumentado {i+1} salvo: {output_edf_path}, {output_rml_path}")


def extract_segments(
    raw_data,
    sfreq,
    rml_path,
    window_seconds,
    overlap_percent,
    channel_mapping,
    class_mapping,
    no_event_label,
    min_event_ratio,
    raw_channels_data=None, # Adicionado para passar os dados dos canais
    event_dispatcher=None, # Adicionado para despachar eventos
    sleep_stage_labels=None # Adicionado para arousals
):
    """
    Extrai janelas de dados e seus rótulos correspondentes de um sinal bruto e um arquivo RML.

    Args:
        raw_data (np.ndarray): Dados brutos do EDF (canais x amostras).
        sfreq (float): Frequência de amostragem dos dados.
        rml_path (str): Caminho para o arquivo RML com as anotações.
        window_seconds (int): Duração da janela em segundos.
        overlap_percent (float): Porcentagem de sobreposição entre janelas.
        channel_mapping (dict): Mapeamento de nomes de canais para tipos de canais.
        class_mapping (dict): Mapeamento de nomes de eventos/estágios para rótulos numéricos.
        no_event_label (int): Rótulo numérico para segmentos sem evento/estágio.
        min_event_ratio (float): Proporção mínima de amostras de evento em uma janela para ser considerada uma janela de evento.
        raw_channels_data (dict, optional): Dicionário com os dados dos canais brutos.
        event_dispatcher (EventDispatcher, optional): Instância do EventDispatcher.
        sleep_stage_labels (np.ndarray, optional): Rótulos dos estágios do sono, se aplicável.

    Returns:
        tuple: (X_segments, y_labels) onde X_segments é um array de janelas de dados
               e y_labels é um array de rótulos dominantes para cada janela.
    """
    print(f"Extraindo segmentos de {rml_path}...")
    total_samples = raw_data.shape[1]
    
    # 1. Gerar vetor de rótulos contínuo
    if config.ACTIVE_ANALYSIS in ["respiratory_events", "sleep_staging"]:
        labels_full = create_labels_from_annotations(
            rml_path, total_samples, sfreq, class_mapping, no_event_label
        )
    else:
        # Para os novos eventos, usar o EventDispatcher para gerar os rótulos
        if event_dispatcher is None or raw_channels_data is None:
            raise ValueError("EventDispatcher e raw_channels_data são necessários para detecção de novos eventos.")
        
        # Preparar data_channels para o dispatcher
        data_channels_for_dispatcher = {}
        for key in channel_mapping.keys(): # Iterar sobre as chaves internas
            if key in raw_channels_data:
                data_channels_for_dispatcher[key] = raw_channels_data[key]
            else:
                print(f"Aviso: Canal interno {key} não encontrado no raw_channels_data para {config.ACTIVE_ANALYSIS}.")
                # Se um canal essencial estiver faltando, talvez seja melhor pular o arquivo
                return np.array([]), np.array([]) # Retorna arrays vazios se canais essenciais faltarem

        detection_results = event_dispatcher.detect_events(
            config.ACTIVE_ANALYSIS, data_channels_for_dispatcher, sleep_stage_labels
        )
        labels_full = event_dispatcher.create_labels(
            config.ACTIVE_ANALYSIS, total_samples, detection_results
        )

    if labels_full.size == 0:
        print("Erro: Não foi possível gerar rótulos a partir do RML ou detecção de eventos.")
        return np.array([]), np.array([])

    # 2. Normalizar os dados brutos
    normalized_data = normalize_data_by_channel(raw_data)

    # 3. Segmentar dados e rótulos
    window_samples = int(window_seconds * sfreq)
    X_segments, y_labels_per_window = segment_data_and_labels(
        normalized_data, labels_full, window_samples, overlap_percent, min_event_ratio
    )

    if X_segments is None or X_segments.size == 0:
        print("Aviso: Nenhuma janela de dados ou rótulos foi gerada.")
        return np.array([]), np.array([])

    return X_segments, y_labels_per_window

def balance_segments_uniformly(X_segments, y_labels, class_mapping, no_event_label, no_event_ratio=1.0):
    """
    Balanceia os segmentos de dados para que cada classe (incluindo \'no event\')
    tenha uma representação mais uniforme.
    """
    # Coletar índices por classe
    class_indices = defaultdict(list)
    for i, label in enumerate(y_labels):
        class_indices[label].append(i)

    # Calcular o número de amostras para as classes de evento (excluindo \'no event\')
    event_class_counts = [
        len(indices) for label, indices in class_indices.items()
        if label != no_event_label
    ]
    
    if not event_class_counts:
        print("Aviso: Nenhuma classe de evento encontrada para balanceamento.")
        return X_segments, y_labels

    target_event_samples = int(np.mean(event_class_counts))
    if target_event_samples == 0:
        target_event_samples = 1

    # Adicionar segmentos de classes de evento (oversampling/undersampling)
    X_balanced = []
    y_balanced = []
    for label, indices in class_indices.items():
        if label != no_event_label:
            if len(indices) < target_event_samples:
                selected_indices = np.random.choice(indices, target_event_samples, replace=True)
            else:
                selected_indices = np.random.choice(indices, target_event_samples, replace=False)
            X_balanced.extend(X_segments[selected_indices])
            y_balanced.extend(y_labels[selected_indices])

    # Adicionar segmentos \'no event\' com base na proporção definida
    no_event_indices = class_indices.get(no_event_label, [])
    if no_event_indices:
        num_event_samples_after_balancing = len(X_balanced)  # Total de amostras de evento após balanceamento
        target_no_event_samples = int(num_event_samples_after_balancing * no_event_ratio)
        
        if len(no_event_indices) < target_no_event_samples:
            selected_no_event_indices = np.random.choice(no_event_indices, target_no_event_samples, replace=True)
        else:
            selected_no_event_indices = np.random.choice(no_event_indices, target_no_event_samples, replace=False)
        
        X_balanced.extend(X_segments[selected_no_event_indices])
        y_balanced.extend(y_labels[selected_no_event_indices])

    X_balanced = np.array(X_balanced)
    y_balanced = np.array(y_balanced)

    # Embaralhar os dados balanceados
    permutation = np.random.permutation(len(X_balanced))
    X_balanced = X_balanced[permutation]
    y_balanced = y_balanced[permutation]

    print(f"Balanceamento concluído. Total de segmentos balanceados: {len(X_balanced)}")
    return X_balanced, y_balanced

# --- Bloco de Teste Opcional ---
if __name__ == "__main__":
    print("--- Testando data_builder.py ---")

    # Criar arquivos dummy para teste
    # Certifique-se de que config.py está configurado para o ACTIVE_ANALYSIS correto
    # e que os caminhos em config.ORIGINAL_FILES apontam para arquivos existentes ou dummy.

    # Exemplo de uso da função generate_augmented_data_files
    # Certifique-se de que os arquivos em config.ORIGINAL_FILES existem para este teste
    # e que o diretório config.AUGMENTED_DATA_DIR está acessível.
    
    # Para este teste, vamos usar os arquivos dummy criados anteriormente
    # e configurar o config.py para apontar para eles.

    # Certifique-se de que os arquivos EDF e RML de exemplo foram criados e estão no diretório \'upload\'
    # e que o config.py está apontando para eles.

    # Teste de geração de dados aumentados para eventos respiratórios
    print("\n--- Testando Geração de Dados Aumentados (Eventos Respiratórios) ---")
    config.ACTIVE_ANALYSIS = "respiratory_events"
    
    # Crie um arquivo EDF e RML dummy para o teste
    dummy_edf_path = "./dummy_data.edf"
    dummy_rml_path = "./dummy_data.rml"

    # Crie um objeto MNE Raw dummy
    sfreq_dummy = 250  # Hz
    ch_names_dummy = ["Flow Patient-0", "Effort THO", "Effort ABD", "SpO2"]
    ch_types_dummy = ["misc"] * len(ch_names_dummy)
    info_dummy = mne.create_info(ch_names=ch_names_dummy, sfreq=sfreq_dummy, ch_types=ch_types_dummy)
    data_dummy = np.random.randn(len(ch_names_dummy), sfreq_dummy * 300) * 1e-5  # 5 minutos de dados
    raw_dummy = mne.io.RawArray(data_dummy, info_dummy)
    raw_dummy.export(dummy_edf_path, overwrite=True, verbose=False)

    # Crie um arquivo RML dummy com algumas anotações
    root = ET.Element("PatientStudy", xmlns="http://www.respironics.com/PatientStudy.xsd" )
    scoring_data = ET.SubElement(root, "ScoringData")
    events_element = ET.SubElement(scoring_data, "Events")
    ET.SubElement(events_element, "Event", Type="ObstructiveApnea", Start="10.0", Duration="20.0")
    ET.SubElement(events_element, "Event", Type="ObstructiveHypopnea", Start="60.0", Duration="15.0")
    tree = ET.ElementTree(root)
    tree.write(dummy_rml_path, encoding="utf-8", xml_declaration=True)

    # Configure config.ORIGINAL_FILES para o dummy
    original_files_dummy = [(dummy_edf_path, dummy_rml_path)]
    output_dir_dummy = "./augmented_test_data"
    os.makedirs(output_dir_dummy, exist_ok=True)

    generate_augmented_data_files(
        original_files_dummy,
        output_dir_dummy,
        config.RESPIRATORY_CHANNELS,
        config.COMMON_FREQ_RESPIRATORY,
        config.LOW_FREQ_FILTER_RESPIRATORY,
        config.HIGH_FREQ_FILTER_RESPIRATORY,
        config.WINDOW_SECONDS_RESPIRATORY,
        config.OVERLAP_PERCENT,
        config.RESPIRATORY_EVENT_MAPPING,
        config.NO_EVENT_LABEL_RESPIRATORY,
        config.MIN_EVENT_RATIO,
        config.NOISE_LEVEL,
        config.SCALE_FACTOR_RANGE,
        config.AUGMENTATION_FACTORS_PER_CLASS,
        num_augmented_files=1, # Gerar apenas 1 arquivo aumentado para teste
        target_augmented_duration_sec=60, # 1 minuto para teste
        no_event_ratio=config.NO_EVENT_RATIO
    )
    print("\n--- Teste de Geração de Dados Aumentados concluído ---")

    # Limpar arquivos dummy
    os.remove(dummy_edf_path)
    os.remove(dummy_rml_path)
    # os.remove(os.path.join(output_dir_dummy, "augmented_file_1.edf"))
    # os.remove(os.path.join(output_dir_dummy, "augmented_file_1.rml"))
    # os.rmdir(output_dir_dummy) # Remova o diretório se estiver vazio

    print("--- Testando data_builder.py concluído ---")

