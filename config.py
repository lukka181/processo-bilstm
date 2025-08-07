import os

# --- General Settings ---
# Configuração global de SIMULATE_DATA pode ser sobrescrita por evento
SIMULATE_DATA = False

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

# Original files
# Coloque seus arquivos EDF/RML em DATA_DIR/original/<qualquer_estrutura>/
# Cada tupla é ( caminho_absoluto_edf, caminho_absoluto_rml )
ORIGINAL_FILES = []

def discover_original_files(search_root: str = os.path.join(DATA_DIR, "original")):
    """Procura recursivamente por pares (EDF, RML) com o mesmo nome-base.
    Retorna lista de tuplas (edf_path_abs, rml_path_abs).
    """
    pairs = []
    if not os.path.exists(search_root):
        return pairs
    # Mapear basename (sem extensão) -> caminhos
    from collections import defaultdict
    edf_map = defaultdict(list)
    rml_map = defaultdict(list)
    for root, _, files in os.walk(search_root):
        for f in files:
            lower = f.lower()
            if lower.endswith('.edf'):
                key = os.path.splitext(lower)[0]
                edf_map[key].append(os.path.join(root, f))
            elif lower.endswith('.rml'):
                key = os.path.splitext(lower)[0]
                rml_map[key].append(os.path.join(root, f))
    # Unir por chave
    for key in sorted(set(list(edf_map.keys()) + list(rml_map.keys()))):
        if key in edf_map and key in rml_map:
            # Escolher o primeiro de cada (ou poderíamos validar tamanhos)
            pairs.append((os.path.abspath(edf_map[key][0]), os.path.abspath(rml_map[key][0])))
    return pairs

def get_original_files():
    """Retorna a lista de arquivos originais: usa ORIGINAL_FILES se preenchido; senão, tenta descobrir em DATA_DIR/original."""
    if ORIGINAL_FILES:
        return ORIGINAL_FILES
    return discover_original_files()

# Augmented data settings
NUM_AUGMENTED_FILES = 2  # reduzido para testes rápidos
TARGET_AUGMENTED_DURATION_SEC = 1200  # Duração alvo de cada arquivo aumentado em segundos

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
HIGH_FREQ_FILTER_AROUSAL_EMG = 50.0 # Hz

LOW_FREQ_FILTER_PLM_EMG = 10.0 # Hz
HIGH_FREQ_FILTER_PLM_EMG = 60.0 # Hz

LOW_FREQ_FILTER_BRUXISM_EMG = 10.0 # Hz
HIGH_FREQ_FILTER_BRUXISM_EMG = 60.0 # Hz
LOW_FREQ_FILTER_BRUXISM_AUDIO = 50.0 # Hz
HIGH_FREQ_FILTER_BRUXISM_AUDIO = 2000.0 # Hz

LOW_FREQ_FILTER_CARDIAC_ECG = 0.5 # Hz
HIGH_FREQ_FILTER_CARDIAC_ECG = 40.0 # Hz

LOW_FREQ_FILTER_SNORE_AUDIO = 50.0 # Hz
HIGH_FREQ_FILTER_SNORE_AUDIO = 450.0 # Hz

LOW_FREQ_FILTER_DESATURATION_SPO2 = 0.01 # Hz (reduzido para ser menor que Nyquist)
HIGH_FREQ_FILTER_DESATURATION_SPO2 = 0.4 # Hz (reduzido para ser menor que Nyquist de 5Hz)

# Janelamento
WINDOW_SECONDS_RESPIRATORY = 30  # segundos
WINDOW_SECONDS_SLEEP = 30        # segundos (época padrão para estagiação do sono)
WINDOW_SECONDS_AROUSAL = 30      # segundos (2-10 segundos, AASM)
WINDOW_SECONDS_PLM = 30         # segundos (0.5-10 segundos, AASM)
WINDOW_SECONDS_BRUXISM = 30      # segundos (0.25-2 segundos fásico, >2 segundos tônico)
WINDOW_SECONDS_CARDIAC = 30     # segundos (para capturar bradicardia/taquicardia)
WINDOW_SECONDS_SNORE = 30       # segundos (0.3-2 segundos)
WINDOW_SECONDS_DESATURATION = 30 # segundos (min 10 segundos)

OVERLAP_PERCENT = 0.4            # Porcentagem de sobreposição entre janelas (0.0 a 1.0)

# --- Channel Mappings para TREINAMENTO (usar nomes do EDF) ---
# Canais para detecção de eventos respiratórios
RESPIRATORY_CHANNELS_EDF = {
    "flow": "Flow Patient-0",  # Canal 18 do EDF
    "effort_tho": "Effort THO",  # Canal 21 do EDF
    "effort_abd": "Effort ABD",  # Canal 22 do EDF
    "spo2": "SpO2"  # Canal 25 do EDF
}

# Canais para estagiação do sono
SLEEP_STAGING_CHANNELS_EDF = {
    "eeg_f3": "EEG F3-A2",  # Canal 03 do EDF
    "eeg_c4": "EEG C4-A1",  # Canal 07 do EDF
    "eog_loc": "EOG LOC-A2",  # Canal 10 do EDF
    "eog_roc": "EOG ROC-A2",  # Canal 11 do EDF
    "emg_chin": "EMG Chin"  # Canal 12 do EDF
}

# Novos canais para eventos adicionais
AROUSAL_CHANNELS_EDF = {
    "eeg_c3": "EEG C3-A2",  # Canal 06 do EDF
    "eeg_c4": "EEG C4-A1",  # Canal 07 do EDF
    "emg_chin": "EMG Chin",  # Canal 12 do EDF
    "eog_loc": "EOG LOC-A2",  # Canal 10 do EDF
    "eog_roc": "EOG ROC-A2"  # Canal 11 do EDF
}

PLM_CHANNELS_EDF = {
    "emg_leg1": "Leg 1",  # Canal 29 do EDF
    "emg_leg2": "Leg 2",  # Canal 28 do EDF
    "eeg_c3": "EEG C3-A2",  # Canal 06 do EDF (Para correlacionar com arousals)
}

BRUXISM_CHANNELS_EDF = {
    "emg_chin": "EMG Chin"  # Canal 12 do EDF
}

CARDIAC_CHANNELS_EDF = {
    "ecg": "ECG I",  # Canal 15 do EDF (ou ECG II - Canal 17)
    "rr": "RR"  # Canal 16 do EDF
}

SNORE_CHANNELS_EDF = {
    "snore_mic": "Snore-0",  # Canal 23 do EDF
    "flow": "Flow Patient-0"  # Canal 18 do EDF
}

DESATURATION_CHANNELS_EDF = {
    "spo2": "SpO2",  # Canal 25 do EDF
    "pulserate": "PulseRate"  # Canal 27 do EDF
}

# --- Mapeamento EDF → RML para conversão quando necessário ---
EDF_TO_RML_CHANNEL_MAPPING = {
    # EEG channels
    "EEG F7-A2": "F7M2",
    "EEG F8-A1": "F8M1",
    "EEG F3-A2": "F3M2",
    "EEG F4-A1": "F4M1",
    "EEG A1-A2": "M1M2",
    "EEG C3-A2": "C3M2",
    "EEG C4-A1": "C4M1",
    "EEG O1-A2": "O1M2",
    "EEG O2-A1": "O2M1",
    
    # EOG channels
    "EOG LOC-A2": "LEOGM2",
    "EOG ROC-A2": "REOGM2",
    
    # EMG channels
    "EMG Chin": "Queixo",
    "EMG Aux1": "Mass E",
    "EMG Aux2": "Mass D",
    
    # ECG channels
    "ECG I": "ECG1",
    "RR": "rr",
    "ECG II": "ECG2",
    
    # Respiratory channels
    "Flow Patient-0": "Cânula",
    "Flow Patient-1": "Termisto",  # Assumindo mapeamento
    "Flow Patient-2": "FluPac",    # Assumindo mapeamento
    "Effort THO": "Torax",
    "Effort ABD": "Abdome",
    
    # Other channels - CORRIGIDO: SpO2 mapeia para SpO2 (mesmo nome)
    "Snore-0": "RoncoMic",
    "Snore-1": "RoncoCan",
    "SpO2": "SpO2",  # SpO2 tem o mesmo nome no EDF e RML
    "Pleth": "Plet",
    "PulseRate": "FrPulso",
    "Leg 2": "Perna E",
    "Leg 1": "Perna D",
    "Body": "Posição",
    
    # xPAP channels
    "xPAP CPAP": "CPAP",
    "xPAP IPAP": "IPAP",
    "xPAP EPAP": "EPAP",
    "Leak Total": "Fuga",
    
    # Additional channels
    "CO2 EndTidal": "EtCO2",
    "TidVol Exhaled": "Vcorrent",
    "PressCheck": "P-Check",
    "ECG IIHF": "ECG-AF",
    "Technical": "imp"
}

# --- Class Mappings (manter nomes compatíveis com RML) ---
# Eventos Respiratórios
RESPIRATORY_EVENT_MAPPING = {
    "ObstructiveApnea": 0,      # Family="Respiratory" Type="ObstructiveApnea"
    "CentralApnea": 1,          # Family="Respiratory" Type="CentralApnea"
    "MixedApnea": 2,            # Family="Respiratory" Type="MixedApnea"
    "ObstructiveHypopnea": 3,   # Family="Respiratory" Type="ObstructiveHypopnea"
    "RelativeDesaturation": 4,  # Family="SpO2" Type="RelativeDesaturation"
    "NoEvent": 5
}
NO_EVENT_LABEL_RESPIRATORY = RESPIRATORY_EVENT_MAPPING["NoEvent"]
NUM_CLASSES_RESPIRATORY = len(RESPIRATORY_EVENT_MAPPING)

# Estágios do Sono
SLEEP_STAGE_MAPPING = {
    "Wake": 0,      # Type="Wake"
    "NonREM1": 1,   # Type="NonREM1"
    "NonREM2": 2,   # Type="NonREM2"
    "NonREM3": 3,   # Type="NonREM3"
    "REM": 4        # Type="REM"
}
NUM_CLASSES_SLEEP = len(SLEEP_STAGE_MAPPING)
NO_EVENT_LABEL_SLEEP = SLEEP_STAGE_MAPPING["Wake"]

# Novos mapeamentos de classes para eventos adicionais
AROUSAL_EVENT_MAPPING = {
    "Arousal": 0,       # Family="Neuro" Type="Arousal"
    "NoArousal": 1
}
NO_EVENT_LABEL_AROUSAL = AROUSAL_EVENT_MAPPING["NoArousal"]
NUM_CLASSES_AROUSAL = len(AROUSAL_EVENT_MAPPING)

PLM_EVENT_MAPPING = {
    "LegMovement": 0,   # Family="Limb" Type="LegMovement"
    "PLMS": 1,          # Periodic Limb Movement Syndrome
    "NoPLM": 2
}
NO_EVENT_LABEL_PLM = PLM_EVENT_MAPPING["NoPLM"]
NUM_CLASSES_PLM = len(PLM_EVENT_MAPPING)

BRUXISM_EVENT_MAPPING = {
    "Bruxism": 0,       # Family="EMG" Type="Bruxism" (exemplo)
    "NoBruxism": 1
}
NO_EVENT_LABEL_BRUXISM = BRUXISM_EVENT_MAPPING["NoBruxism"]
NUM_CLASSES_BRUXISM = len(BRUXISM_EVENT_MAPPING)

CARDIAC_EVENT_MAPPING = {
    "Bradycardia": 0,   # Family="Cardiac" Type="Bradycardia" (exemplo)
    "Tachycardia": 1,   # Family="Cardiac" Type="Tachycardia" (exemplo)
    "SinusPause": 2,    # Family="Cardiac" Type="SinusPause" (exemplo)
    "Arrhythmia": 3,    # Family="Cardiac" Type="Arrhythmia" (exemplo)
    "NoCardiacEvent": 4
}
NO_EVENT_LABEL_CARDIAC = CARDIAC_EVENT_MAPPING["NoCardiacEvent"]
NUM_CLASSES_CARDIAC = len(CARDIAC_EVENT_MAPPING)

SNORE_EVENT_MAPPING = {
    "Snore": 0,         # Family="Nasal" Type="Snore"
    "NoSnore": 1
}
NO_EVENT_LABEL_SNORE = SNORE_EVENT_MAPPING["NoSnore"]
NUM_CLASSES_SNORE = len(SNORE_EVENT_MAPPING)

DESATURATION_EVENT_MAPPING = {
    "RelativeDesaturation": 0,  # Family="SpO2" Type="RelativeDesaturation"
    "NoDesaturation": 1
}
NO_EVENT_LABEL_DESATURATION = DESATURATION_EVENT_MAPPING["NoDesaturation"]
NUM_CLASSES_DESATURATION = len(DESATURATION_EVENT_MAPPING)

# --- Model Settings (padrão) ---
CNN_CHANNELS = 64
CNN_KERNEL_SIZE = 8
LSTM_HIDDEN_SIZE = 256
LSTM_LAYERS = 5
DROPOUT_RATE = 0.3

# --- Training Settings (padrão) ---
BATCH_SIZE = 8
LEARNING_RATE = 0.001
NUM_EPOCHS = 3
WEIGHT_DECAY = 1e-5
TRAIN_VAL_SPLIT_RATIO = 0.1

# --- Data Augmentation Parameters ---
NOISE_LEVEL = 0.05
SCALE_FACTOR_RANGE = (0.8, 1.2)

# Fatores de aumento por classe
AUGMENTATION_FACTORS_PER_CLASS = {
    "ObstructiveApnea": 300,
    "CentralApnea": 200,
    "MixedApnea": 100, # Se houver dados, aumentar
    "ObstructiveHypopnea": 300,
    "RelativeDesaturation": 200,
    "Wake": 100,
    "NonREM1": 300,
    "NonREM2": 300,
    "NonREM3": 300,
    "REM": 300,
    "Arousal": 5,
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

MIN_EVENT_RATIO = 0.1
NO_EVENT_RATIO = 0.5  # Ajustado para 20% dos eventos

# --- Configurações específicas por evento ---
EVENT_SPECIFIC_CONFIGS = {
        "respiratory_events": {
        "channel_map": RESPIRATORY_CHANNELS_EDF,
        "class_map": RESPIRATORY_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_RESPIRATORY,
        "num_classes": NUM_CLASSES_RESPIRATORY,
        "simulate_data": True,
        "num_epochs": 3,
        "learning_rate": 0.001,
        "batch_size": 32,
        "cnn_channels": 64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    },
    "sleep_staging": {
        "channel_map": SLEEP_STAGING_CHANNELS_EDF,
        "class_map": SLEEP_STAGE_MAPPING,
        "no_event_label": NO_EVENT_LABEL_SLEEP,
        "num_classes": NUM_CLASSES_SLEEP,
        "simulate_data": False,
        "num_epochs": 50,
        "learning_rate": 0.001,
        "batch_size": 32,
        "cnn_channels":64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    },
    "arousal": {
        "channel_map": AROUSAL_CHANNELS_EDF,
        "class_map": AROUSAL_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_AROUSAL,
        "num_classes": NUM_CLASSES_AROUSAL,
        "simulate_data": False,  # Arousal pode precisar de dados sintéticos
        "num_epochs": 50,
        "learning_rate": 0.001,
        "batch_size": 32,
        "cnn_channels": 64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    },
    "plm": {
        "channel_map": PLM_CHANNELS_EDF,
        "class_map": PLM_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_PLM,
        "num_classes": NUM_CLASSES_PLM,
        "simulate_data": False,  # PLM pode precisar de dados sintéticos
        "num_epochs": 50,
        "learning_rate": 0.001,
        "batch_size": 32,
        "cnn_channels": 64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    },
    "bruxism": {
        "channel_map": BRUXISM_CHANNELS_EDF,
        "class_map": BRUXISM_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_BRUXISM,
        "num_classes": NUM_CLASSES_BRUXISM,
        "simulate_data": True,  # Bruxism pode precisar de dados sintéticos
        "num_epochs": 50,
        "learning_rate": 0.001,
        "batch_size": 32,
        "cnn_channels": 64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    },
    "cardiac": {
        "channel_map": CARDIAC_CHANNELS_EDF,
        "class_map": CARDIAC_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_CARDIAC,
        "num_classes": NUM_CLASSES_CARDIAC,
        "simulate_data": True,
        "num_epochs": 3,
        "learning_rate": 0.0008,
        "batch_size": 12,
        "cnn_channels": 128,
        "lstm_hidden_size": 256,
        "dropout_rate": 0.5
    },
    "snore": {
        "channel_map": SNORE_CHANNELS_EDF,
        "class_map": SNORE_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_SNORE,
        "num_classes": NUM_CLASSES_SNORE,
        "simulate_data": True,
        "num_epochs": 3,
        "learning_rate": 0.003,
        "batch_size": 32,
        "cnn_channels": 64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    },
    "desaturation": {
        "channel_map": DESATURATION_CHANNELS_EDF,
        "class_map": DESATURATION_EVENT_MAPPING,
        "no_event_label": NO_EVENT_LABEL_DESATURATION,
        "num_classes": NUM_CLASSES_DESATURATION,
        "simulate_data": False,
        "num_epochs": 50,
        "learning_rate": 0.001,
        "batch_size": 32,
        "cnn_channels": 64,
        "lstm_hidden_size": 128,
        "dropout_rate": 0.5
    }
}

# --- Funções auxiliares para caminhos de modelos e resultados ---
def get_model_path(event_type):
    """Retorna o caminho do modelo para um tipo específico de evento"""
    event_models_dir = os.path.join(MODELS_DIR, event_type)
    os.makedirs(event_models_dir, exist_ok=True)
    return os.path.join(event_models_dir, f"{event_type}_model.pth")

def get_results_path(event_type):
    """Retorna o caminho dos resultados para um tipo específico de evento"""
    event_results_dir = os.path.join(RESULTS_DIR, event_type)
    os.makedirs(event_results_dir, exist_ok=True)
    return os.path.join(event_results_dir, f"{event_type}_results.txt")

def get_augmented_data_path(event_type):
    """Retorna o caminho dos dados aumentados para um tipo específico de evento"""
    event_augmented_dir = os.path.join(AUGMENTED_DATA_DIR, event_type)
    os.makedirs(event_augmented_dir, exist_ok=True)
    return event_augmented_dir

def get_edf_channel_name(rml_channel_name):
    """Converte nome de canal RML para nome de canal EDF"""
    # Mapeamento reverso
    rml_to_edf = {v: k for k, v in EDF_TO_RML_CHANNEL_MAPPING.items()}
    return rml_to_edf.get(rml_channel_name, rml_channel_name)

def get_rml_channel_name(edf_channel_name):
    """Converte nome de canal EDF para nome de canal RML"""
    return EDF_TO_RML_CHANNEL_MAPPING.get(edf_channel_name, edf_channel_name)

def get_event_config(event_type):
    """Retorna a configuração específica para um tipo de evento, mesclando configurações padrão com específicas"""
    
    # Mapear canais baseado no tipo de evento (usar nomes EDF para treinamento)
    channel_maps = {
        "respiratory_events": RESPIRATORY_CHANNELS_EDF,
        "sleep_staging": SLEEP_STAGING_CHANNELS_EDF,
        "arousal": AROUSAL_CHANNELS_EDF,
        "plm": PLM_CHANNELS_EDF,
        "bruxism": BRUXISM_CHANNELS_EDF,
        "cardiac": CARDIAC_CHANNELS_EDF,
        "snore": SNORE_CHANNELS_EDF,
        "desaturation": DESATURATION_CHANNELS_EDF
    }
    
    # Mapear configurações de frequência e filtros
    freq_configs = {
        "respiratory_events": {
            "common_freq": COMMON_FREQ_RESPIRATORY,
            "l_freq": LOW_FREQ_FILTER_RESPIRATORY,
            "h_freq": HIGH_FREQ_FILTER_RESPIRATORY,
            "window_seconds": WINDOW_SECONDS_RESPIRATORY
        },
        "sleep_staging": {
            "common_freq": COMMON_FREQ_SLEEP,
            "l_freq": LOW_FREQ_FILTER_SLEEP,
            "h_freq": HIGH_FREQ_FILTER_SLEEP,
            "window_seconds": WINDOW_SECONDS_SLEEP
        },
        "arousal": {
            "common_freq": COMMON_FREQ_AROUSAL,
            "l_freq": LOW_FREQ_FILTER_AROUSAL_EEG,
            "h_freq": HIGH_FREQ_FILTER_AROUSAL_EEG,
            "window_seconds": WINDOW_SECONDS_AROUSAL
        },
        "plm": {
            "common_freq": COMMON_FREQ_PLM,
            "l_freq": LOW_FREQ_FILTER_PLM_EMG,
            "h_freq": HIGH_FREQ_FILTER_PLM_EMG,
            "window_seconds": WINDOW_SECONDS_PLM
        },
        "bruxism": {
            "common_freq": COMMON_FREQ_BRUXISM_EMG,
            "l_freq": LOW_FREQ_FILTER_BRUXISM_EMG,
            "h_freq": HIGH_FREQ_FILTER_BRUXISM_EMG,
            "window_seconds": WINDOW_SECONDS_BRUXISM
        },
        "cardiac": {
            "common_freq": COMMON_FREQ_CARDIAC,
            "l_freq": LOW_FREQ_FILTER_CARDIAC_ECG,
            "h_freq": HIGH_FREQ_FILTER_CARDIAC_ECG,
            "window_seconds": WINDOW_SECONDS_CARDIAC
        },
        "snore": {
            "common_freq": COMMON_FREQ_SNORE_FLOW,
            "l_freq": LOW_FREQ_FILTER_RESPIRATORY,
            "h_freq": HIGH_FREQ_FILTER_RESPIRATORY,
            "window_seconds": WINDOW_SECONDS_SNORE
        },
        "desaturation": {
            "common_freq": COMMON_FREQ_DESATURATION,
            "l_freq": LOW_FREQ_FILTER_DESATURATION_SPO2,
            "h_freq": HIGH_FREQ_FILTER_DESATURATION_SPO2,
            "window_seconds": WINDOW_SECONDS_DESATURATION
        }
    }
    
    # Mapear classes
    class_configs = {
        "respiratory_events": {
            "class_map": RESPIRATORY_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_RESPIRATORY,
            "num_classes": NUM_CLASSES_RESPIRATORY
        },
        "sleep_staging": {
            "class_map": SLEEP_STAGE_MAPPING,
            "no_event_label": NO_EVENT_LABEL_SLEEP,
            "num_classes": NUM_CLASSES_SLEEP
        },
        "arousal": {
            "class_map": AROUSAL_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_AROUSAL,
            "num_classes": NUM_CLASSES_AROUSAL
        },
        "plm": {
            "class_map": PLM_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_PLM,
            "num_classes": NUM_CLASSES_PLM
        },
        "bruxism": {
            "class_map": BRUXISM_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_BRUXISM,
            "num_classes": NUM_CLASSES_BRUXISM
        },
        "cardiac": {
            "class_map": CARDIAC_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_CARDIAC,
            "num_classes": NUM_CLASSES_CARDIAC
        },
        "snore": {
            "class_map": SNORE_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_SNORE,
            "num_classes": NUM_CLASSES_SNORE
        },
        "desaturation": {
            "class_map": DESATURATION_EVENT_MAPPING,
            "no_event_label": NO_EVENT_LABEL_DESATURATION,
            "num_classes": NUM_CLASSES_DESATURATION
        }
    }
    
    # Configuração base
    base_config = {
        "channel_map": channel_maps.get(event_type, {}),
        **freq_configs.get(event_type, {}),
        **class_configs.get(event_type, {}),
        # Configurações de treinamento padrão
        "simulate_data": SIMULATE_DATA,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "cnn_channels": CNN_CHANNELS,
        "lstm_hidden_size": LSTM_HIDDEN_SIZE,
        "dropout_rate": DROPOUT_RATE
    }
    
    # Mesclar com configurações específicas do evento
    if event_type in EVENT_SPECIFIC_CONFIGS:
        base_config.update(EVENT_SPECIFIC_CONFIGS[event_type])
    
    return base_config

# --- Lista de todos os tipos de eventos suportados ---
SUPPORTED_EVENT_TYPES = [
    "respiratory_events",
    "sleep_staging", 
    "arousal",
    "plm",
    "bruxism",
    "cardiac",
    "snore",
    "desaturation"
]

# --- Mapeamento de configurações por evento (mantido para compatibilidade) ---
EVENT_CONFIGS = {}
for event_type in SUPPORTED_EVENT_TYPES:
    EVENT_CONFIGS[event_type] = get_event_config(event_type)

# --- Função para controle de análise ativa ---
def get_active_analysis():
    """Retorna a lista de eventos ativos para análise. 
    Pode ser modificada para permitir seleção específica de eventos."""
    return SUPPORTED_EVENT_TYPES

def set_active_analysis(event_types):
    """Define quais tipos de eventos devem ser analisados.
    
    Args:
        event_types (list or str): Lista de tipos de eventos ou um único tipo de evento.
                                  Use 'all' para todos os eventos.
    """
    global ACTIVE_ANALYSIS
    if event_types == 'all':
        ACTIVE_ANALYSIS = SUPPORTED_EVENT_TYPES.copy()
    elif isinstance(event_types, str):
        if event_types in SUPPORTED_EVENT_TYPES:
            ACTIVE_ANALYSIS = [event_types]
        else:
            raise ValueError(f"Tipo de evento inválido: {event_types}")
    elif isinstance(event_types, list):
        invalid_types = [et for et in event_types if et not in SUPPORTED_EVENT_TYPES]
        if invalid_types:
            raise ValueError(f"Tipos de eventos inválidos: {invalid_types}")
        ACTIVE_ANALYSIS = event_types.copy()
    else:
        raise ValueError("event_types deve ser uma string, lista ou 'all'")

# Inicializar com todos os eventos ativos por padrão
ACTIVE_ANALYSIS = SUPPORTED_EVENT_TYPES.copy()


SUPPORTED_EVENT_TYPES = list(EVENT_SPECIFIC_CONFIGS.keys())

TEST_SIZE = 0.2



EARLY_STOP_PATIENCE = 5



LR_SCHEDULER_FACTOR = 0.1
LR_SCHEDULER_PATIENCE = 3
