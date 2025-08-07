# -*- coding: utf-8 -*-
"""Módulo para extração de características de sinais de EEG, EMG e EOG para estagiação do sono."""

import numpy as np
from scipy.signal import welch, butter, filtfilt
from scipy.integrate import simpson
import config

def _bandpower(data, sf, band, window_sec=None, relative=False):
    """
    Calcula a potência de uma banda de frequência usando o método Welch.
    Args:
        data (np.ndarray): Sinal de entrada (1D).
        sf (float): Frequência de amostragem do sinal.
        band (list): Lista de duas floats para a banda de frequência [low, high].
        window_sec (float, optional): Tamanho da janela em segundos para o Welch. Padrão é None (usa a duração do sinal).
        relative (bool, optional): Se True, retorna a potência relativa. Padrão é False.
    Returns:
        float: Potência da banda de frequência.
    """
    band = np.asarray(band)
    low, high = band

    # Define o tamanho da janela para Welch
    nperseg = int(window_sec * sf) if window_sec else int(data.shape[-1])

    freqs, psd = welch(data, sf, nperseg=nperseg, average='mean')

    # Encontra os índices da banda de frequência
    idx_band = np.logical_and(freqs >= low, freqs <= high)
    
    # Calcula a potência da banda usando integração (método Simpson)
    bp = simpson(psd[idx_band], freqs[idx_band])

    if relative:
        # Calcula a potência total para normalização
        idx_total = np.logical_and(freqs >= 0, freqs <= sf / 2)
        total_power = simpson(psd[idx_total], freqs[idx_total])
        bp /= total_power
    return bp

def _butter_bandpass_filter(data, lowcut, highcut, sf, order=5):
    """
    Aplica um filtro passa-banda Butterworth ao sinal.
    Args:
        data (np.ndarray): Sinal de entrada (1D).
        lowcut (float): Frequência de corte inferior.
        highcut (float): Frequência de corte superior.
        sf (float): Frequência de amostragem.
        order (int, optional): Ordem do filtro. Padrão é 5.
    Returns:
        np.ndarray: Sinal filtrado.
    """
    nyq = 0.5 * sf
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def extract_eeg_features(eeg_signal, sfreq, window_sec):
    """
    Extrai características de EEG (potência de banda).
    Args:
        eeg_signal (np.ndarray): Sinal de EEG (1D).
        sfreq (float): Frequência de amostragem.
        window_sec (float): Tamanho da janela em segundos.
    Returns:
        np.ndarray: Vetor de características de EEG.
    """
    features = []
    # Bandas de frequência típicas para EEG
    bands = {
        'delta': [0.5, 4],
        'theta': [4, 8],
        'alpha': [8, 13],
        'beta': [13, 30],
        'gamma': [30, 100] # Opcional, dependendo da aplicação
    }

    for band_name, band_limits in bands.items():
        power = _bandpower(eeg_signal, sfreq, band_limits, window_sec=window_sec, relative=True)
        features.append(power)
    
    # Adicionar placeholders para fusos do sono e complexos K se necessário
    # Estes seriam detectados por algoritmos mais complexos, não apenas potência de banda
    features.append(0.0) # Placeholder para Spindle Density
    features.append(0.0) # Placeholder para K-Complex Count

    return np.array(features)

def extract_emg_features(emg_signal, sfreq, window_sec):
    """
    Extrai características de EMG (RMS, variância, etc.).
    Args:
        emg_signal (np.ndarray): Sinal de EMG (1D).
        sfreq (float): Frequência de amostragem.
        window_sec (float): Tamanho da janela em segundos.
    Returns:
        np.ndarray: Vetor de características de EMG.
    """
    features = []
    features.append(np.sqrt(np.mean(emg_signal**2))) # RMS
    features.append(np.var(emg_signal)) # Variância
    features.append(np.mean(np.abs(np.diff(emg_signal)))) # Mean Absolute Difference
    return np.array(features)

def extract_eog_features(eog_signal, sfreq, window_sec):
    """
    Extrai características de EOG (variância, movimentos oculares).
    Args:
        eog_signal (np.ndarray): Sinal de EOG (1D).
        sfreq (float): Frequência de amostragem.
        window_sec (float): Tamanho da janela em segundos.
    Returns:
        np.ndarray: Vetor de características de EOG.
    """
    features = []
    features.append(np.var(eog_signal)) # Variância
    
    # Contagem de cruzamentos por zero (indicador de atividade)
    zero_crossings = np.where(np.diff(np.sign(eog_signal)))[0]
    features.append(len(zero_crossings))

    # Amplitude pico a pico
    features.append(np.max(eog_signal) - np.min(eog_signal))

    return np.array(features)

def extract_features(data_windows, sfreq, channel_mapping, window_sec):
    """
    Extrai todas as características relevantes para estagiação do sono ou eventos respiratórios de janelas de dados.
    Args:
        data_windows (np.ndarray): Janelas de dados brutos (n_windows, n_channels, n_samples).
        sfreq (float): Frequência de amostragem.
        window_sec (float): Tamanho da janela em segundos.
        channel_mapping (dict): Mapeamento de nomes de canais para índices.
    Returns:
        np.ndarray: Vetor concatenado de todas as características para cada janela.
    """
    all_features_list = []

    # Inverter o channel_mapping para obter o índice do canal pelo nome do canal EDF
    # Isso é necessário porque data_windows já está na ordem dos canais do EDF
    # e não na ordem do dicionário channel_mapping.
    # A ordem dos canais em data_windows é a mesma que `channel_names_combined` em main.py
    # que é a ordem em que o MNE os retorna após `raw.pick` e `raw.reorder_channels`.
    # Portanto, precisamos de um mapeamento do nome do canal para o índice dentro de `data_windows`.
    
    # Para simplificar, vamos assumir que `channel_mapping` já está na ordem correta
    # ou que `data_windows` tem os canais na ordem esperada.
    # Uma abordagem mais robusta seria passar `channel_names_combined` de `main.py` para cá
    # e construir um mapeamento de nome para índice.

    # Por enquanto, vamos usar o `channel_mapping` diretamente, mas com cuidado.
    # O `channel_mapping` em `config.py` mapeia um nome interno (e.g., "eeg_f3") para o nome do canal EDF (e.g., "EEG F3-A2").
    # Precisamos do índice do canal dentro de `data_windows`.
    # A maneira mais segura é ter uma lista de nomes de canais na ordem em que eles aparecem em `data_windows`.
    # No `main.py`, `channel_names_combined` é essa lista.
    # Vamos ajustar a assinatura da função para receber `channel_names_in_data_windows`.

    # Temporariamente, vamos usar o `channel_mapping` como um dicionário de nomes internos para nomes EDF,
    # e então encontrar o índice desses nomes EDF dentro de `data_windows`.

    # Ajuste: A função `extract_features` em `main.py` já passa `channel_mapping`.
    # Precisamos que `channel_mapping` seja um dicionário que mapeia o nome do canal EDF para seu índice na matriz `data_window`.
    # Isso significa que `main.py` precisaria construir esse mapeamento antes de chamar `extract_features`.
    # Ou, podemos fazer isso aqui, se tivermos a lista de nomes de canais na ordem correta.

    # Vamos assumir que `channel_mapping` aqui é o dicionário de `config.py`
    # e que `data_windows` tem os canais na ordem de `config.RESPIRATORY_CHANNELS` ou `config.SLEEP_STAGING_CHANNELS`.
    # Isso é garantido pelo `raw.reorder_channels(channels_to_pick)` em `data_loader.py`.
    # Então, podemos usar `list(channel_mapping.values()).index(edf_channel_name)` para obter o índice.

    # Para cada janela de dados:
    for i in range(data_windows.shape[0]):
        data_window = data_windows[i, :, :]
        current_window_features = []

        if config.ACTIVE_ANALYSIS == "sleep_staging":
            # Extrair características de EEG
            eeg_channels_keys = [k for k in config.SLEEP_STAGING_CHANNELS.keys() if 'eeg' in k.lower()]
            if eeg_channels_keys:
                # Pega o nome do canal EDF correspondente ao primeiro EEG key
                eeg_edf_name = config.SLEEP_STAGING_CHANNELS[eeg_channels_keys[0]]
                # Encontra o índice desse canal na data_window
                eeg_idx = list(channel_mapping.values()).index(eeg_edf_name)
                eeg_signal = data_window[eeg_idx, :]
                current_window_features.extend(extract_eeg_features(eeg_signal, sfreq, window_sec))
            else:
                current_window_features.extend(np.zeros(7)) # 5 bandas + 2 placeholders

            # Extrair características de EMG
            emg_channels_keys = [k for k in config.SLEEP_STAGING_CHANNELS.keys() if 'emg' in k.lower()]
            if emg_channels_keys:
                emg_edf_name = config.SLEEP_STAGING_CHANNELS[emg_channels_keys[0]]
                emg_idx = list(channel_mapping.values()).index(emg_edf_name)
                emg_signal = data_window[emg_idx, :]
                current_window_features.extend(extract_emg_features(emg_signal, sfreq, window_sec))
            else:
                current_window_features.extend(np.zeros(3))

            # Extrair características de EOG
            eog_channels_keys = [k for k in config.SLEEP_STAGING_CHANNELS.keys() if 'eog' in k.lower()]
            if eog_channels_keys:
                eog_edf_name = config.SLEEP_STAGING_CHANNELS[eog_channels_keys[0]]
                eog_idx = list(channel_mapping.values()).index(eog_edf_name)
                eog_signal = data_window[eog_idx, :]
                current_window_features.extend(extract_eog_features(eog_signal, sfreq, window_sec))
            else:
                current_window_features.extend(np.zeros(3))

        elif config.ACTIVE_ANALYSIS == "respiratory_events":
            # Para eventos respiratórios, as features podem ser mais simples ou baseadas em todos os canais
            # Por exemplo, RMS de todos os canais, ou apenas os dados brutos como features
            # Por enquanto, vamos usar os dados brutos da janela como features para simplificar
            # Isso pode ser expandido para features mais complexas se necessário.
            current_window_features.extend(data_window.flatten()) # Aplanar todos os dados da janela

        all_features_list.append(np.array(current_window_features))

    return np.array(all_features_list)

# --- Bloco de Teste Opcional ---
if __name__ == "__main__":
    print("--- Testando feature_extractor.py ---")
    
    # Configurações de teste
    test_sfreq = 256 # Hz
    test_window_sec = 30 # segundos
    test_samples = int(test_sfreq * test_window_sec)

    # Simular dados de uma janela
    # Canais: EEG F3, EMG Chin, EOG LOC, EOG ROC
    test_channel_mapping_sleep = {
        "eeg_f3": "EEG F3-A2",
        "emg_chin": "EMG Chin",
        "eog_loc": "EOG LOC-A2",
        "eog_roc": "EOG ROC-A2"
    }
    # Gerar dados aleatórios para simular uma janela de 30 segundos
    # data_windows deve ter shape (n_windows, n_channels, n_samples)
    dummy_data_windows_sleep = np.random.randn(1, len(test_channel_mapping_sleep), test_samples) * 10 # Multiplicar por 10 para ter alguma amplitude

    # Testar extração de todas as features para sleep staging
    print("\nTestando extração de todas as features de sono...")
    config.ACTIVE_ANALYSIS = "sleep_staging" # Definir para teste
    all_sleep_features = extract_features(dummy_data_windows_sleep, test_sfreq, test_channel_mapping_sleep, test_window_sec)
    print(f"Todas as features de sono extraídas: {all_sleep_features.shape}\n{all_sleep_features}")
    # Esperado: (1 janela, 7 EEG + 3 EMG + 3 EOG = 13 features)
    assert all_sleep_features.shape[1] == (7 + 3 + 3), "Número incorreto de todas as features de sono"

    # Testar para respiratory events (apenas para garantir que não quebra)
    test_channel_mapping_resp = {
        "flow": "Flow Patient-0",
        "effort_tho": "Effort THO",
        "spo2": "SpO2"
    }
    dummy_data_windows_resp = np.random.randn(1, len(test_channel_mapping_resp), test_samples) * 10
    print("\nTestando extração de features para eventos respiratórios (dados brutos aplanados)...")
    config.ACTIVE_ANALYSIS = "respiratory_events" # Definir para teste
    all_resp_features = extract_features(dummy_data_windows_resp, test_sfreq, test_channel_mapping_resp, test_window_sec)
    print(f"Todas as features respiratórias extraídas: {all_resp_features.shape}\n{all_resp_features}")
    # Esperado: (1 janela, n_channels * n_samples)
    assert all_resp_features.shape[1] == (len(test_channel_mapping_resp) * test_samples), "Número incorreto de features respiratórias"

    print("\nfeature_extractor.py testado com sucesso!")