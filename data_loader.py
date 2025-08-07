import mne
import numpy as np
import os

import config

def load_edf_file(edf_path, channel_map, common_freq, l_freq, h_freq):
    """Carrega um arquivo EDF, aplica filtros e retorna os dados processados e a sfreq.

    Args:
        edf_path (str): Caminho para o arquivo EDF.
        channel_map (dict): Dicionário de mapeamento de canais internos para nomes de canais EDF.
        common_freq (int): Frequência de amostragem comum desejada.
        l_freq (float): Frequência de corte inferior para o filtro passa-banda.
        h_freq (float): Frequência de corte superior para o filtro passa-banda.

    Returns:
        tuple: (processed_data, sfreq, raw_channels_data) ou (None, None, None) se houver erro.
    """
    try:
        # Carregar informações brutas do EDF sem carregar todos os dados para a memória inicialmente
        raw_info = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        
        # Mapear nomes de canais para garantir que estamos pegando os canais corretos
        # e lidar com canais ausentes
        ch_names_in_edf = raw_info.ch_names
        
        # Identificar canais presentes no EDF que são relevantes para o channel_map
        channels_to_load = []
        for internal_key, edf_channel_name in channel_map.items():
            if edf_channel_name in ch_names_in_edf:
                channels_to_load.append(edf_channel_name)
            else:
                print(f"Aviso: Canal \'{edf_channel_name}\' (chave interna \'{internal_key}\') não encontrado no arquivo EDF. Será preenchido com zeros.")
        
        if not channels_to_load:
            print(f"Erro: Nenhum canal relevante do channel_map encontrado no arquivo EDF: {edf_path}")
            return None, None, None
        print(f"[DEBUG] Canais a serem carregados: {channels_to_load}")

        # Carregar apenas os canais necessários
        raw = mne.io.read_raw_edf(edf_path, preload=True, include=channels_to_load, verbose=False, infer_types=True)
        print(f"[DEBUG] Canais carregados pelo MNE: {raw.ch_names}")
        sfreq = raw.info["sfreq"]

        # Aplicar filtro passa-banda
        raw.filter(l_freq, h_freq, fir_design='firwin', verbose=False)
        print(f"[DEBUG] Dados após filtro: {raw._data.shape}")

        # Resample para a frequência comum, se necessário
        if sfreq != common_freq:
            raw.resample(sfreq=common_freq, verbose=False)
            sfreq = raw.info["sfreq"] # Atualiza sfreq após resample

        # Extrair dados e organizar em um dicionário raw_channels_data
        raw_channels_data = {}
        for internal_key, edf_channel_name in channel_map.items():
            if edf_channel_name in raw.ch_names:
                # Encontra o índice do canal no objeto raw
                ch_idx = raw.ch_names.index(edf_channel_name)
                raw_channels_data[internal_key] = raw._data[ch_idx, :]
            else:
                # Se o canal não foi encontrado no EDF, preenche com zeros
                # O tamanho deve ser baseado na duração total do arquivo e na common_freq
                # Assumimos que raw.n_times já foi ajustado pelo resample
                raw_channels_data[internal_key] = np.zeros(raw.n_times, dtype=np.float32)

        # Converter os dados processados para um array numpy para retorno
        # A ordem dos canais no processed_data deve ser consistente com a ordem em channel_map
        processed_data_list = []
        for internal_key in channel_map.keys():
            processed_data_list.append(raw_channels_data[internal_key])
        
        processed_data = np.array(processed_data_list)

        return processed_data, sfreq, raw_channels_data

    except Exception as e:
        print(f"Erro ao carregar ou pré-processar EDF {edf_path}: {e}")
        return None, None, None

