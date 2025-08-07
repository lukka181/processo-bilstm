# -*- coding: utf-8 -*-
"""
Módulo para detecção de bruxismo do sono baseado nas diretrizes da AASM.
"""

import numpy as np
from scipy.signal import butter, filtfilt, spectrogram, find_peaks
from scipy.stats import zscore

class BruxismDetector:
    def __init__(self, sfreq_emg=128, sfreq_audio=1000, 
                 phasic_min_duration=0.25, phasic_max_duration=2.0,
                 tonic_min_duration=2.0, amplitude_threshold_factor=3.0,
                 phasic_frequency_range=(1, 4), audio_frequency_range=(100, 1000)):
        """
        Inicializa o detector de bruxismo.
        
        Args:
            sfreq_emg (float): Frequência de amostragem do EMG em Hz
            sfreq_audio (float): Frequência de amostragem do áudio em Hz
            phasic_min_duration (float): Duração mínima do bruxismo fásico em segundos (AASM: 0.25s)
            phasic_max_duration (float): Duração máxima do bruxismo fásico em segundos (AASM: 2s)
            tonic_min_duration (float): Duração mínima do bruxismo tônico em segundos (AASM: 2s)
            amplitude_threshold_factor (float): Fator multiplicativo para threshold de amplitude
            phasic_frequency_range (tuple): Faixa de frequência para bruxismo fásico em Hz
            audio_frequency_range (tuple): Faixa de frequência para análise de áudio em Hz
        """
        self.sfreq_emg = sfreq_emg
        self.sfreq_audio = sfreq_audio
        self.phasic_min_duration = phasic_min_duration
        self.phasic_max_duration = phasic_max_duration
        self.tonic_min_duration = tonic_min_duration
        self.amplitude_threshold_factor = amplitude_threshold_factor
        self.phasic_frequency_range = phasic_frequency_range
        self.audio_frequency_range = audio_frequency_range
        
        # Parâmetros para análise espectral
        self.emg_window_size = int(1 * sfreq_emg)  # Janela de 1 segundo
        self.audio_window_size = int(0.5 * sfreq_audio)  # Janela de 0.5 segundos
        
    def _preprocess_emg(self, emg_data):
        """
        Pré-processa os dados de EMG dos músculos mastigatórios.
        
        Args:
            emg_data (np.ndarray): Dados de EMG (n_samples,)
            
        Returns:
            tuple: (filtered_emg, rectified_emg, envelope)
        """
        # Filtro passa-banda 10-100 Hz para EMG mastigatório
        nyquist = self.sfreq_emg / 2
        low = 10.0 / nyquist
        high = min(100.0 / nyquist, 0.99) # Limitar a 0.99 para garantir que seja menor que 1
        b, a = butter(4, [low, high], btype='band')
        filtered_emg = filtfilt(b, a, emg_data)
        
        # Retificação
        rectified_emg = np.abs(filtered_emg)
        
        # Envelope usando filtro passa-baixa
        low_env = 5.0 / nyquist  # 5 Hz para envelope
        b_env, a_env = butter(4, low_env, btype='low')
        envelope = filtfilt(b_env, a_env, rectified_emg)
        
        return filtered_emg, rectified_emg, envelope
    
    def _preprocess_audio(self, audio_data):
        """
        Pré-processa os dados de áudio para detecção de sons de bruxismo.
        
        Args:
            audio_data (np.ndarray): Dados de áudio (n_samples,)
            
        Returns:
            tuple: (filtered_audio, envelope)
        """
        # Filtro passa-banda para sons de bruxismo
        nyquist = self.sfreq_audio / 2
        low = self.audio_frequency_range[0] / nyquist
        high = min(self.audio_frequency_range[1] / nyquist, 0.99)
        b, a = butter(4, [low, high], btype='band')
        filtered_audio = filtfilt(b, a, audio_data)
        envelope = np.abs(filtered_audio) # Exemplo simples de envelope para áudio
        return filtered_audio, envelope

    def _calculate_baseline_activity(self, emg_envelope):
        """
        Calcula a atividade basal do EMG para determinar thresholds.

        Args:
            emg_envelope (np.ndarray): Envelope do EMG

        Returns:
            tuple: (baseline_mean, baseline_std)
        """
        # Usar percentil 20 como baseline (atividade baixa)
        baseline_values = emg_envelope[emg_envelope <= np.percentile(emg_envelope, 20)]
        
        if len(baseline_values) > 0:
            baseline_mean = np.mean(baseline_values)
            baseline_std = np.std(baseline_values)
        else:
            baseline_mean = np.mean(emg_envelope)
            baseline_std = np.std(emg_envelope)
        
        return baseline_mean, baseline_std
    
    def _detect_phasic_bruxism(self, emg_envelope, baseline_mean, baseline_std):
        """
        Detecta episódios de bruxismo fásico (rítmico).
        
        Args:
            emg_envelope (np.ndarray): Envelope do EMG
            baseline_mean (float): Média da atividade basal
            baseline_std (float): Desvio padrão da atividade basal
            
        Returns:
            list: Lista de episódios fásicos como (start_time, end_time, frequency)
        """
        # Threshold para detecção
        threshold = baseline_mean + self.amplitude_threshold_factor * baseline_std
        
        # Encontrar regiões acima do threshold
        above_threshold = emg_envelope > threshold
        
        phasic_episodes = []
        in_episode = False
        start_idx = None
        
        for i, is_above in enumerate(above_threshold):
            if is_above and not in_episode:
                start_idx = i
                in_episode = True
            elif not is_above and in_episode:
                end_idx = i
                duration = (end_idx - start_idx) / self.sfreq_emg
                
                # Verificar duração para bruxismo fásico
                if self.phasic_min_duration <= duration <= self.phasic_max_duration:
                    # Analisar frequência do padrão
                    segment = emg_envelope[start_idx:end_idx]
                    frequency = self._analyze_rhythmic_pattern(segment)
                    
                    if self.phasic_frequency_range[0] <= frequency <= self.phasic_frequency_range[1]:
                        start_time = start_idx / self.sfreq_emg
                        end_time = end_idx / self.sfreq_emg
                        phasic_episodes.append((start_time, end_time, frequency))
                
                in_episode = False
        
        # Verificar último episódio
        if in_episode and start_idx is not None:
            end_idx = len(above_threshold)
            duration = (end_idx - start_idx) / self.sfreq_emg
            if self.phasic_min_duration <= duration <= self.phasic_max_duration:
                segment = emg_envelope[start_idx:end_idx]
                frequency = self._analyze_rhythmic_pattern(segment)
                if self.phasic_frequency_range[0] <= frequency <= self.phasic_frequency_range[1]:
                    start_time = start_idx / self.sfreq_emg
                    end_time = end_idx / self.sfreq_emg
                    phasic_episodes.append((start_time, end_time, frequency))
        
        return phasic_episodes
    
    def _detect_tonic_bruxism(self, emg_envelope, baseline_mean, baseline_std):
        """
        Detecta episódios de bruxismo tônico (sustentado).
        
        Args:
            emg_envelope (np.ndarray): Envelope do EMG
            baseline_mean (float): Média da atividade basal
            baseline_std (float): Desvio padrão da atividade basal
            
        Returns:
            list: Lista de episódios tônicos como (start_time, end_time, mean_amplitude)
        """
        # Threshold para detecção (pode ser menor que para fásico)
        threshold = baseline_mean + (self.amplitude_threshold_factor * 0.7) * baseline_std
        
        # Suavizar o sinal para detectar atividade sustentada
        window_size = int(0.5 * self.sfreq_emg)  # 0.5 segundos
        smoothed_envelope = np.convolve(emg_envelope, np.ones(window_size)/window_size, mode='same')
        above_threshold = smoothed_envelope > threshold
        
        tonic_episodes = []
        in_episode = False
        start_idx = None
        
        for i, is_above in enumerate(above_threshold):
            if is_above and not in_episode:
                start_idx = i
                in_episode = True
            elif not is_above and in_episode:
                end_idx = i
                duration = (end_idx - start_idx) / self.sfreq_emg
                
                # Verificar duração para bruxismo tônico
                if duration >= self.tonic_min_duration:
                    segment = emg_envelope[start_idx:end_idx]
                    mean_amplitude = np.mean(segment)
                    
                    start_time = start_idx / self.sfreq_emg
                    end_time = end_idx / self.sfreq_emg
                    tonic_episodes.append((start_time, end_time, mean_amplitude))
                
                in_episode = False
        
        # Verificar último episódio
        if in_episode and start_idx is not None:
            end_idx = len(above_threshold)
            duration = (end_idx - start_idx) / self.sfreq_emg
            if duration >= self.tonic_min_duration:
                segment = emg_envelope[start_idx:end_idx]
                mean_amplitude = np.mean(segment)
                start_time = start_idx / self.sfreq_emg
                end_time = end_idx / self.sfreq_emg
                tonic_episodes.append((start_time, end_time, mean_amplitude))
        
        return tonic_episodes
    
    def _analyze_rhythmic_pattern(self, signal_segment):
        """
        Analisa o padrão rítmico de um segmento de sinal.
        
        Args:
            signal_segment (np.ndarray): Segmento do sinal
            
        Returns:
            float: Frequência dominante em Hz
        """
        if len(signal_segment) < 10:
            return 0.0
        
        # Encontrar picos no sinal
        peaks, _ = find_peaks(signal_segment, height=np.mean(signal_segment))
        
        if len(peaks) < 2:
            return 0.0
        
        # Calcular intervalos entre picos
        intervals = np.diff(peaks) / self.sfreq_emg
        
        if len(intervals) == 0:
            return 0.0
        
        # Frequência média
        mean_interval = np.mean(intervals)
        frequency = 1.0 / mean_interval if mean_interval > 0 else 0.0
        
        return frequency
    
    def _correlate_with_audio(self, bruxism_episodes, audio_envelope):
        """
        Correlaciona episódios de bruxismo com sinais de áudio.
        
        Args:
            bruxism_episodes (list): Lista de episódios de bruxismo
            audio_envelope (np.ndarray): Envelope do áudio
            
        Returns:
            list: Episódios validados com correlação de áudio
        """
        validated_episodes = []
        
        # Calcular threshold de áudio
        audio_threshold = np.mean(audio_envelope) + 2 * np.std(audio_envelope)
        
        for episode in bruxism_episodes:
            start_time, end_time = episode[0], episode[1]
            
            # Converter para índices de áudio
            start_idx_audio = int(start_time * self.sfreq_audio)
            end_idx_audio = int(end_time * self.sfreq_audio)
            
            # Verificar se há atividade de áudio correlacionada
            if end_idx_audio < len(audio_envelope):
                audio_segment = audio_envelope[start_idx_audio:end_idx_audio]
                
                # Verificar se há picos de áudio durante o episódio
                audio_peaks = np.sum(audio_segment > audio_threshold)
                audio_ratio = audio_peaks / len(audio_segment) if len(audio_segment) > 0 else 0
                
                # Se há correlação com áudio (>5% do tempo), validar
                if audio_ratio > 0.05:
                    validated_episodes.append(episode)
                # Caso contrário, ainda aceitar se a amplitude EMG for muito alta
                elif len(episode) > 2 and episode[2] > audio_threshold:  # Para episódios com amplitude
                    validated_episodes.append(episode)
            else:
                # Se não há dados de áudio, aceitar baseado apenas no EMG
                validated_episodes.append(episode)
        
        return validated_episodes
    
    def detect_bruxism(self, emg_chin, audio_data=None):
        """
        Detecta episódios de bruxismo nos dados de polissonografia.
        
        Args:
            emg_chin (np.ndarray): Dados de EMG do queixo/mastigatório
            audio_data (np.ndarray, optional): Dados de áudio para correlação
            
        Returns:
            dict: Dicionário com resultados da detecção
        """
        # Pré-processamento do EMG
        filtered_emg, rectified_emg, emg_envelope = self._preprocess_emg(emg_chin)
        
        # Calcular atividade basal
        baseline_mean, baseline_std = self._calculate_baseline_activity(emg_envelope)
        
        # Detectar bruxismo fásico
        phasic_episodes = self._detect_phasic_bruxism(emg_envelope, baseline_mean, baseline_std)
        
        # Detectar bruxismo tônico
        tonic_episodes = self._detect_tonic_bruxism(emg_envelope, baseline_mean, baseline_std)
        
        # Processar áudio se disponível
        audio_envelope = None
        if audio_data is not None:
            _, audio_envelope = self._preprocess_audio(audio_data)
            
            # Correlacionar com áudio
            phasic_episodes = self._correlate_with_audio(phasic_episodes, audio_envelope)
            tonic_episodes = self._correlate_with_audio(tonic_episodes, audio_envelope)
        
        # Combinar episódios e remover sobreposições
        all_episodes = []
        for start, end, freq in phasic_episodes:
            all_episodes.append((start, end, 'phasic', freq))
        for start, end, amp in tonic_episodes:
            all_episodes.append((start, end, 'tonic', amp))
        
        # Ordenar por tempo
        all_episodes.sort(key=lambda x: x[0])
        
        # Remover sobreposições (manter o mais longo)
        final_episodes = []
        for episode in all_episodes:
            overlaps = False
            for existing in final_episodes:
                if (episode[0] < existing[1] and episode[1] > existing[0]):
                    # Há sobreposição, manter o mais longo
                    if (episode[1] - episode[0]) > (existing[1] - existing[0]):
                        final_episodes.remove(existing)
                        final_episodes.append(episode)
                    overlaps = True
                    break
            
            if not overlaps:
                final_episodes.append(episode)
        
        results = {
            'phasic_episodes': phasic_episodes,
            'tonic_episodes': tonic_episodes,
            'all_episodes': final_episodes,
            'total_episodes': len(final_episodes),
            'total_phasic': len(phasic_episodes),
            'total_tonic': len(tonic_episodes),
            'baseline_mean': baseline_mean,
            'baseline_std': baseline_std,
            'emg_envelope': emg_envelope,
            'audio_envelope': audio_envelope
        }
        
        return results
    
    def create_bruxism_labels(self, total_samples, bruxism_results):
        """
        Cria um vetor de rótulos para os episódios de bruxismo detectados.
        
        Args:
            total_samples (int): Número total de amostras
            bruxism_results (dict): Resultados da detecção de bruxismo
            
        Returns:
            np.ndarray: Vetor de rótulos (0 = NoBruxism, 1 = Bruxism)
        """
        labels = np.zeros(total_samples, dtype=np.int32)
        
        for start_time, end_time, _, _ in bruxism_results['all_episodes']:
            start_idx = int(start_time * self.sfreq_emg)
            end_idx = int(end_time * self.sfreq_emg)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 1  # Bruxism
        
        return labels
    
    def calculate_bruxism_index(self, bruxism_results, total_sleep_time_hours):
        """
        Calcula o índice de bruxismo por hora.
        
        Args:
            bruxism_results (dict): Resultados da detecção de bruxismo
            total_sleep_time_hours (float): Tempo total de sono em horas
            
        Returns:
            float: Índice de bruxismo por hora
        """
        if total_sleep_time_hours <= 0:
            return 0.0
        
        return bruxism_results['total_episodes'] / total_sleep_time_hours

# Exemplo de uso
if __name__ == "__main__":
    print("--- Testando BruxismDetector ---")
    
    # Dados simulados
    sfreq_emg = 128
    sfreq_audio = 1000
    duration = 300  # 5 minutos
    total_samples_emg = int(sfreq_emg * duration)
    total_samples_audio = int(sfreq_audio * duration)
    
    # Simular dados de EMG e áudio
    np.random.seed(42)
    emg_chin = np.random.randn(total_samples_emg) * 5  # μV
    audio_data = np.random.randn(total_samples_audio) * 0.1
    
    # Simular episódios de bruxismo
    # Episódio fásico aos 60-62 segundos
    start_idx = int(60 * sfreq_emg)
    end_idx = int(62 * sfreq_emg)
    for i in range(start_idx, end_idx, int(0.5 * sfreq_emg)):  # Padrão rítmico
        end_burst = min(i + int(0.2 * sfreq_emg), end_idx)
        emg_chin[i:end_burst] += 30
    
    # Correlacionar com áudio
    start_idx_audio = int(60 * sfreq_audio)
    end_idx_audio = int(62 * sfreq_audio)
    audio_data[start_idx_audio:end_idx_audio] += 0.5
    
    # Episódio tônico aos 180-185 segundos
    start_idx = int(180 * sfreq_emg)
    end_idx = int(185 * sfreq_emg)
    emg_chin[start_idx:end_idx] += 20  # Atividade sustentada
    
    # Criar detector
    detector = BruxismDetector(sfreq_emg=sfreq_emg, sfreq_audio=sfreq_audio)
    
    # Detectar bruxismo
    bruxism_results = detector.detect_bruxism(emg_chin, audio_data)
    
    print(f"Episódios de bruxismo detectados: {bruxism_results['total_episodes']}")
    print(f"Episódios fásicos: {bruxism_results['total_phasic']}")
    print(f"Episódios tônicos: {bruxism_results['total_tonic']}")
    
    for i, (start, end, type_br, value) in enumerate(bruxism_results['all_episodes']):
        if type_br == 'phasic':
            print(f"  Episódio {i+1}: {type_br} {start:.1f}s - {end:.1f}s (freq: {value:.1f} Hz)")
        else:
            print(f"  Episódio {i+1}: {type_br} {start:.1f}s - {end:.1f}s (amp: {value:.1f})")
    
    # Criar vetor de rótulos
    bruxism_labels = detector.create_bruxism_labels(total_samples_emg, bruxism_results)
    print(f"Amostras marcadas como bruxismo: {np.sum(bruxism_labels)}")
    print(f"Porcentagem de bruxismo: {100 * np.sum(bruxism_labels) / total_samples_emg:.2f}%")
    
    # Calcular índice de bruxismo
    sleep_time_hours = duration / 3600
    bruxism_index = detector.calculate_bruxism_index(bruxism_results, sleep_time_hours)
    print(f"Índice de bruxismo: {bruxism_index:.1f} episódios/hora")
    
    print("--- Teste BruxismDetector concluído ---")