# -*- coding: utf-8 -*-
"""Módulo para detecção de arousals (microdespertares) baseado nas diretrizes da AASM.
"""

import numpy as np
import scipy.signal
from scipy.signal import butter, filtfilt, spectrogram
from collections import Counter

class ArousalDetector:
    def __init__(self, sfreq=128, min_duration=3, max_duration=15, 
                 min_stable_sleep=10, alpha_band=(8, 12), theta_band=(4, 8), 
                 beta_band=(13, 30), emg_threshold_factor=2.0):
        """
        Inicializa o detector de arousals.
        
        Args:
            sfreq (float): Frequência de amostragem em Hz
            min_duration (float): Duração mínima do arousal em segundos (AASM: 3s)
            max_duration (float): Duração máxima do arousal em segundos (AASM: 15s)
            min_stable_sleep (float): Tempo mínimo de sono estável precedente em segundos (AASM: 10s)
            alpha_band (tuple): Banda de frequência alfa (Hz)
            theta_band (tuple): Banda de frequência theta (Hz)
            beta_band (tuple): Banda de frequência beta (Hz)
            emg_threshold_factor (float): Fator multiplicativo para threshold do EMG
        """
        self.sfreq = sfreq
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_stable_sleep = min_stable_sleep
        self.alpha_band = alpha_band
        self.theta_band = theta_band
        self.beta_band = beta_band
        self.emg_threshold_factor = emg_threshold_factor
        
        # Parâmetros para análise espectral
        self.window_size = int(2 * sfreq)  # Janela de 2 segundos
        self.overlap = int(0.5 * self.window_size)  # 50% de sobreposição
        
    def _preprocess_eeg(self, eeg_data):
        """
        Pré-processa os dados de EEG com filtragem passa-banda.
        
        Args:
            eeg_data (np.ndarray): Dados de EEG (n_samples,)
            
        Returns:
            np.ndarray: Dados de EEG filtrados
        """
        # Filtro passa-banda 0.3-30 Hz para EEG
        nyquist = self.sfreq / 2.0
        low = 0.3 / nyquist
        high = 30.0 / nyquist
        b, a = butter(4, [low, high], btype='band')
        return filtfilt(b, a, eeg_data)
    
    def _preprocess_emg(self, emg_data):
        """
        Pré-processa os dados de EMG com filtragem e retificação.
        
        Args:
            emg_data (np.ndarray): Dados de EMG (n_samples,)
            
        Returns:
            np.ndarray: Dados de EMG processados
        """
        # Filtro passa-banda 10-100 Hz para EMG
        nyquist = self.sfreq / 2.0
        low = 10.0 / nyquist
        high = min(100.0 / nyquist, 0.99) # Limitar a 0.99 para garantir que seja menor que 1
        b, a = butter(4, [low, high], btype='band')
        filtered_emg = filtfilt(b, a, emg_data)
        
        # Retificação e suavização
        rectified_emg = np.abs(filtered_emg)
        
        # Suavização com janela móvel
        window_size = int(0.1 * self.sfreq)  # 100ms
        smoothed_emg = np.convolve(rectified_emg, np.ones(window_size)/window_size, mode='same')
        
        return smoothed_emg
    
    def _calculate_spectral_power(self, eeg_data):
        """
        Calcula a densidade espectral de potência para as bandas de frequência.
        
        Args:
            eeg_data (np.ndarray): Dados de EEG filtrados
            
        Returns:
            tuple: (alpha_power, theta_power, beta_power, frequencies, times)
        """
        # Calcular espectrograma
        frequencies, times, Sxx = spectrogram(
            eeg_data, 
            fs=self.sfreq, 
            window='hann', 
            nperseg=self.window_size,
            noverlap=self.overlap
        )
        
        # Encontrar índices das bandas de frequência
        alpha_idx = np.where((frequencies >= self.alpha_band[0]) & 
                           (frequencies <= self.alpha_band[1]))[0]
        theta_idx = np.where((frequencies >= self.theta_band[0]) & 
                           (frequencies <= self.theta_band[1]))[0]
        beta_idx = np.where((frequencies >= self.beta_band[0]) & 
                          (frequencies <= self.beta_band[1]))[0]
        
        # Calcular potência média para cada banda
        alpha_power = np.mean(Sxx[alpha_idx, :], axis=0)
        theta_power = np.mean(Sxx[theta_idx, :], axis=0)
        beta_power = np.mean(Sxx[beta_idx, :], axis=0)
        
        return alpha_power, theta_power, beta_power, frequencies, times
    
    def _detect_frequency_changes(self, alpha_power, theta_power, beta_power, times):
        """
        Detecta mudanças abruptas nas frequências do EEG.
        
        Args:
            alpha_power (np.ndarray): Potência da banda alfa
            theta_power (np.ndarray): Potência da banda theta
            beta_power (np.ndarray): Potência da banda beta
            times (np.ndarray): Tempos correspondentes
            
        Returns:
            list: Lista de candidatos a arousal com (start_time, end_time)
        """
        # Calcular linha de base (mediana dos primeiros 30 segundos ou todo o sinal se menor)
        baseline_duration = min(30, times[-1])
        baseline_idx = np.where(times <= baseline_duration)[0]
        
        if len(baseline_idx) == 0:
            baseline_idx = np.arange(min(len(times), 10))  # Fallback
        
        alpha_baseline = np.median(alpha_power[baseline_idx])
        theta_baseline = np.median(theta_power[baseline_idx])
        beta_baseline = np.median(beta_power[baseline_idx])
        
        # Detectar aumentos significativos (threshold: 2x baseline)
        arousal_candidates = []
        in_arousal = False
        start_time = None
        
        # AASM rules for EEG arousal: abrupt shift in EEG frequency for >= 3 seconds
        # to alpha, theta, and/or frequencies >16 Hz (but not spindles) that is different from that of sleep.
        # Visual scoring: 3-15 seconds duration. 
        # For this automated detection, we look for sustained increase in power.
        
        # Combine power increases for detection
        # Using a simple threshold for demonstration. More sophisticated methods would use relative power.
        
        # Calculate relative power changes
        alpha_ratio = alpha_power / alpha_baseline if alpha_baseline != 0 else np.zeros_like(alpha_power)
        theta_ratio = theta_power / theta_baseline if theta_baseline != 0 else np.zeros_like(theta_power)
        beta_ratio = beta_power / beta_baseline if beta_baseline != 0 else np.zeros_like(beta_power)

        # Define a threshold for significant increase (e.g., 1.5x baseline)
        power_increase_threshold = 1.5

        # Identify points where there's a significant increase in at least one band
        arousal_mask = ((alpha_ratio > power_increase_threshold) | 
                       (theta_ratio > power_increase_threshold) | 
                       (beta_ratio > power_increase_threshold))
        
        # Find continuous periods of arousal
        in_arousal = False
        arousal_start_time = None

        for i in range(len(arousal_mask)):
            if arousal_mask[i] and not in_arousal:
                arousal_start_time = times[i]
                in_arousal = True
            elif not arousal_mask[i] and in_arousal:
                arousal_end_time = times[i-1] if i > 0 else times[i]
                duration = arousal_end_time - arousal_start_time
                if self.min_duration <= duration <= self.max_duration:
                    arousal_candidates.append((arousal_start_time, arousal_end_time))
                in_arousal = False
        
        # Check for arousal at the end of the signal
        if in_arousal and arousal_start_time is not None:
            arousal_end_time = times[-1]
            duration = arousal_end_time - arousal_start_time
            if self.min_duration <= duration <= self.max_duration:
                arousal_candidates.append((arousal_start_time, arousal_end_time))
        
        return arousal_candidates
    
    def _validate_emg_increase(self, emg_data, arousal_candidates, sleep_stage_labels):
        """
        Valida arousals durante REM verificando aumento no EMG do queixo.
        
        Args:
            emg_data (np.ndarray): Dados de EMG processados
            arousal_candidates (list): Lista de candidatos a arousal
            sleep_stage_labels (np.ndarray): Rótulos dos estágios do sono
            
        Returns:
            list: Lista de arousals validados
        """
        validated_arousals = []
        
        # Calcular linha de base do EMG
        # Usar uma janela móvel para a linha de base do EMG para ser mais robusto
        emg_baseline_window = int(5 * self.sfreq) # 5 segundos para baseline
        emg_baseline = np.convolve(emg_data, np.ones(emg_baseline_window)/emg_baseline_window, mode='same')

        for start_time, end_time in arousal_candidates:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            
            # Ensure indices are within bounds
            start_idx = max(0, start_idx)
            end_idx = min(len(emg_data), end_idx)

            if start_idx >= end_idx: # Skip invalid segments
                continue

            # Verificar estágio do sono durante o arousal
            # Mapeamento de estágios do sono: 0=Wake, 1=N1, 2=N2, 3=N3, 4=REM
            # AASM: Arousals in REM sleep must be accompanied by a concurrent increase in submental EMG activity.
            
            # Get sleep stages during the arousal candidate
            stages_in_segment = sleep_stage_labels[start_idx:end_idx]
            
            # Check if REM is the predominant stage or present during the arousal
            is_rem_arousal = False
            if 4 in stages_in_segment: # If REM is present
                # Check if more than 50% of the arousal is in REM
                if np.sum(stages_in_segment == 4) / len(stages_in_segment) > 0.5:
                    is_rem_arousal = True

            if is_rem_arousal:  
                emg_segment = emg_data[start_idx:end_idx]
                emg_baseline_segment = emg_baseline[start_idx:end_idx]

                # Aumento de EMG: 100% acima da amplitude de repouso (baseline) por pelo menos 1 segundo
                # AASM: Increase in submental EMG amplitude of at least 100% above the resting amplitude for at least 1 second
                emg_threshold = emg_baseline_segment * 2.0  # 100% increase
                emg_above_threshold = emg_segment > emg_threshold
                duration_above_threshold = np.sum(emg_above_threshold) / self.sfreq
                
                if duration_above_threshold >= 1.0:
                    validated_arousals.append((start_time, end_time))
            else:
                # Para NREM, não é necessário aumento no EMG
                validated_arousals.append((start_time, end_time))
        
        return validated_arousals
    
    def _check_stable_sleep(self, arousal_candidates, sleep_stage_labels):
        """
        Verifica se há sono estável precedendo cada arousal.
        
        Args:
            arousal_candidates (list): Lista de candidatos a arousal
            sleep_stage_labels (np.ndarray): Rótulos dos estágios do sono
            
        Returns:
            list: Lista de arousals com sono estável precedente
        """
        final_arousals = []
        
        for start_time, end_time in arousal_candidates:
            start_idx = int(start_time * self.sfreq)
            
            # Verificar período precedente
            precedent_start_idx = max(0, start_idx - int(self.min_stable_sleep * self.sfreq))
            precedent_labels = sleep_stage_labels[precedent_start_idx:start_idx]
            
            # Verificar se há sono estável (não Wake = 0)
            if len(precedent_labels) > 0:
                wake_ratio = np.sum(precedent_labels == 0) / len(precedent_labels)
                if wake_ratio < 0.5:  # Menos de 50% de vigília no período precedente
                    final_arousals.append((start_time, end_time))
            else:
                # Se não há período precedente suficiente, aceitar o arousal
                final_arousals.append((start_time, end_time))
        
        return final_arousals
    
    def _preprocess_eog(self, eog_data):
        """
        Pré-processa os dados de EOG com filtragem passa-banda.
        
        Args:
            eog_data (np.ndarray): Dados de EOG (n_samples,)
            
        Returns:
            np.ndarray: Dados de EOG filtrados
        """
        # Filtro passa-banda 0.3-30 Hz para EOG (mesmo do EEG para fins de arousal)
        nyquist = self.sfreq / 2.0
        low = 0.3 / nyquist
        high = 30.0 / nyquist
        b, a = butter(4, [low, high], btype='band')
        return filtfilt(b, a, eog_data)

    def detect_arousals(self, eeg_c3, eeg_c4, emg_chin, sleep_stage_labels, eog_loc=None, eog_roc=None):
        """
        Detecta arousals nos dados de polissonografia.
        
        Args:
            eeg_c3 (np.ndarray): Dados de EEG C3-A2
            eeg_c4 (np.ndarray): Dados de EEG C4-A1
            emg_chin (np.ndarray): Dados de EMG do queixo
            sleep_stage_labels (np.ndarray): Rótulos dos estágios do sono
            
        Returns:
            list: Lista de arousals detectados como (start_time, end_time)
        """
        # Pré-processamento
        eeg_c3_filtered = self._preprocess_eeg(eeg_c3)
        eeg_c4_filtered = self._preprocess_eeg(eeg_c4)
        emg_processed = self._preprocess_emg(emg_chin)
        
        eog_loc_filtered = None
        eog_roc_filtered = None
        if eog_loc is not None:
            eog_loc_filtered = self._preprocess_eog(eog_loc)
        if eog_roc is not None:
            eog_roc_filtered = self._preprocess_eog(eog_roc)

        # Usar a média dos dois canais de EEG para análise
        eeg_avg = (eeg_c3_filtered + eeg_c4_filtered) / 2
        
        # Análise espectral
        alpha_power, theta_power, beta_power, frequencies, times = self._calculate_spectral_power(eeg_avg)
        
        # Detectar mudanças de frequência
        arousal_candidates = self._detect_frequency_changes(alpha_power, theta_power, beta_power, times)
        
        # Validar com EMG para REM
        validated_arousals = self._validate_emg_increase(emg_processed, arousal_candidates, sleep_stage_labels)
        
        # Verificar sono estável precedente
        final_arousals = self._check_stable_sleep(validated_arousals, sleep_stage_labels)
        
        return final_arousals
    
    def create_arousal_labels(self, total_samples, detected_arousals):
        """
        Cria um vetor de rótulos para os arousals detectados.
        
        Args:
            total_samples (int): Número total de amostras
            detected_arousals (list): Lista de arousals detectados
            
        Returns:
            np.ndarray: Vetor de rótulos (0 = NoArousal, 1 = Arousal)
        """
        labels = np.zeros(total_samples, dtype=np.int32)
        
        for start_time, end_time in detected_arousals:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 1  # Arousal
        
        return labels

# Exemplo de uso
if __name__ == "__main__":
    print("--- Testando ArousalDetector ---")
    
    # Dados simulados
    sfreq = 128
    duration = 300  # 5 minutos
    total_samples = int(sfreq * duration)
    
    # Simular dados de EEG e EMG
    np.random.seed(42)
    eeg_c3 = np.random.randn(total_samples) * 50  # μV
    eeg_c4 = np.random.randn(total_samples) * 50  # μV
    emg_chin = np.random.randn(total_samples) * 10  # μV
    
    # Simular estágios do sono (0=Wake, 1=N1, 2=N2, 3=N3, 4=REM)
    sleep_stages = np.random.choice([1, 2, 3, 4], total_samples, p=[0.1, 0.4, 0.3, 0.2])
    
    # Simular alguns arousals artificiais
    # Arousal 1: aos 60-65 segundos
    start_idx1 = int(60 * sfreq)
    end_idx1 = int(65 * sfreq)
    eeg_c3[start_idx1:end_idx1] += 100  # Aumento na amplitude
    eeg_c4[start_idx1:end_idx1] += 100
    
    # Arousal 2: aos 180-185 segundos (durante REM)
    start_idx2 = int(180 * sfreq)
    end_idx2 = int(185 * sfreq)
    sleep_stages[start_idx2:end_idx2] = 4  # REM
    eeg_c3[start_idx2:end_idx2] += 80
    eeg_c4[start_idx2:end_idx2] += 80
    emg_chin[start_idx2:end_idx2] += 50  # Aumento no EMG para REM
    
    # Criar detector
    detector = ArousalDetector(sfreq=sfreq)
    
    # Detectar arousals
    detected_arousals = detector.detect_arousals(eeg_c3, eeg_c4, emg_chin, sleep_stages)
    
    print(f"Arousals detectados: {len(detected_arousals)}")
    for i, (start, end) in enumerate(detected_arousals):
        print(f"  Arousal {i+1}: {start:.2f}s - {end:.2f}s (duração: {end-start:.2f}s)")
    
    # Criar vetor de rótulos
    arousal_labels = detector.create_arousal_labels(total_samples, detected_arousals)
    print(f"Total de amostras marcadas como arousal: {np.sum(arousal_labels)}")
    print(f"Porcentagem de arousal: {100 * np.sum(arousal_labels) / total_samples:.2f}%")
    
    print("--- Teste ArousalDetector concluído ---")