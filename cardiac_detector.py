# -*- coding: utf-8 -*-
"""
Módulo para detecção de eventos cardíacos durante o sono baseado nas diretrizes da AASM.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import zscore

class CardiacDetector:
    def __init__(self, sfreq=250, bradycardia_threshold=50, tachycardia_threshold=100,
                 sinus_pause_threshold=3.0, min_event_duration=10.0,
                 rr_interval_outlier_factor=2.0):
        """
        Inicializa o detector de eventos cardíacos.
        
        Args:
            sfreq (float): Frequência de amostragem do ECG em Hz
            bradycardia_threshold (int): Threshold para bradicardia em bpm (AASM: <50 bpm)
            tachycardia_threshold (int): Threshold para taquicardia em bpm (AASM: >100 bpm)
            sinus_pause_threshold (float): Threshold para pausa sinusal em segundos (AASM: >3s)
            min_event_duration (float): Duração mínima do evento em segundos (AASM: 10s)
            rr_interval_outlier_factor (float): Fator para detecção de outliers nos intervalos RR
        """
        self.sfreq = sfreq
        self.bradycardia_threshold = bradycardia_threshold
        self.tachycardia_threshold = tachycardia_threshold
        self.sinus_pause_threshold = sinus_pause_threshold
        self.min_event_duration = min_event_duration
        self.rr_interval_outlier_factor = rr_interval_outlier_factor
        
        # Parâmetros para detecção de QRS
        self.qrs_min_distance = int(0.3 * sfreq)  # Distância mínima entre QRS (300ms)
        self.qrs_height_factor = 0.3  # Fator para altura mínima dos picos QRS
        
    def _preprocess_ecg(self, ecg_data):
        """
        Pré-processa os dados de ECG.
        
        Args:
            ecg_data (np.ndarray): Dados de ECG (n_samples,)
            
        Returns:
            np.ndarray: ECG filtrado
        """
        # Filtro passa-banda 0.5-40 Hz para ECG
        nyquist = self.sfreq / 2
        low = 0.5 / nyquist
        high = 40.0 / nyquist
        b, a = butter(4, [low, high], btype='band')
        filtered_ecg = filtfilt(b, a, ecg_data)
        
        return filtered_ecg
    
    def _detect_qrs_complexes(self, ecg_filtered):
        """
        Detecta complexos QRS no ECG.
        
        Args:
            ecg_filtered (np.ndarray): ECG filtrado
            
        Returns:
            np.ndarray: Índices dos picos QRS
        """
        # Calcular derivada para realçar QRS
        ecg_diff = np.diff(ecg_filtered)
        ecg_diff_squared = ecg_diff ** 2
        
        # Suavização
        window_size = int(0.08 * self.sfreq)  # 80ms
        ecg_smoothed = np.convolve(ecg_diff_squared, np.ones(window_size)/window_size, mode='same')
        
        # Detectar picos
        height_threshold = self.qrs_height_factor * np.max(ecg_smoothed)
        qrs_peaks, _ = find_peaks(
            ecg_smoothed, 
            height=height_threshold,
            distance=self.qrs_min_distance
        )
        
        return qrs_peaks
    
    def _calculate_heart_rate(self, qrs_peaks, window_size_sec=10):
        """
        Calcula a frequência cardíaca instantânea e média.
        
        Args:
            qrs_peaks (np.ndarray): Índices dos picos QRS
            window_size_sec (float): Tamanho da janela para cálculo da FC média
            
        Returns:
            tuple: (heart_rates, times, rr_intervals)
        """
        if len(qrs_peaks) < 2:
            return np.array([]), np.array([]), np.array([])
        
        # Calcular intervalos RR
        rr_intervals = np.diff(qrs_peaks) / self.sfreq  # em segundos
        rr_times = qrs_peaks[1:] / self.sfreq  # tempos dos intervalos RR
        
        # Calcular frequência cardíaca instantânea
        instantaneous_hr = 60.0 / rr_intervals  # bpm
        
        # Calcular frequência cardíaca média em janelas
        window_samples = int(window_size_sec * self.sfreq)
        total_samples = qrs_peaks[-1] - qrs_peaks[0]
        
        heart_rates = []
        times = []
        
        for i in range(0, total_samples, window_samples // 2):  # 50% overlap
            start_time = (qrs_peaks[0] + i) / self.sfreq
            end_time = start_time + window_size_sec
            
            # Encontrar QRS nesta janela
            qrs_in_window = qrs_peaks[
                (qrs_peaks >= qrs_peaks[0] + i) & 
                (qrs_peaks < qrs_peaks[0] + i + window_samples)
            ]
            
            if len(qrs_in_window) >= 2:
                # Calcular FC média na janela
                window_rr = np.diff(qrs_in_window) / self.sfreq
                window_hr = 60.0 / np.mean(window_rr)
                
                heart_rates.append(window_hr)
                times.append(start_time + window_size_sec / 2)
        
        return np.array(heart_rates), np.array(times), rr_intervals
    
    def _detect_bradycardia(self, heart_rates, times):
        """
        Detecta episódios de bradicardia.
        
        Args:
            heart_rates (np.ndarray): Frequências cardíacas
            times (np.ndarray): Tempos correspondentes
            
        Returns:
            list: Lista de episódios de bradicardia como (start_time, end_time, min_hr)
        """
        bradycardia_mask = heart_rates < self.bradycardia_threshold
        episodes = []
        
        in_episode = False
        start_time = None
        min_hr_in_episode = float('inf')
        
        for i, is_brady in enumerate(bradycardia_mask):
            if is_brady and not in_episode:
                start_time = times[i]
                min_hr_in_episode = heart_rates[i]
                in_episode = True
            elif is_brady and in_episode:
                min_hr_in_episode = min(min_hr_in_episode, heart_rates[i])
            elif not is_brady and in_episode:
                end_time = times[i-1] if i > 0 else times[i]
                duration = end_time - start_time
                
                if duration >= self.min_event_duration:
                    episodes.append((start_time, end_time, min_hr_in_episode))
                
                in_episode = False
                min_hr_in_episode = float('inf')
        
        # Verificar último episódio
        if in_episode and start_time is not None:
            end_time = times[-1]
            duration = end_time - start_time
            if duration >= self.min_event_duration:
                episodes.append((start_time, end_time, min_hr_in_episode))
        
        return episodes
    
    def _detect_tachycardia(self, heart_rates, times):
        """
        Detecta episódios de taquicardia.
        
        Args:
            heart_rates (np.ndarray): Frequências cardíacas
            times (np.ndarray): Tempos correspondentes
            
        Returns:
            list: Lista de episódios de taquicardia como (start_time, end_time, max_hr)
        """
        tachycardia_mask = heart_rates > self.tachycardia_threshold
        episodes = []
        
        in_episode = False
        start_time = None
        max_hr_in_episode = 0
        
        for i, is_tachy in enumerate(tachycardia_mask):
            if is_tachy and not in_episode:
                start_time = times[i]
                max_hr_in_episode = heart_rates[i]
                in_episode = True
            elif is_tachy and in_episode:
                max_hr_in_episode = max(max_hr_in_episode, heart_rates[i])
            elif not is_tachy and in_episode:
                end_time = times[i-1] if i > 0 else times[i]
                duration = end_time - start_time
                
                if duration >= self.min_event_duration:
                    episodes.append((start_time, end_time, max_hr_in_episode))
                
                in_episode = False
                max_hr_in_episode = 0
        
        # Verificar último episódio
        if in_episode and start_time is not None:
            end_time = times[-1]
            duration = end_time - start_time
            if duration >= self.min_event_duration:
                episodes.append((start_time, end_time, max_hr_in_episode))
        
        return episodes
    
    def _detect_sinus_pauses(self, qrs_peaks, rr_intervals):
        """
        Detecta pausas sinusais.
        
        Args:
            qrs_peaks (np.ndarray): Índices dos picos QRS
            rr_intervals (np.ndarray): Intervalos RR em segundos
            
        Returns:
            list: Lista de pausas sinusais como (start_time, end_time, pause_duration)
        """
        pauses = []
        
        for i, rr_interval in enumerate(rr_intervals):
            if rr_interval > self.sinus_pause_threshold:
                start_time = qrs_peaks[i] / self.sfreq
                end_time = qrs_peaks[i+1] / self.sfreq
                pause_duration = rr_interval
                
                pauses.append((start_time, end_time, pause_duration))
        
        return pauses
    
    def _detect_arrhythmias(self, rr_intervals, qrs_peaks):
        """
        Detecta arritmias baseadas na variabilidade dos intervalos RR.
        
        Args:
            rr_intervals (np.ndarray): Intervalos RR em segundos
            qrs_peaks (np.ndarray): Índices dos picos QRS
            
        Returns:
            list: Lista de arritmias como (start_time, end_time, type)
        """
        if len(rr_intervals) < 10:
            return []
        
        arrhythmias = []
        
        # Calcular z-scores dos intervalos RR
        rr_zscore = np.abs(zscore(rr_intervals))
        
        # Detectar outliers (possíveis batimentos ectópicos)
        outlier_threshold = self.rr_interval_outlier_factor
        outlier_indices = np.where(rr_zscore > outlier_threshold)[0]
        
        # Agrupar outliers próximos
        if len(outlier_indices) > 0:
            groups = []
            current_group = [outlier_indices[0]]
            
            for i in range(1, len(outlier_indices)):
                if outlier_indices[i] - outlier_indices[i-1] <= 5:  # Máximo 5 batimentos de diferença
                    current_group.append(outlier_indices[i])
                else:
                    groups.append(current_group)
                    current_group = [outlier_indices[i]]
            
            groups.append(current_group)
            
            # Converter grupos em episódios de arritmia
            for group in groups:
                if len(group) >= 3:  # Pelo menos 3 batimentos anômalos
                    start_idx = group[0]
                    end_idx = group[-1] + 1
                    
                    start_time = qrs_peaks[start_idx] / self.sfreq
                    end_time = qrs_peaks[min(end_idx, len(qrs_peaks)-1)] / self.sfreq
                    
                    # Classificar tipo de arritmia baseado no padrão
                    group_rr = rr_intervals[group]
                    if np.std(group_rr) > 0.2:  # Alta variabilidade
                        arrhythmia_type = "irregular_rhythm"
                    else:
                        arrhythmia_type = "ectopic_beats"
                    
                    arrhythmias.append((start_time, end_time, arrhythmia_type))
        
        return arrhythmias
    
    def detect_cardiac_events(self, ecg_data):
        """
        Detecta eventos cardíacos nos dados de ECG.
        
        Args:
            ecg_data (np.ndarray): Dados de ECG
            
        Returns:
            dict: Dicionário com resultados da detecção
        """
        # Pré-processamento
        ecg_filtered = self._preprocess_ecg(ecg_data)
        
        # Detectar complexos QRS
        qrs_peaks = self._detect_qrs_complexes(ecg_filtered)
        
        if len(qrs_peaks) < 2:
            return {
                'qrs_peaks': qrs_peaks,
                'heart_rates': np.array([]),
                'times': np.array([]),
                'rr_intervals': np.array([]),
                'bradycardia_episodes': [],
                'tachycardia_episodes': [],
                'sinus_pauses': [],
                'arrhythmias': [],
                'total_events': 0
            }
        
        # Calcular frequência cardíaca
        heart_rates, times, rr_intervals = self._calculate_heart_rate(qrs_peaks)
        
        # Detectar eventos específicos
        bradycardia_episodes = self._detect_bradycardia(heart_rates, times)
        tachycardia_episodes = self._detect_tachycardia(heart_rates, times)
        sinus_pauses = self._detect_sinus_pauses(qrs_peaks, rr_intervals)
        arrhythmias = self._detect_arrhythmias(rr_intervals, qrs_peaks)
        
        total_events = (len(bradycardia_episodes) + len(tachycardia_episodes) + 
                       len(sinus_pauses) + len(arrhythmias))
        
        results = {
            'qrs_peaks': qrs_peaks,
            'heart_rates': heart_rates,
            'times': times,
            'rr_intervals': rr_intervals,
            'bradycardia_episodes': bradycardia_episodes,
            'tachycardia_episodes': tachycardia_episodes,
            'sinus_pauses': sinus_pauses,
            'arrhythmias': arrhythmias,
            'total_events': total_events,
            'mean_hr': np.mean(heart_rates) if len(heart_rates) > 0 else 0,
            'hr_variability': np.std(rr_intervals) if len(rr_intervals) > 0 else 0
        }
        
        return results
    
    def create_cardiac_labels(self, total_samples, cardiac_results):
        """
        Cria um vetor de rótulos para os eventos cardíacos detectados.
        
        Args:
            total_samples (int): Número total de amostras
            cardiac_results (dict): Resultados da detecção cardíaca
            
        Returns:
            np.ndarray: Vetor de rótulos (0=Normal, 1=Bradycardia, 2=Tachycardia, 3=SinusPause, 4=Arrhythmia)
        """
        labels = np.zeros(total_samples, dtype=np.int32)
        
        # Marcar bradicardia
        for start_time, end_time, _ in cardiac_results['bradycardia_episodes']:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 1  # Bradycardia
        
        # Marcar taquicardia
        for start_time, end_time, _ in cardiac_results['tachycardia_episodes']:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 2  # Tachycardia
        
        # Marcar pausas sinusais
        for start_time, end_time, _ in cardiac_results['sinus_pauses']:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 3  # SinusPause
        
        # Marcar arritmias
        for start_time, end_time, _ in cardiac_results['arrhythmias']:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 4  # Arrhythmia
        
        return labels

# Exemplo de uso
if __name__ == "__main__":
    print("--- Testando CardiacDetector ---")
    
    # Dados simulados
    sfreq = 250
    duration = 300  # 5 minutos
    total_samples = int(sfreq * duration)
    
    # Simular ECG com QRS regulares
    np.random.seed(42)
    t = np.arange(total_samples) / sfreq
    
    # Simular batimentos cardíacos normais (70 bpm)
    hr_normal = 70
    qrs_interval = 60 / hr_normal  # segundos entre QRS
    
    ecg_signal = np.random.randn(total_samples) * 0.1  # Ruído de fundo
    
    # Adicionar complexos QRS simulados
    qrs_times = np.arange(0, duration, qrs_interval)
    for qrs_time in qrs_times:
        qrs_idx = int(qrs_time * sfreq)
        if qrs_idx < total_samples - 10:
            # Simular complexo QRS
            ecg_signal[qrs_idx:qrs_idx+10] += np.array([0, 0.2, 1.0, -0.5, 0.3, 0.1, 0, 0, 0, 0])
    
    # Simular bradicardia (40 bpm) dos 120-180 segundos
    bradycardia_start = 120
    bradycardia_end = 180
    hr_brady = 40
    qrs_interval_brady = 60 / hr_brady
    
    # Remover QRS normais neste período e adicionar QRS lentos
    brady_start_idx = int(bradycardia_start * sfreq)
    brady_end_idx = int(bradycardia_end * sfreq)
    ecg_signal[brady_start_idx:brady_end_idx] = np.random.randn(brady_end_idx - brady_start_idx) * 0.1
    
    brady_times = np.arange(bradycardia_start, bradycardia_end, qrs_interval_brady)
    for qrs_time in brady_times:
        qrs_idx = int(qrs_time * sfreq)
        if qrs_idx < total_samples - 10:
            ecg_signal[qrs_idx:qrs_idx+10] += np.array([0, 0.2, 1.0, -0.5, 0.3, 0.1, 0, 0, 0, 0])
    
    # Simular pausa sinusal aos 240 segundos (4 segundos sem QRS)
    pause_start_idx = int(240 * sfreq)
    pause_end_idx = int(244 * sfreq)
    ecg_signal[pause_start_idx:pause_end_idx] = np.random.randn(pause_end_idx - pause_start_idx) * 0.05
    
    # Criar detector
    detector = CardiacDetector(sfreq=sfreq)
    
    # Detectar eventos cardíacos
    cardiac_results = detector.detect_cardiac_events(ecg_signal)
    
    print(f"QRS detectados: {len(cardiac_results['qrs_peaks'])}")
    print(f"Frequência cardíaca média: {cardiac_results['mean_hr']:.1f} bpm")
    print(f"Variabilidade da FC: {cardiac_results['hr_variability']:.3f} s")
    print(f"Total de eventos cardíacos: {cardiac_results['total_events']}")
    
    print(f"\nBradicardia: {len(cardiac_results['bradycardia_episodes'])} episódios")
    for i, (start, end, min_hr) in enumerate(cardiac_results['bradycardia_episodes']):
        print(f"  Episódio {i+1}: {start:.1f}s - {end:.1f}s (FC mín: {min_hr:.1f} bpm)")
    
    print(f"\nTaquicardia: {len(cardiac_results['tachycardia_episodes'])} episódios")
    for i, (start, end, max_hr) in enumerate(cardiac_results['tachycardia_episodes']):
        print(f"  Episódio {i+1}: {start:.1f}s - {end:.1f}s (FC máx: {max_hr:.1f} bpm)")
    
    print(f"\nPausas sinusais: {len(cardiac_results['sinus_pauses'])} episódios")
    for i, (start, end, duration) in enumerate(cardiac_results['sinus_pauses']):
        print(f"  Pausa {i+1}: {start:.1f}s - {end:.1f}s (duração: {duration:.1f}s)")
    
    print(f"\nArritmias: {len(cardiac_results['arrhythmias'])} episódios")
    for i, (start, end, arr_type) in enumerate(cardiac_results['arrhythmias']):
        print(f"  Arritmia {i+1}: {start:.1f}s - {end:.1f}s (tipo: {arr_type})")
    
    # Criar vetor de rótulos
    cardiac_labels = detector.create_cardiac_labels(total_samples, cardiac_results)
    print(f"\nDistribuição de rótulos:")
    print(f"  Normal: {np.sum(cardiac_labels == 0)} amostras")
    print(f"  Bradicardia: {np.sum(cardiac_labels == 1)} amostras")
    print(f"  Taquicardia: {np.sum(cardiac_labels == 2)} amostras")
    print(f"  Pausa sinusal: {np.sum(cardiac_labels == 3)} amostras")
    print(f"  Arritmia: {np.sum(cardiac_labels == 4)} amostras")
    
    print("--- Teste CardiacDetector concluído ---")