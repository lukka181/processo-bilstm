# -*- coding: utf-8 -*-
"""
Módulo para detecção de ronco baseado nas diretrizes da AASM.
"""

import numpy as np
from scipy.signal import butter, filtfilt, spectrogram, find_peaks
from scipy.stats import zscore

class SnoreDetector:
    def __init__(self, sfreq_audio=1000, sfreq_flow=25, 
                 min_duration=0.3, max_duration=10.0,
                 snore_frequency_range=(50, 2000), 
                 amplitude_threshold_factor=2.0,
                 spectral_peak_threshold=0.6):
        """
        Inicializa o detector de ronco.
        
        Args:
            sfreq_audio (float): Frequência de amostragem do áudio em Hz
            sfreq_flow (float): Frequência de amostragem do fluxo respiratório em Hz
            min_duration (float): Duração mínima do ronco em segundos (AASM: 0.3s)
            max_duration (float): Duração máxima do ronco em segundos
            snore_frequency_range (tuple): Faixa de frequência do ronco em Hz
            amplitude_threshold_factor (float): Fator multiplicativo para threshold de amplitude
            spectral_peak_threshold (float): Threshold para picos espectrais
        """
        self.sfreq_audio = sfreq_audio
        self.sfreq_flow = sfreq_flow
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.snore_frequency_range = snore_frequency_range
        self.amplitude_threshold_factor = amplitude_threshold_factor
        self.spectral_peak_threshold = spectral_peak_threshold
        
        # Parâmetros para análise espectral
        self.window_size_audio = int(0.5 * sfreq_audio)  # Janela de 0.5 segundos
        self.overlap_audio = int(0.25 * sfreq_audio)     # 50% de sobreposição
        
    def _preprocess_audio(self, audio_data):
        """
        Pré-processa os dados de áudio.
        
        Args:
            audio_data (np.ndarray): Dados de áudio (n_samples,)
            
        Returns:
            tuple: (filtered_audio, envelope)
        """
        # Filtro passa-banda para frequências de ronco
        nyquist = self.sfreq_audio / 2.0
        low = self.snore_frequency_range[0] / nyquist
        high = min(self.snore_frequency_range[1] / nyquist, 0.99)
        b, a = butter(4, [low, high], btype='band')
        filtered_audio = filtfilt(b, a, audio_data)
        
        # Envelope do áudio
        envelope = np.abs(filtered_audio)
        
        # Suavização do envelope
        window_size = int(0.05 * self.sfreq_audio)  # 50ms
        envelope = np.convolve(envelope, np.ones(window_size)/window_size, mode='same')
        
        return filtered_audio, envelope
    
    def _preprocess_flow(self, flow_data):
        """
        Pré-processa os dados de fluxo respiratório.
        
        Args:
            flow_data (np.ndarray): Dados de fluxo respiratório
            
        Returns:
            np.ndarray: Fluxo filtrado
        """
        # Filtro passa-banda para fluxo respiratório
        nyquist = self.sfreq_flow / 2.0
        low = 0.1 / nyquist
        high = 5.0 / nyquist
        b, a = butter(4, [low, high], btype='band')
        filtered_flow = filtfilt(b, a, flow_data)
        
        return filtered_flow
    
    def _analyze_spectral_characteristics(self, audio_segment):
        """
        Analisa características espectrais de um segmento de áudio.
        
        Args:
            audio_segment (np.ndarray): Segmento de áudio
            
        Returns:
            tuple: (is_snore_like, dominant_frequency, spectral_power)
        """
        if len(audio_segment) < self.window_size_audio:
            return False, 0.0, 0.0
        
        # Calcular espectrograma
        frequencies, times, Sxx = spectrogram(
            audio_segment,
            fs=self.sfreq_audio,
            window='hann',
            nperseg=min(self.window_size_audio, len(audio_segment)),
            noverlap=self.overlap_audio
        )
        
        # Encontrar índices da faixa de frequência do ronco
        snore_freq_idx = np.where(
            (frequencies >= self.snore_frequency_range[0]) & 
            (frequencies <= self.snore_frequency_range[1])
        )[0]
        
        if len(snore_freq_idx) == 0:
            return False, 0.0, 0.0
        
        # Calcular potência espectral na faixa do ronco
        snore_power = np.mean(Sxx[snore_freq_idx, :])
        total_power = np.mean(Sxx)
        
        # Calcular frequência dominante
        mean_spectrum = np.mean(Sxx, axis=1)
        snore_spectrum = mean_spectrum[snore_freq_idx]
        dominant_freq_idx = np.argmax(snore_spectrum)
        dominant_frequency = frequencies[snore_freq_idx[dominant_freq_idx]]
        
        # Verificar se há picos espectrais característicos do ronco
        spectral_ratio = snore_power / (total_power + 1e-10)
        is_snore_like = spectral_ratio > self.spectral_peak_threshold
        
        return is_snore_like, dominant_frequency, snore_power
    
    def _correlate_with_breathing(self, snore_candidates, flow_data):
        """
        Correlaciona candidatos a ronco com padrões respiratórios.
        
        Args:
            snore_candidates (list): Lista de candidatos a ronco
            flow_data (np.ndarray): Dados de fluxo respiratório
            
        Returns:
            list: Candidatos validados
        """
        validated_snores = []
        
        # Redimensionar flow_data se necessário
        flow_duration = len(flow_data) / self.sfreq_flow
        
        for start_time, end_time, characteristics in snore_candidates:
            # Verificar se o tempo está dentro do range do fluxo
            if end_time > flow_duration:
                continue
            
            # Converter para índices do fluxo
            start_idx_flow = int(start_time * self.sfreq_flow)
            end_idx_flow = int(end_time * self.sfreq_flow)
            
            if end_idx_flow < len(flow_data):
                flow_segment = flow_data[start_idx_flow:end_idx_flow]
                
                # Verificar se há fluxo respiratório durante o ronco
                flow_amplitude = np.std(flow_segment)
                flow_mean = np.mean(np.abs(flow_segment))
                
                # Ronco geralmente ocorre durante inspiração/expiração
                if flow_amplitude > 0.1 and flow_mean > 0.05:  # Thresholds empíricos
                    validated_snores.append((start_time, end_time, characteristics))
                # Aceitar também se as características espectrais forem muito fortes
                elif characteristics.get('spectral_power', 0) > 2 * self.amplitude_threshold_factor:
                    validated_snores.append((start_time, end_time, characteristics))
        
        return validated_snores
    
    def _detect_audio_events(self, audio_envelope, filtered_audio):
        """
        Detecta eventos de ronco baseado no áudio.
        
        Args:
            audio_envelope (np.ndarray): Envelope do áudio
            filtered_audio (np.ndarray): Áudio filtrado
            
        Returns:
            list: Lista de candidatos a ronco
        """
        # Calcular threshold baseado na atividade de fundo
        background_level = np.percentile(audio_envelope, 20)  # 20º percentil como fundo
        threshold = background_level + self.amplitude_threshold_factor * np.std(audio_envelope)
        
        # Encontrar regiões acima do threshold
        above_threshold = audio_envelope > threshold
        
        snore_candidates = []
        in_event = False
        start_idx = None
        
        for i, is_above in enumerate(above_threshold):
            if is_above and not in_event:
                start_idx = i
                in_event = True
            elif not is_above and in_event:
                end_idx = i
                duration = (end_idx - start_idx) / self.sfreq_audio
                
                # Verificar duração
                if self.min_duration <= duration <= self.max_duration:
                    # Analisar características espectrais
                    audio_segment = filtered_audio[start_idx:end_idx]
                    is_snore_like, dominant_freq, spectral_power = self._analyze_spectral_characteristics(audio_segment)
                    
                    if is_snore_like:
                        start_time = start_idx / self.sfreq_audio
                        end_time = end_idx / self.sfreq_audio
                        
                        characteristics = {
                            'dominant_frequency': dominant_freq,
                            'spectral_power': spectral_power,
                            'duration': duration,
                            'amplitude': np.max(audio_envelope[start_idx:end_idx])
                        }
                        
                        snore_candidates.append((start_time, end_time, characteristics))
                
                in_event = False
        
        # Verificar último evento
        if in_event and start_idx is not None:
            end_idx = len(above_threshold)
            duration = (end_idx - start_idx) / self.sfreq_audio
            if self.min_duration <= duration <= self.max_duration:
                audio_segment = filtered_audio[start_idx:end_idx]
                is_snore_like, dominant_freq, spectral_power = self._analyze_spectral_characteristics(audio_segment)
                
                if is_snore_like:
                    start_time = start_idx / self.sfreq_audio
                    end_time = end_idx / self.sfreq_audio
                    
                    characteristics = {
                        'dominant_frequency': dominant_freq,
                        'spectral_power': spectral_power,
                        'duration': duration,
                        'amplitude': np.max(audio_envelope[start_idx:end_idx])
                    }
                    
                    snore_candidates.append((start_time, end_time, characteristics))
        
        return snore_candidates
    
    def detect_snore(self, audio_data, flow_data=None):
        """
        Detecta eventos de ronco nos dados de polissonografia.
        
        Args:
            audio_data (np.ndarray): Dados de áudio/microfone
            flow_data (np.ndarray, optional): Dados de fluxo respiratório para correlação
            
        Returns:
            dict: Dicionário com resultados da detecção
        """
        # Pré-processamento do áudio
        filtered_audio, audio_envelope = self._preprocess_audio(audio_data)
        
        # Detectar candidatos a ronco baseado no áudio
        snore_candidates = self._detect_audio_events(audio_envelope, filtered_audio)
        
        # Correlacionar com fluxo respiratório se disponível
        validated_snores = snore_candidates
        if flow_data is not None:
            filtered_flow = self._preprocess_flow(flow_data)
            validated_snores = self._correlate_with_breathing(snore_candidates, filtered_flow)
        
        # Calcular estatísticas
        total_snore_time = sum(end - start for start, end, _ in validated_snores)
        
        # Classificar intensidade dos roncos
        light_snores = []
        moderate_snores = []
        loud_snores = []
        
        for start, end, char in validated_snores:
            amplitude = char.get('amplitude', 0)
            if amplitude < np.percentile([c.get('amplitude', 0) for _, _, c in validated_snores], 33):
                light_snores.append((start, end, char))
            elif amplitude < np.percentile([c.get('amplitude', 0) for _, _, c in validated_snores], 67):
                moderate_snores.append((start, end, char))
            else:
                loud_snores.append((start, end, char))
        
        results = {
            'snore_events': validated_snores,
            'total_events': len(validated_snores),
            'total_snore_time': total_snore_time,
            'light_snores': light_snores,
            'moderate_snores': moderate_snores,
            'loud_snores': loud_snores,
            'audio_envelope': audio_envelope,
            'filtered_audio': filtered_audio
        }
        
        return results
    
    def create_snore_labels(self, total_samples, snore_results):
        """
        Cria um vetor de rótulos para os eventos de ronco detectados.
        
        Args:
            total_samples (int): Número total de amostras
            snore_results (dict): Resultados da detecção de ronco
            
        Returns:
            np.ndarray: Vetor de rótulos (0 = NoSnore, 1 = Snore)
        """
        labels = np.zeros(total_samples, dtype=np.int32)
        
        for start_time, end_time, _ in snore_results['snore_events']:
            start_idx = int(start_time * self.sfreq_audio)
            end_idx = int(end_time * self.sfreq_audio)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 1  # Snore
        
        return labels
    
    def calculate_snore_index(self, snore_results, total_sleep_time_hours):
        """
        Calcula o índice de ronco por hora.
        
        Args:
            snore_results (dict): Resultados da detecção de ronco
            total_sleep_time_hours (float): Tempo total de sono em horas
            
        Returns:
            float: Índice de ronco por hora
        """
        if total_sleep_time_hours <= 0:
            return 0.0
        
        return snore_results['total_events'] / total_sleep_time_hours

# Exemplo de uso
if __name__ == "__main__":
    print("--- Testando SnoreDetector ---")
    
    # Dados simulados
    sfreq_audio = 1000
    sfreq_flow = 25
    duration = 300  # 5 minutos
    total_samples_audio = int(sfreq_audio * duration)
    total_samples_flow = int(sfreq_flow * duration)
    
    # Simular dados de áudio e fluxo
    np.random.seed(42)
    audio_data = np.random.randn(total_samples_audio) * 0.1  # Ruído de fundo
    flow_data = np.sin(2 * np.pi * 0.3 * np.arange(total_samples_flow) / sfreq_flow)  # Respiração ~0.3 Hz
    flow_data += np.random.randn(total_samples_flow) * 0.1
    
    # Simular eventos de ronco
    # Ronco 1: aos 60-63 segundos
    start_idx1 = int(60 * sfreq_audio)
    end_idx1 = int(63 * sfreq_audio)
    t_snore1 = np.arange(end_idx1 - start_idx1) / sfreq_audio
    # Simular som de ronco com frequências características (100-500 Hz)
    snore_sound1 = (0.5 * np.sin(2 * np.pi * 150 * t_snore1) + 
                   0.3 * np.sin(2 * np.pi * 300 * t_snore1) +
                   0.2 * np.random.randn(len(t_snore1)))
    audio_data[start_idx1:end_idx1] += snore_sound1
    
    # Ronco 2: aos 180-182 segundos (mais intenso)
    start_idx2 = int(180 * sfreq_audio)
    end_idx2 = int(182 * sfreq_audio)
    t_snore2 = np.arange(end_idx2 - start_idx2) / sfreq_audio
    snore_sound2 = (0.8 * np.sin(2 * np.pi * 200 * t_snore2) + 
                   0.5 * np.sin(2 * np.pi * 400 * t_snore2) +
                   0.3 * np.random.randn(len(t_snore2)))
    audio_data[start_idx2:end_idx2] += snore_sound2
    
    # Ronco 3: aos 240-241 segundos (leve)
    start_idx3 = int(240 * sfreq_audio)
    end_idx3 = int(241 * sfreq_audio)
    t_snore3 = np.arange(end_idx3 - start_idx3) / sfreq_audio
    snore_sound3 = (0.3 * np.sin(2 * np.pi * 120 * t_snore3) + 
                   0.2 * np.sin(2 * np.pi * 250 * t_snore3) +
                   0.1 * np.random.randn(len(t_snore3)))
    audio_data[start_idx3:end_idx3] += snore_sound3
    
    # Criar detector
    detector = SnoreDetector(sfreq_audio=sfreq_audio, sfreq_flow=sfreq_flow)
    
    # Detectar ronco
    snore_results = detector.detect_snore(audio_data, flow_data)
    
    print(f"Eventos de ronco detectados: {snore_results['total_events']}")
    print(f"Tempo total de ronco: {snore_results['total_snore_time']:.2f} segundos")
    print(f"Roncos leves: {len(snore_results['light_snores'])}")
    print(f"Roncos moderados: {len(snore_results['moderate_snores'])}")
    print(f"Roncos altos: {len(snore_results['loud_snores'])}")
    
    for i, (start, end, char) in enumerate(snore_results['snore_events']):
        print(f"  Ronco {i+1}: {start:.1f}s - {end:.1f}s")
        print(f"    Duração: {char['duration']:.2f}s")
        print(f"    Frequência dominante: {char['dominant_frequency']:.1f} Hz")
        print(f"    Potência espectral: {char['spectral_power']:.2f}")
        print(f"    Amplitude: {char['amplitude']:.2f}")
    
    # Criar vetor de rótulos
    snore_labels = detector.create_snore_labels(total_samples_audio, snore_results)
    print(f"Amostras marcadas como ronco: {np.sum(snore_labels == 1)}")
    
    # Calcular índice de ronco
    sleep_time_hours = duration / 3600  # Converter para horas
    snore_index = detector.calculate_snore_index(snore_results, sleep_time_hours)
    print(f"Índice de Ronco: {snore_index:.1f} eventos/hora")
    
    print("--- Teste SnoreDetector concluído ---")