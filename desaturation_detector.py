# -*- coding: utf-8 -*-
"""
Módulo para detecção de dessaturações de oxigênio baseado nas diretrizes da AASM.
"""

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.ndimage import uniform_filter1d

class DesaturationDetector:
    def __init__(self, sfreq=10, min_drop=3.0, min_duration=10.0, 
                 baseline_window=120, recovery_threshold=1.0,
                 artifact_threshold=20.0, min_spo2=70.0, max_spo2=100.0):
        """
        Inicializa o detector de dessaturações de oxigênio.
        
        Args:
            sfreq (float): Frequência de amostragem da SpO2 em Hz
            min_drop (float): Queda mínima na SpO2 em % (AASM: 3%)
            min_duration (float): Duração mínima da dessaturação em segundos (AASM: 10s)
            baseline_window (int): Janela para cálculo da linha de base em segundos (AASM: 120s)
            recovery_threshold (float): Threshold para considerar recuperação em %
            artifact_threshold (float): Threshold para detectar artefatos (quedas muito grandes)
            min_spo2 (float): SpO2 mínima fisiologicamente plausível
            max_spo2 (float): SpO2 máxima fisiologicamente plausível
        """
        self.sfreq = sfreq
        self.min_drop = min_drop
        self.min_duration = min_duration
        self.baseline_window = baseline_window
        self.recovery_threshold = recovery_threshold
        self.artifact_threshold = artifact_threshold
        self.min_spo2 = min_spo2
        self.max_spo2 = max_spo2
        
        # Parâmetros para processamento
        self.baseline_samples = int(baseline_window * sfreq)
        self.min_duration_samples = int(min_duration * sfreq)
        
    def _preprocess_spo2(self, spo2_data):
        """
        Pré-processa os dados de SpO2.
        
        Args:
            spo2_data (np.ndarray): Dados de SpO2 (n_samples,)
            
        Returns:
            tuple: (filtered_spo2, artifact_mask)
        """
        # Remover valores fora da faixa fisiológica
        valid_mask = (spo2_data >= self.min_spo2) & (spo2_data <= self.max_spo2)
        
        # Interpolar valores inválidos
        filtered_spo2 = np.copy(spo2_data)
        if not np.all(valid_mask):
            valid_indices = np.where(valid_mask)[0]
            invalid_indices = np.where(~valid_mask)[0]
            
            if len(valid_indices) > 1:
                filtered_spo2[invalid_indices] = np.interp(
                    invalid_indices, valid_indices, spo2_data[valid_indices]
                )
        
        # Filtro passa-baixa para suavizar
        if len(filtered_spo2) > 10:
            nyquist = self.sfreq / 2
            cutoff = min(0.5, nyquist * 0.8)  # 0.5 Hz ou 80% da Nyquist
            b, a = butter(2, cutoff / nyquist, btype='low')
            filtered_spo2 = filtfilt(b, a, filtered_spo2)
        
        # Detectar artefatos (mudanças muito abruptas)
        if len(filtered_spo2) > 1:
            diff_spo2 = np.abs(np.diff(filtered_spo2))
            artifact_mask = np.zeros_like(filtered_spo2, dtype=bool)
            artifact_mask[1:] = diff_spo2 > self.artifact_threshold
            artifact_mask[:-1] |= diff_spo2 > self.artifact_threshold
        else:
            artifact_mask = np.zeros_like(filtered_spo2, dtype=bool)
        
        return filtered_spo2, artifact_mask
    
    def _calculate_baseline(self, spo2_data, artifact_mask):
        """
        Calcula a linha de base adaptativa da SpO2.
        
        Args:
            spo2_data (np.ndarray): Dados de SpO2 filtrados
            artifact_mask (np.ndarray): Máscara de artefatos
            
        Returns:
            np.ndarray: Linha de base adaptativa
        """
        baseline = np.zeros_like(spo2_data)
        half_window = self.baseline_samples // 2
        
        for i in range(len(spo2_data)):
            start_idx = max(0, i - half_window)
            end_idx = min(len(spo2_data), i + half_window)
            
            # Usar apenas dados sem artefatos para calcular baseline
            window_data = spo2_data[start_idx:end_idx]
            window_artifacts = artifact_mask[start_idx:end_idx]
            
            clean_data = window_data[~window_artifacts]
            
            if len(clean_data) > 0:
                # Usar percentil 90 como baseline (valores altos, estáveis)
                baseline[i] = np.percentile(clean_data, 90)
            else:
                # Fallback se todos os dados forem artefatos
                baseline[i] = np.mean(window_data) if len(window_data) > 0 else 95.0
        
        # Suavizar a linha de base
        if len(baseline) > 10:
            window_length = min(int(30 * self.sfreq), len(baseline))  # 30 segundos
            if window_length % 2 == 0:
                window_length -= 1
            if window_length >= 3:
                baseline = savgol_filter(baseline, window_length, 2)
        
        return baseline
    
    def _detect_desaturation_events(self, spo2_data, baseline, artifact_mask):
        """
        Detecta eventos de dessaturação.
        
        Args:
            spo2_data (np.ndarray): Dados de SpO2 filtrados
            baseline (np.ndarray): Linha de base adaptativa
            artifact_mask (np.ndarray): Máscara de artefatos
            
        Returns:
            list: Lista de dessaturações como (start_time, end_time, nadir_time, drop_magnitude, nadir_value)
        """
        # Calcular queda relativa à linha de base
        spo2_drop = baseline - spo2_data
        
        # Identificar regiões com queda significativa
        significant_drop = (spo2_drop >= self.min_drop) & (~artifact_mask)
        
        desaturations = []
        in_desaturation = False
        start_idx = None
        nadir_idx = None
        max_drop = 0
        
        for i, is_drop in enumerate(significant_drop):
            if is_drop and not in_desaturation:
                # Início de uma dessaturação
                start_idx = i
                nadir_idx = i
                max_drop = spo2_drop[i]
                in_desaturation = True
                
            elif is_drop and in_desaturation:
                # Continuação da dessaturação, atualizar nadir
                if spo2_drop[i] > max_drop:
                    max_drop = spo2_drop[i]
                    nadir_idx = i
                    
            elif not is_drop and in_desaturation:
                # Possível fim da dessaturação, verificar recuperação
                recovery_level = baseline[nadir_idx] - self.recovery_threshold
                
                if spo2_data[i] >= recovery_level:
                    # Recuperação confirmada
                    end_idx = i
                    duration_samples = end_idx - start_idx
                    
                    # Verificar duração mínima
                    if duration_samples >= self.min_duration_samples:
                        start_time = start_idx / self.sfreq
                        end_time = end_idx / self.sfreq
                        nadir_time = nadir_idx / self.sfreq
                        nadir_value = spo2_data[nadir_idx]
                        
                        desaturations.append((
                            start_time, end_time, nadir_time, max_drop, nadir_value
                        ))
                    
                    in_desaturation = False
                    max_drop = 0
        
        # Verificar última dessaturação se ainda ativa
        if in_desaturation and start_idx is not None:
            end_idx = len(spo2_data) - 1
            duration_samples = end_idx - start_idx
            
            if duration_samples >= self.min_duration_samples:
                start_time = start_idx / self.sfreq
                end_time = end_idx / self.sfreq
                nadir_time = nadir_idx / self.sfreq
                nadir_value = spo2_data[nadir_idx]
                
                desaturations.append((
                    start_time, end_time, nadir_time, max_drop, nadir_value
                ))
        
        return desaturations
    
    def _classify_desaturations(self, desaturations):
        """
        Classifica dessaturações por severidade.
        
        Args:
            desaturations (list): Lista de dessaturações
            
        Returns:
            dict: Dessaturações classificadas por severidade
        """
        mild_desaturations = []      # 3-4% drop
        moderate_desaturations = []  # 5-9% drop
        severe_desaturations = []    # ≥10% drop
        
        for desat in desaturations:
            start_time, end_time, nadir_time, drop_magnitude, nadir_value = desat
            
            if drop_magnitude < 5.0:
                mild_desaturations.append(desat)
            elif drop_magnitude < 10.0:
                moderate_desaturations.append(desat)
            else:
                severe_desaturations.append(desat)
        
        return {
            'mild': mild_desaturations,
            'moderate': moderate_desaturations,
            'severe': severe_desaturations
        }
    
    def _calculate_time_below_thresholds(self, spo2_data):
        """
        Calcula tempo abaixo de diferentes thresholds de SpO2.
        
        Args:
            spo2_data (np.ndarray): Dados de SpO2 filtrados
            
        Returns:
            dict: Tempo abaixo de diferentes thresholds
        """
        thresholds = [90, 85, 80, 75]
        time_below = {}
        
        for threshold in thresholds:
            below_threshold = spo2_data < threshold
            time_seconds = np.sum(below_threshold) / self.sfreq
            time_percentage = 100 * np.sum(below_threshold) / len(spo2_data)
            
            time_below[f'below_{threshold}'] = {
                'time_seconds': time_seconds,
                'time_percentage': time_percentage
            }
        
        return time_below
    
    def detect_desaturations(self, spo2_data, pulse_rate_data=None):
        """
        Detecta dessaturações de oxigênio nos dados de polissonografia.
        
        Args:
            spo2_data (np.ndarray): Dados de SpO2
            pulse_rate_data (np.ndarray, optional): Dados de frequência de pulso para validação
            
        Returns:
            dict: Dicionário com resultados da detecção
        """
        # Pré-processamento
        filtered_spo2, artifact_mask = self._preprocess_spo2(spo2_data)
        
        # Calcular linha de base
        baseline = self._calculate_baseline(filtered_spo2, artifact_mask)
        
        # Detectar dessaturações
        desaturations = self._detect_desaturation_events(filtered_spo2, baseline, artifact_mask)
        
        # Classificar por severidade
        classified_desaturations = self._classify_desaturations(desaturations)
        
        # Calcular tempo abaixo de thresholds
        time_below_thresholds = self._calculate_time_below_thresholds(filtered_spo2)
        
        # Calcular estatísticas
        spo2_stats = {
            'mean': np.mean(filtered_spo2[~artifact_mask]),
            'median': np.median(filtered_spo2[~artifact_mask]),
            'min': np.min(filtered_spo2[~artifact_mask]),
            'max': np.max(filtered_spo2[~artifact_mask]),
            'std': np.std(filtered_spo2[~artifact_mask])
        }
        
        # Validar com frequência de pulso se disponível
        validated_desaturations = desaturations
        if pulse_rate_data is not None:
            validated_desaturations = self._validate_with_pulse_rate(
                desaturations, pulse_rate_data, artifact_mask
            )
        
        results = {
            'desaturations': validated_desaturations,
            'classified_desaturations': classified_desaturations,
            'total_events': len(validated_desaturations),
            'time_below_thresholds': time_below_thresholds,
            'spo2_statistics': spo2_stats,
            'baseline': baseline,
            'filtered_spo2': filtered_spo2,
            'artifact_mask': artifact_mask,
            'artifact_percentage': 100 * np.sum(artifact_mask) / len(artifact_mask)
        }
        
        return results
    
    def _validate_with_pulse_rate(self, desaturations, pulse_rate_data, artifact_mask):
        """
        Valida dessaturações com dados de frequência de pulso.
        
        Args:
            desaturations (list): Lista de dessaturações
            pulse_rate_data (np.ndarray): Dados de frequência de pulso
            artifact_mask (np.ndarray): Máscara de artefatos
            
        Returns:
            list: Dessaturações validadas
        """
        validated = []
        
        # Ajustar tamanho se necessário
        min_length = min(len(pulse_rate_data), len(artifact_mask))
        pulse_rate_data = pulse_rate_data[:min_length]
        pulse_artifact_mask = artifact_mask[:min_length]
        
        for desat in desaturations:
            start_time, end_time, nadir_time, drop_magnitude, nadir_value = desat
            
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            
            # Verificar se há dados de pulso válidos durante a dessaturação
            if end_idx < len(pulse_rate_data):
                pulse_segment = pulse_rate_data[start_idx:end_idx]
                pulse_artifacts = pulse_artifact_mask[start_idx:end_idx]
                
                valid_pulse = pulse_segment[~pulse_artifacts]
                
                # Se há dados de pulso válidos, aceitar a dessaturação
                if len(valid_pulse) > 0:
                    # Verificar se a frequência de pulso está em faixa razoável
                    mean_pulse = np.mean(valid_pulse)
                    if 40 <= mean_pulse <= 200:  # Faixa fisiológica
                        validated.append(desat)
                # Se não há dados de pulso, aceitar baseado apenas na SpO2
                else:
                    validated.append(desat)
            else:
                # Se não há dados de pulso suficientes, aceitar
                validated.append(desat)
        
        return validated
    
    def create_desaturation_labels(self, total_samples, desaturation_results):
        """
        Cria um vetor de rótulos para as dessaturações detectadas.
        
        Args:
            total_samples (int): Número total de amostras
            desaturation_results (dict): Resultados da detecção de dessaturações
            
        Returns:
            np.ndarray: Vetor de rótulos (0 = NoDesaturation, 1 = Desaturation)
        """
        labels = np.zeros(total_samples, dtype=np.int32)
        
        for start_time, end_time, _, _, _ in desaturation_results['desaturations']:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 1  # Desaturation
        
        return labels
    
    def calculate_desaturation_index(self, desaturation_results, total_sleep_time_hours):
        """
        Calcula o índice de dessaturação por hora.
        
        Args:
            desaturation_results (dict): Resultados da detecção de dessaturações
            total_sleep_time_hours (float): Tempo total de sono em horas
            
        Returns:
            float: Índice de dessaturação por hora
        """
        if total_sleep_time_hours <= 0:
            return 0.0
        
        return desaturation_results['total_events'] / total_sleep_time_hours

# Exemplo de uso
if __name__ == "__main__":
    print("--- Testando DesaturationDetector ---")
    
    # Dados simulados
    sfreq = 10  # 10 Hz para SpO2
    duration = 600  # 10 minutos
    total_samples = int(sfreq * duration)
    
    # Simular dados de SpO2 e frequência de pulso
    np.random.seed(42)
    
    # SpO2 basal em torno de 96%
    spo2_baseline = 96.0
    spo2_data = spo2_baseline + np.random.randn(total_samples) * 0.5
    
    # Simular dessaturações
    # Dessaturação 1: aos 120-150 segundos (queda de 5%)
    start_idx1 = int(120 * sfreq)
    end_idx1 = int(150 * sfreq)
    desat_profile1 = np.linspace(0, -5, (end_idx1 - start_idx1) // 2)
    desat_profile1 = np.concatenate([desat_profile1, desat_profile1[::-1]])
    if len(desat_profile1) != (end_idx1 - start_idx1):
        desat_profile1 = np.resize(desat_profile1, end_idx1 - start_idx1)
    spo2_data[start_idx1:end_idx1] += desat_profile1
    
    # Dessaturação 2: aos 300-320 segundos (queda de 8%)
    start_idx2 = int(300 * sfreq)
    end_idx2 = int(320 * sfreq)
    desat_profile2 = np.linspace(0, -8, (end_idx2 - start_idx2) // 2)
    desat_profile2 = np.concatenate([desat_profile2, desat_profile2[::-1]])
    if len(desat_profile2) != (end_idx2 - start_idx2):
        desat_profile2 = np.resize(desat_profile2, end_idx2 - start_idx2)
    spo2_data[start_idx2:end_idx2] += desat_profile2
    
    # Dessaturação 3: aos 450-465 segundos (queda de 12% - severa)
    start_idx3 = int(450 * sfreq)
    end_idx3 = int(465 * sfreq)
    desat_profile3 = np.linspace(0, -12, (end_idx3 - start_idx3) // 2)
    desat_profile3 = np.concatenate([desat_profile3, desat_profile3[::-1]])
    if len(desat_profile3) != (end_idx3 - start_idx3):
        desat_profile3 = np.resize(desat_profile3, end_idx3 - start_idx3)
    spo2_data[start_idx3:end_idx3] += desat_profile3
    
    # Simular alguns artefatos
    artifact_indices = [int(60 * sfreq), int(240 * sfreq), int(500 * sfreq)]
    for idx in artifact_indices:
        if idx < len(spo2_data):
            spo2_data[idx] = 50  # Artefato óbvio
    
    # Simular frequência de pulso
    pulse_rate_data = 70 + np.random.randn(total_samples) * 5
    
    # Criar detector
    detector = DesaturationDetector(sfreq=sfreq)
    
    # Detectar dessaturações
    desat_results = detector.detect_desaturations(spo2_data, pulse_rate_data)
    
    print(f"Dessaturações detectadas: {desat_results['total_events']}")
    print(f"Artefatos: {desat_results['artifact_percentage']:.1f}% dos dados")
    
    print(f"\nEstatísticas da SpO2:")
    stats = desat_results['spo2_statistics']
    print(f"  Média: {stats['mean']:.1f}%")
    print(f"  Mediana: {stats['median']:.1f}%")
    print(f"  Mínima: {stats['min']:.1f}%")
    print(f"  Máxima: {stats['max']:.1f}%")
    
    print(f"\nDessaturações por severidade:")
    classified = desat_results['classified_desaturations']
    print(f"  Leves (3-4%): {len(classified['mild'])}")
    print(f"  Moderadas (5-9%): {len(classified['moderate'])}")
    print(f"  Severas (≥10%): {len(classified['severe'])}")
    
    print(f"\nDetalhes das dessaturações:")
    for i, (start, end, nadir_time, drop, nadir_value) in enumerate(desat_results['desaturations']):
        print(f"  Dessaturação {i+1}: {start:.1f}s - {end:.1f}s")
        print(f"    Queda: {drop:.1f}% (nadir: {nadir_value:.1f}% aos {nadir_time:.1f}s)")
    
    print(f"\nTempo abaixo de thresholds:")
    time_below = desat_results['time_below_thresholds']
    for threshold, data in time_below.items():
        print(f"  {threshold}: {data['time_seconds']:.1f}s ({data['time_percentage']:.1f}%)")
    
    # Criar vetor de rótulos
    desat_labels = detector.create_desaturation_labels(total_samples, desat_results)
    print(f"\nAmostras marcadas como dessaturação: {np.sum(desat_labels)}")
    print(f"Porcentagem de dessaturação: {100 * np.sum(desat_labels) / total_samples:.2f}%")
    
    # Calcular índice de dessaturação
    sleep_time_hours = duration / 3600
    desat_index = detector.calculate_desaturation_index(desat_results, sleep_time_hours)
    print(f"Índice de dessaturação: {desat_index:.1f} eventos/hora")
    
    print("--- Teste DesaturationDetector concluído ---")