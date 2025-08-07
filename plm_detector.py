# -*- coding: utf-8 -*-
"""
Módulo para detecção de Movimentos Periódicos de Membros (PLMs) baseado nas diretrizes da AASM.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from collections import defaultdict

class PLMDetector:
    def __init__(self, sfreq=128, min_amplitude=8.0, min_duration=0.5, max_duration=10.0,
                 min_interval=5.0, max_interval=90.0, min_sequence_length=4):
        """
        Inicializa o detector de PLMs.
        
        Args:
            sfreq (float): Frequência de amostragem em Hz
            min_amplitude (float): Amplitude mínima em μV acima da linha de base (AASM: 8μV)
            min_duration (float): Duração mínima do movimento em segundos (AASM: 0.5s)
            max_duration (float): Duração máxima do movimento em segundos (AASM: 10s)
            min_interval (float): Intervalo mínimo entre movimentos em segundos (AASM: 5s)
            max_interval (float): Intervalo máximo entre movimentos em segundos (AASM: 90s)
            min_sequence_length (int): Número mínimo de movimentos para formar uma série (AASM: 4)
        """
        self.sfreq = sfreq
        self.min_amplitude = min_amplitude
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_interval = min_interval
        self.max_interval = max_interval
        self.min_sequence_length = min_sequence_length
        
        # Parâmetros para detecção de linha de base
        self.baseline_window = int(30 * sfreq)  # Janela de 30 segundos para linha de base
        
    def _preprocess_emg(self, emg_data):
        """
        Pré-processa os dados de EMG das pernas.
        
        Args:
            emg_data (np.ndarray): Dados de EMG (n_samples,)
            
        Returns:
            tuple: (filtered_emg, rectified_emg, baseline)
        """
        # Filtro passa-banda 10-100 Hz para EMG
        nyquist = self.sfreq / 2.0
        low = 10.0 / nyquist
        high = min(100.0 / nyquist, 0.99) # Limitar a 0.99 para garantir que seja menor que 1
        b, a = butter(4, [low, high], btype='band')
        filtered_emg = filtfilt(b, a, emg_data)
        
        # Retificação
        rectified_emg = np.abs(filtered_emg)
        
        # Calcular linha de base adaptativa
        baseline = self._calculate_adaptive_baseline(rectified_emg)
        
        return filtered_emg, rectified_emg, baseline
    
    def _calculate_adaptive_baseline(self, rectified_emg):
        """
        Calcula linha de base adaptativa usando janelas deslizantes.
        
        Args:
            rectified_emg (np.ndarray): EMG retificado
            
        Returns:
            np.ndarray: Linha de base adaptativa
        """
        baseline = np.zeros_like(rectified_emg)
        half_window = self.baseline_window // 2
        
        for i in range(len(rectified_emg)):
            start_idx = max(0, i - half_window)
            end_idx = min(len(rectified_emg), i + half_window)
            
            # Usar percentil 10 como linha de base (atividade mínima)
            baseline[i] = np.percentile(rectified_emg[start_idx:end_idx], 10)
        
        return baseline
    
    def _detect_individual_movements(self, rectified_emg, baseline):
        """
        Detecta movimentos individuais de membros.
        
        Args:
            rectified_emg (np.ndarray): EMG retificado
            baseline (np.ndarray): Linha de base adaptativa
            
        Returns:
            list: Lista de movimentos como (start_time, end_time, peak_amplitude)
        """
        # Calcular sinal acima da linha de base
        above_baseline = rectified_emg - baseline
        
        # Threshold para detecção
        threshold = self.min_amplitude
        
        # Encontrar regiões acima do threshold
        above_threshold = above_baseline > threshold
        
        movements = []
        in_movement = False
        start_idx = None
        
        for i, is_above in enumerate(above_threshold):
            if is_above and not in_movement:
                # Início de um movimento
                start_idx = i
                in_movement = True
            elif not is_above and in_movement:
                # Fim de um movimento
                end_idx = i
                duration = (end_idx - start_idx) / self.sfreq
                
                # Verificar duração
                if self.min_duration <= duration <= self.max_duration:
                    # Calcular amplitude de pico
                    peak_amplitude = np.max(above_baseline[start_idx:end_idx])
                    
                    start_time = start_idx / self.sfreq
                    end_time = end_idx / self.sfreq
                    
                    movements.append((start_time, end_time, peak_amplitude))
                
                in_movement = False
        
        # Verificar se o último movimento ainda está ativo
        if in_movement and start_idx is not None:
            end_idx = len(above_threshold)
            duration = (end_idx - start_idx) / self.sfreq
            if self.min_duration <= duration <= self.max_duration:
                peak_amplitude = np.max(above_baseline[start_idx:end_idx])
                start_time = start_idx / self.sfreq
                end_time = end_idx / self.sfreq
                movements.append((start_time, end_time, peak_amplitude))
        
        return movements
    
    def _identify_periodic_sequences(self, movements):
        """
        Identifica sequências periódicas de movimentos.
        
        Args:
            movements (list): Lista de movimentos individuais
            
        Returns:
            tuple: (plm_sequences, isolated_movements)
        """
        if len(movements) < self.min_sequence_length:
            return [], movements
        
        plm_sequences = []
        isolated_movements = []
        
        # Calcular intervalos entre movimentos
        intervals = []
        for i in range(1, len(movements)):
            interval = movements[i][0] - movements[i-1][1]  # Do fim do anterior ao início do atual
            intervals.append(interval)
        
        # Encontrar sequências de movimentos com intervalos apropriados
        current_sequence = [movements[0]]
        
        for i, interval in enumerate(intervals):
            if self.min_interval <= interval <= self.max_interval:
                # Intervalo válido, adicionar à sequência atual
                current_sequence.append(movements[i+1])
            else:
                # Intervalo inválido, finalizar sequência atual
                if len(current_sequence) >= self.min_sequence_length:
                    plm_sequences.append(current_sequence)
                else:
                    isolated_movements.extend(current_sequence)
                
                # Iniciar nova sequência
                current_sequence = [movements[i+1]]
        
        # Verificar a última sequência
        if len(current_sequence) >= self.min_sequence_length:
            plm_sequences.append(current_sequence)
        else:
            isolated_movements.extend(current_sequence)
        
        return plm_sequences, isolated_movements
    
    def _check_bilateral_movements(self, movements_leg1, movements_leg2):
        """
        Verifica movimentos bilaterais e os combina apropriadamente.
        
        Args:
            movements_leg1 (list): Movimentos da perna 1
            movements_leg2 (list): Movimentos da perna 2
            
        Returns:
            list: Lista combinada de movimentos
        """
        all_movements = []
        
        # Adicionar movimentos da perna 1
        for start, end, amplitude in movements_leg1:
            all_movements.append((start, end, amplitude, 'leg1'))
        
        # Adicionar movimentos da perna 2
        for start, end, amplitude in movements_leg2:
            all_movements.append((start, end, amplitude, 'leg2'))
        
        # Ordenar por tempo de início
        all_movements.sort(key=lambda x: x[0])
        
        # Combinar movimentos simultâneos (dentro de 0.5s)
        combined_movements = []
        i = 0
        
        while i < len(all_movements):
            current_movement = all_movements[i]
            start1, end1, amp1, leg1 = current_movement
            
            # Verificar se há movimento simultâneo na outra perna
            j = i + 1
            combined = False
            
            while j < len(all_movements) and all_movements[j][0] <= start1 + 0.5:
                start2, end2, amp2, leg2 = all_movements[j]
                
                if leg1 != leg2:  # Pernas diferentes
                    # Combinar movimentos
                    combined_start = min(start1, start2)
                    combined_end = max(end1, end2)
                    combined_amplitude = max(amp1, amp2)
                    
                    combined_movements.append((combined_start, combined_end, combined_amplitude))
                    combined = True
                    
                    # Remover o movimento combinado da lista
                    all_movements.pop(j)
                    break
                
                j += 1
            
            if not combined:
                # Movimento isolado
                combined_movements.append((start1, end1, amp1))
            
            i += 1
        
        return combined_movements
    
    def detect_plms(self, emg_leg1, emg_leg2=None):
        """
        Detecta PLMs nos dados de EMG das pernas.
        
        Args:
            emg_leg1 (np.ndarray): Dados de EMG da perna 1
            emg_leg2 (np.ndarray, optional): Dados de EMG da perna 2
            
        Returns:
            dict: Dicionário com resultados da detecção
        """
        # Processar perna 1
        _, rectified_emg1, baseline1 = self._preprocess_emg(emg_leg1)
        movements_leg1 = self._detect_individual_movements(rectified_emg1, baseline1)
        
        # Processar perna 2 se disponível
        movements_leg2 = []
        if emg_leg2 is not None:
            _, rectified_emg2, baseline2 = self._preprocess_emg(emg_leg2)
            movements_leg2 = self._detect_individual_movements(rectified_emg2, baseline2)
        
        # Combinar movimentos bilaterais
        if emg_leg2 is not None:
            combined_movements = self._check_bilateral_movements(movements_leg1, movements_leg2)
        else:
            combined_movements = [(start, end, amp) for start, end, amp in movements_leg1]
        
        # Identificar sequências periódicas
        plm_sequences, isolated_movements = self._identify_periodic_sequences(combined_movements)
        
        # Calcular estatísticas
        total_plms = sum(len(seq) for seq in plm_sequences)
        total_isolated = len(isolated_movements)
        
        results = {
            'plm_sequences': plm_sequences,
            'isolated_movements': isolated_movements,
            'total_plms': total_plms,
            'total_isolated_movements': total_isolated,
            'num_sequences': len(plm_sequences),
            'movements_leg1': movements_leg1,
            'movements_leg2': movements_leg2
        }
        
        return results
    
    def create_plm_labels(self, total_samples, plm_results):
        """
        Cria um vetor de rótulos para os PLMs detectados.
        
        Args:
            total_samples (int): Número total de amostras
            plm_results (dict): Resultados da detecção de PLMs
            
        Returns:
            np.ndarray: Vetor de rótulos (0 = NoPLM, 1 = LegMovement, 2 = PLMS)
        """
        labels = np.zeros(total_samples, dtype=np.int32)
        
        # Marcar movimentos isolados
        for start_time, end_time, _ in plm_results['isolated_movements']:
            start_idx = int(start_time * self.sfreq)
            end_idx = int(end_time * self.sfreq)
            start_idx = max(0, start_idx)
            end_idx = min(total_samples, end_idx)
            labels[start_idx:end_idx] = 1  # LegMovement
        
        # Marcar PLMs (sequências periódicas)
        for sequence in plm_results['plm_sequences']:
            for start_time, end_time, _ in sequence:
                start_idx = int(start_time * self.sfreq)
                end_idx = int(end_time * self.sfreq)
                start_idx = max(0, start_idx)
                end_idx = min(total_samples, end_idx)
                labels[start_idx:end_idx] = 2  # PLMS
        
        return labels
    
    def calculate_plm_index(self, plm_results, total_sleep_time_hours):
        """
        Calcula o índice de PLMs por hora.
        
        Args:
            plm_results (dict): Resultados da detecção de PLMs
            total_sleep_time_hours (float): Tempo total de sono em horas
            
        Returns:
            float: Índice de PLMs por hora
        """
        if total_sleep_time_hours <= 0:
            return 0.0
        
        return plm_results['total_plms'] / total_sleep_time_hours

# Exemplo de uso
if __name__ == "__main__":
    print("--- Testando PLMDetector ---")
    
    # Dados simulados
    sfreq = 128
    duration = 600  # 10 minutos
    total_samples = int(sfreq * duration)
    
    # Simular dados de EMG das pernas
    np.random.seed(42)
    emg_leg1 = np.random.randn(total_samples) * 5  # μV
    emg_leg2 = np.random.randn(total_samples) * 5  # μV
    
    # Simular alguns PLMs artificiais
    # Sequência 1: movimentos a cada 20 segundos por 2 minutos
    for i in range(6):  # 6 movimentos
        start_time = 60 + i * 20  # Começar aos 60s
        start_idx = int(start_time * sfreq)
        end_idx = int((start_time + 2) * sfreq)  # Duração de 2s
        
        if end_idx < total_samples:
            emg_leg1[start_idx:end_idx] += 20  # Amplitude de 20μV
    
    # Sequência 2: movimentos bilaterais
    for i in range(4):  # 4 movimentos
        start_time = 300 + i * 15  # Começar aos 300s
        start_idx = int(start_time * sfreq)
        end_idx = int((start_time + 1.5) * sfreq)  # Duração de 1.5s
        
        if end_idx < total_samples:
            emg_leg1[start_idx:end_idx] += 15
            emg_leg2[start_idx:end_idx] += 12  # Movimento bilateral
    
    # Movimento isolado
    start_idx = int(500 * sfreq)
    end_idx = int(502 * sfreq)
    emg_leg1[start_idx:end_idx] += 25
    
    # Criar detector
    detector = PLMDetector(sfreq=sfreq)
    
    # Detectar PLMs
    plm_results = detector.detect_plms(emg_leg1, emg_leg2)
    
    print(f"Sequências de PLMs detectadas: {plm_results['num_sequences']}")
    print(f"Total de PLMs: {plm_results['total_plms']}")
    print(f"Movimentos isolados: {plm_results['total_isolated_movements']}")
    
    for i, sequence in enumerate(plm_results['plm_sequences']):
        print(f"  Sequência {i+1}: {len(sequence)} movimentos")
        for j, (start, end, amp) in enumerate(sequence):
            print(f"    Movimento {j+1}: {start:.1f}s - {end:.1f}s (amp: {amp:.1f}μV)")
    
    # Criar vetor de rótulos
    plm_labels = detector.create_plm_labels(total_samples, plm_results)
    print(f"Amostras marcadas como LegMovement: {np.sum(plm_labels == 1)}")
    print(f"Amostras marcadas como PLMS: {np.sum(plm_labels == 2)}")
    
    # Calcular índice PLM
    sleep_time_hours = duration / 3600  # Converter para horas
    plm_index = detector.calculate_plm_index(plm_results, sleep_time_hours)
    print(f"Índice PLM: {plm_index:.1f} movimentos/hora")
    
    print("--- Teste PLMDetector concluído ---")