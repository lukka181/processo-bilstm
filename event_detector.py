# -*- coding: utf-8 -*-
"""
Módulo para despachar a detecção de eventos para os detectores específicos.
"""

import numpy as np
import config
from arousal_detector import ArousalDetector
from plm_detector import PLMDetector
from bruxism_detector import BruxismDetector
from cardiac_detector import CardiacDetector
from snore_detector import SnoreDetector
from desaturation_detector import DesaturationDetector

class EventDispatcher:
    def __init__(self, sfreq_map):
        """
        Inicializa o despachante de eventos com os detectores específicos.
        Args:
            sfreq_map (dict): Dicionário de frequências de amostragem para cada tipo de sinal.
        """
        self.sfreq_map = sfreq_map
        self.arousal_detector = ArousalDetector(sfreq=sfreq_map["eeg"])
        self.plm_detector = PLMDetector(sfreq=sfreq_map["emg_plm"])
        self.bruxism_detector = BruxismDetector(sfreq_emg=sfreq_map["emg_bruxism"], sfreq_audio=sfreq_map["audio_bruxism"])
        self.cardiac_detector = CardiacDetector(sfreq=sfreq_map["ecg"])
        self.snore_detector = SnoreDetector(sfreq_audio=sfreq_map["audio_snore"], sfreq_flow=sfreq_map["flow_snore"])
        self.desaturation_detector = DesaturationDetector(sfreq=sfreq_map["spo2"])

    def detect_events(self, analysis_type, data_channels, sleep_stage_labels=None):
        """
        Despacha a detecção para o detector apropriado e retorna os resultados.
        Args:
            analysis_type (str): Tipo de análise (e.g., "arousal", "plm").
            data_channels (dict): Dicionário com os dados dos canais necessários para a detecção.
            sleep_stage_labels (np.ndarray, optional): Rótulos dos estágios do sono, se aplicável.
        Returns:
            dict: Resultados da detecção.
        """
        if analysis_type == "arousal":
            return self.arousal_detector.detect_arousals(
                data_channels["eeg_c3"], data_channels["eeg_c4"], data_channels["emg_chin"], sleep_stage_labels,
                data_channels.get("eog_loc"), data_channels.get("eog_roc")
            )
        elif analysis_type == "plm":
            return self.plm_detector.detect_plms(
                data_channels["emg_leg1"], data_channels.get("emg_leg2")
            )
        elif analysis_type == "bruxism":
            return self.bruxism_detector.detect_bruxism(
                data_channels["emg_chin"], data_channels.get("snore_mic")
            )
        elif analysis_type == "cardiac":
            return self.cardiac_detector.detect_cardiac_events(
                data_channels["ecg"]
            )
        elif analysis_type == "snore":
            return self.snore_detector.detect_snore(
                data_channels["snore_mic"], data_channels.get("flow")
            )
        elif analysis_type == "desaturation":
            return self.desaturation_detector.detect_desaturations(
                data_channels["spo2"], data_channels.get("pulserate")
            )
        else:
            raise ValueError(f"Tipo de análise desconhecido: {analysis_type}")

    def create_labels(self, analysis_type, total_samples, detection_results):
        """
        Cria um vetor de rótulos a partir dos resultados da detecção.
        Args:
            analysis_type (str): Tipo de análise.
            total_samples (int): Número total de amostras.
            detection_results (dict): Resultados da detecção.
        Returns:
            np.ndarray: Vetor de rótulos.
        """
        if analysis_type == "arousal":
            return self.arousal_detector.create_arousal_labels(total_samples, detection_results)
        elif analysis_type == "plm":
            return self.plm_detector.create_plm_labels(total_samples, detection_results)
        elif analysis_type == "bruxism":
            return self.bruxism_detector.create_bruxism_labels(total_samples, detection_results)
        elif analysis_type == "cardiac":
            return self.cardiac_detector.create_cardiac_labels(total_samples, detection_results)
        elif analysis_type == "snore":
            return self.snore_detector.create_snore_labels(total_samples, detection_results)
        elif analysis_type == "desaturation":
            return self.desaturation_detector.create_desaturation_labels(total_samples, detection_results)
        else:
            raise ValueError(f"Tipo de análise desconhecido para criação de rótulos: {analysis_type}")

# Exemplo de uso (simplificado, para demonstração)
if __name__ == "__main__":
    print("--- Testando EventDispatcher ---")
    
    # Simular frequências de amostragem
    sfreq_map = {
        "eeg": 128,
        "emg_plm": 128,
        "emg_bruxism": 128,
        "audio_bruxism": 1000,
        "ecg": 250,
        "audio_snore": 1000,
        "flow_snore": 25,
        "spo2": 10
    }
    
    dispatcher = EventDispatcher(sfreq_map)
    
    # Exemplo de dados simulados para Arousal
    total_samples_arousal = int(sfreq_map["eeg"] * 300)
    eeg_c3 = np.random.randn(total_samples_arousal)
    eeg_c4 = np.random.randn(total_samples_arousal)
    emg_chin = np.random.randn(total_samples_arousal)
    sleep_stages = np.random.choice([1, 2, 3, 4], total_samples_arousal)
    
    # Simular um arousal
    start_idx = int(60 * sfreq_map["eeg"])
    end_idx = int(65 * sfreq_map["eeg"])
    eeg_c3[start_idx:end_idx] += 100
    eeg_c4[start_idx:end_idx] += 100
    
    arousal_results = dispatcher.detect_events("arousal", {
        "eeg_c3": eeg_c3, "eeg_c4": eeg_c4, "emg_chin": emg_chin
    }, sleep_stages)
    print(f"Arousals detectados: {len(arousal_results)}")
    
    arousal_labels = dispatcher.create_labels("arousal", total_samples_arousal, arousal_results)
    print(f"Amostras de arousal: {np.sum(arousal_labels)}")
    
    print("--- Teste EventDispatcher concluído ---")