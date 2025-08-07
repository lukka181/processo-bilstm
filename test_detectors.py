import unittest
import numpy as np
from arousal_detector import ArousalDetector
from plm_detector import PLMDetector
from bruxism_detector import BruxismDetector
from cardiac_detector import CardiacDetector
from snore_detector import SnoreDetector
from desaturation_detector import DesaturationDetector

class TestArousalDetector(unittest.TestCase):
    def setUp(self):
        self.sfreq = 128
        self.detector = ArousalDetector(sfreq=self.sfreq)

    def test_detect_arousals_basic(self):
        # Simular dados de EEG e EMG
        duration = 60 # 1 minuto
        total_samples = int(self.sfreq * duration)
        eeg_c3 = np.random.randn(total_samples) * 50
        eeg_c4 = np.random.randn(total_samples) * 50
        emg_chin = np.random.randn(total_samples) * 10
        sleep_stages = np.full(total_samples, 2) # NREM2

        # Simular um arousal
        arousal_start_sec = 20
        arousal_duration_sec = 4
        start_idx = int(arousal_start_sec * self.sfreq)
        end_idx = int((arousal_start_sec + arousal_duration_sec) * self.sfreq)
        eeg_c3[start_idx:end_idx] += 100
        eeg_c4[start_idx:end_idx] += 100

        arousals = self.detector.detect_arousals(eeg_c3, eeg_c4, emg_chin, sleep_stages)
        self.assertEqual(len(arousals), 1)
        self.assertAlmostEqual(arousals[0][0], arousal_start_sec, delta=0.5)
        self.assertAlmostEqual(arousals[0][1], arousal_start_sec + arousal_duration_sec, delta=0.5)

    def test_detect_arousals_rem_emg(self):
        # Simular arousal em REM com aumento de EMG
        duration = 60
        total_samples = int(self.sfreq * duration)
        eeg_c3 = np.random.randn(total_samples) * 50
        eeg_c4 = np.random.randn(total_samples) * 50
        emg_chin = np.random.randn(total_samples) * 10
        sleep_stages = np.full(total_samples, 4) # REM

        arousal_start_sec = 30
        arousal_duration_sec = 5
        start_idx = int(arousal_start_sec * self.sfreq)
        end_idx = int((arousal_start_sec + arousal_duration_sec) * self.sfreq)
        eeg_c3[start_idx:end_idx] += 80
        eeg_c4[start_idx:end_idx] += 80
        emg_chin[start_idx:end_idx] += 50 # Aumento de EMG

        arousals = self.detector.detect_arousals(eeg_c3, eeg_c4, emg_chin, sleep_stages)
        self.assertEqual(len(arousals), 1)

    def test_create_arousal_labels(self):
        total_samples = 1000
        detected_arousals = [(10, 15), (50, 53)]
        labels = self.detector.create_arousal_labels(total_samples, detected_arousals)
        self.assertEqual(labels.shape[0], total_samples)
        self.assertTrue(np.all(labels[int(10*self.sfreq):int(15*self.sfreq)] == 1))
        self.assertTrue(np.all(labels[int(50*self.sfreq):int(53*self.sfreq)] == 1))
        self.assertEqual(np.sum(labels), int(8 * self.sfreq))

class TestPLMDetector(unittest.TestCase):
    def setUp(self):
        self.sfreq = 128
        self.detector = PLMDetector(sfreq=self.sfreq)

    def test_detect_plms_basic(self):
        duration = 120 # 2 minutos
        total_samples = int(self.sfreq * duration)
        emg_leg1 = np.random.randn(total_samples) * 5

        # Simular uma sequência de PLMs
        for i in range(4): # 4 movimentos
            start_time = 10 + i * 10 # A cada 10 segundos
            start_idx = int(start_time * self.sfreq)
            end_idx = int((start_time + 1) * self.sfreq) # Duração de 1s
            emg_leg1[start_idx:end_idx] += 20

        results = self.detector.detect_plms(emg_leg1)
        self.assertEqual(results["num_sequences"], 1)
        self.assertEqual(results["total_plms"], 4)

    def test_create_plm_labels(self):
        total_samples = 1000
        plm_results = {
            "plm_sequences": [[(10, 11, 20), (20, 21, 20), (30, 31, 20), (40, 41, 20)]],
            "isolated_movements": [(50, 51, 25)]
        }
        labels = self.detector.create_plm_labels(total_samples, plm_results)
        self.assertEqual(labels.shape[0], total_samples)
        self.assertTrue(np.all(labels[int(10*self.sfreq):int(11*self.sfreq)] == 2)) # PLMS
        self.assertTrue(np.all(labels[int(50*self.sfreq):int(51*self.sfreq)] == 1)) # LegMovement

class TestBruxismDetector(unittest.TestCase):
    def setUp(self):
        self.sfreq_emg = 128
        self.sfreq_audio = 1000
        self.detector = BruxismDetector(sfreq_emg=self.sfreq_emg, sfreq_audio=self.sfreq_audio)

    def test_detect_phasic_bruxism(self):
        duration = 60
        total_samples_emg = int(self.sfreq_emg * duration)
        emg_chin = np.random.randn(total_samples_emg) * 5

        # Simular bruxismo fásico
        start_idx = int(20 * self.sfreq_emg)
        end_idx = int(21 * self.sfreq_emg)
        for i in range(start_idx, end_idx, int(0.2 * self.sfreq_emg)): # Padrão rítmico
            burst_end = min(i + int(0.1 * self.sfreq_emg), end_idx)
            emg_chin[i:burst_end] += 30

        results = self.detector.detect_bruxism(emg_chin)
        self.assertEqual(results["total_phasic"], 1)

    def test_detect_tonic_bruxism(self):
        duration = 60
        total_samples_emg = int(self.sfreq_emg * duration)
        emg_chin = np.random.randn(total_samples_emg) * 5

        # Simular bruxismo tônico
        start_idx = int(30 * self.sfreq_emg)
        end_idx = int(35 * self.sfreq_emg)
        emg_chin[start_idx:end_idx] += 20

        results = self.detector.detect_bruxism(emg_chin)
        self.assertEqual(results["total_tonic"], 1)

    def test_create_bruxism_labels(self):
        total_samples = 1000
        bruxism_results = {
            "all_episodes": [
                (10, 12, "phasic", 2.5),
                (30, 35, "tonic", 15.0)
            ]
        }
        labels = self.detector.create_bruxism_labels(total_samples, bruxism_results)
        self.assertEqual(labels.shape[0], total_samples)
        self.assertTrue(np.all(labels[int(10*self.sfreq_emg):int(12*self.sfreq_emg)] == 1))
        self.assertTrue(np.all(labels[int(30*self.sfreq_emg):int(35*self.sfreq_emg)] == 1))

class TestCardiacDetector(unittest.TestCase):
    def setUp(self):
        self.sfreq = 250
        self.detector = CardiacDetector(sfreq=self.sfreq)

    def test_detect_bradycardia(self):
        duration = 120
        total_samples = int(self.sfreq * duration)
        ecg_data = np.random.randn(total_samples) * 0.1

        # Simular bradicardia (FC ~40 bpm)
        hr_brady = 40
        qrs_interval_brady = 60 / hr_brady
        brady_start_sec = 30
        brady_end_sec = 60
        
        qrs_times = np.arange(brady_start_sec, brady_end_sec, qrs_interval_brady)
        for qrs_time in qrs_times:
            qrs_idx = int(qrs_time * self.sfreq)
            if qrs_idx < total_samples - 10:
                ecg_data[qrs_idx:qrs_idx+10] += np.array([0, 0.2, 1.0, -0.5, 0.3, 0.1, 0, 0, 0, 0])

        results = self.detector.detect_cardiac_events(ecg_data)
        self.assertGreaterEqual(len(results["bradycardia_episodes"]), 1)

    def test_detect_sinus_pauses(self):
        duration = 60
        total_samples = int(self.sfreq * duration)
        ecg_data = np.random.randn(total_samples) * 0.1

        # Simular QRS normais
        hr_normal = 70
        qrs_interval_normal = 60 / hr_normal
        qrs_times = np.arange(0, 20, qrs_interval_normal)
        for qrs_time in qrs_times:
            qrs_idx = int(qrs_time * self.sfreq)
            if qrs_idx < total_samples - 10:
                ecg_data[qrs_idx:qrs_idx+10] += np.array([0, 0.2, 1.0, -0.5, 0.3, 0.1, 0, 0, 0, 0])

        # Simular pausa sinusal
        pause_start_sec = 25
        pause_duration_sec = 4
        # Não adicionar QRS neste intervalo

        qrs_times = np.arange(pause_start_sec + pause_duration_sec, 40, qrs_interval_normal)
        for qrs_time in qrs_times:
            qrs_idx = int(qrs_time * self.sfreq)
            if qrs_idx < total_samples - 10:
                ecg_data[qrs_idx:qrs_idx+10] += np.array([0, 0.2, 1.0, -0.5, 0.3, 0.1, 0, 0, 0, 0])

        results = self.detector.detect_cardiac_events(ecg_data)
        self.assertGreaterEqual(len(results["sinus_pauses"]), 1)

    def test_create_cardiac_labels(self):
        total_samples = 1000
        cardiac_results = {
            "bradycardia_episodes": [(10, 20, 45)],
            "tachycardia_episodes": [(30, 40, 110)],
            "sinus_pauses": [(50, 55, 4.5)],
            "arrhythmias": [(60, 65, "irregular_rhythm")]
        }
        labels = self.detector.create_cardiac_labels(total_samples, cardiac_results)
        self.assertEqual(labels.shape[0], total_samples)
        self.assertTrue(np.all(labels[int(10*self.sfreq):int(20*self.sfreq)] == 1)) # Bradycardia
        self.assertTrue(np.all(labels[int(30*self.sfreq):int(40*self.sfreq)] == 2)) # Tachycardia
        self.assertTrue(np.all(labels[int(50*self.sfreq):int(55*self.sfreq)] == 3)) # SinusPause
        self.assertTrue(np.all(labels[int(60*self.sfreq):int(65*self.sfreq)] == 4)) # Arrhythmia

class TestSnoreDetector(unittest.TestCase):
    def setUp(self):
        self.sfreq_audio = 1000
        self.sfreq_flow = 25
        self.detector = SnoreDetector(sfreq_audio=self.sfreq_audio, sfreq_flow=self.sfreq_flow)

    def test_detect_snore_basic(self):
        duration = 60
        total_samples_audio = int(self.sfreq_audio * duration)
        audio_data = np.random.randn(total_samples_audio) * 0.01
        flow_data = np.sin(2 * np.pi * 0.3 * np.arange(int(self.sfreq_flow * duration)) / self.sfreq_flow)

        # Simular um ronco
        snore_start_sec = 20
        snore_duration_sec = 1.5
        start_idx_audio = int(snore_start_sec * self.sfreq_audio)
        end_idx_audio = int((snore_start_sec + snore_duration_sec) * self.sfreq_audio)
        t_snore = np.arange(end_idx_audio - start_idx_audio) / self.sfreq_audio
        audio_data[start_idx_audio:end_idx_audio] += 0.5 * np.sin(2 * np.pi * 200 * t_snore)

        results = self.detector.detect_snore(audio_data, flow_data)
        self.assertEqual(results["total_events"], 1)

    def test_create_snore_labels(self):
        total_samples = 10000
        snore_results = {
            "snore_events": [
                (1.0, 2.0, {"dominant_frequency": 200, "spectral_power": 0.5, "duration": 1.0, "amplitude": 0.8}),
                (5.0, 6.5, {"dominant_frequency": 150, "spectral_power": 0.3, "duration": 1.5, "amplitude": 0.6})
            ]
        }
        labels = self.detector.create_snore_labels(total_samples, snore_results)
        self.assertEqual(labels.shape[0], total_samples)
        self.assertTrue(np.all(labels[int(1.0*self.sfreq_audio):int(2.0*self.sfreq_audio)] == 1))
        self.assertTrue(np.all(labels[int(5.0*self.sfreq_audio):int(6.5*self.sfreq_audio)] == 1))

class TestDesaturationDetector(unittest.TestCase):
    def setUp(self):
        self.sfreq = 10
        self.detector = DesaturationDetector(sfreq=self.sfreq)

    def test_detect_desaturations_basic(self):
        duration = 180 # 3 minutos
        total_samples = int(self.sfreq * duration)
        spo2_data = np.full(total_samples, 97.0)
        pulse_rate_data = np.full(total_samples, 70.0)

        # Simular uma dessaturação
        desat_start_sec = 60
        desat_duration_sec = 15
        start_idx = int(desat_start_sec * self.sfreq)
        end_idx = int((desat_start_sec + desat_duration_sec) * self.sfreq)
        spo2_data[start_idx:end_idx] = np.linspace(97, 90, end_idx - start_idx) # Queda de 7%

        results = self.detector.detect_desaturations(spo2_data, pulse_rate_data)
        self.assertEqual(results["total_events"], 1)
        self.assertAlmostEqual(results["desaturations"][0][3], 7.0, delta=0.5) # Queda de 7%

    def test_create_desaturation_labels(self):
        total_samples = 1000
        desaturation_results = {
            "desaturations": [
                (10, 25, 17.5, 5.0, 92.0),
                (50, 62, 56.0, 4.0, 93.0)
            ]
        }
        labels = self.detector.create_desaturation_labels(total_samples, desaturation_results)
        self.assertEqual(labels.shape[0], total_samples)
        self.assertTrue(np.all(labels[int(10*self.sfreq):int(25*self.sfreq)] == 1))
        self.assertTrue(np.all(labels[int(50*self.sfreq):int(62*self.sfreq)] == 1))

if __name__ == '__main__':
    unittest.main(argv=["first-arg-is-ignored"], exit=False)
