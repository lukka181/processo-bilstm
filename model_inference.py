import torch
import numpy as np
import os
from typing import Dict, Any, List
import mne
import pandas as pd
from datetime import datetime

# Importar módulos do pipeline fornecido
import config
from data_loader import load_edf_file
from model import CNN_BiLSTM_Classifier
from event_detector import EventDispatcher
from rml_generator import create_rml_from_csv_and_edf 

class PolissonografiaAnalyzer:
    """
    Classe para análise de arquivos EDF usando múltiplos modelos de IA.
    Agora com inferência real e geração de RML.
    """
    
    def __init__(self, modelos_dir: str = "modelos"):
        self.modelos_dir = modelos_dir
        self.modelos = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Definir os tipos de eventos e seus modelos correspondentes
        self.model_types = config.SUPPORTED_EVENT_TYPES
        
        self.load_modelos()
        
        # Inicializar EventDispatcher com as frequências de amostragem corretas
        sfreq_map_dispatcher = {
            "eeg": config.COMMON_FREQ_AROUSAL,
            "emg_plm": config.COMMON_FREQ_PLM,
            "emg_bruxism": config.COMMON_FREQ_BRUXISM_EMG,
            "audio_bruxism": config.COMMON_FREQ_BRUXISM_AUDIO,
            "ecg": config.COMMON_FREQ_CARDIAC,
            "audio_snore": config.COMMON_FREQ_SNORE_AUDIO,
            "flow_snore": config.COMMON_FREQ_SNORE_FLOW,
            "spo2": config.COMMON_FREQ_DESATURATION
        }
        self.event_dispatcher = EventDispatcher(sfreq_map_dispatcher)

    def load_modelos(self):
        """Carrega todos os modelos disponíveis"""
        print("Carregando modelos...")
        
        for event_type in self.model_types:
            event_config = config.EVENT_CONFIGS[event_type]
            model_path = os.path.join(self.modelos_dir, f"{event_type}_model.pth")
            
            if os.path.exists(model_path):
                try:
                    # Reconstruir o modelo com base na arquitetura definida em model.py
                    input_size = len(event_config["channel_map"])
                    num_classes = event_config["num_classes"]
                    
                    model = CNN_BiLSTM_Classifier(
                        input_size=input_size,
                        cnn_channels=event_config["cnn_channels"],
                        kernel_size=config.CNN_KERNEL_SIZE,
                        lstm_hidden_size=event_config["lstm_hidden_size"],
                        lstm_layers=config.LSTM_LAYERS,
                        num_classes=num_classes,
                        dropout=event_config["dropout_rate"]
                    ).to(self.device)
                    model.load_state_dict(torch.load(model_path, map_location=self.device))
                    model.eval()  # Modo de avaliação
                    self.modelos[event_type] = model
                    print(f"✓ Modelo {event_type} carregado com sucesso")
                except Exception as e:
                    print(f"✗ Erro ao carregar modelo {event_type} de {model_path}: {str(e)}")
            else:
                print(f"✗ Arquivo do modelo {event_type} não encontrado: {model_path}")

    def run_inference_for_event_type(self, event_type: str, raw_channels_data: Dict[str, np.ndarray], sfreq: float, total_samples: int) -> List[Dict[str, Any]]:
        """
        Executa a inferência para um tipo de evento específico usando o modelo carregado.
        Retorna uma lista de eventos detectados.
        """
        if event_type not in self.modelos:
            print(f"Aviso: Modelo para {event_type} não carregado. Pulando inferência.")
            return []

        model = self.modelos[event_type]
        event_config = config.EVENT_CONFIGS[event_type]
        
        # Preparar dados para inferência
        # Mapear os dados brutos para os canais esperados pelo modelo
        model_input_data = []
        for internal_key in event_config["channel_map"].keys():
            if internal_key in raw_channels_data:
                model_input_data.append(raw_channels_data[internal_key])
            else:
                # Se um canal esperado pelo modelo não estiver nos dados brutos, preencher com zeros
                print(f"Aviso: Canal {internal_key} não encontrado nos dados brutos para {event_type}. Preenchendo com zeros.")
                model_input_data.append(np.zeros(total_samples))
        
        model_input_data = np.array(model_input_data)
        
        # Normalização (se o modelo foi treinado com dados normalizados)
        # Aqui, estamos assumindo que a normalização é feita por canal, como no pipeline de treinamento
        normalized_data = (model_input_data - np.mean(model_input_data, axis=1, keepdims=True)) / (np.std(model_input_data, axis=1, keepdims=True) + 1e-8)
        
        # Segmentação dos dados para inferência
        window_samples = int(event_config["window_seconds"] * sfreq)
        
        detected_events_list = []
        
        # Para cada janela, executar inferência
        for i in range(0, total_samples - window_samples + 1, int(window_samples * (1 - config.OVERLAP_PERCENT))):
            segment = normalized_data[:, i : i + window_samples]
            
            # Adicionar dimensão de batch e converter para tensor
            # O modelo espera (batch, time, channels), então precisamos transpor
            segment_tensor = torch.tensor(segment.T, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, time, channels)
            
            with torch.no_grad():
                output = model(segment_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
            
            # Mapear de volta para o nome do evento
            predicted_event_name = None
            for name, label_id in event_config["class_map"].items():
                if label_id == predicted_class:
                    predicted_event_name = name
                    break
            
            # Se o evento detectado não for o 


            # Se o evento detectado não for o "NoEvent" (ou equivalente)
            if predicted_event_name and predicted_event_name != list(event_config["class_map"].keys())[list(event_config["class_map"].values()).index(event_config["no_event_label"]) ]:
                start_sec = i / sfreq
                duration_sec = window_samples / sfreq
                
                # Para estágios do sono, a duração é fixa (30s) e o evento é o próprio estágio
                if event_type == "sleep_staging":
                    detected_events_list.append({
                        "start_sec": start_sec,
                        "duration_sec": duration_sec,
                        "event_type": f"SleepStage:{predicted_event_name}"
                    })
                else:
                    # Para outros eventos, adiciona o prefixo da família se aplicável
                    family_prefix = ""
                    if event_type == "respiratory_events":
                        family_prefix = "Respiratory:"
                    elif event_type == "arousal":
                        family_prefix = "Arousal:"
                    elif event_type == "plm":
                        family_prefix = "PLM:"
                    elif event_type == "bruxism":
                        family_prefix = "Bruxism:"
                    elif event_type == "cardiac":
                        family_prefix = "Cardiac:"
                    elif event_type == "snore":
                        family_prefix = "Snore:"
                    elif event_type == "desaturation":
                        family_prefix = "Desaturation:"

                    detected_events_list.append({
                        "start_sec": start_sec,
                        "duration_sec": duration_sec,
                        "event_type": f"{family_prefix}{predicted_event_name}"
                    })
        
        return detected_events_list

    def analyze_file(self, edf_path: str) -> Dict[str, Any]:
        """
        Executa análise completa do arquivo EDF com todos os modelos e gera RML.
        Agora considerando todos os canais de todos os modelos.
        """
        print(f"Iniciando análise do arquivo: {edf_path}")
        
        if not self.model_types:
            return {"error": "Nenhum tipo de modelo configurado para análise."}

        # 1. Coletar todos os canais necessários de todos os modelos
        all_channels_needed = {}
        all_freqs = []
        all_l_freqs = []
        all_h_freqs = []

        for event_type in self.model_types:
            event_config = config.EVENT_CONFIGS[event_type]
            all_channels_needed.update(event_config["channel_map"])
            all_freqs.append(event_config["common_freq"])
            all_l_freqs.append(event_config["l_freq"])
            all_h_freqs.append(event_config["h_freq"])

        # 2. Definir a frequência de reamostragem e filtros mais abrangentes
        common_freq = max(all_freqs)
        l_freq = min(all_l_freqs)
        h_freq = max(all_h_freqs)

        # 3. Carregar todos os canais necessários de uma vez
        processed_data, sfreq, raw_channels_data = load_edf_file(
            edf_path,
            all_channels_needed,
            common_freq,
            l_freq,
            h_freq
        )

        if processed_data is None or sfreq is None or not raw_channels_data:
            return {"error": "Falha no pré-processamento do arquivo EDF."}

        total_samples = processed_data.shape[1]
        total_duration_sec = total_samples / sfreq

        all_detected_events = {}
        results_summary = {}

        # 4. Executar inferência para cada tipo de evento
        for event_type in self.model_types:
            print(f"Executando inferência para: {event_type}")
            detected_events = self.run_inference_for_event_type(
                event_type, raw_channels_data, sfreq, total_samples
            )
            all_detected_events[event_type] = detected_events
            results_summary[event_type] = self.summarize_events(event_type, detected_events, total_duration_sec)

        # 5. Gerar RML
        filename_base = os.path.splitext(os.path.basename(edf_path))[0]
        rml_output_path = os.path.join(config.RESULTS_DIR, f"C:\\Users\\luizf\\OneDrive\\Documentos\\processo bilstm\\logica_final\\resultados{filename_base}_detected.rml")

        patient_info = {
            "nome": "PACIENTE EXEMPLO",
            "id": "EXAM001",
            "sexo": "U",
            "idade_anos": 40,
            "data_exame": datetime.now().strftime("%Y-%m-%d")
        }

        create_rml_from_csv_and_edf(rml_output_path, patient_info, all_detected_events, total_duration_sec)
        print("Análise concluída e RML gerado!")

        results_summary["file_info"] = {
            "filename": os.path.basename(edf_path),
            "duration_hours": round(total_duration_sec / 3600, 2),
            "sampling_frequency": sfreq,
            "total_samples": total_samples
        }

        return {"results_summary": results_summary, "rml_path": rml_output_path}

    def summarize_events(self, event_type: str, events: List[Dict[str, Any]], total_duration_sec: float) -> Dict[str, Any]:
        """
        Sumariza os eventos detectados para serem usados no PDF e Excel.
        """
        summary = {}
        total_hours = total_duration_sec / 3600.0

        if event_type == "respiratory_events":
            apneias_obstrutivas = sum(1 for e in events if "ObstructiveApnea" in e["event_type"])
            apneias_centrais = sum(1 for e in events if "CentralApnea" in e["event_type"])
            apneias_mistas = sum(1 for e in events if "MixedApnea" in e["event_type"])
            hipopneias_obstrutivas = sum(1 for e in events if "ObstructiveHypopnea" in e["event_type"])
            # rera não é diretamente detectado pelos modelos atuais, mas pode ser inferido ou adicionado se houver um modelo específico
            rera = 0 # Placeholder

            total_eventos = apneias_obstrutivas + apneias_centrais + apneias_mistas + hipopneias_obstrutivas
            iah = round(total_eventos / total_hours, 1) if total_hours > 0 else 0.0
            idr = round((total_eventos + rera) / total_hours, 1) if total_hours > 0 else 0.0
            iaho = round((apneias_obstrutivas + hipopneias_obstrutivas) / total_hours, 1) if total_hours > 0 else 0.0
            iahc = round((apneias_centrais) / total_hours, 1) if total_hours > 0 else 0.0

            summary = {
                "apneias_obstrutivas": apneias_obstrutivas,
                "apneias_centrais": apneias_centrais,
                "apneias_mistas": apneias_mistas,
                "hipopneias_obstrutivas": hipopneias_obstrutivas,
                "rera": rera,
                "idr": idr,
                "iah": iah,
                "iaho": iaho,
                "iahc": iahc
            }
        elif event_type == "desaturation":
            # Estes valores geralmente vêm de uma análise mais complexa de SpO2, não apenas contagem de eventos
            # Por enquanto, usaremos valores simulados ou calculados de forma simples
            num_desaturations = len(events)
            indice_dessaturacao = round(num_desaturations / total_hours, 1) if total_hours > 0 else 0.0
            
            # Estes valores (basal, media, minima, tempo_abaixo_90) precisariam de uma análise de sinal mais aprofundada
            # Por enquanto, manteremos como placeholders ou valores simulados
            summary = {
                "spo2_basal": 95, # Placeholder
                "spo2_media": 94, # Placeholder
                "spo2_minima": 85, # Placeholder
                "indice_dessaturacao_rem": indice_dessaturacao, # Simplificado
                "indice_dessaturacao_nrem": indice_dessaturacao, # Simplificado
                "tempo_abaixo_90": 0.5 # Placeholder
            }
        elif event_type == "arousal":
            total_despertares = len(events)
            indice_despertares = round(total_despertares / total_hours, 1) if total_hours > 0 else 0.0
            summary = {
                "total_despertares": total_despertares,
                "indice_despertares": indice_despertares,
                "despertares_respiratorios": 0, # Necessitaria de correlação com eventos respiratórios
                "despertares_espontaneos": total_despertares # Simplificado
            }
        elif event_type == "plm":
            plms_total = len(events)
            plms_indice = round(plms_total / total_hours, 1) if total_hours > 0 else 0.0
            summary = {
                "plms_total": plms_total,
                "plms_indice": plms_indice,
                "plms_com_despertar": 0, # Necessitaria de correlação com arousals
                "plms_indice_despertar": 0.0 # Necessitaria de correlação com arousals
            }
        elif event_type == "bruxism":
            episodios_bruxismo = len(events)
            indice_bruxismo = round(episodios_bruxismo / total_hours, 1) if total_hours > 0 else 0.0
            summary = {
                "episodios_bruxismo": episodios_bruxismo,
                "indice_bruxismo": indice_bruxismo,
                "duracao_media_episodio": 0.0 # Necessitaria de cálculo de duração
            }
        elif event_type == "snore":
            episodios_ronco = len(events)
            indice_ronco = round(episodios_ronco / total_hours, 1) if total_hours > 0 else 0.0
            summary = {
                "episodios_ronco": episodios_ronco,
                "indice_ronco": indice_ronco,
                "tempo_total_ronco": 0.0 # Necessitaria de soma das durações
            }
        elif event_type == "cardiac":
            # Estes valores precisariam de análise de sinal ECG, não apenas contagem de eventos
            summary = {
                "fc_media": 70, # Placeholder
                "fc_maxima": 90, # Placeholder
                "fc_minima": 50, # Placeholder
                "arritmias": len(events) # Contagem simples de eventos cardíacos detectados
            }
        elif event_type == "sleep_staging":
            # Para estágios do sono, precisamos calcular a duração de cada estágio
            # A lista de eventos aqui são os inícios dos estágios
            stage_durations = {stage_name: 0.0 for stage_name in config.SLEEP_STAGE_MAPPING.keys()}
            
            # Ordenar os estágios por tempo de início
            sorted_stages = sorted(events, key=lambda x: x["start_sec"])
            
            for i in range(len(sorted_stages)):
                current_stage = sorted_stages[i]
                current_stage_type = current_stage["event_type"].replace("SleepStage:", "")
                start_sec = current_stage["start_sec"]
                
                if i + 1 < len(sorted_stages):
                    next_stage_start_sec = sorted_stages[i+1]["start_sec"]
                    duration = next_stage_start_sec - start_sec
                else:
                    duration = total_duration_sec - start_sec # Último estágio vai até o fim do estudo
                
                if current_stage_type in stage_durations:
                    stage_durations[current_stage_type] += duration
            
            total_sleep_time = sum(stage_durations.values()) # TTS pode ser diferente da duração total do estudo
            
            summary = {
                "latencia_sono": 0.0, # Necessitaria de lógica para encontrar o primeiro estágio de sono
                "latencia_rem": 0.0, # Necessitaria de lógica para encontrar o primeiro REM
                "tempo_total_sono": round(total_sleep_time / 60.0, 1), # Em minutos
                "eficiencia_sono": round((total_sleep_time / total_duration_sec) * 100, 1) if total_duration_sec > 0 else 0.0,
                "estagio_n1_pct": round((stage_durations.get("NonREM1", 0) / total_sleep_time) * 100, 1) if total_sleep_time > 0 else 0.0,
                "estagio_n2_pct": round((stage_durations.get("NonREM2", 0) / total_sleep_time) * 100, 1) if total_sleep_time > 0 else 0.0,
                "estagio_n3_pct": round((stage_durations.get("NonREM3", 0) / total_sleep_time) * 100, 1) if total_sleep_time > 0 else 0.0,
                "estagio_rem_pct": round((stage_durations.get("REM", 0) / total_sleep_time) * 100, 1) if total_sleep_time > 0 else 0.0,
                "tempo_vigilia_apos_adormecer": 0.0 # Necessitaria de lógica para calcular vigília após adormecer
            }
            # Calcular latência do sono e REM
            first_sleep_stage_found = False
            first_rem_stage_found = False
            sleep_onset_time = 0.0
            rem_onset_time = 0.0

            for stage in sorted_stages:
                if not first_sleep_stage_found and stage["event_type"] in ["SleepStage:NonREM1", "SleepStage:NonREM2", "SleepStage:NonREM3", "SleepStage:REM"]:
                    sleep_onset_time = stage["start_sec"]
                    first_sleep_stage_found = True
                    summary["latencia_sono"] = round(sleep_onset_time / 60.0, 1)
                
                if not first_rem_stage_found and stage["event_type"] == "SleepStage:REM":
                    rem_onset_time = stage["start_sec"]
                    first_rem_stage_found = True
                    summary["latencia_rem"] = round(rem_onset_time / 60.0, 1)
                
                if first_sleep_stage_found and first_rem_stage_found:
                    break
            
            # Calcular tempo de vigília após adormecer (WASO)
            waso_duration = 0.0
            if first_sleep_stage_found:
                in_sleep = False
                last_sleep_end_time = sleep_onset_time
                for stage in sorted_stages:
                    if stage["event_type"] in ["SleepStage:NonREM1", "SleepStage:NonREM2", "SleepStage:NonREM3", "SleepStage:REM"]:
                        if not in_sleep:
                            # Início de um período de sono
                            in_sleep = True
                            if stage["start_sec"] > last_sleep_end_time:
                                waso_duration += (stage["start_sec"] - last_sleep_end_time)
                        last_sleep_end_time = stage["start_sec"] + stage["duration_sec"]
                    elif stage["event_type"] == "SleepStage:Wake" and in_sleep:
                        # Vigília dentro do período de sono
                        pass # WASO é calculado pela diferença entre o fim de um sono e o início do próximo
                summary["tempo_vigilia_apos_adormecer"] = round(waso_duration / 60.0, 1)

        return summary

def run_inference_on_file(edf_path: str, save_folder: str = "resultados") -> Dict[str, str]:
    """
    Função principal para executar inferência em um arquivo EDF.
    Retorna os caminhos para o Excel e PDF gerados.
    """
    analyzer = PolissonografiaAnalyzer(modelos_dir=config.MODELOS_DIR)
    analysis_output = analyzer.analyze_file(edf_path)
    
    if "error" in analysis_output:
        raise Exception(analysis_output["error"])

    results = analysis_output["results_summary"]
    rml_path = analysis_output["rml_path"]
    
    # Salva resultados em Excel
    filename = os.path.splitext(os.path.basename(edf_path))[0]
    excel_path = os.path.join(save_folder, f"{filename}_resultados.xlsx")
    
    # Converte resultados para DataFrame e salva
    df_data = []
    for model_name, model_results in results.items():
        if isinstance(model_results, dict) and 'error' not in model_results:
            for metric, value in model_results.items():
                df_data.append({
                    'Modelo': model_name,
                    'Métrica': metric,
                    'Valor': value
                })
    
    df = pd.DataFrame(df_data)
    df.to_excel(excel_path, index=False)
    
    return {"excel_path": excel_path, "rml_path": rml_path}


if __name__ == "__main__":
    # Exemplo de uso
    edf_file = "/home/ubuntu/polissonografia_system/00001302-200219.edf" # Use o arquivo EDF real
    output_folder = "/home/ubuntu/polissonografia_system/resultados"
    
    # Certifique-se de que a pasta de modelos exista e contenha os modelos .pth
    # config.MODELS_DIR = "/home/ubuntu/polissonografia_system/models"
    # os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    # Crie arquivos .pth dummy para teste se não tiver os reais
    # for event_type in config.SUPPORTED_EVENT_TYPES:
    #     dummy_model_path = os.path.join(config.MODELS_DIR, f"{event_type}_model.pth")
    #     if not os.path.exists(dummy_model_path):
    #         # Crie um modelo dummy para que o carregamento não falhe
    #         # Isso é apenas para teste da estrutura, não para inferência real
    #         dummy_model = CNN_BiLSTM_Classifier(input_size=1, num_classes=2, cnn_channels=1, kernel_size=1, lstm_hidden_size=1, lstm_layers=1)
    #         torch.save(dummy_model.state_dict(), dummy_model_path)

    try:
        paths = run_inference_on_file(edf_file, save_folder=output_folder)
        print(f"Excel gerado em: {paths['excel_path']}")
        print(f"RML gerado em: {paths['rml_path']}")
    except Exception as e:
        print(f"Erro durante a execução: {e}")
