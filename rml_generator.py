#!/usr/bin/env python3
"""
Gerador de RML melhorado para análise de polissonografia.
Corrige problemas de mapeamento de eventos e garante consistência na nomenclatura.
"""

import xml.etree.ElementTree as ET
from xml.dom import minidom
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import pyedflib

# Configurar logging
logger = logging.getLogger(__name__)

class ImprovedRMLGenerator:
    """
    Gerador de RML melhorado que corrige problemas de mapeamento de eventos
    e garante consistência na nomenclatura.
    """
    
    def __init__(self):
        """Inicializa o gerador de RML."""
        # Mapeamento reverso: de nomes padronizados para formato RML
        self.standard_to_rml_mapping = self._create_standard_to_rml_mapping()
        
        logger.info("RMLGenerator melhorado inicializado")
    
    def _create_standard_to_rml_mapping(self) -> Dict[str, Tuple[str, str]]:
        """
        Cria mapeamento de nomes padronizados para formato RML (Family, Type).
        
        Returns:
            Dicionário mapeando nomes padronizados para tuplas (Family, Type)
        """
        mapping = {
            # Eventos respiratórios
            'ObstructiveApnea': ('Respiratory', 'ObstructiveApnea'),
            'CentralApnea': ('Respiratory', 'CentralApnea'),
            'MixedApnea': ('Respiratory', 'MixedApnea'),
            'ObstructiveHypopnea': ('Respiratory', 'ObstructiveHypopnea'),
            'CentralHypopnea': ('Respiratory', 'CentralHypopnea'),
            'RelativeDesaturation': ('SpO2', 'RelativeDesaturation'),
            
            # Estágios do sono
            'Wake': ('Sleep', 'Wake'),
            'NonREM1': ('Sleep', 'NonREM1'),
            'NonREM2': ('Sleep', 'NonREM2'),
            'NonREM3': ('Sleep', 'NonREM3'),
            'REM': ('Sleep', 'REM'),
            
            # Arousals
            'Arousal': ('Neuro', 'Arousal'),
            
            # Movimentos de membros
            'LegMovement': ('Limb', 'LegMovement'),
            'PLMS': ('Limb', 'LegMovement'),  # PLMS é um tipo de LegMovement
            
            # Ronco
            'Snore': ('Nasal', 'Snore'),
            
            # Eventos cardíacos
            'Bradycardia': ('Cardiac', 'Bradycardia'),
            'Tachycardia': ('Cardiac', 'Tachycardia'),
            'SinusPause': ('Cardiac', 'SinusPause'),
            'Arrhythmia': ('Cardiac', 'Arrhythmia'),
            
            # Bruxismo
            'Bruxism': ('EMG', 'Bruxism'),
        }
        
        return mapping
    
    def extract_patient_info_from_edf(self, edf_file_path: str) -> Dict[str, Any]:
        """
        Extrai informações do paciente do arquivo EDF.
        
        Args:
            edf_file_path: Caminho para o arquivo EDF
            
        Returns:
            Dicionário com informações do paciente
        """
        try:
            with pyedflib.EdfReader(edf_file_path) as edf:
                header = edf.getHeader()
                
                patient_info = {
                    'patient_id': header.get('patientcode', 'Unknown'),
                    'recording_start': header.get('startdate', datetime.now()),
                    'duration': edf.file_duration,
                    'sample_frequency': edf.samplefrequency(0) if edf.signals_in_file > 0 else 256,
                    'signals_in_file': edf.signals_in_file,
                    'patient_name': header.get('patient', 'Unknown Patient'),
                    'recording_info': header.get('recording', ''),
                    'equipment': header.get('equipment', 'Unknown'),
                }
                
                # Extrair informações adicionais se disponíveis
                signal_labels = [edf.getSignalLabel(i) for i in range(edf.signals_in_file)]
                patient_info['signal_labels'] = signal_labels
                
                logger.info(f"Informações do paciente extraídas do EDF: {patient_info['patient_id']}")
                
                return patient_info
                
        except Exception as e:
            logger.error(f"Erro ao extrair informações do EDF: {e}")
            return {
                'patient_id': 'Unknown',
                'recording_start': datetime.now(),
                'duration': 0,
                'sample_frequency': 256,
                'signals_in_file': 0,
                'patient_name': 'Unknown Patient',
                'recording_info': '',
                'equipment': 'Unknown',
                'signal_labels': []
            }
    
    def create_rml_from_events(self, 
                              events_csv_path: str,
                              edf_file_path: str,
                              output_rml_path: str,
                              patient_info: Optional[Dict[str, Any]] = None) -> bool:
        """
        Cria arquivo RML a partir de eventos detectados e informações do EDF.
        
        Args:
            events_csv_path: Caminho para o CSV com eventos detectados
            edf_file_path: Caminho para o arquivo EDF original
            output_rml_path: Caminho de saída para o arquivo RML
            patient_info: Informações adicionais do paciente (opcional)
            
        Returns:
            True se o RML foi criado com sucesso, False caso contrário
        """
        try:
            # Carregar eventos do CSV
            events_df = pd.read_csv(events_csv_path)
            logger.info(f"Carregados {len(events_df)} eventos do CSV")
            
            # Extrair informações do EDF
            edf_info = self.extract_patient_info_from_edf(edf_file_path)
            
            # Mesclar com informações adicionais do paciente
            if patient_info:
                edf_info.update(patient_info)
            
            # Criar estrutura XML do RML
            rml_root = self._create_rml_structure(edf_info)
            
            # Adicionar eventos
            self._add_events_to_rml(rml_root, events_df)
            
            # Adicionar estágios do sono se disponíveis
            if 'sleep_stage' in events_df.columns:
                self._add_sleep_stages_to_rml(rml_root, events_df)
            
            # Salvar arquivo RML
            self._save_rml_file(rml_root, output_rml_path)
            
            logger.info(f"Arquivo RML criado com sucesso: {output_rml_path}")
            return True
            
        except Exception as e:
            logger.error(f"Erro ao criar arquivo RML: {e}")
            return False
    
    def _create_rml_structure(self, edf_info: Dict[str, Any]) -> ET.Element:
        """
        Cria a estrutura básica do arquivo RML.
        
        Args:
            edf_info: Informações extraídas do EDF
            
        Returns:
            Elemento raiz do XML RML
        """
        # Namespace do RML
        ns = "http://www.respironics.com/PatientStudy.xsd"
        ET.register_namespace('', ns)
        
        # Criar elemento raiz
        root = ET.Element("PatientStudy")
        root.set("StudyType", "PSG")
        root.set("AcquisitionType", "95807 : Estudo do sono")
        root.set("State", "New")
        root.set("Version", "9")
        root.set("xmlns", ns)
        
        # Seção do paciente
        patient = ET.SubElement(root, "Patient")
        patient.set("PatientType", "Adult")
        
        # Informações básicas do paciente
        patient_id = ET.SubElement(patient, "PatientID")
        patient_id.text = str(edf_info.get('patient_id', 'Unknown'))
        
        contact_info = ET.SubElement(patient, "ContactInfo")
        first_name = ET.SubElement(contact_info, "FirstName")
        first_name.text = edf_info.get('first_name', 'Unknown')
        last_name = ET.SubElement(contact_info, "LastName")
        last_name.text = edf_info.get('last_name', 'Patient')
        
        # Dados demográficos
        birth_date = ET.SubElement(patient, "BirthDate")
        birth_date.text = edf_info.get('birth_date', '1990-01-01')
        
        gender = ET.SubElement(patient, "Gender")
        gender.text = edf_info.get('gender', 'Unknown')
        
        height = ET.SubElement(patient, "Height")
        height.text = str(edf_info.get('height', 170))
        
        weight = ET.SubElement(patient, "Weight")
        weight.text = str(edf_info.get('weight', 70))
        
        # Configuração de canais
        self._add_channel_config(root, edf_info)
        
        # Informações de aquisição
        self._add_acquisition_info(root, edf_info)
        
        # Seção de dados de scoring (será preenchida com eventos)
        scoring_data = ET.SubElement(root, "ScoringData")
        last_modified = ET.SubElement(scoring_data, "LastModified")
        last_modified.text = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        
        # Seção de eventos (será preenchida posteriormente)
        events_section = ET.SubElement(scoring_data, "Events")
        
        return root
    
    def _add_channel_config(self, root: ET.Element, edf_info: Dict[str, Any]):
        """
        Adiciona configuração de canais ao RML.
        
        Args:
            root: Elemento raiz do XML
            edf_info: Informações do EDF
        """
        channel_config = ET.SubElement(root, "ChannelConfig")
        config_name = ET.SubElement(channel_config, "ConfigName")
        config_name.text = "Completa"
        
        channels = ET.SubElement(channel_config, "Channels")
        
        # Adicionar canais baseados nos rótulos do EDF
        for i, label in enumerate(edf_info.get('signal_labels', [])):
            channel = ET.SubElement(channels, "Channel")
            channel.set("EdfSignal", str(i))
            channel.set("UseForAnalysis", "true")
            
            channel_label = ET.SubElement(channel, "Label")
            channel_label.text = label
    
    def _add_acquisition_info(self, root: ET.Element, edf_info: Dict[str, Any]):
        """
        Adiciona informações de aquisição ao RML.
        
        Args:
            root: Elemento raiz do XML
            edf_info: Informações do EDF
        """
        acquisition = ET.SubElement(root, "Acquisition")
        
        # Número da aquisição (extraído do ID do paciente se possível)
        acq_number = ET.SubElement(acquisition, "AcqNumber")
        acq_number.text = str(edf_info.get('acquisition_number', '1000'))
        
        # Informações do dispositivo
        device = ET.SubElement(acquisition, "Device")
        device.set("DeviceType", edf_info.get('equipment', 'Alice6LDx'))
        
        serial_number = ET.SubElement(device, "SerialNumber")
        serial_number.text = edf_info.get('serial_number', '000000')
        
        # Sessões
        sessions = ET.SubElement(acquisition, "Sessions")
        session = ET.SubElement(sessions, "Session")
        
        recording_start = ET.SubElement(session, "RecordingStart")
        if isinstance(edf_info.get('recording_start'), datetime):
            recording_start.text = edf_info['recording_start'].strftime("%Y-%m-%dT%H:%M:%S")
        else:
            recording_start.text = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        
        duration = ET.SubElement(session, "Duration")
        duration.text = str(int(edf_info.get('duration', 28800)))  # 8 horas padrão
        
        lights_off = ET.SubElement(session, "LightsOff")
        lights_off.text = str(edf_info.get('lights_off', 1800))  # 30 min padrão
        
        lights_on = ET.SubElement(session, "LightsOn")
        lights_on.text = str(int(edf_info.get('duration', 28800)))
    
    def _add_events_to_rml(self, root: ET.Element, events_df: pd.DataFrame):
        """
        Adiciona eventos detectados ao RML.
        
        Args:
            root: Elemento raiz do XML
            events_df: DataFrame com eventos detectados
        """
        # Encontrar seção de eventos
        events_section = root.find(".//Events")
        if events_section is None:
            logger.error("Seção de eventos não encontrada no RML")
            return
        
        # Processar cada evento
        for _, event_row in events_df.iterrows():
            event_type = event_row.get('event_type', 'Unknown')
            start_time = event_row.get('start_time', 0)
            duration = event_row.get('duration', 0)
            
            # Mapear para formato RML
            if event_type in self.standard_to_rml_mapping:
                family, rml_type = self.standard_to_rml_mapping[event_type]
                
                # Criar elemento de evento
                event_elem = ET.SubElement(events_section, "Event")
                event_elem.set("Family", family)
                event_elem.set("Type", rml_type)
                event_elem.set("Start", str(start_time))
                event_elem.set("Duration", str(duration))
                
                # Adicionar atributos específicos se disponíveis
                if 'confidence' in event_row:
                    event_elem.set("Machine", "true")
                
                # Adicionar dados específicos do evento
                if family == "Respiratory" and rml_type in ["ObstructiveApnea", "CentralApnea", "ObstructiveHypopnea"]:
                    self._add_respiratory_event_data(event_elem, event_row)
                elif family == "SpO2" and rml_type == "RelativeDesaturation":
                    self._add_desaturation_event_data(event_elem, event_row)
            else:
                logger.warning(f"Tipo de evento não mapeado: {event_type}")
    
    def _add_respiratory_event_data(self, event_elem: ET.Element, event_row: pd.Series):
        """
        Adiciona dados específicos de eventos respiratórios.
        
        Args:
            event_elem: Elemento XML do evento
            event_row: Linha do DataFrame com dados do evento
        """
        # Frequência cardíaca antes do evento
        hr_before = ET.SubElement(event_elem, "HRBefore")
        hr_before.text = str(event_row.get('hr_before', 0))
        
        # Frequência cardíaca extrema
        hr_extreme = ET.SubElement(event_elem, "HRExtreme")
        hr_extreme.text = str(event_row.get('hr_extreme', 0))
        
        # SpO2 antes do evento
        o2_before = ET.SubElement(event_elem, "O2Before")
        o2_before.text = str(event_row.get('o2_before', 95))
        
        # SpO2 mínima
        o2_min = ET.SubElement(event_elem, "O2Min")
        o2_min.text = str(event_row.get('o2_min', 90))
    
    def _add_desaturation_event_data(self, event_elem: ET.Element, event_row: pd.Series):
        """
        Adiciona dados específicos de eventos de dessaturação.
        
        Args:
            event_elem: Elemento XML do evento
            event_row: Linha do DataFrame com dados do evento
        """
        # Marcar como evento automático
        event_elem.set("Machine", "true")
        
        # Frequência cardíaca antes do evento
        hr_before = ET.SubElement(event_elem, "HRBefore")
        hr_before.text = str(event_row.get('hr_before', 0))
        
        # Frequência cardíaca extrema
        hr_extreme = ET.SubElement(event_elem, "HRExtreme")
        hr_extreme.text = str(event_row.get('hr_extreme', 0))
        
        # SpO2 antes do evento
        o2_before = ET.SubElement(event_elem, "O2Before")
        o2_before.text = str(event_row.get('o2_before', 95))
        
        # SpO2 mínima
        o2_min = ET.SubElement(event_elem, "O2Min")
        o2_min.text = str(event_row.get('o2_min', 90))
    
    def _add_sleep_stages_to_rml(self, root: ET.Element, events_df: pd.DataFrame):
        """
        Adiciona estágios do sono ao RML.
        
        Args:
            root: Elemento raiz do XML
            events_df: DataFrame com eventos (incluindo estágios do sono)
        """
        # Filtrar apenas estágios do sono
        sleep_stages = events_df[events_df['event_type'].isin(['Wake', 'NonREM1', 'NonREM2', 'NonREM3', 'REM'])]
        
        if sleep_stages.empty:
            logger.info("Nenhum estágio do sono encontrado nos eventos")
            return
        
        # Encontrar ou criar seção de staging
        scoring_data = root.find(".//ScoringData")
        if scoring_data is None:
            logger.error("Seção ScoringData não encontrada")
            return
        
        staging_data = ET.SubElement(scoring_data, "StagingData")
        staging_data.set("StagingDisplay", "NeuroAdultAASM")
        
        user_staging = ET.SubElement(staging_data, "UserStaging")
        neuro_staging = ET.SubElement(user_staging, "NeuroAdultAASMStaging")
        
        # Adicionar estágios ordenados por tempo
        sleep_stages_sorted = sleep_stages.sort_values('start_time')
        
        for _, stage_row in sleep_stages_sorted.iterrows():
            stage_elem = ET.SubElement(neuro_staging, "Stage")
            stage_elem.set("Type", stage_row['event_type'])
            stage_elem.set("Start", str(int(stage_row['start_time'])))
    
    def _save_rml_file(self, root: ET.Element, output_path: str):
        """
        Salva o arquivo RML formatado.
        
        Args:
            root: Elemento raiz do XML
            output_path: Caminho de saída
        """
        # Converter para string XML
        xml_str = ET.tostring(root, encoding='unicode')
        
        # Formatar com minidom para melhor legibilidade
        dom = minidom.parseString(xml_str)
        formatted_xml = dom.toprettyxml(indent="   ", encoding=None)
        
        # Remover linhas vazias extras
        lines = [line for line in formatted_xml.split('\n') if line.strip()]
        formatted_xml = '\n'.join(lines)
        
        # Salvar arquivo
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(formatted_xml)
        
        logger.info(f"Arquivo RML salvo: {output_path}")

def create_rml_from_csv_and_edf(events_csv_path: str,
                               edf_file_path: str,
                               output_rml_path: str,
                               patient_info: Optional[Dict[str, Any]] = None) -> bool:
    """
    Função utilitária para criar RML a partir de CSV e EDF.
    
    Args:
        events_csv_path: Caminho para o CSV com eventos
        edf_file_path: Caminho para o arquivo EDF
        output_rml_path: Caminho de saída para o RML
        patient_info: Informações adicionais do paciente
        
    Returns:
        True se bem-sucedido, False caso contrário
    """
    generator = ImprovedRMLGenerator()
    return generator.create_rml_from_events(
        events_csv_path, edf_file_path, output_rml_path, patient_info
    )

# Exemplo de uso
if __name__ == "__main__":
    # Exemplo de criação de RML
    generator = ImprovedRMLGenerator()
    
    print("Gerador de RML melhorado criado com sucesso!")
    print(f"Mapeamentos suportados: {len(generator.standard_to_rml_mapping)}")
    print("Tipos de eventos suportados:")
    for standard_name, (family, rml_type) in generator.standard_to_rml_mapping.items():
        print(f"  {standard_name} -> {family}:{rml_type}")
