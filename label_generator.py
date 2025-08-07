#!/usr/bin/env python3
"""
Gerador de rótulos melhorado para análise de polissonografia.
Corrige problemas de mapeamento de eventos e nomenclatura inconsistente.
"""

import xml.etree.ElementTree as ET
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime

# Configurar logging
logger = logging.getLogger(__name__)

class ImprovedLabelGenerator:
    """
    Gerador de rótulos melhorado que corrige problemas de mapeamento de eventos
    e garante consistência na nomenclatura.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Inicializa o gerador de rótulos.
        
        Args:
            config: Dicionário de configuração do evento
        """
        self.config = config
        self.class_map = config.get('class_map', {})
        self.no_event_label = config.get('no_event_label', 0)
        
        # Mapeamento de eventos RML para nomes padronizados
        self.rml_event_mapping = self._create_rml_event_mapping()
        
        logger.info(f"LabelGenerator inicializado com {len(self.class_map)} classes")
        logger.debug(f"Mapeamento de classes: {self.class_map}")
    
    def _create_rml_event_mapping(self) -> Dict[str, str]:
        """
        Cria mapeamento entre eventos do RML e nomes padronizados.
        
        Returns:
            Dicionário mapeando eventos RML para nomes padronizados
        """
        mapping = {}
        
        # Mapeamentos baseados na análise do RML real
        rml_mappings = {
            # Eventos respiratórios
            ('Respiratory', 'ObstructiveApnea'): 'ObstructiveApnea',
            ('Respiratory', 'CentralApnea'): 'CentralApnea',
            ('Respiratory', 'MixedApnea'): 'MixedApnea',
            ('Respiratory', 'ObstructiveHypopnea'): 'ObstructiveHypopnea',
            ('Respiratory', 'CentralHypopnea'): 'CentralHypopnea',
            ('SpO2', 'RelativeDesaturation'): 'RelativeDesaturation',
            
            # Estágios do sono
            ('Sleep', 'Wake'): 'Wake',
            ('Sleep', 'NonREM1'): 'NonREM1',
            ('Sleep', 'NonREM2'): 'NonREM2',
            ('Sleep', 'NonREM3'): 'NonREM3',
            ('Sleep', 'REM'): 'REM',
            
            # Arousals
            ('Neuro', 'Arousal'): 'Arousal',
            
            # Movimentos de membros
            ('Limb', 'LegMovement'): 'LegMovement',
            ('Limb', 'PLMS'): 'PLMS',
            
            # Ronco
            ('Nasal', 'Snore'): 'Snore',
            
            # Eventos cardíacos (exemplos)
            ('Cardiac', 'Bradycardia'): 'Bradycardia',
            ('Cardiac', 'Tachycardia'): 'Tachycardia',
            ('Cardiac', 'SinusPause'): 'SinusPause',
            ('Cardiac', 'Arrhythmia'): 'Arrhythmia',
            
            # Bruxismo (exemplo)
            ('EMG', 'Bruxism'): 'Bruxism',
        }
        
        # Criar mapeamento direto
        for (family, event_type), standard_name in rml_mappings.items():
            key = f"{family}:{event_type}"
            mapping[key] = standard_name
            
            # Também mapear apenas o tipo (para compatibilidade)
            mapping[event_type] = standard_name
        
        return mapping
    
    def parse_rml_events(self, rml_file_path: str) -> List[Dict[str, Any]]:
        """
        Extrai eventos do arquivo RML com mapeamento correto.
        
        Args:
            rml_file_path: Caminho para o arquivo RML
            
        Returns:
            Lista de eventos extraídos
        """
        try:
            tree = ET.parse(rml_file_path)
            root = tree.getroot()
            
            events = []
            
            # Encontrar seção de eventos
            events_section = root.find('.//{http://www.respironics.com/PatientStudy.xsd}Events')
            if events_section is None:
                logger.warning("Seção de eventos não encontrada no RML")
                return events
            
            # Extrair eventos
            for event_elem in events_section.findall('.//{http://www.respironics.com/PatientStudy.xsd}Event'):
                family = event_elem.get('Family', '')
                event_type = event_elem.get('Type', '')
                start = float(event_elem.get('Start', 0))
                duration = float(event_elem.get('Duration', 0))
                
                # Mapear evento para nome padronizado
                event_key = f"{family}:{event_type}"
                standard_name = self.rml_event_mapping.get(event_key)
                
                if standard_name is None:
                    # Tentar mapear apenas pelo tipo
                    standard_name = self.rml_event_mapping.get(event_type)
                
                if standard_name is None:
                    logger.debug(f"Evento não mapeado: {family}:{event_type}")
                    continue
                
                # Verificar se o evento está no mapeamento de classes atual
                if standard_name not in self.class_map:
                    logger.debug(f"Evento {standard_name} não está no mapeamento de classes atual")
                    continue
                
                event_data = {
                    'family': family,
                    'type': event_type,
                    'standard_name': standard_name,
                    'start': start,
                    'duration': duration,
                    'end': start + duration,
                    'class_id': self.class_map[standard_name]
                }
                
                # Extrair atributos adicionais se existirem
                for child in event_elem:
                    if child.tag.endswith('HRBefore'):
                        event_data['hr_before'] = child.text
                    elif child.tag.endswith('HRExtreme'):
                        event_data['hr_extreme'] = child.text
                    elif child.tag.endswith('O2Before'):
                        event_data['o2_before'] = child.text
                    elif child.tag.endswith('O2Min'):
                        event_data['o2_min'] = child.text
                
                events.append(event_data)
            
            logger.info(f"Extraídos {len(events)} eventos do RML")
            
            # Estatísticas por tipo de evento
            event_counts = {}
            for event in events:
                standard_name = event['standard_name']
                event_counts[standard_name] = event_counts.get(standard_name, 0) + 1
            
            logger.info("Contagem de eventos por tipo:")
            for event_name, count in sorted(event_counts.items()):
                logger.info(f"  {event_name}: {count}")
            
            return events
            
        except ET.ParseError as e:
            logger.error(f"Erro ao analisar arquivo RML: {e}")
            return []
        except Exception as e:
            logger.error(f"Erro inesperado ao processar RML: {e}")
            return []
    
    def parse_rml_sleep_stages(self, rml_file_path: str) -> List[Dict[str, Any]]:
        """
        Extrai estágios do sono do arquivo RML.
        
        Args:
            rml_file_path: Caminho para o arquivo RML
            
        Returns:
            Lista de estágios do sono
        """
        try:
            tree = ET.parse(rml_file_path)
            root = tree.getroot()
            
            stages = []
            
            # Encontrar seção de staging
            staging_section = root.find('.//{http://www.respironics.com/PatientStudy.xsd}NeuroAdultAASMStaging')
            if staging_section is None:
                logger.warning("Seção de staging não encontrada no RML")
                return stages
            
            # Extrair estágios
            for stage_elem in staging_section.findall('.//{http://www.respironics.com/PatientStudy.xsd}Stage'):
                stage_type = stage_elem.get('Type', '')
                start = float(stage_elem.get('Start', 0))
                
                # Mapear estágio para nome padronizado
                standard_name = self.rml_event_mapping.get(stage_type, stage_type)
                
                if standard_name not in self.class_map:
                    logger.debug(f"Estágio {standard_name} não está no mapeamento de classes atual")
                    continue
                
                stage_data = {
                    'type': stage_type,
                    'standard_name': standard_name,
                    'start': start,
                    'duration': 30, # Estágios do sono geralmente têm 30 segundos de duração
                    'end': start + 30, # Adiciona o campo 'end' explicitamente
                    'class_id': self.class_map[standard_name]
                }
                
                stages.append(stage_data)
            
            logger.info(f"Extraídos {len(stages)} estágios do sono do RML")
            
            return stages
            
        except ET.ParseError as e:
            logger.error(f"Erro ao analisar arquivo RML: {e}")
            return []
        except Exception as e:
            logger.error(f"Erro inesperado ao processar estágios do RML: {e}")
            return []
    
    def generate_labels_for_windows(self, 
                                   windows: List[Tuple[float, float]], 
                                   events: List[Dict[str, Any]],
                                   min_overlap_ratio: float = 0.5) -> np.ndarray:
        """
        Gera rótulos para janelas baseado nos eventos.
        
        Args:
            windows: Lista de tuplas (start_time, end_time) das janelas
            events: Lista de eventos extraídos
            min_overlap_ratio: Proporção mínima de sobreposição para considerar evento
            
        Returns:
            Array numpy com rótulos para cada janela
        """
        labels = np.full(len(windows), self.no_event_label, dtype=int)
        
        for i, (window_start, window_end) in enumerate(windows):
            window_duration = window_end - window_start
            best_overlap = 0
            best_label = self.no_event_label
            
            for event in events:
                event_start = event['start']
                event_end = event['end']
                
                # Calcular sobreposição
                overlap_start = max(window_start, event_start)
                overlap_end = min(window_end, event_end)
                overlap_duration = max(0, overlap_end - overlap_start)
                
                if overlap_duration > 0:
                    overlap_ratio = overlap_duration / window_duration
                    
                    if overlap_ratio >= min_overlap_ratio and overlap_ratio > best_overlap:
                        best_overlap = overlap_ratio
                        best_label = event['class_id']
            
            labels[i] = best_label
        
        # Estatísticas dos rótulos
        unique_labels, counts = np.unique(labels, return_counts=True)
        logger.info("Distribuição de rótulos:")
        for label, count in zip(unique_labels, counts):
            # Encontrar nome da classe
            class_name = "Unknown"
            for name, class_id in self.class_map.items():
                if class_id == label:
                    class_name = name
                    break
            logger.info(f"  {class_name} (ID {label}): {count} janelas")
        
        return labels
    
    def validate_events(self, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Valida eventos extraídos e retorna estatísticas.
        
        Args:
            events: Lista de eventos extraídos
            
        Returns:
            Dicionário com estatísticas de validação
        """
        stats = {
            'total_events': len(events),
            'event_types': {},
            'duration_stats': {},
            'temporal_coverage': 0,
            'issues': []
        }
        
        if not events:
            stats['issues'].append("Nenhum evento encontrado")
            return stats
        
        # Estatísticas por tipo
        durations_by_type = {}
        for event in events:
            event_type = event['standard_name']
            duration = event['duration']
            
            if event_type not in stats['event_types']:
                stats['event_types'][event_type] = 0
                durations_by_type[event_type] = []
            
            stats['event_types'][event_type] += 1
            durations_by_type[event_type].append(duration)
        
        # Estatísticas de duração
        for event_type, durations in durations_by_type.items():
            durations = np.array(durations)
            stats['duration_stats'][event_type] = {
                'mean': float(np.mean(durations)),
                'std': float(np.std(durations)),
                'min': float(np.min(durations)),
                'max': float(np.max(durations)),
                'median': float(np.median(durations))
            }
        
        # Cobertura temporal
        if events:
            total_duration = sum(event['duration'] for event in events)
            recording_duration = max(event['end'] for event in events)
            stats['temporal_coverage'] = total_duration / recording_duration if recording_duration > 0 else 0
        
        # Verificar problemas
        for event in events:
            if event['duration'] <= 0:
                stats['issues'].append(f"Evento com duração inválida: {event}")
            if event['start'] < 0:
                stats['issues'].append(f"Evento com início inválido: {event}")
        
        return stats

def create_label_generator(event_type: str, config: Dict[str, Any]) -> ImprovedLabelGenerator:
    """
    Cria um gerador de rótulos para um tipo específico de evento.
    
    Args:
        event_type: Tipo de evento
        config: Configuração do evento
        
    Returns:
        Instância do gerador de rótulos
    """
    return ImprovedLabelGenerator(config)

# Exemplo de uso
if __name__ == "__main__":
    # Configuração de exemplo para eventos respiratórios
    config = {
        'class_map': {
            'ObstructiveApnea': 0,
            'CentralApnea': 1,
            'MixedApnea': 2,
            'ObstructiveHypopnea': 3,
            'RelativeDesaturation': 4,
            'NoEvent': 5
        },
        'no_event_label': 5
    }
    
    # Criar gerador
    generator = ImprovedLabelGenerator(config)
    
    # Exemplo de uso (seria usado com dados reais)
    print("Gerador de rótulos melhorado criado com sucesso!")
    print(f"Mapeamento RML: {len(generator.rml_event_mapping)} entradas")
    print(f"Classes suportadas: {list(config['class_map'].keys())}")