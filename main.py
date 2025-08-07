#!/usr/bin/env python3
"""
Pipeline de treinamento melhorado para análise de polissonografia.
Suporta treinamento individual de modelos e configurações específicas por evento.
"""

import argparse
import sys
import os
import logging
from typing import List, Optional

# Importar a configuração melhorada
try:
    from config import (
        SUPPORTED_EVENT_TYPES, 
        get_active_analysis, 
        set_active_analysis,
        get_event_config,
        EVENT_CONFIGS
    )
except ImportError:
    print("Erro: Não foi possível importar config_improved.py")
    print("Certifique-se de que o arquivo config_improved.py está no mesmo diretório.")
    sys.exit(1)

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def setup_environment():
    """Configura o ambiente necessário para o treinamento."""
    try:
        # Importar módulos necessários (simulando as importações originais)
        logger.info("Configurando ambiente de treinamento...")
        
        # Verificar se os arquivos necessários existem
        required_files = [
            'data_loader.py',
            'pre_processing.py', 
            'feature_extractor.py',
            'label_generator.py',
            'data_builder.py',
            'model.py',
            'train.py'
        ]
        
        missing_files = []
        for file in required_files:
            if not os.path.exists(file):
                missing_files.append(file)
        
        if missing_files:
            logger.warning(f"Arquivos não encontrados: {missing_files}")
            logger.warning("Continuando em modo de demonstração...")
        
        logger.info("Ambiente configurado com sucesso.")
        return True
        
    except Exception as e:
        logger.error(f"Erro ao configurar ambiente: {e}")
        return False

def train_single_event(event_type: str, verbose: bool = True, simulate_data_override: Optional[bool] = None) -> bool:
    """
    Treina um modelo para um tipo específico de evento.
    
    Args:
        event_type (str): Tipo de evento para treinar
        verbose (bool): Se deve imprimir informações detalhadas
        
    Returns:
        bool: True se o treinamento foi bem-sucedido, False caso contrário
    """
    if event_type not in SUPPORTED_EVENT_TYPES:
        logger.error(f"Tipo de evento não suportado: {event_type}")
        return False
    
    try:
        # Obter configuração específica do evento
        config = get_event_config(event_type)
        if simulate_data_override is not None:
            config["simulate_data"] = simulate_data_override
            logger.info(f"Iniciando treinamento para: {event_type}")
            logger.info(f"Configurações:")
            logger.info(f"  - SIMULATE_DATA: {config['simulate_data']}")
            logger.info(f"  - NUM_EPOCHS: {config['num_epochs']}")
            logger.info(f"  - LEARNING_RATE: {config['learning_rate']}")
            logger.info(f"  - BATCH_SIZE: {config['batch_size']}")
            logger.info(f"  - CNN_CHANNELS: {config['cnn_channels']}")
            logger.info(f"  - LSTM_HIDDEN_SIZE: {config['lstm_hidden_size']}")
            logger.info(f"  - DROPOUT_RATE: {config['dropout_rate']}")
        
        from train import train_model_pipeline
        train_model_pipeline(event_type, config)
        
        return True
        
    except Exception as e:
        logger.error(f"Erro durante treinamento de {event_type}: {e}")
        return False

def train_all_events(verbose: bool = True) -> bool:
    """
    Treina modelos para todos os tipos de eventos ativos.
    
    Args:
        verbose (bool): Se deve imprimir informações detalhadas
        
    Returns:
        bool: True se todos os treinamentos foram bem-sucedidos, False caso contrário
    """
    active_events = get_active_analysis()
    
    if verbose:
        logger.info(f"Iniciando treinamento para {len(active_events)} tipos de eventos:")
        for event in active_events:
            logger.info(f"  - {event}")
    
    success_count = 0
    failed_events = []
    
    for event_type in active_events:
        logger.info(f"\n{'='*50}")
        logger.info(f"TREINANDO: {event_type.upper()}")
        logger.info(f"{'='*50}")
        
        if train_single_event(event_type, verbose):
            success_count += 1
        else:
            failed_events.append(event_type)
    
    logger.info(f"\n{'='*50}")
    logger.info(f"RESUMO DO TREINAMENTO")
    logger.info(f"{'='*50}")
    logger.info(f"Sucessos: {success_count}/{len(active_events)}")
    
    if failed_events:
        logger.error(f"Falhas: {failed_events}")
        return False
    else:
        logger.info("Todos os treinamentos foram concluídos com sucesso!")
        return True

def list_supported_events():
    """Lista todos os tipos de eventos suportados."""
    print("Tipos de eventos suportados:")
    for i, event_type in enumerate(SUPPORTED_EVENT_TYPES, 1):
        config = get_event_config(event_type)
        print(f"  {i:2d}. {event_type}")
        print(f"      - Canais: {len(config['channel_map'])}")
        print(f"      - Classes: {config['num_classes']}")
        print(f"      - Dados sintéticos: {config['simulate_data']}")
        print(f"      - Épocas: {config['num_epochs']}")

def show_event_config(event_type: str):
    """Mostra a configuração detalhada de um tipo de evento."""
    if event_type not in SUPPORTED_EVENT_TYPES:
        print(f"Erro: Tipo de evento '{event_type}' não suportado.")
        return
    
    config = get_event_config(event_type)
    
    print(f"Configuração para {event_type}:")
    print(f"{'='*40}")
    print(f"Canais utilizados:")
    for key, channel in config['channel_map'].items():
        print(f"  {key}: {channel}")
    
    print(f"\nParâmetros de pré-processamento:")
    print(f"  Frequência comum: {config['common_freq']} Hz")
    print(f"  Filtro passa-baixa: {config['l_freq']} Hz")
    print(f"  Filtro passa-alta: {config['h_freq']} Hz")
    print(f"  Janela: {config['window_seconds']} segundos")
    
    print(f"\nMapeamento de classes:")
    for class_name, class_id in config['class_map'].items():
        print(f"  {class_name}: {class_id}")
    
    print(f"\nParâmetros de treinamento:")
    print(f"  Dados sintéticos: {config['simulate_data']}")
    print(f"  Épocas: {config['num_epochs']}")
    print(f"  Taxa de aprendizado: {config['learning_rate']}")
    print(f"  Tamanho do lote: {config['batch_size']}")
    print(f"  Canais CNN: {config['cnn_channels']}")
    print(f"  Tamanho LSTM: {config['lstm_hidden_size']}")
    print(f"  Dropout: {config['dropout_rate']}")

def main():
    """Função principal do pipeline de treinamento."""
    parser = argparse.ArgumentParser(
        description="Pipeline de treinamento para análise de polissonografia",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python main.py --train-all                    # Treina todos os modelos
  python main.py --train respiratory_events     # Treina apenas eventos respiratórios
  python main.py --train arousal plm            # Treina arousal e PLM
  python main.py --list                         # Lista eventos suportados
  python main.py --config arousal               # Mostra configuração do arousal
  python main.py --set-active arousal plm       # Define eventos ativos
        """
    )
    
    # Argumentos principais
    parser.add_argument('--train', nargs='*', metavar='EVENT_TYPE',
                       help='Treina modelos para tipos específicos de eventos')
    parser.add_argument('--train-all', action='store_true',
                       help='Treina modelos para todos os tipos de eventos ativos')
    parser.add_argument('--list', action='store_true',
                       help='Lista todos os tipos de eventos suportados')
    parser.add_argument('--config', metavar='EVENT_TYPE',
                       help='Mostra a configuração detalhada de um tipo de evento')
    parser.add_argument('--set-active', nargs='*', metavar='EVENT_TYPE',
                       help='Define quais tipos de eventos estão ativos para treinamento')
    parser.add_argument('--show-active', action='store_true',
                       help='Mostra os tipos de eventos atualmente ativos')
    
    # Argumentos opcionais
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Reduz a verbosidade da saída')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Aumenta a verbosidade da saída')
    parser.add_argument('--simulate-data', type=bool, help='Sobrescreve a configuração SIMULATE_DATA para o treinamento')
    
    args = parser.parse_args()
    
    # Configurar verbosidade
    verbose = not args.quiet
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    elif args.quiet:
        logging.getLogger().setLevel(logging.WARNING)
    
    # Verificar se pelo menos um argumento foi fornecido
    if not any([args.train, args.train_all, args.list, args.config, 
                args.set_active, args.show_active]):
        parser.print_help()
        return 1
    
    # Configurar ambiente
    if not setup_environment():
        logger.error("Falha ao configurar ambiente. Abortando.")
        return 1
    
    # Processar argumentos
    try:
        if args.list:
            list_supported_events()
            return 0
        
        if args.config:
            show_event_config(args.config)
            return 0
        
        if args.show_active:
            active_events = get_active_analysis()
            print(f"Eventos ativos: {', '.join(active_events)}")
            return 0
        
        if args.set_active is not None:
            if len(args.set_active) == 0:
                print("Erro: Especifique pelo menos um tipo de evento ou 'all'")
                return 1
            
            if 'all' in args.set_active:
                set_active_analysis('all')
                print("Todos os eventos foram ativados.")
            else:
                set_active_analysis(args.set_active)
                print(f"Eventos ativados: {', '.join(args.set_active)}")
            return 0
        
        if args.train_all:
            success = train_all_events(verbose)
            return 0 if success else 1
        
        if args.train is not None:
            if len(args.train) == 0:
                print("Erro: Especifique pelo menos um tipo de evento para treinar")
                return 1
            
            success_count = 0
            for event_type in args.train:
                if train_single_event(event_type, verbose, args.simulate_data):
                    success_count += 1
            
            if success_count == len(args.train):
                logger.info(f"Todos os {success_count} treinamentos foram concluídos com sucesso!")
                return 0
            else:
                logger.error(f"Apenas {success_count}/{len(args.train)} treinamentos foram bem-sucedidos.")
                return 1
    
    except KeyboardInterrupt:
        logger.info("Treinamento interrompido pelo usuário.")
        return 1
    except Exception as e:
        logger.error(f"Erro inesperado: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())