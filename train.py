# -*- coding: utf-8 -*-
"""Handles the training and validation loops for the BiLSTM model with scheduler and early stopping."""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import config
import time
import numpy as np
from collections import defaultdict
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from collections import Counter 
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau # Importar o scheduler
from sklearn.model_selection import GroupShuffleSplit
import random

# Importar as funções de carregamento e pré-processamento
from data_loader import load_edf_file
from label_generator import ImprovedLabelGenerator
from pre_processing import normalize_data_by_channel, segment_data_and_labels
from model import CNN_BiLSTM_Classifier

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Usar CrossEntropyLoss com pesos se alpha for fornecido
        if self.alpha is not None:
            BCE_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        else:
            BCE_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        pt = torch.exp(-BCE_loss)
        F_loss = (1-pt)**self.gamma * BCE_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss

# Função para calcular o rótulo dominante de uma janela
def get_dominant_label(label_window, event_type):
    """Calcula o rótulo mais frequente em uma janela, priorizando eventos sobre 'No Event' ou 'Wake' para estagiação."""
    # Garantir que label_window seja um array numpy com tipo inteiro
    if isinstance(label_window, torch.Tensor):
        label_window = label_window.cpu().numpy()
    
    label_window = label_window.astype(int)
    labels, counts = np.unique(label_window, return_counts=True)
    
    if event_type == "respiratory_events":
        # Para eventos respiratórios, prioriza eventos sobre 'No Event'
        event_labels = labels[labels != config.NO_EVENT_LABEL_RESPIRATORY]
        event_counts = counts[labels != config.NO_EVENT_LABEL_RESPIRATORY]

        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_RESPIRATORY)
    
    elif event_type == "sleep_staging":
        # Para estagiação do sono, o rótulo dominante é simplesmente o mais frequente
        # (não há um rótulo "sem evento" que deva ser priorizado ou despriorizado)
        if len(labels) > 0:
            return int(labels[np.argmax(counts)])
        return int(config.SLEEP_STAGE_MAPPING.get("Wake", 0)) # Fallback para Wake
    elif event_type == "arousal":
        event_labels = labels[labels != config.NO_EVENT_LABEL_AROUSAL]
        event_counts = counts[labels != config.NO_EVENT_LABEL_AROUSAL]
        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_AROUSAL)
    elif event_type == "plm":
        event_labels = labels[labels != config.NO_EVENT_LABEL_PLM]
        event_counts = counts[labels != config.NO_EVENT_LABEL_PLM]
        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_PLM)
    elif event_type == "bruxism":
        event_labels = labels[labels != config.NO_EVENT_LABEL_BRUXISM]
        event_counts = counts[labels != config.NO_EVENT_LABEL_BRUXISM]
        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_BRUXISM)
    elif event_type == "cardiac":
        event_labels = labels[labels != config.NO_EVENT_LABEL_CARDIAC]
        event_counts = counts[labels != config.NO_EVENT_LABEL_CARDIAC]
        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_CARDIAC)
    elif event_type == "snore":
        event_labels = labels[labels != config.NO_EVENT_LABEL_SNORE]
        event_counts = counts[labels != config.NO_EVENT_LABEL_SNORE]
        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_SNORE)
    elif event_type == "desaturation":
        event_labels = labels[labels != config.NO_EVENT_LABEL_DESATURATION]
        event_counts = counts[labels != config.NO_EVENT_LABEL_DESATURATION]
        if len(event_labels) > 0:
            return int(event_labels[np.argmax(event_counts)])
        return int(config.NO_EVENT_LABEL_DESATURATION)
    
    # Fallback para outros tipos de evento, se houver
    if len(labels) > 0:
        return int(labels[np.argmax(counts)])
    return 0 # Valor padrão se não houver rótulos


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_class_weights(labels, num_classes, beta: float = 0.999, min_weight=0.1, max_weight=10.0):
    """Calcula pesos de classe usando Effective Number of Samples (Cui et al.)."""
    class_counts = Counter(labels)
    weights = torch.ones(num_classes, dtype=torch.float32)

    for i in range(num_classes):
        count = class_counts.get(i, 0)
        if count > 0:
            effective_num = (1.0 - beta**count) / (1.0 - beta)
            weight = 1.0 / effective_num
            weight = float(np.clip(weight, min_weight, max_weight))
        else:
            weight = max_weight
        weights[i] = weight

    # Normalizar por média para manter escala razoável (não somar 1)
    weights = weights / weights.mean().clamp(min=1e-8)
    return weights


class AugmentingDataset(torch.utils.data.Dataset):
    """Aplica aumentação leve on-the-fly aos segmentos de treino."""
    def __init__(self, X_tensor: torch.Tensor, y_tensor: torch.Tensor,
                 noise_std: float = 0.02, scale_range: tuple = (0.9, 1.1)):
        self.X = X_tensor
        self.y = y_tensor
        self.noise_std = noise_std
        self.scale_range = scale_range

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        # Probabilistic augmentations
        if np.random.rand() < 0.5:
            # Scaling por canal
            scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
            x = x * scale
        if np.random.rand() < 0.5:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        return x, y


def train_model(model, train_loader, learning_rate, num_epochs, model_save_path, class_weights_tensor, event_type, val_loader=None):
    """
    Executa o loop de treinamento do modelo com cálculo de macro-F1 por época
    e salva o modelo de acordo com o melhor macro-F1.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=config.WEIGHT_DECAY)
    # Usar FocalLoss com os pesos de classe
    criterion = FocalLoss(alpha=class_weights_tensor.to(device), gamma=2, reduction='mean')
    
    best_macro_f1 = 0.0  # melhor macro-f1 inicial
    epochs_no_improve = 0
    early_stop_patience = config.EARLY_STOP_PATIENCE # Definido em config.py
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=config.LR_SCHEDULER_FACTOR, patience=config.LR_SCHEDULER_PATIENCE)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        for inputs, labels_batch in train_loader:
            inputs, labels_batch = inputs.to(device), labels_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(inputs)
                loss = criterion(outputs, labels_batch)
            scaler.scale(loss).backward()
            # Clipping para estabilizar
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())

            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels_batch.cpu().numpy())

        # cálculo do loss e acurácia
        epoch_loss = running_loss / max(1, len(train_loader))
        train_acc = accuracy_score(all_labels, all_preds)

        # calcular macro_f1
        report = classification_report(all_labels, all_preds, output_dict=True, zero_division=0)
        macro_f1 = report['macro avg']['f1-score']

        print(f"[Época {epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f} | Acurácia: {train_acc:.4f} | Macro-F1: {macro_f1:.4f}")

        # validação opcional
        if val_loader:
            model.eval()
            val_preds = []
            val_labels = []
            with torch.no_grad():
                for val_inputs, val_labels_batch in val_loader:
                    val_inputs = val_inputs.to(device)
                    val_labels_batch = val_labels_batch.to(device)

                    outputs = model(val_inputs)
                    _, predicted = torch.max(outputs.data, 1)

                    val_preds.extend(predicted.cpu().numpy())
                    val_labels.extend(val_labels_batch.cpu().numpy())

            val_acc = accuracy_score(val_labels, val_preds)
            val_report = classification_report(val_labels, val_preds, output_dict=True, zero_division=0)
            val_macro_f1 = val_report['macro avg']['f1-score']
            print(f"[Validação] Acurácia: {val_acc:.4f} | Macro-F1: {val_macro_f1:.4f}")

            # Atualizar o scheduler com o macro_f1 de validação
            scheduler.step(val_macro_f1)

            # Early Stopping
            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                epochs_no_improve = 0
                os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
                torch.save(model.state_dict(), model_save_path)
                print(f"[SALVO] Modelo salvo com macro-F1 {val_macro_f1:.4f} na época {epoch+1}")
            else:
                epochs_no_improve += 1
                print(f"[Early Stopping] Sem melhoria por {epochs_no_improve} épocas.")
                if epochs_no_improve == early_stop_patience:
                    print("[Early Stopping] Parando treinamento.")
                    break
        else:
            # Se não houver val_loader, usa o macro_f1 de treinamento para salvar o modelo e early stopping
            if macro_f1 > best_macro_f1:
                best_macro_f1 = macro_f1
                epochs_no_improve = 0
                os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
                torch.save(model.state_dict(), model_save_path)
                print(f"[SALVO] Modelo salvo com macro-F1 {macro_f1:.4f} na época {epoch+1}")
            else:
                epochs_no_improve += 1
                print(f"[Early Stopping] Sem melhoria por {epochs_no_improve} épocas.")
                if epochs_no_improve == early_stop_patience:
                    print("[Early Stopping] Parando treinamento.")
                    break

    return model


def evaluate_model(model, test_loader, model_path, num_classes, class_mapping, results_path, event_type):
    """
    Avalia o modelo treinado no conjunto de teste.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels_window in test_loader:
            inputs, labels_window = inputs.to(device), labels_window.to(device)
            # labels_window já é o rótulo dominante de cada janela
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels_window.cpu().numpy())

    # Gerar relatório de classificação
    if event_type == "respiratory_events":
        # Certifique-se de que a ordem dos nomes das classes corresponde aos rótulos numéricos
        # Crie uma lista de nomes de classes que inclua todas as classes mapeadas e a classe NO_EVENT_LABEL
        # Primeiro, crie um dicionário invertido para mapear IDs para nomes
        inv_class_mapping = {v: k for k, v in class_mapping.items()}
        # Adicione o NO_EVENT_LABEL ao mapeamento invertido se ainda não estiver lá
        if config.NO_EVENT_LABEL_RESPIRATORY not in inv_class_mapping:
            inv_class_mapping[config.NO_EVENT_LABEL_RESPIRATORY] = "No Event"
        
        # Ordene os nomes das classes pelo ID numérico
        class_names = [inv_class_mapping[i] for i in sorted(inv_class_mapping.keys())]
        # Garante que class_names tenha o tamanho correto, preenchendo com rótulos genéricos se necessário
        # Isso é necessário porque o modelo pode prever classes que não estão presentes no conjunto de teste
        # ou para garantir que o relatório de classificação tenha o número correto de colunas.
        for i in range(num_classes):
            if i not in inv_class_mapping:
                inv_class_mapping[i] = f"Class_{i}"
        class_names = [inv_class_mapping[i] for i in sorted(inv_class_mapping.keys())]

    elif event_type == "sleep_staging":
        class_names = [k for k, v in sorted(class_mapping.items(), key=lambda item: item[1])]
    else:
        # Para outros eventos, use os nomes das classes do mapeamento, se existirem
        # ou rótulos genéricos se não houver mapeamento específico
        inv_class_mapping = {v: k for k, v in class_mapping.items()}
        class_names = [inv_class_mapping.get(i, f"Class_{i}") for i in range(num_classes)]

    report = classification_report(all_labels, all_preds, target_names=class_names, labels=np.arange(num_classes), zero_division=0)
    print("\nRelatório de Classificação:\n", report)

    # Salvar resultados
    with open(results_path, "w") as f:
        f.write("Relatório de Classificação:\n")
        f.write(report)
    print(f"Resultados salvos em {results_path}")


def train_model_pipeline(event_type, event_config):
    """
    Função principal para orquestrar o pipeline de treinamento para um tipo de evento específico.
    """
    print(f"--- Iniciando pipeline de treinamento para {event_type} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    set_seed(42)

    channel_mapping = event_config["channel_map"]
    common_freq = event_config["common_freq"]
    l_freq = event_config["l_freq"]
    h_freq = event_config["h_freq"]
    window_seconds = event_config["window_seconds"]
    class_mapping = event_config["class_map"]
    no_event_label = event_config["no_event_label"]
    num_classes = event_config["num_classes"]
    model_save_path = config.get_model_path(event_type)
    results_path = config.get_results_path(event_type)
    input_size_model = len(channel_mapping) # Corrigido para usar o número de canais
    
    label_generator = ImprovedLabelGenerator(event_config)

    # Acumular dados por arquivo (para split por grupo)
    X_per_file = []
    y_per_file = []
    file_ids = []
    file_counter = 0

    # Carregar dados originais para teste de treinamento
    for edf_path, rml_path in config.get_original_files():
        raw_data, sfreq, _ = load_edf_file(
            edf_path, channel_mapping,
            common_freq, l_freq, h_freq
        )
        if raw_data is None:
            continue

        if event_type == "sleep_staging":
            events_or_stages = label_generator.parse_rml_sleep_stages(rml_path)
        else:
            events_or_stages = label_generator.parse_rml_events(rml_path)

        # Criar janelas de tempo para os rótulos
        total_samples_edf = raw_data.shape[1]
        window_samples = int(window_seconds * common_freq)
        step_size = int(window_samples * (1 - config.OVERLAP_PERCENT))
        
        windows = []
        for i in range(0, total_samples_edf - window_samples + 1, step_size):
            windows.append((i / common_freq, (i + window_samples) / common_freq))

        labels = label_generator.generate_labels_for_windows(
            windows, events_or_stages, min_overlap_ratio=config.MIN_EVENT_RATIO
        )
        # Ajustar o tamanho dos rótulos para corresponder ao raw_data
        labels_full = np.full(total_samples_edf, no_event_label, dtype=int)
        for idx, (win_start_sec, win_end_sec) in enumerate(windows):
            start_sample = int(win_start_sec * common_freq)
            end_sample = int(win_end_sec * common_freq)
            if idx < len(labels):
                labels_full[start_sample:end_sample] = labels[idx]

        if labels_full.size == 0 or labels_full.shape[0] != raw_data.shape[1]:
            continue

        X_file, y_file = segment_data_and_labels(
            normalize_data_by_channel(raw_data), labels_full, window_samples, config.OVERLAP_PERCENT, no_event_label, config.MIN_EVENT_RATIO, event_type
        )
        if X_file is not None and X_file.size > 0:
            X_per_file.append(X_file)
            y_per_file.append(y_file)
            file_ids.extend([file_counter] * len(y_file))
            file_counter += 1

    # Se simulate_data for True, gerar dados sintéticos
    if event_config["simulate_data"]:
        print(f"Gerando dados sintéticos para {event_type}...")
        augmented_data_dir = config.get_augmented_data_path(event_type)
        from data_builder import generate_augmented_data_files
        generate_augmented_data_files(
            original_files=config.get_original_files(),
            output_dir=augmented_data_dir,
            channel_mapping=channel_mapping,
            common_freq=common_freq,
            l_freq=l_freq,
            h_freq=h_freq,
            window_seconds=window_seconds,
            overlap_percent=config.OVERLAP_PERCENT,
            class_mapping=class_mapping,
            no_event_label=no_event_label,
            min_event_ratio=config.MIN_EVENT_RATIO,
            noise_level=config.NOISE_LEVEL,
            scale_factor_range=config.SCALE_FACTOR_RANGE,
            augmentation_factors_per_class=config.AUGMENTATION_FACTORS_PER_CLASS,
            num_augmented_files=config.NUM_AUGMENTED_FILES,
            target_augmented_duration_sec=config.TARGET_AUGMENTED_DURATION_SEC,
            no_event_ratio=config.NO_EVENT_RATIO,
            current_event_type=event_type,
            simulate_data=event_config["simulate_data"]
        )
        
        # Carregar os dados aumentados para treinamento
        if os.path.exists(augmented_data_dir):
            for root, _, files in os.walk(augmented_data_dir):
                for file in files:
                    if file.endswith(".edf"):
                        edf_path = os.path.join(root, file)
                        rml_path = os.path.join(root, file.replace(".edf", ".rml"))
                        
                        raw_data, sfreq, _ = load_edf_file(
                            edf_path, channel_mapping,
                            common_freq, l_freq, h_freq
                        )
                        if raw_data is None:
                            continue

                        if event_type == "sleep_staging":
                            events_or_stages = label_generator.parse_rml_sleep_stages(rml_path)
                        else:
                            events_or_stages = label_generator.parse_rml_events(rml_path)

                        total_samples_edf = raw_data.shape[1]
                        window_samples_aug = int(window_seconds * common_freq)
                        step_size_aug = int(window_samples_aug * (1 - config.OVERLAP_PERCENT))
                        
                        windows_aug = []
                        for i in range(0, total_samples_edf - window_samples_aug + 1, step_size_aug):
                            windows_aug.append((i / common_freq, (i + window_samples_aug) / common_freq))

                        labels_aug = label_generator.generate_labels_for_windows(
                            windows_aug, events_or_stages, min_overlap_ratio=config.MIN_EVENT_RATIO
                        )
                        labels_full_aug = np.full(total_samples_edf, no_event_label, dtype=int)
                        for idx, (win_start_sec, win_end_sec) in enumerate(windows_aug):
                            start_sample = int(win_start_sec * common_freq)
                            end_sample = int(win_end_sec * common_freq)
                            if idx < len(labels_aug):
                                labels_full_aug[start_sample:end_sample] = labels_aug[idx]

                        if labels_full_aug.size == 0 or labels_full_aug.shape[0] != raw_data.shape[1]:
                            continue

                        X_file_aug, y_file_aug = segment_data_and_labels(
                            normalize_data_by_channel(raw_data), labels_full_aug, window_samples_aug, config.OVERLAP_PERCENT, no_event_label, config.MIN_EVENT_RATIO, event_type
                        )
                        if X_file_aug is not None and X_file_aug.size > 0:
                            X_per_file.append(X_file_aug)
                            y_per_file.append(y_file_aug)
                            file_ids.extend([file_counter] * len(y_file_aug))
                            file_counter += 1

    if not X_per_file:
        print("Nenhum dado disponível para treinamento (nem original nem simulado). Abortando este evento.")
        return

    # Concatenar tudo e criar grupos por arquivo
    X_combined = np.concatenate(X_per_file, axis=0)
    y_combined = np.concatenate(y_per_file, axis=0)
    groups = np.array(file_ids)
    print(f"Dados combinados. X shape: {X_combined.shape}, y shape: {y_combined.shape}, num arquivos: {groups.max()+1}")

    # Divisão em conjuntos de treinamento e teste por arquivo (group-aware)
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE, random_state=42)
    train_idx, test_idx = next(gss.split(X_combined, y_combined, groups=groups))

    X_train = X_combined[train_idx]
    y_train = y_combined[train_idx]
    X_test = X_combined[test_idx]
    y_test = y_combined[test_idx]

    # Balanceamento de dados no TREINO apenas
    print("Balanceando dados de treino...")
    from data_builder import balance_segments_uniformly
    X_train_bal, y_train_bal = balance_segments_uniformly(
        X_train, y_train, class_mapping, no_event_label, config.NO_EVENT_RATIO
    )
    if X_train_bal.size == 0:
        print("Aviso: Após balanceamento, não há dados de treino suficientes. Usando treino sem balanceamento.")
        X_train_bal, y_train_bal = X_train, y_train
    print(f"Dados de treino balanceados. X shape: {X_train_bal.shape}, y shape: {y_train_bal.shape}")

    # Converter para tensores PyTorch
    X_train_tensor = torch.tensor(X_train_bal, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_bal, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.long)

    # Criar DataLoaders (com aumentação on-the-fly no treino)
    train_dataset = AugmentingDataset(X_train_tensor, y_train_tensor, noise_std=0.02, scale_range=(0.9, 1.1))
    train_loader = DataLoader(train_dataset, batch_size=event_config["batch_size"], shuffle=True, drop_last=False)

    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=event_config["batch_size"], shuffle=False)

    # Calcular pesos de classe com base no TREINO balanceado
    class_weights = calculate_class_weights(y_train_bal, num_classes)
    print(f"Pesos de classe calculados: {class_weights}")

    # Inicializar modelo
    model = CNN_BiLSTM_Classifier(
        input_size=input_size_model,
        cnn_channels=event_config["cnn_channels"],
        kernel_size=config.CNN_KERNEL_SIZE, # Adicionado kernel_size
        lstm_hidden_size=event_config["lstm_hidden_size"],
        lstm_layers=config.LSTM_LAYERS, # Adicionado lstm_layers
        num_classes=num_classes,
        dropout=event_config["dropout_rate"]
    )

    # Treinar modelo
    print("Iniciando treinamento do modelo...")
    trained_model = train_model(
        model, train_loader, event_config["learning_rate"], event_config["num_epochs"],
        model_save_path, class_weights, event_type, val_loader=test_loader
    )

    # Avaliar modelo
    print("Avaliando modelo...")
    evaluate_model(trained_model, test_loader, model_save_path, num_classes, class_mapping, results_path, event_type)

    print(f"--- Pipeline de treinamento para {event_type} concluído ---")
