import torch
import torch.nn as nn
import torch.nn.functional as F
import config # Importado para o bloco de teste


class CNN_BiLSTM_Classifier(nn.Module):
    def __init__(self, input_size, cnn_channels, kernel_size, lstm_hidden_size, lstm_layers, num_classes, dropout=0.3):
        super(CNN_BiLSTM_Classifier, self).__init__()

        # CNN Layers - Aumentando a profundidade e adicionando pooling
        # A entrada da CNN é (Batch, Channels, Time_steps)
        # input_size aqui é o número de canais brutos (não features extraídas)
        self.cnn = nn.Sequential(
            nn.Conv1d(input_size, cnn_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.MaxPool1d(2),  # Pooling para reduzir a dimensionalidade
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.MaxPool1d(2),  # Pooling para reduzir a dimensionalidade
            nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size, padding=kernel_size // 2),  # Aumenta os canais de convolução
            nn.BatchNorm1d(cnn_channels * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # LSTM Layers - Camadas LSTM bidirecionais
        # A entrada da LSTM é (Batch, Time_steps, Features)
        # As features para a LSTM vêm da saída da CNN (cnn_channels * 2)
        self.bilstm = nn.LSTM(
            input_size=cnn_channels * 2,  # Aumento dos canais após CNN
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=True
        )

        # Atenção simples para agregação temporal (attention pooling)
        self.attention = nn.Sequential(
            nn.Linear(2 * lstm_hidden_size, 2 * lstm_hidden_size),
            nn.Tanh(),
            nn.Linear(2 * lstm_hidden_size, 1)
        )

        # Camada de classificação - Melhorando a arquitetura de saída
        # A entrada para o classificador é 2 * lstm_hidden_size (bidirecional)
        self.classifier = nn.Sequential(
            nn.Linear(2 * lstm_hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),  # Camada intermediária adicional
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

        # Normalização de camadas LSTM
        self.layer_norm = nn.LayerNorm(2 * lstm_hidden_size)

    def forward(self, x):
        # x entra como (B, T, C) onde T é o tempo (seq_len) e C é o número de canais
        # Para a CNN, precisamos (B, C, T)
        x = x.permute(0, 2, 1)  # (B, C, T)
        
        # Passando pela CNN
        # A CNN reduz a dimensão temporal (T) devido ao MaxPool1d
        x = self.cnn(x)  # (B, CNN_C, T_reduced)
        
        # Para a LSTM, precisamos (B, T_reduced, CNN_C)
        x = x.permute(0, 2, 1)  # (B, T_reduced, CNN_C)

        # Passando pela LSTM
        lstm_out, _ = self.bilstm(x)

        # Aplicando LayerNorm após o LSTM
        lstm_out = self.layer_norm(lstm_out)

        # Attention pooling em vez de média simples
        # lstm_out: (B, T, H2), attention_scores: (B, T, 1)
        attention_scores = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_scores.squeeze(-1), dim=1).unsqueeze(-1)  # (B, T, 1)
        lstm_out_weighted = (lstm_out * attention_weights).sum(dim=1)  # (B, H2)
        
        # Passando pelo classificador
        out = self.classifier(lstm_out_weighted)
        return out

# --- Bloco de Teste Opcional (Mantido do original) ---
if __name__ == "__main__":
    print("--- Testing CNN_BiLSTM_Classifier ---")

    try:
        from torchinfo import summary
    except ImportError:
        print("torchinfo não está disponível. Instalando...")
        import subprocess
        subprocess.check_call(["pip", "install", "torchinfo"])
        from torchinfo import summary

    # Determinar parâmetros com base no tipo de evento para teste
    # Simular o comportamento de get_event_config do main.py para o teste
    test_event_type = "respiratory_events" # Definir um tipo de evento padrão para o teste
    if test_event_type == "respiratory_events":
        test_input_size = len(config.RESPIRATORY_CHANNELS)
        test_num_classes = config.NUM_CLASSES_RESPIRATORY
        seq_len = int(config.WINDOW_SECONDS_RESPIRATORY * config.COMMON_FREQ_RESPIRATORY)
    elif test_event_type == "sleep_staging":
        test_input_size = len(config.SLEEP_STAGING_CHANNELS)
        test_num_classes = config.NUM_CLASSES_SLEEP
        seq_len = int(config.WINDOW_SECONDS_SLEEP * config.COMMON_FREQ_SLEEP)
    elif test_event_type == "arousal":
        test_input_size = len(config.AROUSAL_CHANNELS)
        test_num_classes = config.NUM_CLASSES_AROUSAL
        seq_len = int(config.WINDOW_SECONDS_AROUSAL * config.COMMON_FREQ_AROUSAL)
    elif test_event_type == "plm":
        test_input_size = len(config.PLM_CHANNELS)
        test_num_classes = config.NUM_CLASSES_PLM
        seq_len = int(config.WINDOW_SECONDS_PLM * config.COMMON_FREQ_PLM)
    elif test_event_type == "bruxism":
        test_input_size = len(config.BRUXISM_CHANNELS)
        test_num_classes = config.NUM_CLASSES_BRUXISM
        seq_len = int(config.WINDOW_SECONDS_BRUXISM * config.COMMON_FREQ_BRUXISM_EMG)
    elif test_event_type == "cardiac":
        test_input_size = len(config.CARDIAC_CHANNELS)
        test_num_classes = config.NUM_CLASSES_CARDIAC
        seq_len = int(config.WINDOW_SECONDS_CARDIAC * config.COMMON_FREQ_CARDIAC)
    elif test_event_type == "snore":
        test_input_size = len(config.SNORE_CHANNELS)
        test_num_classes = config.NUM_CLASSES_SNORE
        seq_len = int(config.WINDOW_SECONDS_SNORE * config.COMMON_FREQ_SNORE_AUDIO)
    elif test_event_type == "desaturation":
        test_input_size = len(config.DESATURATION_CHANNELS)
        test_num_classes = config.NUM_CLASSES_DESATURATION
        seq_len = int(config.WINDOW_SECONDS_DESATURATION * config.COMMON_FREQ_DESATURATION)
    else:
        raise ValueError(f"Tipo de evento inválido para teste do modelo: {test_event_type}")

    # Criar um dummy input para testar o modelo
    # (Batch_size, Time_steps, Features)
    dummy_input = torch.randn(config.BATCH_SIZE, seq_len, test_input_size)

    model = CNN_BiLSTM_Classifier(
        input_size=test_input_size,
        cnn_channels=config.CNN_CHANNELS,
        kernel_size=config.CNN_KERNEL_SIZE,
        lstm_hidden_size=config.LSTM_HIDDEN_SIZE,
        lstm_layers=config.LSTM_LAYERS,
        num_classes=test_num_classes,
        dropout=config.DROPOUT_RATE
    )

    print("\nResumo do Modelo:")
    summary(model, input_size=dummy_input.shape)

    output = model(dummy_input)
    print(f"\nOutput shape: {output.shape} (Esperado: ({config.BATCH_SIZE}, {test_num_classes}))")
    assert output.shape == (config.BATCH_SIZE, test_num_classes), "Output shape mismatch!"

    print("\n--- Teste CNN_BiLSTM_Classifier concluído com sucesso ---")


################################################################OUTROS MODELOS#################################################################################




# Comentários e outros modelos que estavam no seu arquivo original (TCN, BiLSTMClassifier antigo)
# foram mantidos abaixo, pois você pediu para não apagar nada importante.
# Eles estão comentados para não interferir com o modelo principal CNN_BiLSTM_Classifier.

# '''
# -*- coding: utf-8 -*-
# """Defines the Temporal Convolutional Network (TCN) classifier model architecture using PyTorch."""

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import config

# class Chomp1d(nn.Module):
#     """Removes the padding added by causal convolutions."""
#     def __init__(self, chomp_size):
#         super(Chomp1d, self).__init__()
#         self.chomp_size = chomp_size

#     def forward(self, x):
#         return x[:, :, :-self.chomp_size].contiguous()

# class TemporalBlock(nn.Module):
#     """A single temporal block for the TCN, with dilated causal convolutions and residual connections."""
#     def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
#         super(TemporalBlock, self).__init__()
#         self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
#                                stride=stride, padding=padding, dilation=dilation)
#         self.chomp1 = Chomp1d(padding)
#         self.relu1 = nn.ReLU()
#         self.dropout1 = nn.Dropout(dropout)

#         self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
#                                stride=stride, padding=padding, dilation=dilation)
#         self.chomp2 = Chomp1d(padding)
#         self.relu2 = nn.ReLU()
#         self.dropout2 = nn.Dropout(dropout)

#         self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
#                                  self.conv2, self.chomp2, self.relu2, self.dropout2)
#         self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
#         self.relu = nn.ReLU()
#         self.init_weights()

#     def init_weights(self):
#         self.conv1.weight.data.normal_(0, 0.01)
#         self.conv2.weight.data.normal_(0, 0.01)
#         if self.downsample is not None:
#             self.downsample.weight.data.normal_(0, 0.01)

#     def forward(self, x):
#         out = self.net(x)
#         res = x if self.downsample is None else self.downsample(x)
#         return self.relu(out + res)

# class TCNClassifier(nn.Module):
#     """Temporal Convolutional Network (TCN) model for sequence classification."""
#     def __init__(self, input_size, num_channels, kernel_size, dropout, num_classes):
#         super(TCNClassifier, self).__init__()
#         layers = []
#         num_levels = len(num_channels)
#         for i in range(num_levels):
#             dilation_size = 2 ** i
#             in_channels = input_size if i == 0 else num_channels[i-1]
#             out_channels = num_channels[i]
#             layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
#                                      padding=(kernel_size-1) * dilation_size, dropout=dropout)]

#         self.tcn = nn.Sequential(*layers)
#         self.linear = nn.Linear(num_channels[-1], num_classes)

#     def forward(self, x):
#         # x needs to be (batch_size, num_channels, seq_len) for Conv1d
#         # Our input is (batch_size, seq_len, num_features)
#         x = x.permute(0, 2, 1) # (batch_size, num_features, seq_len)
        
#         output = self.tcn(x)
#         # output is (batch_size, num_channels[-1], seq_len)
#         # We want to classify each time step, so apply linear layer to last dimension
#         output = output.permute(0, 2, 1) # (batch_size, seq_len, num_channels[-1])
#         output = self.linear(output)
#         return output

# # Alias to ensure compatibility with train.py and main.py
# BiLSTMModel = TCNClassifier


# # --- Optional Test Block ---
# if __name__ == "__main__":
#     print("--- Testing TCNClassifier ---")

#     test_input_size = len(config.RESPIRATORY_CHANNELS)
#     # num_channels defines the number of filters in each TCN layer
#     # Example: [25, 25, 25, 25] means 4 layers, each with 25 filters
#     test_num_channels = [config.HIDDEN_SIZE] * config.NUM_LAYERS_TCN # Reusing config values
#     test_kernel_size = 7 # Common kernel size for TCNs
#     test_dropout = config.DROPOUT_RATE
#     test_num_classes = config.NUM_CLASSES

#     batch_size = config.BATCH_SIZE
#     seq_len = int(config.WINDOW_SECONDS * config.COMMON_FREQ)
#     dummy_input = torch.randn(batch_size, seq_len, test_input_size)

#     model = TCNClassifier(
#         input_size=test_input_size,
#         num_channels=test_num_channels,
#         kernel_size=test_kernel_size,
#         dropout=test_dropout,
#         num_classes=test_num_classes
#     )

#     output = model(dummy_input)
#     print(f"Input shape: {dummy_input.shape}")
#     print(f"Output shape: {output.shape}")

#     try:
#         from torchinfo import summary
#         print("\nModel Summary:")
#         # For TCN, input_size should be (batch_size, seq_len, input_features)
#         summary(model, input_size=dummy_input.shape)
#     except ImportError:
#         print("\n(Install torchinfo for model summary: pip install torchinfo)")
#         print(model)

#     print("\n--- Teste model.py concluído com sucesso ---")
# '''



## -*- coding: utf-8 -*-
##"""Defines the BiLSTM classifier model architecture using PyTorch."""
##
##import torch
##import config  # To potentially use config values if needed directly
##
##class BiLSTMClassifier(nn.Module):
##    """Bidirectional LSTM model for sequence classification (time-step level)."""
##    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
##        super(BiLSTMClassifier, self).__init__()
##        self.num_layers = num_layers
##        self.hidden_size = hidden_size
##        lstm_dropout = dropout if num_layers > 1 else 0
##
##        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
##                            batch_first=True,
##                            bidirectional=True,
##                            dropout=lstm_dropout)
##        self.dropout = nn.Dropout(dropout)
##        self.fc = nn.Linear(hidden_size * 2, num_classes)
##
##    def forward(self, x):
##        lstm_out, _ = self.lstm(x)
##        out = self.dropout(lstm_out)
##        out = out.reshape(-1, out.shape[2])
##        out = self.fc(out)
##        out = out.view(x.size(0), x.size(1), -1)
##        return out

## # Alias to ensure compatibility with test.py
## BiLSTMModel = BiLSTMClassifier


## --- Optional Test Block ---
## if __name__ == "__main__":
##     print("--- Testing BiLSTMClassifier ---")
##
##     test_input_size = len(config.RESPIRATORY_CHANNELS)
##     test_hidden_size = config.HIDDEN_SIZE
##     test_num_layers = config.NUM_LSTM_LAYERS
##     test_num_classes = config.NUM_CLASSES
##     test_dropout = config.DROPOUT_RATE
##
##     batch_size = config.BATCH_SIZE
##     seq_len = int(config.WINDOW_SECONDS * config.COMMON_FREQ)
##     dummy_input = torch.randn(batch_size, seq_len, test_input_size)
##
##     model = BiLSTMClassifier(
##         input_size=test_input_size,
##         hidden_size=test_hidden_size,
##         num_layers=test_num_layers,
##         num_classes=test_num_classes,
##         dropout=test_dropout
##     )
##
##     output = model(dummy_input)
##     print(f"Input shape: {dummy_input.shape}")
##     print(f"Output shape: {output.shape}")
##
##     try:
##         from torchinfo import summary
##         print("\nModel Summary:")
##         summary(model, input_size=dummy_input.shape)
##     except ImportError:
##         print("\n(Install torchinfo for model summary: pip install torchinfo)")
##         print(model)
##
##     print("\n--- Teste model.py concluído com sucesso ---")