import torch
import torch.nn as nn
import torch.nn.functional as F

class SpectrogramExtractor(nn.Module):
    """Extracts spectrogram features from raw audio waveform."""
    def __init__(self, n_mels=80, n_fft=256, hop_length=100):
        super().__init__()
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.mel_spec = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=1),  # dummy for shape
            nn.ReLU()
        )

    def forward(self, x):
        # x: (B, T)
        x = x.unsqueeze(1)  # (B, 1, T)
        x = F.pad(x, (0, self.n_fft - x.shape[2] % self.n_fft))
        x = torch.stft(x, n_fft=self.n_fft, hop_length=self.hop_length, return_complex=True)
        x = torch.abs(x)  # magnitude spectrogram
        x = x.mean(dim=1)  # (B, F, T)
        x = x.transpose(1, 2)  # (B, T, F)
        return x


class TCNBlock(nn.Module):
    """Temporal Convolutional Network block."""
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding='same', dilation=dilation)
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.conv(x)
        x = self.batch_norm(x)
        x = F.relu(x)
        x = self.dropout(x)
        return x


class AudioFeatureExtractor(nn.Module):
    """End-to-end audio feature extractor using TCN."""
    def __init__(self, input_dim=80, hidden_dim=32, num_layers=3):
        super().__init__()
        self.spectrogram = SpectrogramExtractor()
        self.tcn_layers = nn.Sequential(
            TCNBlock(input_dim, hidden_dim, dilation=1),
            TCNBlock(hidden_dim, hidden_dim, dilation=2),
            TCNBlock(hidden_dim, hidden_dim, dilation=4)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.spectrogram(x)  # (B, T, F)
        x = x.transpose(1, 2)  # (B, F, T)
        x = self.tcn_layers(x)  # (B, F, T)
        x = self.pool(x)  # (B, F, 1)
        x = x.squeeze(-1)  # (B, F)
        return x
