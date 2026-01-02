import torch
import torch.nn as nn
import torch.nn.functional as F

class FacialAUExtractor(nn.Module):
    """CNN for detecting Facial Action Units (AUs) from video frames."""
    def __init__(self, num_au=12, input_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_au)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class VideoFeatureExtractor(nn.Module):
    """Video feature extractor using AU detection + TCN."""
    def __init__(self, num_au=12, hidden_dim=32, num_layers=3):
        super().__init__()
        self.au_extractor = FacialAUExtractor(num_au=num_au)
        self.tcn_layers = nn.Sequential(
            nn.Conv1d(num_au, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x: (B, T, H, W, C) -> reshape to (B*T, C, H, W)
        B, T, H, W, C = x.shape
        x = x.view(B * T, C, H, W)
        x = self.au_extractor(x)  # (B*T, num_au)
        x = x.view(B, T, -1).transpose(1, 2)  # (B, num_au, T)
        x = self.tcn_layers(x)  # (B, num_au, T)
        x = self.pool(x)  # (B, num_au, 1)
        x = x.squeeze(-1)  # (B, num_au)
        return x
