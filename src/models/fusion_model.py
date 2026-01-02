import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """Cross-modal attention mechanism between audio and visual features."""
    def __init__(self, dim=32, num_heads=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, audio_features, visual_features):
        # audio_features: (B, T_a, D), visual_features: (B, T_v, D)
        B, T_a, D = audio_features.shape
        _, T_v, _ = visual_features.shape

        q = self.q_proj(audio_features)  # (B, T_a, D)
        k = self.k_proj(visual_features)  # (B, T_v, D)
        v = self.v_proj(visual_features)  # (B, T_v, D)

        # Compute attention
        q = q.view(B, T_a, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T_a, D/H)
        k = k.view(B, T_v, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T_v, D/H)
        v = v.view(B, T_v, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T_v, D/H)

        attn_weights = torch.einsum('bhtd,bhvd->bh tv', q, k) / (self.head_dim ** 0.5)  # (B, H, T_a, T_v)
        attn_weights = F.softmax(attn_weights, dim=-1)  # (B, H, T_a, T_v)
        attn_output = torch.einsum('bh tv,bhvd->bhtd', attn_weights, v)  # (B, H, T_a, D/H)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T_a, D)  # (B, T_a, D)
        attn_output = self.out_proj(attn_output)  # (B, T_a, D)
        return attn_output


class WeightedLateFusion(nn.Module):
    """Weighted late fusion of audio and visual features."""
    def __init__(self, audio_dim=32, visual_dim=12, output_dim=32):
        super().__init__()
        self.audio_proj = nn.Linear(audio_dim, output_dim)
        self.visual_proj = nn.Linear(visual_dim, output_dim)
        self.fusion_weight = nn.Parameter(torch.tensor([0.5, 0.5]))  # learnable weights

    def forward(self, audio_features, visual_features):
        audio_proj = self.audio_proj(audio_features)  # (B, D)
        visual_proj = self.visual_proj(visual_features)  # (B, D)
        fused = self.fusion_weight[0] * audio_proj + self.fusion_weight[1] * visual_proj
        return fused


class EmotionClassifier(nn.Module):
    """Final emotion classifier."""
    def __init__(self, input_dim=32, num_classes=6):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        x = F.relu(x)
        x = self.fc(x)
        return F.softmax(x, dim=1)


class AudioFeatureExtractor(nn.Module):
    """End-to-end audio feature extractor using TCN."""
    def __init__(self, input_dim=80, hidden_dim=32, num_layers=3):
        super().__init__()
        self.spectrogram = nn.Linear(input_dim, 32)  # Simplified
        self.tcn_layers = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.spectrogram(x)  # (B, T, F) -> (B, T, 32)
        x = x.transpose(1, 2)  # (B, 32, T)
        x = self.tcn_layers(x)  # (B, 32, T)
        x = self.pool(x)  # (B, 32, 1)
        x = x.squeeze(-1)  # (B, 32)
        return x


class VideoFeatureExtractor(nn.Module):
    """Video feature extractor using AU detection + TCN."""
    def __init__(self, num_au=12, hidden_dim=32, num_layers=3):
        super().__init__()
        self.au_extractor = nn.Linear(3 * 32 * 32, num_au)  # Simplified
        self.tcn_layers = nn.Sequential(
            nn.Linear(num_au, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # x: (B, T, H, W, C) -> reshape to (B*T, C, H, W)
        B, T, H, W, C = x.shape
        x = x.view(B * T, C, H, W)
        x = x.view(B * T, -1)  # Flatten
        x = self.au_extractor(x)  # (B*T, num_au)
        x = x.view(B, T, -1).transpose(1, 2)  # (B, num_au, T)
        x = self.tcn_layers(x)  # (B, num_au, T)
        x = self.pool(x)  # (B, num_au, 1)
        x = x.squeeze(-1)  # (B, num_au)
        return x


class MultiModalEmotionRecognizer(nn.Module):
    """Full multi-modal emotion recognition model."""
    def __init__(self, audio_dim=80, visual_dim=12, num_classes=6):
        super().__init__()
        self.audio_extractor = AudioFeatureExtractor(input_dim=audio_dim, hidden_dim=32)
        self.video_extractor = VideoFeatureExtractor(num_au=visual_dim, hidden_dim=32)
        self.cross_attention = CrossModalAttention(dim=32)
        self.fusion = WeightedLateFusion(audio_dim=32, visual_dim=visual_dim, output_dim=32)
        self.classifier = EmotionClassifier(input_dim=32, num_classes=num_classes)

    def forward(self, audio, video):
        # audio: (B, T_audio)
        # video: (B, T_video, H, W, C)
        audio_features = self.audio_extractor(audio)  # (B, 32)
        visual_features = self.video_extractor(video)  # (B, 12)

        # Cross-modal attention (optional: reshape to sequence if needed)
        # For simplicity, we treat as static features
        fused_features = self.fusion(audio_features, visual_features)
        output = self.classifier(fused_features)
        return output