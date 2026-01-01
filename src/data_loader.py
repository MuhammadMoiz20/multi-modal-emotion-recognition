import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SyntheticEmotionDataset(Dataset):
    """Synthetic dataset for testing."""
    def __init__(self, num_samples=100, seq_len=10, audio_dim=16, visual_dim=12, num_classes=6):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.audio_dim = audio_dim
        self.visual_dim = visual_dim
        self.num_classes = num_classes
        self.data = []
        self.labels = []
        for i in range(num_samples):
            # audio: (T,)
            audio = torch.randn(seq_len, audio_dim)
            # video: (T, H, W, C) -> we'll use (T, 32, 32, 3) for simplicity
            video = torch.randn(seq_len, 32, 32, 3)
            # label: one-hot
            label = torch.zeros(num_classes)
            label[torch.randint(0, num_classes, (1,))] = 1.0
            self.data.append((audio, video))
            self.labels.append(label)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        audio, video = self.data[idx]
        label = self.labels[idx]
        return audio, video, label


def get_dataloader(batch_size=2, num_samples=10, seq_len=10):
    """Get synthetic dataloader for testing."""
    dataset = SyntheticEmotionDataset(num_samples=num_samples, seq_len=seq_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)
