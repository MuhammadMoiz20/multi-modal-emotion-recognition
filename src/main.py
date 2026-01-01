import torch
import torch.nn as nn
from torch.optim import Adam
from src.models.fusion_model import MultiModalEmotionRecognizer
from src.data_loader import get_dataloader


def train_model():
    """Train the model on synthetic data."""
    model = MultiModalEmotionRecognizer()
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    dataloader = get_dataloader(batch_size=2, num_samples=10, seq_len=10)

    model.train()
    for batch_idx, (audio, video, label) in enumerate(dataloader):
        optimizer.zero_grad()
        audio = audio.permute(1, 0, 2)  # (T, B, D) -> (B, T, D)
        video = video.permute(1, 0, 2, 3, 4)  # (T, B, H, W, C) -> (B, T, H, W, C)
        label = label.argmax(dim=1)  # convert to class index
        output = model(audio, video)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        print(f'Batch {batch_idx}, Loss: {loss.item():.4f}')

if __name__ == '__main__':
    train_model()
