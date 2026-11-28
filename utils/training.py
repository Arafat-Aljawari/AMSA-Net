import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast, GradScaler
from configs.honghu import PCA_COMPONENTS, NUM_CLASSES, get_device
from models.rihp_net import RIHPNet
from utils.rotation import rotation_consistency_loss

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        return loss.mean()


def train_model(train_loader, epochs, class_distribution_train):
    device = get_device()
    print(f"Using device: {device}")
    
    
    
    net = RIHPNet(
        num_bands=PCA_COMPONENTS,
        num_classes=NUM_CLASSES,
        embed_dim=128,      # keep your D
        in2d_ch=8,          # 8 is a good default
        Nrot=8,             # C8 rotations; set 12 if you can afford it
        base_ch=32
    ).to(device)


    class_counts = [class_distribution_train.get(i, 0) for i in range(NUM_CLASSES)]
    print(f"HongHu training class counts: {class_counts}")
    class_weights_raw = [1.0 / (c if c > 0 else 1e-6) for c in class_counts]
    sum_class_weights = sum(class_weights_raw)
    class_weights_normalized = [w / sum_class_weights * NUM_CLASSES for w in class_weights_raw]
    alpha = torch.tensor(class_weights_normalized).to(device)
    print(f"Focal Loss alpha weights: {alpha.cpu().numpy()}")
    criterion = FocalLoss(gamma=2.0, alpha=alpha)
    optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    print("\nStarting model training...")
    total_loss_avg = 0.0
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        for i, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            with autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                outputs = net(data)
                loss_main = criterion(outputs, target)
                loss_cons = rotation_consistency_loss(net, data)
                loss = loss_main + 0.05 * loss_cons   # try 0.05–0.15

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
        scheduler.step()
        epoch_loss_avg = running_loss / len(train_loader)
        total_loss_avg = (total_loss_avg * epoch + epoch_loss_avg) / (epoch + 1)
        print(f'[Epoch: {epoch + 1:2d}] [Loss Avg: {total_loss_avg:.4f}] [Current Epoch Loss: {epoch_loss_avg:.4f}]')
    print('Finished Training')
    return net, device
