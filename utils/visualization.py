import os
import numpy as np
import scipy.io as sio
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from configs.honghu import RESULTS_DIR, BATCH_SIZE_TRAIN, PCA_COMPONENTS, WINDOW_SIZE

HONGHU_COLORS = np.array([
    [255, 0, 0],         # 1: Red roof
    [255, 255, 255],     # 2: Road
    [139, 69, 19],       # 3: Bare soil
    [255, 255, 0],       # 4: Cotton
    [255, 127, 80],      # 5: Cotton firewood
    [0, 255, 0],         # 6: Rape
    [0, 128, 0],         # 7: Chinese cabbage
    [0, 100, 0],         # 8: Pakchoi
    [175, 238, 238],     # 9: Cabbage
    [128, 0, 128],       # 10: Tuber mustard
    [221, 160, 221],     # 11: Brassica parachinensis
    [0, 0, 255],         # 12: Brassica chinensis
    [0, 0, 128],         # 13: Small brassica chinensis
    [219, 112, 147],     # 14: Lactuca sativa
    [139, 69, 19],       # 15: Celtuce
    [0, 255, 255],       # 16: Film covered lettuce
    [255, 140, 0],       # 17: Romaine lettuce
    [152, 251, 152],     # 18: Carrot
    [189, 183, 107],     # 19: White radish
    [0, 139, 139],       # 20: Garlic sprout
    [220, 220, 220],     # 21: Broad bean
    [255, 165, 0]        # 22: Tree
]) / 255.0

def save_classification_map(pred_map, save_path, dpi=1000):
    color_img = np.zeros((pred_map.shape[0], pred_map.shape[1], 3))
    for i in range(pred_map.shape[0]):
        for j in range(pred_map.shape[1]):
            val = pred_map[i, j]
            if val == 0:
                color_img[i, j] = [0, 0, 0]  # background as black
            else:
                color_img[i, j] = HONGHU_COLORS[val-1]
    
    plt.figure(figsize=(8, 8))
    plt.axis('off')
    plt.imshow(color_img)
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
    plt.close()

def generate_classification_map(model, device, dataloader, y_all, model_name='RIHP_Net'):
    model.eval()
    pred_map = []
    for inputs, _ in dataloader:
        inputs = inputs.to(device)
        with torch.no_grad():
            outputs = model(inputs)
            pred = torch.argmax(outputs, dim=1)
            pred_map.append(pred.cpu().numpy())
    pred_map = np.concatenate(pred_map)
    gt_shape = y_all.shape
    mask = y_all > 0
    full_map = np.zeros_like(y_all, dtype=int)
    full_map[mask] = pred_map + 1
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_path = RESULTS_DIR / f'{model_name}_map.png'
    save_classification_map(full_map, save_path, dpi=1000)
    print(f"Saved classification map to {save_path}")
    mat_map_filename = RESULTS_DIR / f'{model_name}_classification_map.mat'
    sio.savemat(mat_map_filename, {'classification_map': full_map})
    print(f"Classification map (.mat) saved to {mat_map_filename}")
    return full_map
