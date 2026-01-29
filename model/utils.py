import random
import numpy as np
import torch
import os
import matplotlib.pyplot as plt

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def draw_trajectory(epoch_trajectory, saved_file):
    epochs = list(range(1, len(epoch_trajectory) + 1))
    losses = [x[0] for x in epoch_trajectory]
    ndcgs = [x[3] for x in epoch_trajectory]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='blue')
    ax1.plot(epochs, losses, color='blue', label='Loss')
    ax1.tick_params(axis='y', labelcolor='blue')

    ax2 = ax1.twinx()
    ax2.set_ylabel('NDCG@10', color='red')
    ax2.plot(epochs, ndcgs, color='red', label='NDCG@10')
    ax2.tick_params(axis='y', labelcolor='red')

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='best')

    plt.title('Training Loss and NDCG@10 over Epochs')
    plt.tight_layout()

    plt.savefig(saved_file)
    plt.close(fig)