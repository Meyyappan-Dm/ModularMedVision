import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import gzip
import pickle
import os
import time
from datetime import datetime

from modules.loss import LossManager
from modules.trainer import Trainer
from modules.util import create_one_hot
import modules.global_config as global_cfg


def loadMNIST(data_path):
    with gzip.open(data_path, 'rb') as f:
        try:
            train_set, valid_set, test_set = pickle.load(f, encoding='latin1')
        except Exception:
            train_set, valid_set, test_set = pickle.load(f)
    test_set_x, test_set_y = test_set
    valid_set_x, valid_set_y = valid_set
    train_set_x, train_set_y = train_set
    return [(train_set_x, train_set_y), (valid_set_x, valid_set_y), (test_set_x, test_set_y)]

class MNISTDataset(Dataset):
    def __init__(self, X, Y):
        # X shape: [N, 28, 28, 1], Y shape: [N, 10, 1, 1]
        self.X = torch.from_numpy(X).float().permute(0, 3, 1, 2)  # [N, 1, 28, 28]
        self.Y = torch.from_numpy(Y).float().squeeze(-1).squeeze(-1)  # [N, 10]

    def __len__(self):
        return self.X.size(0)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# ----------- Model Definition -----------

class MNISTConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU(inplace=True)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.relu4 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.relu5 = nn.ReLU(inplace=True)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.relu6 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.fc = nn.Linear(3*3*256, 10)

    def forward(self, x):
        # x shape: [N, 1, 28, 28]
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.pool1(x)
        x = self.relu3(self.conv3(x))
        x = self.relu4(self.conv4(x))
        x = self.pool2(x)
        x = self.relu5(self.conv5(x))
        x = self.relu6(self.conv6(x))
        x = self.pool3(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def logger_hook(step, loss, duration):
    if step % global_cfg.log_freq == 0:
        examples_per_sec = global_cfg.log_freq * global_cfg.batch_size / duration
        sec_per_batch = float(duration / global_cfg.log_freq)
        format_str = ('%s: step %d, loss = %.3f (%.1f examples/sec; %.3f sec/batch)')
        print(format_str % (datetime.now(), step, loss, examples_per_sec, sec_per_batch))

def main():
    global_cfg.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global_cfg.batch_size = 128
    global_cfg.train_dir = '../../data/trained/mnist/'
    os.makedirs(global_cfg.train_dir, exist_ok=True)
    global_cfg.num_classes = 10
    global_cfg.max_step = 10000
    global_cfg.log_freq = 100
    global_cfg.use_tboard = True

    #--- Load Data ---
    data_path = '../../data/mnist.pkl.gz'
    dataset = loadMNIST(data_path)
    train_X, train_Y = dataset[0]
    val_X, val_Y = dataset[1]
    test_X, test_Y = dataset[2]

    global_cfg.num_train = train_X.shape[0]
    global_cfg.num_val = val_X.shape[0]
    global_cfg.num_test = test_X.shape[0]

    train_X = np.reshape(train_X, (global_cfg.num_train, 28, 28, 1))
    train_Y = create_one_hot(train_Y, global_cfg.num_classes)
    val_X = np.reshape(val_X, (global_cfg.num_val, 28, 28, 1))
    val_Y = create_one_hot(val_Y, global_cfg.num_classes)
    test_X = np.reshape(test_X, (global_cfg.num_test, 28, 28, 1))
    test_Y = create_one_hot(test_Y, global_cfg.num_classes)

    train_dataset = MNISTDataset(train_X, train_Y)
    train_loader = DataLoader(train_dataset, batch_size=global_cfg.batch_size, shuffle=True, drop_last=False)
    
    #--- Model/Optimizer/LossManager ---
    model = MNISTConvNet().to(global_cfg.device)
    loss_manager = LossManager()
    trainer = Trainer(model)
    trainer.create_adam_optimizer(0.001)

    #--- Training ---
    step = 0
    t0 = time.time()
    while step < global_cfg.max_step:
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(global_cfg.device)
            batch_y = batch_y.to(global_cfg.device)
            
            outputs = model(batch_x)  # [batch, 10]
            targets = torch.argmax(batch_y, dim=1)  # [batch]
            
            # Add cross-entropy loss & L2
            loss_manager.softmax_log_loss(outputs, targets)
            loss_manager.l2_loss(model, wkey='weight', lm=0.0005)
            
            total_loss = loss_manager.total_loss(step=step)
            model.zero_grad()
            total_loss.backward()
            trainer.optimizer.step()
            
            duration = time.time() - t0
            logger_hook(step, total_loss.item(), duration)
            t0 = time.time()
            step += 1
            if step >= global_cfg.max_step:
                break

    trainer.close()
    loss_manager.close()
    print("Training complete.")

if __name__ == '__main__':
    main()
