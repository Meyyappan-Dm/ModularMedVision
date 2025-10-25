import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import glob
import re
import os
import time

from modules.loss import LossManager
from modules.trainer import Trainer
from modules.util import LoadH5
import modules.global_config as global_cfg


class ClassifierDNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.dropout0 = nn.Dropout2d(p=1-0.9)
        self.conv1_1 = nn.Conv2d(3, 32, 3, padding=1)
        self.relu1_1 = nn.ReLU(inplace=True)
        self.conv1_2 = nn.Conv2d(32, 32, 3, padding=1)
        self.relu1_2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, stride=2)
        self.dropout1 = nn.Dropout2d(p=1-0.5)

        self.conv2_1 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2_1 = nn.ReLU(inplace=True)
        self.conv2_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.relu2_2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, stride=2)
        self.dropout2 = nn.Dropout2d(p=1-0.5)

        self.conv3_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.relu3_1 = nn.ReLU(inplace=True)
        self.conv3_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.relu3_2 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, stride=2)
        self.dropout3 = nn.Dropout2d(p=1-0.6)

        self.conv4_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.relu4_1 = nn.ReLU(inplace=True)
        self.conv4_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.relu4_2 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(2, stride=2)
        self.dropout4 = nn.Dropout2d(p=1-0.5)

        self.conv5_1 = nn.Conv2d(256, 512, 3, padding=1)
        self.relu5_1 = nn.ReLU(inplace=True)
        self.pool5 = nn.MaxPool2d(2, stride=2)
        self.dropout5 = nn.Dropout2d(p=1-0.5)

        self.conv6_1 = nn.Conv2d(512, 512, 3, padding=1)
        self.relu6_1 = nn.ReLU(inplace=True)
        self.conv6_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.relu6_2 = nn.ReLU(inplace=True)
        self.dropout6 = nn.Dropout2d(p=1-0.5)

        self.conv6_3 = nn.Conv2d(512, num_classes, 2, padding=0)
        self.relu6_3 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dropout0(x)
        x = self.relu1_1(self.conv1_1(x))
        x = self.relu1_2(self.conv1_2(x))
        x = self.pool1(x)
        x = self.dropout1(x)
        x = self.relu2_1(self.conv2_1(x))
        x = self.relu2_2(self.conv2_2(x))
        x = self.pool2(x)
        x = self.dropout2(x)
        x = self.relu3_1(self.conv3_1(x))
        x = self.relu3_2(self.conv3_2(x))
        x = self.pool3(x)
        x = self.dropout3(x)
        x = self.relu4_1(self.conv4_1(x))
        x = self.relu4_2(self.conv4_2(x))
        x = self.pool4(x)
        x = self.dropout4(x)
        x = self.relu5_1(self.conv5_1(x))
        x = self.pool5(x)
        x = self.dropout5(x)
        x = self.relu6_1(self.conv6_1(x))
        x = self.relu6_2(self.conv6_2(x))
        x = self.dropout6(x)
        x = self.relu6_3(self.conv6_3(x))
        # Output shape: [batch, num_classes, H, W]
        return x


class PixelClassifierDataset(Dataset):
    def __init__(self, X, Y):
        # X: [N, H, W, C] to [N, C, H, W], Y: [N, num_class, 1, 1] to [N, num_class]
        self.X = torch.from_numpy(np.transpose(X, [0, 3, 1, 2])).float()
        self.Y = torch.from_numpy(np.squeeze(Y, axis=(2, 3))).long()
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def train():
    global_cfg.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    global_cfg.train_dir = '../../data/trained/fcn_pretrain1/'
    global_cfg.batch_size = 64
    global_cfg.ckpt_name = 'fcn_pretrain%07d.pth'

    data_path = '../../data/patients_new/'
    dict_obj = LoadH5(data_path + 'patient_train_val_pixel.h5')

    train_X = dict_obj['train_X'].transpose((0, 2, 3, 1)).astype(global_cfg.dtype)
    train_Y = dict_obj['train_Y'].transpose((0, 2, 3, 1)).astype(np.int64)
    val_X = dict_obj['val_X'].transpose((0, 2, 3, 1)).astype(global_cfg.dtype)
    val_Y = dict_obj['val_Y'].transpose((0, 2, 3, 1)).astype(np.int64)

    global_cfg.num_train = train_X.shape[0]
    global_cfg.num_val = val_X.shape[0]

    train_dataset = PixelClassifierDataset(train_X, train_Y)
    val_dataset = PixelClassifierDataset(val_X, val_Y)

    train_loader = DataLoader(train_dataset, batch_size=global_cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=global_cfg.batch_size, shuffle=False, drop_last=False)

    model = ClassifierDNN(num_classes=train_Y.shape[1]).to(global_cfg.device)
    loss_manager = LossManager()
    trainer = Trainer(model)
    trainer.create_adam_optimizer(lr=0.0002)

    start_step = 0
    ckpt_list = glob.glob(os.path.join(global_cfg.train_dir, 'fcn_pretrain*.pth'))
    if len(ckpt_list) > 0:
        ckpt_list = sorted(ckpt_list)
        ckpt = ckpt_list[-1]
        match = re.findall(r'\d+', ckpt)
        if match:
            save_num = int(match[-1])
            trainer.load_checkpoint(ckpt)
            start_step = save_num
        else:
            start_step = 0

    num_ite_per_epoch = int(np.ceil(float(global_cfg.num_train) / float(global_cfg.batch_size)))
    num_val_ite = int(np.ceil(float(global_cfg.num_val) / float(global_cfg.batch_size)))
    global_cfg.max_step = 10000

    print("Starting training...")
    for s in range(start_step, global_cfg.max_step):
        t0 = time.time()
        batch_iter = iter(train_loader)
        batch_x, batch_y = next(batch_iter)
        batch_x = batch_x.to(global_cfg.device)
        batch_y = batch_y.to(global_cfg.device)

        outputs = model(batch_x)
        loss_manager.softmax_log_loss(outputs, batch_y)
        loss_manager.l2_loss(model, wkey="weight", lm=0.0001)
        total_loss = loss_manager.total_loss(step=trainer.global_step)
        total_loss.backward()
        trainer.optimizer.step()
        trainer.global_step += 1

        # Logging
        if s % global_cfg.log_freq == 0:
            speed = float(global_cfg.batch_size * global_cfg.log_freq) / (time.time() - t0)
            print(f'Train loss: {total_loss.item():.3f} at step {s}/{global_cfg.max_step}, speed: {speed:.2f} samples/sec')

        # Validation
        if (s+1) % global_cfg.val_freq == 0:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for val_batch_x, val_batch_y in val_loader:
                    val_batch_x = val_batch_x.to(global_cfg.device)
                    val_batch_y = val_batch_y.to(global_cfg.device)
                    val_outputs = model(val_batch_x)
                    # Use your loss manager or plain CrossEntropyLoss
                    criterion = nn.CrossEntropyLoss()
                    val_loss = criterion(val_outputs, val_batch_y)
                    val_losses.append(val_loss.item())
            avg_val_loss = np.mean(val_losses)
            print(f'Val loss: {avg_val_loss:.3f} at step {s}')
            model.train()

        # Save checkpoint
        if (s+1) % global_cfg.save_freq == 0:
            save_path = os.path.join(global_cfg.train_dir, global_cfg.ckpt_name % trainer.global_step)
            trainer.save_checkpoint(save_path)
            print(f'Checkpoint saved: {save_path}')

    trainer.close()
    loss_manager.close()
    print("Training completed!")

if __name__ == "__main__":
    train()
