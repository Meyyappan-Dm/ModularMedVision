import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import glob
import os
import re
import time
import matplotlib.pyplot as plt

# Import your custom modules
from modules.loss import LossManager
from modules.trainer import Trainer
import modules.global_config as global_cfg


def load_h5(filepath):
    """Load HDF5 file and return dictionary"""
    with h5py.File(filepath, 'r') as f:
        data_dict = {key: f[key][:] for key in f.keys()}
    return data_dict


def create_conv_layer(in_channels, out_channels, kernel_size=3, use_bias=True, activation=True):
    """Create a convolutional layer with optional activation"""
    layers = []
    layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2, bias=use_bias))
    if activation:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def create_projection_layer(in_channels, out_channels):
    """Create 1x1 convolution for channel projection"""
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)


class CTScanDataset(Dataset):
    """Dataset for CT scan segmentation"""
    
    def __init__(self, X, Y, weights):
        """
        Args:
            X: Input images (N, H, W, C)
            Y: Target labels (N, H, W, C)
            weights: Sample weights (N, H, W, C)
        """
        
        self.X = torch.from_numpy(np.transpose(X, [0, 3, 1, 2])).float()
        self.Y = torch.from_numpy(np.transpose(Y, [0, 3, 1, 2])).float()
        self.weights = torch.from_numpy(np.transpose(weights, [0, 3, 1, 2])).float()
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.weights[idx]



class FCN_CTScan(nn.Module):
    """Fully Convolutional Network for CT Scan Segmentation"""
    
    def __init__(self, num_classes=4, dropout_rate=0.5):
        super(FCN_CTScan, self).__init__()
        
        self.dropout_rate = dropout_rate
        
        # Initial dropout
        self.dropout0 = nn.Dropout2d(p=1-0.9)
        
        # CONV STACK 1
        self.conv1_1 = create_conv_layer(3, 32, kernel_size=3)
        self.conv1_2 = create_conv_layer(32, 32, kernel_size=3)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(p=1-dropout_rate)
        
        # CONV STACK 2
        self.conv2_1 = create_conv_layer(32, 64, kernel_size=3)
        self.conv2_2 = create_conv_layer(64, 64, kernel_size=3)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(p=1-dropout_rate)
        
        # CONV STACK 3
        self.conv3_1 = create_conv_layer(64, 128, kernel_size=3)
        self.conv3_2 = create_conv_layer(128, 128, kernel_size=3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(p=1-dropout_rate)
        
        # CONV STACK 4
        self.conv4_1 = create_conv_layer(128, 256, kernel_size=3)
        self.conv4_2 = create_conv_layer(256, 256, kernel_size=3)
        self.dropout4 = nn.Dropout2d(p=1-dropout_rate)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # CONV STACK 5
        self.conv5_1 = create_conv_layer(256, 512, kernel_size=3)
        self.dropout5 = nn.Dropout2d(p=1-dropout_rate)
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # CONV STACK 6
        self.conv6_1 = create_conv_layer(512, 512, kernel_size=3)
        self.conv6_2 = create_conv_layer(512, 512, kernel_size=3)
        self.dropout6 = nn.Dropout2d(p=1-dropout_rate)
        
        # Projection layers
        self.project4 = create_projection_layer(256, num_classes)
        self.project5 = create_projection_layer(512, num_classes)
        self.project6 = create_projection_layer(512, num_classes)
    
    def forward(self, x, is_train=True):
        """
        Forward pass
        Args:
            x: Input tensor (N, C, H, W)
            is_train: Boolean for dropout behavior
        Returns:
            logits: Output logits (N, num_classes, H, W)
        """
        # Initial dropout
        if is_train:
            x = self.dropout0(x)
        
        # CONV STACK 1
        x = self.conv1_1(x)
        x = self.conv1_2(x)
        x = self.pool1(x)
        if is_train:
            x = self.dropout1(x)
        
        # CONV STACK 2
        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.pool2(x)
        if is_train:
            x = self.dropout2(x)
        
        # CONV STACK 3
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.pool3(x)
        if is_train:
            x = self.dropout3(x)
        
        # CONV STACK 4
        x = self.conv4_1(x)
        x = self.conv4_2(x)
        if is_train:
            drop4 = self.dropout4(x)
        else:
            drop4 = x
        x = self.pool4(drop4)
        
        # CONV STACK 5
        x = self.conv5_1(x)
        if is_train:
            drop5 = self.dropout5(x)
        else:
            drop5 = x
        x = self.pool5(drop5)
        
        # CONV STACK 6
        x = self.conv6_1(x)
        x = self.conv6_2(x)
        if is_train:
            drop6 = self.dropout6(x)
        else:
            drop6 = x
        
        # Project to num_classes channels
        x4 = self.project4(drop4)  # (N, 4, 60, 60)
        x5 = self.project5(drop5)  # (N, 4, 30, 30)
        x6 = self.project6(drop6)  # (N, 4, 15, 15)
        
        # Upsample to original resolution
        target_size = (480, 480)
        x4 = F.interpolate(x4, size=target_size, mode='bilinear', align_corners=False)
        x5 = F.interpolate(x5, size=target_size, mode='bilinear', align_corners=False)
        x6 = F.interpolate(x6, size=target_size, mode='bilinear', align_corners=False)
        
        # Fuse multi-scale features
        logits = x4 + x5 + x6
        
        return logits


def train():
    """Main training loop"""
    
    # Configuration
    global_cfg.train_dir = '../../data/trained/fcn_ctscan_pytorch/'
    global_cfg.batch_size = 4
    global_cfg.ckpt_name = 'fcn_ctscan_pytorch.pth'
    os.makedirs(global_cfg.train_dir, exist_ok=True)
    
    # Load data
    data_path = '../../data/patients_new/'
    dict_obj = load_h5(data_path + 'patient_train_val_480_step2_clahe_localnorm.h5')
    
    train_X = np.asarray(dict_obj['train_X'], dtype=np.float32)
    train_Y = np.asarray(dict_obj['train_Y'], dtype=np.float32)
    val_X = np.asarray(dict_obj['val_X'], dtype=np.float32)
    val_Y = np.asarray(dict_obj['val_Y'], dtype=np.float32)
    
    # Prepare weights
    train_weight = np.ones_like(train_Y[:, 0:4, :, :])
    S = train_weight.shape
    label_5 = train_Y[:, 4, :, :].reshape(S[0], 1, S[2], S[3])
    label_5 = np.repeat(label_5, S[1], axis=1).astype(bool)
    label_4 = train_Y[:, 3, :, :].reshape(S[0], 1, S[2], S[3])
    label_4 = np.repeat(label_4, S[1], axis=1).astype(bool)
    train_weight[label_5] = 0  # Ignore label 5
    train_weight[label_4] = 0.2  # Down-weight "Other" class
    train_Y = train_Y[:, 0:4, :, :]
    
    val_weight = np.ones_like(val_Y[:, 0:4, :, :])
    S = val_weight.shape
    label_5 = val_Y[:, 4, :, :].reshape(S[0], 1, S[2], S[3])
    label_5 = np.repeat(label_5, S[1], axis=1).astype(bool)
    val_weight[label_5] = 0
    val_Y = val_Y[:, 0:4, :, :]
    
    global_cfg.num_train = train_X.shape[0]
    global_cfg.num_val = val_X.shape[0]
    
    # Create datasets and dataloaders
    train_dataset = CTScanDataset(
        np.transpose(train_X, [0, 2, 3, 1]),  # Convert to NHWC for dataset
        np.transpose(train_Y, [0, 2, 3, 1]),
        np.transpose(train_weight, [0, 2, 3, 1])
    )
    val_dataset = CTScanDataset(
        np.transpose(val_X, [0, 2, 3, 1]),
        np.transpose(val_Y, [0, 2, 3, 1]),
        np.transpose(val_weight, [0, 2, 3, 1])
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=global_cfg.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=global_cfg.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # Create model
    model = FCN_CTScan(num_classes=4, dropout_rate=0.5).to(global_cfg.device)
    
    # Create loss manager and trainer
    loss_manager = LossManager()
    trainer = Trainer(model)
    trainer.create_adam_optimizer(lr=0.0001)
    
    # Load checkpoint if exists
    ckpt_list = glob.glob(os.path.join(global_cfg.train_dir, '*.pth'))
    start_step = 0
    if len(ckpt_list) > 0:
        ckpt_list = sorted(ckpt_list)
        ckpt_path = ckpt_list[-1]
        print(f"Loading checkpoint: {ckpt_path}")
        trainer.load_checkpoint(ckpt_path)
        start_step = trainer.global_step
    
    # Training loop
    print("Starting training...")
    num_ite_per_epoch = int(np.ceil(float(global_cfg.num_train) / float(global_cfg.batch_size)))
    
    for step in range(start_step, global_cfg.max_step):
        t0 = time.time()
        
        # Get batch
        epoch = step // num_ite_per_epoch
        batch_idx = step % num_ite_per_epoch
        
        for i, (batch_x, batch_y, batch_weight) in enumerate(train_loader):
            if i != batch_idx % len(train_loader):
                continue
            
            # Move to device
            batch_x = batch_x.to(global_cfg.device)
            batch_y = batch_y.to(global_cfg.device)
            batch_weight = batch_weight.to(global_cfg.device)
            
            # Forward pass
            model.train()
            trainer.optimizer.zero_grad()
            
            outputs = model(batch_x, is_train=True)
            
            # Compute losses
            # Weighted cross-entropy loss
            loss_manager.softmax_log_loss(
                outputs, 
                torch.argmax(batch_y, dim=1),  # Convert one-hot to class indices
                target_weight=batch_weight[:, 0, :, :],  # Use first channel as weight map
                lm=1.0,
                step=trainer.global_step
            )
            
            # L2 regularization
            loss_manager.l2_loss(model, wkey='weight', lm=0.0001, step=trainer.global_step)
            
            # Total loss and backward
            total_loss = loss_manager.total_loss(step=trainer.global_step)
            total_loss.backward()
            trainer.optimizer.step()
            trainer.global_step += 1
            
            # Logging
            if trainer.global_step % global_cfg.log_freq == 0:
                speed = float(global_cfg.batch_size * global_cfg.log_freq) / (time.time() - t0)
                print(f'Train loss: {total_loss.item():.3f} at step {trainer.global_step}/{global_cfg.max_step}, '
                      f'speed: {speed:.2f} samples/sec')
                t0 = time.time()
            
            # Validation
            if (trainer.global_step + 1) % global_cfg.val_freq == 0:
                model.eval()
                val_losses = []
                
                with torch.no_grad():
                    for val_batch_x, val_batch_y, val_batch_weight in val_loader:
                        val_batch_x = val_batch_x.to(global_cfg.device)
                        val_batch_y = val_batch_y.to(global_cfg.device)
                        val_batch_weight = val_batch_weight.to(global_cfg.device)
                        
                        val_outputs = model(val_batch_x, is_train=False)
                        
                        # Compute validation loss
                        loss_fn = nn.CrossEntropyLoss(reduction='mean')
                        val_loss = loss_fn(val_outputs, torch.argmax(val_batch_y, dim=1))
                        val_losses.append(val_loss.item())
                
                avg_val_loss = np.mean(val_losses)
                print(f'Val loss: {avg_val_loss:.3f} at step {trainer.global_step}')
            
            # Save checkpoint
            if (trainer.global_step + 1) % global_cfg.save_freq == 0:
                save_path = os.path.join(global_cfg.train_dir, f'checkpoint_{trainer.global_step:07d}.pth')
                trainer.save_checkpoint(save_path)
                print(f'Checkpoint saved: {save_path}')
            
            break  # Only process one batch per step
        
        if trainer.global_step >= global_cfg.max_step:
            break
    
    # Cleanup
    trainer.close()
    loss_manager.close()
    print("Training completed!")


def test():
    """Evaluation on test set"""
    
    # Configuration
    global_cfg.train_dir = '../../data/trained/fcn_ctscan_pytorch/'
    global_cfg.batch_size = 4
    global_cfg.ckpt_name = 'fcn_ctscan_pytorch.pth'
    
    # Load test data
    data_path = '../../data/patients_new/'
    dict_obj = load_h5(data_path + 'patient_test_480_trainstep2_clahe_localnorm.h5')
    
    test_X = np.asarray(dict_obj['test_X'], dtype=np.float32)
    test_Y = np.asarray(dict_obj['test_Y'], dtype=np.float32)
    
    # Prepare weights
    test_weight = np.ones_like(test_Y[:, 0:4, :, :])
    S = test_weight.shape
    label_5 = test_Y[:, 4, :, :].reshape(S[0], 1, S[2], S[3])
    label_5 = np.repeat(label_5, S[1], axis=1).astype(bool)
    test_weight[label_5] = 0
    test_Y = test_Y[:, 0:4, :, :]
    
    global_cfg.num_test = test_X.shape[0]
    
    # Create dataset
    test_dataset = CTScanDataset(
        np.transpose(test_X, [0, 2, 3, 1]),
        np.transpose(test_Y, [0, 2, 3, 1]),
        np.transpose(test_weight, [0, 2, 3, 1])
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=global_cfg.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # Create model
    model = FCN_CTScan(num_classes=4, dropout_rate=0.5).to(global_cfg.device)
    
    # Load checkpoint
    ckpt_list = glob.glob(os.path.join(global_cfg.train_dir, '*.pth'))
    if len(ckpt_list) == 0:
        print('No trained model found, returning...')
        return
    
    ckpt_list = sorted(ckpt_list)
    ckpt_path = ckpt_list[-1]
    print(f"Loading checkpoint: {ckpt_path}")
    
    checkpoint = torch.load(ckpt_path, map_location=global_cfg.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Run inference
    all_pred = []
    all_targets = []
    all_weights = []
    
    print("Running inference on test set...")
    with torch.no_grad():
        for batch_x, batch_y, batch_weight in test_loader:
            batch_x = batch_x.to(global_cfg.device)
            
            logits = model(batch_x, is_train=False)
            pred = torch.argmax(logits, dim=1)  # (N, H, W)
            
            all_pred.append(pred.cpu().numpy())
            all_targets.append(torch.argmax(batch_y, dim=1).numpy())
            all_weights.append(batch_weight[:, 0, :, :].numpy())
    
    # Concatenate results
    all_pred = np.concatenate(all_pred, axis=0) + 1  # Convert to 1-indexed
    all_targets = np.concatenate(all_targets, axis=0) + 1
    all_weights = np.concatenate(all_weights, axis=0)
    
    # Apply weights
    all_pred = all_pred * all_weights
    all_targets = all_targets * all_weights
    true_pred = np.copy(all_pred)
    true_pred[all_pred != all_targets] = 0
    
    # Compute metrics
    # Pixel accuracy
    pixel_acc = float(np.sum(true_pred != 0)) / float(np.sum(all_targets != 0))
    print(f'Pixel accuracy: {pixel_acc:.4f}')
    
    # Mean accuracy
    mean_acc = []
    for label in range(1, 5):
        acc = float(np.sum(true_pred == label)) / float(np.sum(all_targets == label))
        mean_acc.append(acc)
        print(f'Class {label} accuracy: {acc:.4f}')
    
    mean_acc = np.mean(mean_acc)
    print(f'Mean accuracy: {mean_acc:.4f}')
    
    # Mean IoU
    mean_IU = []
    freq_IU = []
    for label in range(1, 5):
        intersection = np.sum(true_pred == label)
        union = np.sum(all_targets == label) + np.sum(all_pred == label) - intersection
        iou = float(intersection) / float(union) if union > 0 else 0
        mean_IU.append(iou)
        freq_IU.append(iou * np.sum(all_targets == label))
        print(f'Class {label} IoU: {iou:.4f}')
    
    print(f'Mean IoU: {np.mean(mean_IU):.4f}')
    print(f'Frequency weighted IoU: {np.sum(freq_IU) / float(np.sum(all_targets != 0)):.4f}')
    
    # Confusion matrix
    conf_mat = np.zeros((4, 4), dtype=np.float32)
    for true_label in range(1, 5):
        for pred_label in range(1, 5):
            idx = all_targets == true_label
            conf_mat[true_label-1, pred_label-1] = np.sum(all_pred[idx] == pred_label)
    
    print("\nConfusion Matrix:")
    print(conf_mat)
    
    vis_dir = os.path.join(global_cfg.train_dir, 'visual')
    os.makedirs(vis_dir, exist_ok=True)
    
    print("\nTest completed!")

if __name__ == "__main__":
    # Uncomment the function you want to run
    train()
     # test()