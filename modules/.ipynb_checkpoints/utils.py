import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import global_config as global_cfg


class Trainer:
    
    def __init__(self, model: nn.Module):
        self.model = model
        self.batch_size = global_cfg.batch_size
        self.num_train = global_cfg.num_train
        self.use_tboard = global_cfg.use_tboard
        
        self.optimizer = None
        self.scheduler = None
        self.global_step = 0
        
        
        if self.use_tboard:
            log_dir = global_cfg.train_dir + "logs/"
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None

    def create_adam_optimizer(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr,
            betas=(beta1, beta2),
            eps=eps
        )

    def train_step(self, loss_manager, x, y, clip_grad=None):
       
        assert self.optimizer is not None, "Create optimizer first!"
        
        self.model.train()
        self.optimizer.zero_grad()
        
        outputs = self.model(x)
        loss_manager.softmax_log_loss(outputs, y, step=self.global_step)
        
        total_loss = loss_manager.total_loss(step=self.global_step)
        total_loss.backward()
        
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_grad)
        
        # Log gradients less frequently to save overhead
        if self.use_tboard and self.global_step % global_cfg.log_freq == 0:
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.writer.add_histogram(f"gradients/{name}", param.grad, self.global_step)
        
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        
        self.global_step += 1
        return total_loss.item()

    def save_checkpoint(self, filepath):
        torch.save({
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, filepath)

    def load_checkpoint(self, filepath):
        checkpoint = torch.load(filepath, map_location=global_cfg.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if self.optimizer is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']

    def close(self):
        if self.writer is not None:
            self.writer.close()
