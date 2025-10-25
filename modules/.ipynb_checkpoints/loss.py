import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import global_config as global_cfg


class LossManager:
    """
    Manages and aggregates different types of loss functions.
    Works similar to the TensorFlow version but in PyTorch style.
    """

    def __init__(self):
        """
        Initialize a loss instance using global_cfg
        """
        self.use_tboard = global_cfg.use_tboard
        self.lkey = global_cfg.lkey
        self.losses = []  # stores all loss tensors

        # TensorBoard setup (optional)
        if self.use_tboard:
            log_dir = global_cfg.train_dir + "logs/"
            self.writer = SummaryWriter(log_dir=log_dir)
        else:
            self.writer = None

    def softmax_log_loss(self, X, target, target_weight=None, lm=1.0, step=None):
        """
        Compute softmax log loss (cross-entropy) using X and target, then add it to loss collection.

        :param X: logits (batch_size x num_classes x ...)
        :param target: target labels (either one-hot or class indices)
        :param target_weight: tensor or scalar to balance between classes / mask padded samples
        :param lm: weighting factor for this loss
        :param step: current training step (for TensorBoard logging)
        """
        # Convert one-hot targets to class indices if needed
        if target.ndim == X.ndim:
            target = torch.argmax(target, dim=-1)

        # CrossEntropyLoss automatically applies log-softmax internally
        if target_weight is not None and not torch.is_tensor(target_weight):
            target_weight = torch.tensor(target_weight, dtype=global_cfg.dtype, device=global_cfg.device)

        loss_fn = nn.CrossEntropyLoss(weight=target_weight)
        l = lm * loss_fn(X, target)

        self.losses.append(l)

        # Optional TensorBoard logging
        if self.use_tboard and self.writer is not None:
            self.writer.add_scalar(f"{self.lkey}/softmax_log_loss", l.item(), step or 0)

    def l2_loss(self, model, wkey=None, lm=1.0, step=None):
        """
        Compute L2 weight decay of all trainable parameters that match wkey.

        :param model: model (nn.Module)
        :param wkey: string tag; any parameter name containing this tag will be included in L2 loss
        :param lm: weighting factor for this loss
        :param step: current training step (for TensorBoard logging)
        """
        l2_reg = torch.tensor(0.0, dtype=global_cfg.dtype, device=global_cfg.device)
        for name, param in model.named_parameters():
            if param.requires_grad and (wkey is None or wkey in name):
                l2_reg += torch.sum(param ** 2)

        l = lm * l2_reg
        self.losses.append(l)

        # Optional TensorBoard logging
        if self.use_tboard and self.writer is not None:
            self.writer.add_scalar(f"{self.lkey}/{wkey or 'all'}_weight_loss", l.item(), step or 0)

    def total_loss(self, step=None):
        """
        Compute the total loss from all collected loss components.
        Clears the collection after returning the total.
        """
        if len(self.losses) == 0:
            return torch.tensor(0.0, dtype=global_cfg.dtype, device=global_cfg.device, requires_grad=True)

        total = torch.stack(self.losses).sum()

        if self.use_tboard and self.writer is not None:
            self.writer.add_scalar(f"{self.lkey}/total_loss", total.item(), step or 0)

        # Reset after summing (optional, can remove if persistent storage needed)
        self.losses.clear()
        return total

    def close(self):
        """
        Close the TensorBoard writer safely.
        """
        if self.writer is not None:
            self.writer.close()
