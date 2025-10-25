import torch
import torch.nn as nn
import torch.optim as optim
import global_config as global_cfg

class Trainer:
    """
    Trainer
    This class creates an optimizer and computes gradients for training.
    """

    def __init__(self, model: nn.Module, loss_fn):
        """
        Initialize a Trainer instance using global_cfg

        :param model: The PyTorch model to train
        :param loss_fn: The loss function
        """
        self.model = model
        self.loss_fn = loss_fn
        self.batch_size = global_cfg.batch_size
        self.num_train = global_cfg.num_train
        self.use_tboard = global_cfg.use_tboard

        self.optimizer = None
        self.global_step = 0  

    def create_sgd_optimizer(self, lr):
        """
        Create an SGD optimizer
        :param lr: learning rate
        """
        self.optimizer = optim.SGD(self.model.parameters(), lr=lr)

    def create_adam_optimizer(self, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        """
        Create an Adam optimizer
        :param lr: learning rate
        :param beta1: beta1 in the paper
        :param beta2: beta2 in the paper
        :param eps: epsilon in the paper
        """
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr,
            betas=(beta1, beta2),
            eps=eps
        )

    def train_step(self, x, y):
        """
        Performs one training step — forward, loss, backward, optimizer step.

        :param x: Input batch
        :param y: Ground truth labels
        :return: loss value
        """
        assert self.optimizer is not None, "Please create an optimizer before calling train_step()."

        self.model.train()
        self.optimizer.zero_grad()

        outputs = self.model(x)
        loss = self.loss_fn(outputs, y)
        loss.backward()

        if self.use_tboard:
            # Example: log gradients and weights if using TensorBoard
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter()
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    writer.add_histogram(f"{name}/grad", param.grad, self.global_step)
                    writer.add_histogram(f"{name}", param, self.global_step)
            writer.close()

        self.optimizer.step()
        self.global_step += 1

        return loss.item()
