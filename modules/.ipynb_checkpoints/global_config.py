import torch
import numpy as np
import os

dtype = torch.float32
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
rng_seed = 1311
torch.manual_seed(rng_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(rng_seed)

base_dir = "../data/"
train_dir = os.path.join(base_dir, "trained/")
os.makedirs(train_dir, exist_ok=True)
use_tboard = True     
log_freq = 10          
val_freq = 160        
save_freq = 500       

batch_size = 32
num_train = 0          
num_test = 0
num_val = 0

max_step = 1_000_000   

ckpt_name = "model.pth"   

lkey = "loss"  