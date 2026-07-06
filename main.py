import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import os
import sys

print("Python:", sys.executable)
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))
print("PYTHONPATH:", os.environ.get("PYTHONPATH"))

import numpy as np
from tqdm.notebook import trange, tqdm
import h5py
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, average_precision_score, f1_score
from torch.utils.data import TensorDataset, random_split, DataLoader
import matplotlib.pyplot as plt

import torch
from tqdm import tqdm

import torch.nn as nn

from datetime import date

today = date.today()

######################################################
name = "Erik"
run = "Baserun_noscheduler_WD0.1"

tag = str(today) + "_" + name + "_" + run
#####################################################

from model_ResNet1D import ResNet1D
from loops import train_loop, eval_loop

# set seed
seed = 42
np.random.seed(seed)
torch.manual_seed(seed)

# choose variables
"""
TASK: Adapt the following hyperparameters if necessary
"""
learning_rate = 1e-6  
weight_decay = 0.1  
num_epochs = 100
batch_size = 32

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tqdm.write("Use device: {device:}\n".format(device=device))

# =============== Build data loaders ======================================#
tqdm.write("Building data loaders...")
root = "/mimer/NOBACKUP/groups/naiss2025-22-941/"
path_to_h5_train, path_to_csv_train, path_to_records = root+'codesubset/train.h5', root+'codesubset/train.csv', root+'codesubset/train/RECORDS.txt'
# load traces
traces = torch.tensor(h5py.File(path_to_h5_train, 'r')['tracings'][()], dtype=torch.float32)
# load labels
ids_traces = [int(x.split('TNMG')[1]) for x in list(pd.read_csv(path_to_records, header=None)[0])] # Get order of ids in traces
df = pd.read_csv(path_to_csv_train)
df.set_index('id_exam', inplace=True)
df = df.reindex(ids_traces) # make sure the order is the same
labels = torch.tensor(np.array(df['AF']), dtype=torch.float32).reshape(-1,1)
# load dataset
dataset = TensorDataset(traces, labels)
len_dataset = len(dataset)
n_classes = len(torch.unique(labels))
# split data
"""
TASK: Split the dataset in train and validation; Insert your code here.
This can be done in <=4 line of code
"""

split_ratio = 0.8
train_size = int(0.8 * len_dataset)
valid_size = len_dataset - train_size

dataset_train, dataset_valid = torch.utils.data.random_split(dataset, [train_size, valid_size])

# build data loaders
train_dataloader = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
valid_dataloader = DataLoader(dataset_valid, batch_size=batch_size, shuffle=False)                         
tqdm.write("Done!\n")


# =============== Define model ============================================#
tqdm.write("Define model...")
"""
TASK: Replace the baseline model with your model; Insert your code here
"""
num_classes = 1
model = ResNet1D(num_classes) #swapped models
model.to(device=device)
tqdm.write("Done!\n")

# =============== Define loss function ====================================#
loss_function = torch.nn.BCEWithLogitsLoss()

# =============== Define optimizer ========================================#
tqdm.write("Define optimiser...")
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay) #swapped Adam -> AdamW
tqdm.write("Done!\n")

# =============== Define lr scheduler =====================================#
# TODO advanced students (non mandatory)
"""
OPTIONAL: define a learning rate scheduler; Insert your code here
"""
lr_scheduler = False

if lr_scheduler:
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
else:
    lr_scheduler = None
# =============== Train model =============================================#
tqdm.write("Training...")
best_loss = np.inf # <-- inf > Inf
# allocation
train_loss_all, valid_loss_all = [], []

# loop over epochs
for epoch in range(1, num_epochs + 1):
    # training loop
    train_loss = train_loop(epoch, train_dataloader, model, optimizer, loss_function, device)
    # validation loop
    valid_loss, y_pred, y_true = eval_loop(epoch, valid_dataloader, model, loss_function, device)

    # collect losses
    train_loss_all.append(train_loss)
    valid_loss_all.append(valid_loss)

    # compute validation metrics for performance evaluation
    y_pred_bin = (y_pred > 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred_bin)
    prec = precision_score(y_true, y_pred_bin)
    rec = recall_score(y_true, y_pred_bin)
    auc = roc_auc_score(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred_bin)

    # save best model: here we save the model only for the lowest validation loss
    if valid_loss < best_loss:
        # Save model parameters
        torch.save({'model': model.state_dict()}, tag + '.pth') 
        # Update best validation loss
        best_loss = valid_loss
        # statement
        model_save_state = "Best model -> saved"
    else:
        model_save_state = ""

    # Print message
    tqdm.write('Epoch {epoch:2d}: \t'
                'Train Loss {train_loss:.6f} \t'
                'Valid Loss {valid_loss:.6f} \t'
                'Accuracy {acc:.6f} \t'
                'Precision {prec:.6f} \t'
                'Recall {rec:.6f} \t'
                'AUC {auc:.6f} \t'
                'AP {ap:.6f} \t'
                'F1 {f1:.6f} \t'
                '{model_save}'
                .format(epoch=epoch,
                        train_loss=train_loss,
                        valid_loss=valid_loss,
                        acc=acc,
                        prec=prec,
                        rec=rec,
                        auc=auc,
                        ap=ap,
                        f1=f1,
                        model_save=model_save_state)
                    )

    # Update learning rate with lr-scheduler
    if lr_scheduler:
        scheduler.step()

tracker_file = "/cephyr/users/aeerik/Alvis/ECGWASP/tracker.txt"
summary_line = (
    f"{tag} | "
    f"AUC={auc:.4f} | "
    f"AP={ap:.4f} | "
    f"F1={f1:.4f} | "
    f"ACC={acc:.4f} | "
    f"PREC={prec:.4f} | "
    f"REC={rec:.4f}\n"
)

with open(tracker_file, "a") as f:
    f.write(summary_line)

loss_df = pd.DataFrame({
    "epoch": list(range(1, num_epochs + 1)),
    "train_loss": train_loss_all,
    "valid_loss": valid_loss_all
})

loss_file = f"/cephyr/users/aeerik/Alvis/ECGWASP/losses/{tag}_losses.csv"
loss_df.to_csv(loss_file, index=False)

plt.plot(train_loss_all, label="train")
plt.plot(valid_loss_all, label="valid")
plt.legend()
plt.title(tag)

plt.savefig(f"/cephyr/users/aeerik/Alvis/ECGWASP/losses/{tag}_loss_curve.png", dpi=200)