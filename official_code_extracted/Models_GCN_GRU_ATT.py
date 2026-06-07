# Extracted from official repo notebook: Models/GCN_GRU_ATT.ipynb
# This file is generated for analysis only; do not edit as source.

# %% cell 1
import torch

def format_pytorch_version(version):
    return version.split('+')[0]

TORCH_version = torch.__version__
TORCH = format_pytorch_version(TORCH_version)

def format_cuda_version(version):
    return 'cu' + version.replace('.', '')

CUDA_version = torch.version.cuda
CUDA = format_cuda_version(CUDA_version)

!pip install torch-scatter     -f https://pytorch-geometric.com/whl/torch-{TORCH}+{CUDA}.html
!pip install torch-sparse      -f https://pytorch-geometric.com/whl/torch-{TORCH}+{CUDA}.html
!pip install torch-cluster     -f https://pytorch-geometric.com/whl/torch-{TORCH}+{CUDA}.html
!pip install torch-spline-conv -f https://pytorch-geometric.com/whl/torch-{TORCH}+{CUDA}.html
!pip install torch-geometric

# %% cell 3
import time as tm
import numpy as np
import pandas as pd
import networkx as nx
import random
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch import nn
from torchmetrics import AUROC, F1Score
from torch_geometric.nn import GCNConv
from torch_geometric.utils.convert import from_networkx

# %% cell 4
df      = pd.read_csv('y_train.csv')
y_train = torch.tensor(df['default']).type(torch.FloatTensor)

# %% cell 5
G      = nx.read_gpickle("G_area.gpickle")
rs     = random.sample(list(G.nodes), int(0.5 * len(list(G.nodes))))
G.remove_edges_from(list(G.edges(rs)))
data   = from_networkx(G, group_node_attrs = all)

# %% cell 6
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# %% cell 7
class GCN_GRU(torch.nn.Module):

    def __init__(self, in_channels:int, out_channels:int, improved:bool = False, cached:bool = False,
                 add_self_loops:bool = True):
        super(GCN_GRU, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.improved = improved
        self.cached = cached
        self.add_self_loops = add_self_loops
        self._create_parameters_and_layers()

    def _create_update_gate_parameters_and_layers(self):
        self.conv_z = GCNConv(in_channels = self.in_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.linear_z = torch.nn.Linear(2 * self.out_channels, self.out_channels)

    def _create_reset_gate_parameters_and_layers(self):
        self.conv_r = GCNConv(in_channels = self.in_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.linear_r = torch.nn.Linear(2 * self.out_channels, self.out_channels)

    def _create_candidate_state_parameters_and_layers(self):
        self.conv_h = GCNConv(in_channels = self.in_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.linear_h = torch.nn.Linear(2 * self.out_channels, self.out_channels)

    def _create_parameters_and_layers(self):
        self._create_update_gate_parameters_and_layers()
        self._create_reset_gate_parameters_and_layers()
        self._create_candidate_state_parameters_and_layers()

    def _calculate_update_gate(self, X, edge_index, H):
        Z = torch.cat([self.conv_z(X, edge_index), H], axis = 1)
        Z = self.linear_z(Z)
        Z = torch.sigmoid(Z)
        return Z

    def _calculate_reset_gate(self, X, edge_index, H):
        R = torch.cat([self.conv_r(X, edge_index), H], axis = 1)
        R = self.linear_r(R)
        R = torch.sigmoid(R)
        return R

    def _calculate_candidate_state(self, X, edge_index, H, R):
        H_tilde = torch.cat([self.conv_h(X, edge_index), H * R], axis = 1)
        H_tilde = self.linear_h(H_tilde)
        H_tilde = torch.tanh(H_tilde)
        return H_tilde

    def forward(self, X:torch.FloatTensor, edge_index:torch.LongTensor, H:torch.FloatTensor = None) -> torch.FloatTensor:
        Z = self._calculate_update_gate(X, edge_index, H)
        R = self._calculate_reset_gate(X, edge_index, H)
        H_tilde = self._calculate_candidate_state(X, edge_index, H, R)
        return H

# %% cell 8
class GCN_GRU_ATT(torch.nn.Module):

    def __init__(self, in_channels:int, out_channels:int, periods:int, improved:bool = False, cached:bool = False,
                 add_self_loops:bool = True):
        super(GCN_GRU_ATT, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.periods = periods
        self.improved = improved
        self.cached = cached
        self.add_self_loops = add_self_loops
        self._setup_layers()

    def forward(self, X1:torch.FloatTensor, edge_index1:torch.LongTensor,
                      X2:torch.FloatTensor, edge_index2:torch.LongTensor,
                      X3:torch.FloatTensor, edge_index3:torch.LongTensor,
                      X4:torch.FloatTensor, edge_index4:torch.LongTensor,
                      X5:torch.FloatTensor, edge_index5:torch.LongTensor,
                      X6:torch.FloatTensor, edge_index6:torch.LongTensor,
                      H:torch.FloatTensor = None) -> torch.FloatTensor:

        for period in range(self.periods):
            if period == 0:
                X = X1
                edge_index = edge_index1
                H = self._base_gcn_gru(X, edge_index, H)
            elif period == 1:
                X = X2
                edge_index = edge_index2
                H = self._base_gcn_gru(X, edge_index, H)
            elif period == 2:
                X = X3
                edge_index = edge_index3
                H = self._base_gcn_gru(X, edge_index, H)
            elif period == 3:
                X = X4
                edge_index = edge_index4
                H = self._base_gcn_gru(X, edge_index, H)
            elif period == 4:
                X = X5
                edge_index = edge_index5
                H = self._base_gcn_gru(X, edge_index, H)
            elif period == 5:
                X = X6
                edge_index = edge_index6
                H = self._base_gcn_gru(X, edge_index, H)
            H_accum = H_accum + probs[period] * H
        return H_accum

# %% cell 9
class RecurrentGCN(torch.nn.Module):
    def __init__(self, node_features, periods):
        super(RecurrentGCN, self).__init__()
        self.recurrent = GCN_GRU_ATT(node_features, --, periods)
        self.linear_1 = torch.nn.Linear(--, --)
        self.dropout = torch.nn.Dropout(p = --)
        self.linear_2 = torch.nn.Linear(--, --)

    def forward(self, x1, edge_index1,
                      x2, edge_index2,
                      x3, edge_index3,
                      x4, edge_index4,
                      x5, edge_index5,
                      x6, edge_index6):
        h = self.recurrent(x1, edge_index1,
                           x2, edge_index2,
                           x3, edge_index3,
                           x4, edge_index4,
                           x5, edge_index5,
                           x6, edge_index6)
        h = self.linear_1(h)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.linear_2(h)
        return torch.sigmoid(h)

model = RecurrentGCN(node_features = --, periods = --).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr = --)

# %% cell 10
st = tm.time()

model.train()
for epoch in tqdm(range(--)):
    for w in range(--):
        for s in range(--):
            exec("x" + str(s + 1) + " = " + "data" + str(w + s + 1) + ".x.to(device)")
            exec("edge_index" + str(s + 1) + " = " + "data" + str(w + s + 1) + ".edge_index.to(device)")
        y_targ = y_train.to(device)
        y_pred = model(x1, edge_index1,
                       x2, edge_index2,
                       x3, edge_index3,
                       x4, edge_index4,
                       x5, edge_index5,
                       x6, edge_index6)
        cost = criterion(y_pred, y_targ.reshape(-1, 1))
        cost.backward()
        optimizer.step()
        optimizer.zero_grad()
    if epoch % 100 == 0:
        print('cost = ', cost.item())
        print('accuracy = ', (torch.round(y_pred) == y_targ.reshape(-1, 1)).sum().item() / len(y_targ))

et = tm.time()
elapsed_time = et - st
print('\ntraining time:', elapsed_time, 'seconds')
