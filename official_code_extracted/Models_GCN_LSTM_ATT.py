# Extracted from official repo notebook: Models/GCN_LSTM_ATT.ipynb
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
from torch.nn import Parameter
from torchmetrics import AUROC, F1Score
from torch_geometric.nn import GCNConv
from torch_geometric.nn.inits import glorot, zeros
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
class GCN_LSTM(torch.nn.Module):

    def __init__(self, in_channels:int, out_channels:int, improved:bool = False, cached:bool = False,
                 add_self_loops:bool = True):        
        super(GCN_LSTM, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.improved = improved
        self.cached = cached
        self.add_self_loops = add_self_loops
        self._create_parameters_and_layers()
        self._set_parameters()
        
    def _create_input_gate_parameters_and_layers(self):
        self.conv_i = GCNConv(in_channels = self.out_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.W_i = Parameter(torch.Tensor(self.in_channels, self.out_channels))
        self.b_i = Parameter(torch.Tensor(1, self.out_channels))

    def _create_forget_gate_parameters_and_layers(self):
        self.conv_f = GCNConv(in_channels = self.out_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.W_f = Parameter(torch.Tensor(self.in_channels, self.out_channels))
        self.b_f = Parameter(torch.Tensor(1, self.out_channels))

    def _create_cell_state_parameters_and_layers(self):
        self.conv_c = GCNConv(in_channels = self.out_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.W_c = Parameter(torch.Tensor(self.in_channels, self.out_channels))
        self.b_c = Parameter(torch.Tensor(1, self.out_channels))

    def _create_output_gate_parameters_and_layers(self):
        self.conv_o = GCNConv(in_channels = self.out_channels, out_channels = self.out_channels, improved = self.improved,
                              cached = self.cached, add_self_loops = self.add_self_loops)
        self.W_o = Parameter(torch.Tensor(self.in_channels, self.out_channels))
        self.b_o = Parameter(torch.Tensor(1, self.out_channels))

    def _create_parameters_and_layers(self):
        self._create_input_gate_parameters_and_layers()
        self._create_forget_gate_parameters_and_layers()
        self._create_cell_state_parameters_and_layers()
        self._create_output_gate_parameters_and_layers()

    def _set_parameters(self):
        glorot(self.W_i)
        glorot(self.W_f)
        glorot(self.W_c)
        glorot(self.W_o)
        zeros(self.b_i)
        zeros(self.b_f)
        zeros(self.b_c)
        zeros(self.b_o)

    def _set_cell_state(self, X, C):
        if C is None:
            C = torch.zeros(X.shape[0], self.out_channels).to(X.device)
        return C

    def _calculate_input_gate(self, X, edge_index, H, C):
        I = torch.matmul(X, self.W_i)
        I = I + self.conv_i(H, edge_index)
        I = I + self.b_i
        I = torch.sigmoid(I)
        return I

    def _calculate_forget_gate(self, X, edge_index, H, C):
        F = torch.matmul(X, self.W_f)
        F = F + self.conv_f(H, edge_index)
        F = F + self.b_f
        F = torch.sigmoid(F)
        return F

    def _calculate_cell_state(self, X, edge_index, H, C, I, F):
        T = torch.matmul(X, self.W_c)
        T = T + self.conv_c(H, edge_index)
        T = T + self.b_c
        T = torch.tanh(T)
        C = F * C + I * T
        return C

    def _calculate_output_gate(self, X, edge_index, H, C):
        O = torch.matmul(X, self.W_o)
        O = O + self.conv_o(H, edge_index)
        O = O + self.b_o
        O = torch.sigmoid(O)
        return O

    def forward(self, X:torch.FloatTensor, edge_index:torch.LongTensor, H:torch.FloatTensor = None,
                C:torch.FloatTensor = None) -> torch.FloatTensor:
        C = self._set_cell_state(X, C)
        I = self._calculate_input_gate(X, edge_index, H, C)
        F = self._calculate_forget_gate(X, edge_index, H, C)
        C = self._calculate_cell_state(X, edge_index, H, C, I, F)
        O = self._calculate_output_gate(X, edge_index, H, C)
        return H, C

# %% cell 8
class GCN_LSTM_ATT(torch.nn.Module):

    def __init__(self, in_channels:int, out_channels:int, periods:int, improved:bool = False, cached:bool = False,
                 add_self_loops:bool = True):
        super(GCN_LSTM_ATT, self).__init__()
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
                      H:torch.FloatTensor = None, C:torch.FloatTensor = None) -> torch.FloatTensor:

        for period in range(self.periods):
            if period == 0:
                X = X1
                edge_index = edge_index1
                H, C = self._base_gcn_lstm(X, edge_index, H, C)
            elif period == 1:
                X = X2
                edge_index = edge_index2
                H, C = self._base_gcn_lstm(X, edge_index, H, C)
            elif period == 2:
                X = X3
                edge_index = edge_index3
                H, C = self._base_gcn_lstm(X, edge_index, H, C)
            elif period == 3:
                X = X4
                edge_index = edge_index4
                H, C = self._base_gcn_lstm(X, edge_index, H, C)
            elif period == 4:
                X = X5
                edge_index = edge_index5
                H, C = self._base_gcn_lstm(X, edge_index, H, C)
            elif period == 5:
                X = X6
                edge_index = edge_index6
                H, C = self._base_gcn_lstm(X, edge_index, H, C)
            H_accum = H_accum + probs[period] * H
        return H_accum

# %% cell 9
class RecurrentGCN(torch.nn.Module):
    def __init__(self, node_features, periods):
        super(RecurrentGCN, self).__init__()
        self.recurrent = GCN_LSTM_ATT(node_features, --, periods)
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
