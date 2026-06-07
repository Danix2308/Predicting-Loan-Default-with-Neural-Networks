# Extracted from official repo notebook: Network Construction/Graph_Test.ipynb
# This file is generated for analysis only; do not edit as source.

# %% cell 1
import warnings
import pandas as pd
import networkx as nx
from tqdm import tqdm
warnings.filterwarnings("ignore")

# %% cell 4
df_te = pd.read_csv('df_orig_te_sc.csv')
el = []
df_temp.reset_index(drop = True, inplace = True)

for i in tqdm(range(len(df_temp))):
    for j in range(len(df_temp)):
        if df_temp.loc[i, 'area'] == df_temp.loc[j, 'area']:
            el.append((df_temp.loc[i, 'id'], df_temp.loc[j, 'id']))

el_df = pd.DataFrame(el)
index = el_df[el_df.loc[:, 0] == el_df.loc[:, 1]].index
el_df.drop(index, inplace = True)
el_df.reset_index(drop = True, inplace = True)
el_df.rename(columns = {0:'source', 1:'target'}, inplace = True)
el_df.to_csv('area_test.csv', index = False)

# %% cell 5
df_orig = pd.read_csv('df_orig_te_sc.csv')
df_mp   = pd.read_csv('df_mp_te_sc.csv')
area    = pd.read_csv('area_test.csv')

# %% cell 6
for i in G_area.nodes():
    id_loan = df_orig[df_orig['id'] == i]['id_loan'].tolist()[0]
    G_area.nodes[i]['fico'] = df_orig.fico[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['if_fthb'] = df_orig.if_fthb[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['mi_pct'] = df_orig.mi_pct[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['cnt_units'] = df_orig.cnt_units[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['if_prim_res'] = df_orig.if_prim_res[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['dti'] = df_orig.dti[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['ltv'] = df_orig.ltv[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['if_corr'] = df_orig.if_corr[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['if_sf'] = df_orig.if_sf[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['if_purc'] = df_orig.if_purc[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['cnt_borr'] = df_orig.cnt_borr[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['if_sc'] = df_orig.if_sc[df_orig['id'] == i].tolist()[0]
    G_area.nodes[i]['current_upb'] = (df_mp.current_upb[(df_mp['id_loan'] == id_loan) &
                                                        (df_mp['counter'] == s)].tolist()[0])
    G_area.nodes[i]['if_delq_sts'] = (df_mp.if_delq_sts[(df_mp['id_loan'] == id_loan) &
                                                        (df_mp['counter'] == s)].tolist()[0])
    G_area.nodes[i]['mths_remng'] = (df_mp.mths_remng[(df_mp['id_loan'] == id_loan) &
                                                      (df_mp['counter'] == s)].tolist()[0])
    G_area.nodes[i]['current_int_rt'] = (df_mp.current_int_rt[(df_mp['id_loan'] == id_loan) &
                                                              (df_mp['counter'] == s)].tolist()[0])

H = nx.Graph()
H.add_nodes_from(sorted(G_area.nodes(data = True)))
H.add_edges_from(G_area.edges(data = True))
nx.write_gpickle(H, 'G_area' + '_test.gpickle')

# %% cell 8
df_te = pd.read_csv('df_orig_te_sc.csv')
el = []
df_temp.reset_index(drop = True, inplace = True)

for i in tqdm(range(len(df_temp))):
    for j in range(len(df_temp)):
        if df_temp.loc[i, 'provider'] == df_temp.loc[j, 'provider']:
            el.append((df_temp.loc[i, 'id'], df_temp.loc[j, 'id']))

el_df = pd.DataFrame(el)
index = el_df[el_df.loc[:, 0] == el_df.loc[:, 1]].index
el_df.drop(index, inplace = True)
el_df.reset_index(drop = True, inplace = True)
el_df.rename(columns = {0:'source', 1:'target'}, inplace = True)
el_df.to_csv('comp_test.csv', index = False)

# %% cell 9
df_orig = pd.read_csv('df_orig_te_sc.csv')
df_mp   = pd.read_csv('df_mp_te_sc.csv')
comp    = pd.read_csv('comp_test.csv')

# %% cell 10
for i in G_comp.nodes():
    id_loan = df_orig[df_orig['id'] == i]['id_loan'].tolist()[0]
    G_comp.nodes[i]['fico'] = df_orig.fico[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['if_fthb'] = df_orig.if_fthb[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['mi_pct'] = df_orig.mi_pct[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['cnt_units'] = df_orig.cnt_units[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['if_prim_res'] = df_orig.if_prim_res[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['dti'] = df_orig.dti[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['ltv'] = df_orig.ltv[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['if_corr'] = df_orig.if_corr[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['if_sf'] = df_orig.if_sf[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['if_purc'] = df_orig.if_purc[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['cnt_borr'] = df_orig.cnt_borr[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['if_sc'] = df_orig.if_sc[df_orig['id'] == i].tolist()[0]
    G_comp.nodes[i]['current_upb'] = (df_mp.current_upb[(df_mp['id_loan'] == id_loan) &
                                                        (df_mp['counter'] == s)].tolist()[0])
    G_comp.nodes[i]['if_delq_sts'] = (df_mp.if_delq_sts[(df_mp['id_loan'] == id_loan) &
                                                        (df_mp['counter'] == s)].tolist()[0])
    G_comp.nodes[i]['mths_remng'] = (df_mp.mths_remng[(df_mp['id_loan'] == id_loan) &
                                                      (df_mp['counter'] == s)].tolist()[0])
    G_comp.nodes[i]['current_int_rt'] = (df_mp.current_int_rt[(df_mp['id_loan'] == id_loan) &
                                                              (df_mp['counter'] == s)].tolist()[0])

H = nx.Graph()
H.add_nodes_from(sorted(G_comp.nodes(data = True)))
H.add_edges_from(G_comp.edges(data = True))
nx.write_gpickle(H, 'G_comp' + '_test.gpickle')
