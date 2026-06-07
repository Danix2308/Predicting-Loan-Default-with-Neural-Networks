# Extracted from official repo notebook: Data Processing/Data_Clean.ipynb
# This file is generated for analysis only; do not edit as source.

# %% cell 1
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
from dateutil import relativedelta
warnings.filterwarnings("ignore")

# %% cell 2
df.reset_index(drop = True, inplace = True)

# %% cell 3
df.drop(['dt_first_pi', 'dt_matr', 'cd_msa', 'cltv', 'st',
         'servicer_name', 'prod_type', 'ppmt_pnlty'], axis = 1, inplace = True)

# %% cell 4
df.drop(df[df['flag_fthb'] == 'Other'].index, inplace = True)
df.reset_index(drop = True, inplace = True)

# %% cell 5
df['id'] = np.arange(1, len(df) + 1)

# %% cell 6
df['fico'] = df['fico'].astype(int)

# %% cell 7
df['flag_fthb'] = df['flag_fthb'].where(df['flag_fthb'] != 'Y', '1')
df['flag_fthb'] = df['flag_fthb'].where(df['flag_fthb'] != 'N', '0')
df['flag_fthb'] = df['flag_fthb'].astype(int)
df.rename(columns = {'flag_fthb':'if_fthb'}, inplace = True)

# %% cell 8
df['mi_pct'] = df['mi_pct'].astype(int)

# %% cell 9
df['cnt_units'] = df['cnt_units'].astype(int)

# %% cell 10
df['occpy_sts'] = df['occpy_sts'].where(df['occpy_sts'] != 'P', '1')
df['occpy_sts'] = df['occpy_sts'].where(df['occpy_sts'] != 'S', '0')
df['occpy_sts'] = df['occpy_sts'].where(df['occpy_sts'] != 'I', '0')
df['occpy_sts'] = df['occpy_sts'].astype(int)
df.rename(columns = {'occpy_sts':'if_prim_res'}, inplace = True)

# %% cell 11
df['dti'] = df['dti'].astype(int)

# %% cell 12
df.rename(columns = {'orig_upb':'upb'}, inplace = True)

# %% cell 13
df['ltv'] = df['ltv'].astype(int)

# %% cell 14
df['channel'] = df['channel'].where(df['channel'] != 'C', '1')
df['channel'] = df['channel'].where(df['channel'] != 'R', '0')
df['channel'] = df['channel'].where(df['channel'] != 'B', '0')
df['channel'] = df['channel'].where(df['channel'] != 'T', '0')
df['channel'] = df['channel'].astype(int)
df.rename(columns = {'channel':'if_corr'}, inplace = True)

# %% cell 15
df['prop_type'] = df['prop_type'].where(df['prop_type'] != 'SF', '1')
df['prop_type'] = df['prop_type'].where(df['prop_type'] != 'CO', '0')
df['prop_type'] = df['prop_type'].where(df['prop_type'] != 'PU', '0')
df['prop_type'] = df['prop_type'].where(df['prop_type'] != 'MH', '0')
df['prop_type'] = df['prop_type'].where(df['prop_type'] != 'CP', '0')
df['prop_type'] = df['prop_type'].astype(int)
df.rename(columns = {'prop_type':'if_sf'}, inplace = True)

# %% cell 16
df['loan_purpose'] = df['loan_purpose'].where(df['loan_purpose'] != 'P', '1')
df['loan_purpose'] = df['loan_purpose'].where(df['loan_purpose'] != 'N', '0')
df['loan_purpose'] = df['loan_purpose'].where(df['loan_purpose'] != 'C', '0')
df['loan_purpose'] = df['loan_purpose'].astype(int)
df.rename(columns = {'loan_purpose':'if_purc'}, inplace = True)

# %% cell 17
df.rename(columns = {'orig_loan_term':'loan_term'}, inplace = True)

# %% cell 18
df['cnt_borr'] = df['cnt_borr'].astype(int)

# %% cell 19
df['flag_sc'] = df['flag_sc'].where(df['flag_sc'] != 'Y', '1')
df['flag_sc'] = df['flag_sc'].where(df['flag_sc'] != 'N', '0')
df['flag_sc'] = df['flag_sc'].astype(int)
df.rename(columns = {'flag_sc':'if_sc'}, inplace = True)

# %% cell 20
cols = df.columns
cols = cols.drop(['id', 'id_loan', 'year', 'month'])
cols = ['id', 'id_loan', 'year', 'month'] + list(cols)
df   = df[cols]
df.sort_values(by = ['id'], inplace = True, ignore_index = True)

# %% cell 21
df_mp.drop_duplicates(subset = ['id_loan', 'loan_age'], keep = 'first', inplace = True)

# %% cell 22
df_mp = df_mp[~df_mp['id_loan'].isin(ll)]

# %% cell 23
df_mp['counter'] = (df_mp['year'] - 2012) * 12 + df_mp['month']
df_mp.reset_index(drop = True, inplace = True)
df_mp.to_csv('df_mp_tot.csv', index = False)

# %% cell 24
df = df[df['id_loan'].isin(list(df_mp['id_loan'].unique()))]
df.reset_index(drop = True, inplace = True)
df.to_csv('df_orig_tot.csv', index = False)

# %% cell 25
df_tr_new = df_train
df_tr_new.sort_values(by = ['id'], inplace = True, ignore_index = True)
df_tr_temp_1 = df_tr_new.loc[:, df_tr_new.columns.isin(['id', 'id_loan', 'year', 'month', 'svcg_cycle'])]
df_tr_temp_2 = df_tr_new.loc[:, ~df_tr_new.columns.isin(['id', 'id_loan', 'year', 'month', 'svcg_cycle'])]
df_tr_temp_2_sc = pd.DataFrame(df_tr_temp_2, columns = df_tr_temp_2.columns)
df_tr_t = pd.concat([df_tr_temp_1, df_tr_temp_2_sc], axis = 1)
df_tr_t = (df_tr_t[['id', 'id_loan', 'year', 'month'] + list(df_tr_temp_2_sc.columns) + ['svcg_cycle']])
df_tr_t.to_csv('df_orig_tr_sc.csv', index = False)

# %% cell 26
df_te_new = df_test
df_te_new.sort_values(by = ['id'], inplace = True, ignore_index = True)
df_te_temp_1 = df_te_new.loc[:, df_te_new.columns.isin(['id', 'id_loan', 'year', 'month', 'svcg_cycle'])]
df_te_temp_2 = df_te_new.loc[:, ~df_te_new.columns.isin(['id', 'id_loan', 'year', 'month', 'svcg_cycle'])]
df_te_temp_2_sc = pd.DataFrame(df_te_temp_2, columns = df_te_temp_2.columns)
df_te_t = pd.concat([df_te_temp_1, df_te_temp_2_sc], axis = 1)
df_te_t = (df_te_t[['id', 'id_loan', 'year', 'month'] + list(df_te_temp_2_sc.columns) + ['svcg_cycle']])
df_te_t.to_csv('df_orig_te_sc.csv', index = False)

# %% cell 27
df_tr_mp_new = df_mp[df_mp['id_loan'].isin(list(df_tr_t['id_loan'].unique()))]
df_tr_mp_new.reset_index(drop = True, inplace = True)
df_tr_mp_temp_1 = df_tr_mp_new.loc[:, df_tr_mp_new.columns.isin(['id_loan', 'year', 'month', 'svcg_cycle', 'loan_age',
                                                                 'counter'])]
df_tr_mp_temp_2 = df_tr_mp_new.loc[:, ~df_tr_mp_new.columns.isin(['id_loan', 'year', 'month', 'svcg_cycle', 'loan_age',
                                                                  'counter'])]
df_tr_mp_temp_2_sc = pd.DataFrame(df_tr_mp_temp_2, columns = df_tr_mp_temp_2.columns)
df_tr_mp_t = pd.concat([df_tr_mp_temp_1, df_tr_mp_temp_2_sc], axis = 1)
df_tr_mp_t.to_csv('df_mp_tr_sc.csv', index = False)

# %% cell 28
df_te_mp_new = df_mp[df_mp['id_loan'].isin(list(df_te_t['id_loan'].unique()))]
df_te_mp_new.reset_index(drop = True, inplace = True)
df_te_mp_temp_1 = df_te_mp_new.loc[:, df_te_mp_new.columns.isin(['id_loan', 'year', 'month', 'svcg_cycle', 'loan_age',
                                                                 'counter'])]
df_te_mp_temp_2 = df_te_mp_new.loc[:, ~df_te_mp_new.columns.isin(['id_loan', 'year', 'month', 'svcg_cycle', 'loan_age',
                                                                  'counter'])]
df_te_mp_temp_2_sc = pd.DataFrame(df_te_mp_temp_2, columns = df_te_mp_temp_2.columns)
df_te_mp_t = pd.concat([df_te_mp_temp_1, df_te_mp_temp_2_sc], axis = 1)
df_te_mp_t.to_csv('df_mp_te_sc.csv', index = False)
