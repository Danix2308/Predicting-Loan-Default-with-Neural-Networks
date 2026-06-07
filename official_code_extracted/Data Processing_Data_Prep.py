# Extracted from official repo notebook: Data Processing/Data_Prep.ipynb
# This file is generated for analysis only; do not edit as source.

# %% cell 1
import pandas as pd
import numpy as np
import warnings
from datetime import datetime
from dateutil.relativedelta import relativedelta
warnings.filterwarnings("ignore")

# %% cell 2
Orig = pd.read_csv(file_name_origdata_csv)
MP   = pd.read_csv(file_name_MP_csv)

# %% cell 3
MP0 = pd.DataFrame(MP)
MP0.drop_duplicates(subset = "id_loan", keep = 'first', inplace = True)
MP0.reset_index(drop = True, inplace = True)
MP0['svcg_cycle'] = MP0['svcg_cycle'].astype(str)
MP0['svcg_cycle'] = MP0['svcg_cycle'].apply(lambda x: x + '01')
MP0['dt_orig'] = MP0.apply(lambda x: f(x['dt_orig_0'], x['loan_age']), axis = 1)
MP0['dt_orig'] = MP0['dt_orig'].astype(int)
drop_list = [column for column in MP0.columns if column not in ['id_loan', 'dt_orig']]
MP0.drop(drop_list, axis = 1, inplace = True)

# %% cell 4
Orig1 = pd.DataFrame(Orig)
Orig1 = Orig1[Orig1['id_loan'].isin(list(MP0['id_loan']))]
Orig1.reset_index(drop = True, inplace = True)
Orig2 = pd.merge(Orig1, MP0, on = 'id_loan', how = 'outer')
mergedDf['svcg_cycle'] = mergedDf['svcg_cycle'].where(mergedDf['svcg_cycle'].isnull() == False, 'N_A')
mergedDf['svcg_cycle'] = mergedDf['svcg_cycle'].astype(str)
mergedDf.drop(['Unnamed: 0'], axis=1, inplace = True)
cols = mergedDf.columns
cols = cols.drop('id_loan')
cols = ['id_loan'] + list(cols)
mergedDf = mergedDf[cols]

# %% cell 5
Data = mergedDf.copy()
Data['fico'].loc[Data['fico'] == 9999] = np.nan
Data['flag_fthb'].loc[Data['flag_fthb'] == '9'] = np.nan
Data['mi_pct'].loc[Data['mi_pct'] == 999] = np.nan
Data['cnt_units'].loc[Data['cnt_units'] == 99] = np.nan
Data['occpy_sts'].loc[Data['occpy_sts'] == '9'] = np.nan
Data['cltv'].loc[Data['cltv'] == 999] = np.nan
Data['dti'].loc[Data['dti'] == 999] = np.nan
Data['ltv'].loc[Data['ltv'] == 999] = np.nan
Data['channel'].loc[Data['channel'] == '9'] = np.nan
Data['prop_type'].loc[Data['prop_type'] == '99'] = np.nan
Data['loan_purpose'].loc[Data['loan_purpose'] == '9'] = np.nan
Data['cnt_borr'].loc[Data['cnt_borr'] == 99] = np.nan
Data['flag_sc'].fillna('N', inplace = True)
Data['flag_fthb'].fillna('Other', inplace = True)

# %% cell 6
n = len(Data.index)
for column in Data:
    null = Data[column].isnull().sum()

    if (null / n) > 0.8:
        Data = Data.drop(column, axis = 1)

    if Data[column].dtype == 'object':
        Data[column].fillna(Data[column].mode()[0], inplace = True)
    else:
        Data[column].fillna(Data[column].median(), inplace = True)

# %% cell 7
Data['year'] = Data['dt_orig'].astype(str).apply(lambda x: x[0:4]).astype(int)
Data['month'] = Data['dt_orig'].astype(str).apply(lambda x: x[4:6]).astype(int)
Data.reset_index(drop = True, inplace = True)
Data.drop(['dt_orig'], axis = 1, inplace = True)

# %% cell 8
MP = MP[MP['id_loan'].isin(list(Data['id_loan']))]
MP.reset_index(drop = True, inplace = True)
drop_list = [column for column in MP.columns if column not in ['id_loan', 'svcg_cycle', 'current_upb',
                                                               'loan_age', 'mths_remng', 'current_int_rt']]
MP.drop(drop_list, axis = 1, inplace = True)

# %% cell 9
Data = Data[Data['id_loan'].isin(l1)]
Data.reset_index(drop = True, inplace = True)
MP = MP[MP['id_loan'].isin(l1)]
MP.reset_index(drop = True, inplace = True)

# %% cell 10
Data.to_csv('df_orig_' + year + '_' + quarter + '.csv', index = False)
MP.to_csv('df_mp_' + year + '_' + quarter + '.csv', index = False)
