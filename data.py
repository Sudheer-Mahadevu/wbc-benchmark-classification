import numpy as np
from fastai.vision.all import *
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import config

prefix = config.DATA_DIR
p1_df        = pd.read_csv(prefix+'phase1_label.csv')
p2_df_train  = pd.read_csv(prefix+'phase2_train.csv')
df_valid     = pd.read_csv(prefix+'phase2_eval.csv')

p1_df['img_path']       = 'phase1/'       + p1_df.ID
p2_df_train['img_path'] = 'phase2/train/' + p2_df_train.ID
df_valid['img_path']    = 'phase2/eval/'  + df_valid.ID

p2_df_train['is_valid'] = False
p1_df['is_valid']       = False
df_valid['is_valid']    = True

df_combined = pd.concat(
    [p2_df_train, p1_df.iloc[:, [0, 1, 2, -2, -1]], df_valid],
    ignore_index=True
)

print(df_combined.info())

train_df = df_combined[df_combined['is_valid'] == False]
class_counts = train_df['labels'].value_counts()

df_combined = df_combined.sort_values('img_path').reset_index(drop=True)
skf = StratifiedKFold(n_splits = 5, shuffle = True, random_state=42)
df_combined['fold'] = -1

for i, (_, val_idx) in enumerate(skf.split(df_combined, df_combined['labels'])):
    df_combined.loc[val_idx, 'fold'] = i

print(class_counts)