import pandas as pd
from fastai.vision.all import *

from data import df_combined

"""
DENSENET201
"""
from densenet.train import train_fold_s1, train_fold_s2

learn = train_fold_s1(0, 0, df_combined)
learn = train_fold_s2(learn, 0, df_combined, 5)


