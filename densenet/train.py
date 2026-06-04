import numpy as np
import logging
from dataloaders import get_dls_densenet

from fastai.vision.all import *


"""
Two Approaches for trainig are followed with densenet201 model:
Approach1:(train_fold_dnet)
The full model is trained with WRS first head and then the entire model

Approach2: (train_fold_s1, train_fold_s2)
Progressive unfreezing approach where the model is initially trained 
on the natural class distribution to enable quality feature learning
and then only the head and the last denseBlock are unfreezed and trained
with softened-oversampling (p=0.3) to strike a balance between the
quality of feature learning and the prior of the classes.
"""


def train_dnet(learn, model_name, f=4, uf=25):
    f_lr  = 1e-3
    uf_lr = slice(1e-5, 3e-4)

    learn.freeze()
    # with learn.no_bar():
        # with learn.added_cbs(ShortEpochCallback(pct=0.05, short_valid=True)):
    learn.fit_one_cycle(f, lr_max=f_lr)

    learn.unfreeze()
    # with learn.added_cbs(ShortEpochCallback(pct=0.05, short_valid=True)):
    learn.fit_one_cycle(
        uf, lr_max=uf_lr,
        cbs=SaveModelCallback(fname= model_name, monitor='fbeta_score', comp=np.greater),
        wd = 0.1
    )

def train_fold_dnet(gpu_id, fold, df_combined):
    
    model_name = f'dn_wrs_da5_fold{fold}_model'

    logger = logging.getLogger(f"Fold_{fold}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(f'[GPU {gpu_id} | Fold {fold}] %(message)s'))
        logger.addHandler(handler)

    logger.info("Initializing DataLoaders...")
    dls = get_dls_densenet(fold, df_combined, False)

    learn = vision_learner(
        dls, 'densenet201',
        metrics=[error_rate, FBeta(beta=1, average='macro')],
        cbs=[
            CSVLogger(fname=f'train_history_fold{fold}.csv', append=True),
            MixUp(alpha=0.15),
            GradientAccumulation(n_acc= 2)
        ]
    ).to_fp16()

    learn.loss_func = LabelSmoothingCrossEntropy()
    train_dnet(learn, model_name, 4, 25)
    
    learn.remove_cb(CSVLogger)
    learn.export(f'{model_name}.pkl')


def train_fold_s1(gpu_id, fold, df_combined):
    
    model_name = f'dn_wrs_da6_fold{fold}_featX'

    logger = logging.getLogger(f"Fold_{fold}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(f'[GPU {gpu_id} | Fold {fold}] %(message)s'))
        logger.addHandler(handler)

    logger.info("Initializing DataLoaders...")
    dls_natural = get_dls_densenet(fold, df_combined, wrs = False)

    learn = vision_learner(
        dls_natural, 'densenet201',
        metrics=[error_rate, FBeta(beta=1, average='macro')],
        cbs=[
            CSVLogger(fname=f'train_history_fold{fold}_featX.csv', append=True),
            MixUp(alpha=0.15),
            GradientAccumulation(n_acc= 2)
        ]
    ).to_fp16()

    learn.loss_func = LabelSmoothingCrossEntropy()

    train_dnet(learn, model_name, 4, 18)
    # train_dnet(learn, model_name, 1, 1)
    
    learn.remove_cb(CSVLogger)
    learn.export(f'{model_name}.pkl')
    
    return learn

def train_fold_s2(learn, fold, df_combined, n_epochs = 4):
    model_name = f'dn_wrs_da5_fold{fold}_s2'

    logger = logging.getLogger(f"Fold_{fold}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(f'[GPU 0 | Fold {fold}] %(message)s'))
        logger.addHandler(handler)

    logger.info("Initializing DataLoaders...")
    dls_wrs = get_dls_densenet(fold, df_combined, wrs = True)

    learn.dls = dls_wrs
    
    learn.add_cb(CSVLogger(fname=f'train_history_fold{fold}_s2.csv', append=True))
    learn.remove_cb(MixUp)
    
    learn.freeze()

    # with learn.no_bar():
    # with learn.added_cbs(ShortEpochCallback(pct=0.02, short_valid=True)):
    learn.fit_one_cycle(n_epochs,
        cbs=SaveModelCallback(fname= model_name, monitor='fbeta_score', comp=np.greater),
        lr_max=1e-3, wd=0.1)
    
    learn.remove_cb(CSVLogger)
    learn.export(f'{model_name}.pkl')