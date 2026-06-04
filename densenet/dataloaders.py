import numpy as np
import torch
import random

from fastai.vision.all import *
from PIL import Image
from torchvision import transforms as tvt
from torchvision.transforms import functional as TF
from fastcore.basics import store_attr
from fastcore.transform import Transform

import config

prefix = config.DATA_DIR

class SimpleStainNormalize(Transform):
    """Channel-wise percentile normalization for stain consistency"""
    def __init__(self, p_low=1, p_high=99):
        self.p_low, self.p_high = p_low, p_high

    def encodes(self, img: PILImage):
        # print("SSN Called..")
        arr = np.array(img).astype(np.float32)
        for c in range(3):
            lo = np.percentile(arr[..., c], self.p_low)
            hi = np.percentile(arr[..., c], self.p_high)
            arr[..., c] = np.clip((arr[..., c] - lo) / (hi - lo + 1e-6), 0, 1)
        return PILImage.create((arr * 255).astype(np.uint8))


class RandomDownUp(RandTransform):
    def __init__(self, min_scale=0.7, p=0.25):
        super().__init__(p=p)
        store_attr()

    def encodes(self, img: PILImage):
        # print("RandomDownUp Called..")
        w, h = img.size
        s = random.uniform(self.min_scale, 1.0)
        img_resized = img.resize((int(w * s), int(h * s)), Image.BILINEAR)
        return PILImage.create(img_resized.resize((w, h), Image.BILINEAR))


class RandomGamma(RandTransform):
    def __init__(self, gamma_range=(0.7, 1.4), p=0.35):
        super().__init__(p=p)
        store_attr()

    def encodes(self, img: PILImage):
        # print("RandomGamma Called..")
        return PILImage.create(TF.adjust_gamma(img, random.uniform(*self.gamma_range)))


class RandomNoise(RandTransform):
    """Applied after image is converted to tensor"""
    def __init__(self, std_range=(0.0, 0.03), p=0.20):
        super().__init__(p=p)
        store_attr()

    def encodes(self, x: TensorImage):
        # print("RandomNoise Called..")
        x_float = x.float()
        noise = torch.randn_like(x_float) * random.uniform(*self.std_range)
        return x + noise


class CustomColorJitter(RandTransform):
    "Wrapper for torchvision ColorJitter"
    def __init__(self, brightness, contrast, saturation, hue, p=1.0):
        super().__init__(p=p)
        self.jitter = tvt.ColorJitter(
            brightness=brightness, contrast=contrast,
            saturation=saturation, hue=hue
        )

    def encodes(self, img: PILImage):
        # print("CustomColorJitter Called..")
        return PILImage.create(self.jitter(img))


class CustomBlur(RandTransform):
    "Wrapper for torchvision GaussianBlur"
    def __init__(self, kernel_size=3, sigma=(0.1, 2.0), p=0.15):
        super().__init__(p=p)
        self.blur = tvt.GaussianBlur(kernel_size, sigma=sigma)

    def encodes(self, img: PILImage):
        # print("CustomBlur Called..")
        return PILImage.create(self.blur(img))
    
def get_dls_densenet(fold_idx, df, wrs=True, wrs_pow=1.0):
    val_indices = df[df['fold'] == fold_idx].index.tolist()
    train_df = df[df['fold'] != fold_idx]
    
    # Handle WRS if enabled
    fold_sample_weights = None
    if wrs:
        counts = train_df['labels'].value_counts()
        cls_weights = {k: 1 / pow(v, wrs_pow) for k, v in counts.items()}
        fold_sample_weights = train_df['labels'].map(cls_weights).values

    img_size = 368 # Keep current successful resolution for CNN

    # Pure Tensor Batch-Level Augmentations
    train_batch_tfms = [
        CustomColorJitter(brightness=(0.85, 1.15), contrast=(0.90, 1.10),
                          saturation=(0.85, 1.15), hue=(-0.03, 0.03), p=0.4),
        RandomGamma((0.85, 1.15), p=0.35),
        CustomBlur(kernel_size=3, sigma=(0.1, 1.2), p=0.10),
        RandomDownUp(min_scale=0.85, p=0.15),
    ]

    my_augs = aug_transforms(
    mult=1.0, 
    do_flip=False,    # Dihedral handles flips perfectly, so turn this off here
    max_rotate=0.0,   # Prevents border lines
    pad_mode='zeros',
    max_warp = 0.0,
    )

    # # 2. Add Dihedral directly to that list
    my_augs.append(Dihedral())
    
    for tfm in train_batch_tfms: tfm.split_idx = 0

    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_x=ColReader('img_path', pref=prefix),
        get_y=ColReader('labels'),
        splitter=IndexSplitter(val_indices),
        item_tfms=[
            Resize(img_size), # Handle basic cropping/resizing safely on CPU
            SimpleStainNormalize(p_low=2, p_high=98),
            *train_batch_tfms,  
        ],
        batch_tfms=[
            *my_augs,
            RandomNoise((0.0, 0.03), p=0.20),
            Normalize.from_stats(*imagenet_stats)
        ]
    )
    physical_bs = 32 #physical 32, actual 64
    if wrs:
        dls = dblock.dataloaders(
            df,
            dl_type=WeightedDL,
            dl_kwargs=[{'wgts': fold_sample_weights}, {}],
            bs = physical_bs, 
        )
    else:
        dls = dblock.dataloaders(df, bs = physical_bs)
    
    print(f"DLS with DA6, size = {img_size}. physical bs = {physical_bs}")
    return dls