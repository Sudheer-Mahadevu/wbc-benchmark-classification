from densenet.dataloaders import get_dls_densenet
from data import df_combined
import config

from fastai.vision.all import *

"""
1. Import Trained Model
"""
dls = get_dls_densenet(0, df_combined, wrs=False)

learn = vision_learner( dls, 'densenet201',
    metrics = [error_rate, FBeta(beta=1, average='macro')],
    cbs     = [MixUp(alpha=0.15), GradientAccumulation(n_acc= 2)]).to_fp16()

learn.loss_func = LabelSmoothingCrossEntropy()

learn.dls = dls
learn.load(config.DENSENET_MODEL_PATH)

learn.dls = dls

"""
2. Plot Confusion Matrix and Print Classification Report
"""
interp = ClassificationInterpretation.from_learner(learn)

interp.plot_confusion_matrix(normalize=True, figsize=(7,7))

report = interp.print_classification_report()

"""
3. Custom Class-wise Precision, Recall, F1 Plot 
"""
from utils import get_report_df, plot_learner_metrics

preds, targs = interp.learn.get_preds()

save_as = 'img.png'
report_df= get_report_df(preds,targs, vocab = interp.dl.vocab)
plot_learner_metrics(report_df,save_as)