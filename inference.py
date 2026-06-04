from fastai.vision.all import *
import pandas as pd

from densenet.dataloaders import get_dls_densenet
from data import df_combined
import config


"""
1. Import the trained model
"""
dls = get_dls_densenet(0, df_combined, wrs=False)

learn = vision_learner( dls, 'densenet201',
    metrics = [error_rate, FBeta(beta=1, average='macro')],
    cbs     = [MixUp(alpha=0.15), GradientAccumulation(n_acc= 2)]).to_fp16()

learn.loss_func = LabelSmoothingCrossEntropy()

learn.dls = dls
learn.load(config.DENSENET_MODEL_PATH)

val_results = learn.validate()

print(val_results)


"""
2. Inference on test data
"""
prefix = config.DATA_DIR

df_test = pd.read_csv(prefix+'phase2_test.csv')
df_test['img_path'] = prefix + 'phase2/test/' + df_test.ID

test_dl = dls.test_dl(df_test['img_path'], with_labels=False)

filenames = [Path(p).name for p in df_test['img_path']]
all_probs = []
all_labels = []
submission_dfs = []


preds, _ = learn.tta(dl=test_dl)
all_probs.append(preds)

pred_idxs = preds.argmax(dim=1)
vocab = learn.dls.vocab
pred_labels = [vocab[i] for i in pred_idxs]
all_labels.append(pred_labels)
submission_df = pd.DataFrame({
'ID': filenames,
'labels': pred_labels
})
submission_dfs.append(submission_df)

preds_np = preds.numpy()
prob_df = pd.DataFrame(preds_np, columns=[vocab[i] for i in range(13)])
prob_df.insert(0, 'ID', filenames)

f_name = f'dn201_da6_f0_featX_pred_probs_tta.csv'
prob_df.to_csv(f_name, index=False)
print(f"Saved: {f_name}")

stacked_probs = torch.stack(all_probs)
avg_probs = stacked_probs.mean(0)
# 4. Convert probabilities to class names
# Get the index of the highest probability
pred_idxs = avg_probs.argmax(dim=1)

# Map indices to the actual labels (e.g., 'Neutrophil', 'Eosinophil')
vocab = learn.dls.vocab
print(learn.dls.vocab)
pred_labels = [vocab[i] for i in pred_idxs]

# 5. Extract just the filename from the path
save_as = '18_dn201_da6_f0_featX_tta.csv'
filenames = [Path(p).name for p in df_test['img_path']]

# 6. Create the final dataframe and save
submission_df_tta = pd.DataFrame({
    'ID': filenames,
    'labels': pred_labels
})

submission_df_tta.to_csv(save_as, index=False)

print(f"Inference complete. File saved as {save_as}")
print(submission_df_tta.head())

"""
3. Plotting
"""
from utils import get_submission_freq

df = pd.read_csv(f'/kaggle/working/{save_as}')
get_submission_freq(df)