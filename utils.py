# ml/utils.py
import torch, numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def compute_metrics(y_true, y_pred, y_prob=None):
    res = {}
    res['accuracy'] = float(accuracy_score(y_true, y_pred))
    res['f1_macro'] = float(f1_score(y_true, y_pred, average='macro'))
    if y_prob is not None:
        try:
            res['roc_auc'] = float(roc_auc_score(y_true, y_prob[:,1]))
        except Exception:
            res['roc_auc'] = None
    return res

def to_device(batch, device):
    for k,v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    return batch
