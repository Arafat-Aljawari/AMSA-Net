import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, cohen_kappa_score


def evaluate(y_true, y_pred, names):
    labels = np.arange(1, len(names)+1)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = np.divide(cm.diagonal(), cm.sum(axis=1), out=np.zeros(len(labels)), where=cm.sum(axis=1)!=0)
    metrics = {'OA': 100*accuracy_score(y_true,y_pred), 'AA': 100*per_class.mean(), 'Kappa': 100*cohen_kappa_score(y_true,y_pred)}
    return metrics, cm, per_class*100, classification_report(y_true,y_pred,labels=labels,target_names=names,zero_division=0)
