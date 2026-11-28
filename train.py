import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from models import AMSA_Net
from utils.data import LoadHSIData, DLMethod, split_indices, extract_patches
from utils.metrics import evaluate


def main():
    p = argparse.ArgumentParser(description='Train and evaluate AMSA-Net')
    p.add_argument('--dataset', choices=['PaviaU_gt','Salinas'], default='PaviaU_gt')
    p.add_argument('--data-dir', type=Path, default=Path('Dataset/PaviaU_gt'))
    p.add_argument('--output', type=Path, default=Path('results'))
    p.add_argument('--window-size', type=int, default=8)
    p.add_argument('--pca-components', type=int, default=15)
    p.add_argument('--test-ratio', type=float, default=0.9)
    p.add_argument('--validation-ratio', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--decay', type=float, default=1e-6)
    a = p.parse_args()
    if a.window_size < 1 or a.pca_components < 1:
        p.error('Window size and PCA components must be positive')
    tf.keras.utils.set_random_seed(a.seed)
    out = a.output / a.dataset / f'seed_{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    hsi, gt, n, names = LoadHSIData(a.dataset, a.data_dir)
    start = time.perf_counter()
    reduced = DLMethod(hsi, a.pca_components)
    pca_seconds = time.perf_counter()-start
    tr, va, te, counts = split_indices(gt,a.test_ratio,a.validation_ratio,a.seed)
    counts.to_csv(out/'sample_counts.csv',index=False)
    np.savez_compressed(out/'split_indices.npz',train=tr,validation=va,test=te)
    def samples(idx):
        return extract_patches(reduced,idx,a.window_size), tf.keras.utils.to_categorical(gt.ravel()[idx]-1,num_classes=n)
    xtr,ytr = samples(tr)
    xva,yva = samples(va)
    xte,yte = samples(te)
    model = AMSA_Net(a.window_size,a.pca_components,n)
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=a.learning_rate,decay=a.decay),loss='categorical_crossentropy',metrics=['accuracy'])
    model.summary()
    start = time.perf_counter()
    history = model.fit(xtr,ytr,validation_data=(xva,yva),epochs=a.epochs,batch_size=a.batch_size)
    train_seconds = time.perf_counter()-start
    start = time.perf_counter()
    pred = model.predict(xte,batch_size=a.batch_size).argmax(axis=1)+1
    test_seconds = time.perf_counter()-start
    metrics,cm,per_class,report = evaluate(gt.ravel()[te],pred,names)
    metrics.update(pca_seconds=pca_seconds,train_seconds=train_seconds,test_seconds=test_seconds)
    pd.DataFrame([metrics]).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(cm,index=names,columns=names).to_csv(out/'confusion_matrix.csv')
    pd.DataFrame({'class':names,'accuracy_percent':per_class}).to_csv(out/'per_class_accuracy.csv',index=False)
    pd.DataFrame(history.history).to_csv(out/'history.csv',index=False)
    (out/'classification_report.txt').write_text(report)
    (out/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    model.save_weights(str(out/'model.weights.h5'))
    print(metrics)

if __name__ == '__main__':
    main()
