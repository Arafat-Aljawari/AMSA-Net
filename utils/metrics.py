import torch
import numpy as np
from operator import truediv
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score

TARGET_NAMES= [
        'Red roof', 'Road', 'Bare soil', 'Cotton', 'Cotton firewood', 'Rape', 
        'Chinese cabbage', 'Pakchoi', 'Cabbage', 'Tuber mustard',
        'Brassica parachinensis', 'Brassica chinensis',
        'Small Brassica chinensis', 'Lactuca sativa', 'Celtuce',
        'Film covered lettuce', 'Romaine lettuce', 'Carrot', 
        'White radish', 'Garlic sprout', 'Broad bean', 'Tree'
    ]

def generate_accuracy_reports(y_true, y_pred):
    target_names =TARGET_NAMES
    classification = classification_report(y_true, y_pred, digits=4, target_names=target_names)
    overall_accuracy = accuracy_score(y_true, y_pred)
    confusion = confusion_matrix(y_true, y_pred)
    list_diag = np.diag(confusion)
    list_raw_sum = np.sum(confusion, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    kappa_score = cohen_kappa_score(y_true, y_pred)
    return (classification, overall_accuracy * 100, confusion, each_acc * 100, average_acc * 100, kappa_score * 100)

def test_model(device, net, test_loader):
    net.eval()
    y_pred_test = []
    y_true_test = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = net(inputs) # Get the actual logits for prediction
            predicted_classes = outputs.argmax(dim=1).cpu().numpy()
            y_pred_test.append(predicted_classes)
            y_true_test.append(labels.numpy())
    y_pred_test = np.concatenate(y_pred_test)
    y_true_test = np.concatenate(y_true_test)
    return y_pred_test, y_true_test
