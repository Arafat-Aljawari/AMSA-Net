import os
import time
import torch
from configs.honghu import MODEL_DIR, RESULTS_DIR, DATASET_NAME, EPOCHS, BATCH_SIZE_TRAIN, PCA_COMPONENTS, WINDOW_SIZE
from utils.data_loader import create_data_loaders
from utils.training import train_model
from utils.metrics import test_model, generate_accuracy_reports
from utils.reporting import save_split_stats
from utils.visualization import generate_classification_map
from utils.rotation import eval_rotation_metrics, save_rotation_eval_csv

def main():
    model_params_dir = MODEL_DIR
    results_dir = RESULTS_DIR

    os.makedirs(model_params_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
        
    (train_loader, test_loader, all_data_loader, 
     y_original_map, class_distribution_train, class_distribution_test) = create_data_loaders()

    save_split_stats(class_distribution_train, class_distribution_test, results_dir, 
                     filename=f"{DATASET_NAME}_train_test_counts")
    
    # Data loaders are constructed once above.
    
    
    print(f"\n--- Starting Training for {DATASET_NAME} with RIHP-Net ---")
    tic1 = time.perf_counter()
    net, device = train_model(train_loader, EPOCHS, class_distribution_train)
    model_name = f'RIHP_Net_{BATCH_SIZE_TRAIN}_{PCA_COMPONENTS}_{WINDOW_SIZE}'
    model_path = os.path.join(model_params_dir, f'{model_name}_params.pth')
    torch.save(net.state_dict(), model_path)
    toc1 = time.perf_counter()
    training_time = toc1 - tic1
    print(f"Training finished in {training_time:.2f} seconds.")
    
    print(f"\n--- Starting Testing for {model_name} ---")
    tic2 = time.perf_counter()
    y_pred_test, y_true_test = test_model(device, net, test_loader)
    toc2 = time.perf_counter()
    test_time = toc2 - tic2
    print(f"Testing finished in {test_time:.2f} seconds.")
    
    classification_report_str, oa, confusion, each_acc, aa, kappa = generate_accuracy_reports(y_true_test, y_pred_test)
    print("\n--- Classification Report ---")
    print(classification_report_str)
    print(f"Overall Accuracy (OA): {oa:.2f}%")
    print(f"Average Accuracy (AA): {aa:.2f}%")
    print(f"Kappa Coefficient: {kappa:.2f}%")
    print(f"Each Class Accuracy: {each_acc}")
    print(f"Confusion Matrix:\n{confusion}")
    
    report_path = os.path.join(results_dir, f"{model_name}_report.txt")
    with open(report_path, 'w') as x_file:
        x_file.write(f'{training_time:.2f} Training_Time (s)\n')
        x_file.write(f'{test_time:.2f} Test_time (s)\n')
        x_file.write(f'{kappa:.2f} Kappa accuracy (%)\n')
        x_file.write(f'{oa:.2f} Overall accuracy (%)\n')
        x_file.write(f'{aa:.2f} Average accuracy (%)\n')
        x_file.write(f'{each_acc} Each accuracy (%)\n')
        x_file.write(f'{classification_report_str}\n')
        x_file.write(f'{confusion}\n')
    print(f"Classification report saved to {report_path}")

    print("\n--- Generating Classification Map ---")
    generate_classification_map(net, device, all_data_loader, y_original_map, model_name=model_name)
    print("Classification map generation complete.")

    print("\n--- Rotation Robustness (Inference-only) ---")
    angles_deg = list(range(0, 360, 30))  # 0,30,...,330
    rot_results = eval_rotation_metrics(net, device, test_loader, angles_deg, temperature=1.0)
    save_rotation_eval_csv(rot_results, results_dir, filename=f"{model_name}_rotation_eval.csv")

if __name__ == '__main__':
    main()
