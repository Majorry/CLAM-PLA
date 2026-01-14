import os
import csv
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import precision_recall_fscore_support, cohen_kappa_score
from utils.parser import parse_args

args = parse_args()


loss_plot_path = f"./plot/loss/range{args.range}_{args.model}_User{args.user}_bz{args.batch_size}_epo{args.epochs}_lr{args.lr}_{args.data_split}_{args.feature_organization}"
acc_plot_path = f"./plot/acc/range{args.range}_{args.model}_User{args.user}_bz{args.batch_size}_epo{args.epochs}_lr{args.lr}_{args.data_split}_{args.feature_organization}"

class StatUtils:
    @staticmethod
    def save_loss_accuracy_plots(train_losses, test_losses, train_accuracies, test_accuracies, num_epochs):
        # Loss curve
        plt.plot(range(num_epochs), train_losses, label='Train Loss')
        plt.plot(range(num_epochs), test_losses, label='Test Loss')
        plt.ylim(0, 1)
        plt.legend()
        plt.savefig(f'{loss_plot_path}_loss_curve.png')
        plt.clf()

        # Accuracy curve
        plt.plot(range(num_epochs), train_accuracies, label='Train Accuracy')
        plt.plot(range(num_epochs), test_accuracies, label='Test Accuracy')
        plt.legend()
        plt.savefig(f'{acc_plot_path}_accuracy_curve.png')


    @staticmethod
    def calculate_metrics(all_labels, all_preds):
        """计算 Precision、Recall、F1、TPR 和 FPR，避免除零错误"""
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        cm = confusion_matrix(all_labels, all_preds)

        # 计算TPR和FPR，避免除零错误
        tpr = np.diag(cm) / np.sum(cm, axis=1)  # 每类的 TPR
        tpr[np.isnan(tpr)] = 0  # 处理除零产生的NaN值，将其设为0

        fpr = (np.sum(cm, axis=0) - np.diag(cm)) / np.sum(cm)  # 每类的 FPR
        fpr[np.isnan(fpr)] = 0  # 处理除零产生的NaN值，将其设为0

        avg_tpr = np.mean(tpr)
        avg_fpr = np.mean(fpr)

        return precision, recall, f1, avg_tpr, avg_fpr

    @staticmethod
    def calculate_kappa(all_labels, all_preds):
        kappa = cohen_kappa_score(all_labels, all_preds)
        print(f"Cohen's Kappa: {kappa:.4f}")
        return kappa

    @staticmethod
    def save_epoch_results_to_csv(results, file_path, header):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(results)

    @staticmethod
    def measure_time(func):
        """装饰器：测量函数执行时间"""

        def wrapper(*args, **kwargs):
            import time
            start_time = time.time()
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            return result, elapsed_time

        return wrapper
