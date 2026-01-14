import os
import numpy as np
import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm

from utils.data_loader import DatasetLoader_2view, DatasetLoader_3view
from utils.statics import StatUtils
from utils.parser import parse_args
from utils.scheduler import WarmUpCosineAnnealingLR, FakeLR
from utils import logger
from utils.init import init_device, init_model
from datetime import datetime



# Helper function to save the model with the highest test accuracy
def save_best_model(model, args, test_accuracy, best_accuracy, model_save_dir):
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        model_save_path = os.path.join(model_save_dir,
            f"range{args.range}_{args.model}_cl{args.user}_bz{args.batch_size}_epo{args.epochs}_lr{args.lr}_{args.feature_organization}_{best_accuracy:.4f}.pt")
        # 保存模型参数和args
        torch.save({
            'state_dict': model.state_dict(),
            'args': vars(args)  # 保存args的字典形式
        }, model_save_path)
        print(f"Saved model with test accuracy: {best_accuracy:.4f}% to {model_save_path}")
    return best_accuracy

# Training function for one epoch
def train_one_epoch_with_metrics(model, train_loader, criterion, optimizer, device, args):
    """训练一个epoch并同时收集指标，避免重复遍历数据"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    total_labels_0 = 0
    correct_labels_0 = 0
    all_labels = []
    all_preds = []

    train_loader_tqdm = tqdm(train_loader, desc="Training", ncols=100)

    for batch in train_loader_tqdm:
        # 数据处理
        if args.feature_organization in ['reverse_m+gasf_m+gadf_m', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_p+gadf_p']:
            inputs1, inputs2, inputs3, labels = batch
            inputs1, inputs2, inputs3, labels = (
                inputs1.to(device), inputs2.to(device), inputs3.to(device), labels.to(device)
            )
            outputs = model(inputs1, inputs2, inputs3)
        else:
            inputs1, inputs2, labels = batch
            inputs1, inputs2, labels = inputs1.to(device), inputs2.to(device), labels.to(device)
            outputs = model(inputs1, inputs2)

        # 反向传播
        optimizer.zero_grad()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # 统计信息（在训练过程中收集，避免额外遍历）
        running_loss += loss.item()
        with torch.no_grad():  # 确保指标计算不影响梯度
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_labels_0 += (labels == 0).sum().item()
            correct_labels_0 += ((labels == 0) & (predicted == 0)).sum().item()

            # 保存标签和预测用于详细指标计算
            all_labels.append(labels.cpu().numpy())
            all_preds.append(predicted.cpu().numpy())

        train_loader_tqdm.set_postfix(
            loss=running_loss / (len(train_loader_tqdm) + 1),
            accuracy=100 * correct / total
        )

    # 计算最终指标
    train_loss = running_loss / len(train_loader)
    train_accuracy = 100 * correct / total
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)

    return (train_loss, train_accuracy, total_labels_0, correct_labels_0,
            all_labels, all_preds)




def evaluate_and_test_model(model, test_loader, criterion, device, args):
    """整合评估和测试功能，避免重复计算"""
    model.eval()
    running_test_loss = 0.0
    correct = 0
    total = 0
    total_labels_0 = 0
    correct_labels_0 = 0
    all_labels = []
    all_preds = []

    test_loader_tqdm = tqdm(test_loader, desc="Test", ncols=100)

    with torch.no_grad():
        for batch in test_loader_tqdm:
            # 处理不同视图数量的输入
            if args.feature_organization in ['reverse_m+gasf_m+gadf_m', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_p+gadf_p']:
                inputs1, inputs2, inputs3, labels = batch
                inputs1, inputs2, inputs3, labels = (
                    inputs1.to(device), inputs2.to(device), inputs3.to(device), labels.to(device)
                )
                outputs = model(inputs1, inputs2, inputs3)
            else:
                inputs1, inputs2, labels = batch
                inputs1, inputs2, labels = inputs1.to(device), inputs2.to(device), labels.to(device)
                outputs = model(inputs1, inputs2)

            # 计算损失和准确率
            loss = criterion(outputs, labels)
            running_test_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # 统计标签0的情况
            total_labels_0 += (labels == 0).sum().item()
            correct_labels_0 += ((labels == 0) & (predicted == 0)).sum().item()

            # 保存所有标签和预测用于计算指标
            all_labels.append(labels.cpu().numpy())
            all_preds.append(predicted.cpu().numpy())

            test_loader_tqdm.set_postfix(
                loss=running_test_loss / (len(test_loader_tqdm) + 1),
                accuracy=100 * correct / total
            )

    test_loss = running_test_loss / len(test_loader)
    test_accuracy = 100 * correct / total
    all_labels = np.concatenate(all_labels)
    all_preds = np.concatenate(all_preds)

    return test_loss, test_accuracy, total_labels_0, correct_labels_0, all_labels, all_preds


def validate_data_consistency(train_loader, test_loader, args):
    """验证数据一致性"""
    print("=== 数据一致性检查 ===")

    # 获取一个batch来检查数据维度
    train_batch = next(iter(train_loader))
    test_batch = next(iter(test_loader))

    if args.feature_organization in ['reverse_m+gasf_m+gadf_m', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_p+gadf_p']:
        train_shapes = [x.shape for x in train_batch[:-1]]  # 除了标签
        test_shapes = [x.shape for x in test_batch[:-1]]
        print(f"训练数据形状: {train_shapes}")
        print(f"测试数据形状: {test_shapes}")

        # 检查除batch维度外的形状是否一致
        for i, (train_shape, test_shape) in enumerate(zip(train_shapes, test_shapes)):
            if train_shape[1:] != test_shape[1:]:
                raise ValueError(f"视图{i + 1}的数据维度不匹配: 训练{train_shape[1:]} vs 测试{test_shape[1:]}")
    else:
        train_shapes = [train_batch[0].shape, train_batch[1].shape]
        test_shapes = [test_batch[0].shape, test_batch[1].shape]
        print(f"训练数据形状: {train_shapes}")
        print(f"测试数据形状: {test_shapes}")

        for i, (train_shape, test_shape) in enumerate(zip(train_shapes, test_shapes)):
            if train_shape[1:] != test_shape[1:]:
                raise ValueError(f"视图{i + 1}的数据维度不匹配: 训练{train_shape[1:]} vs 测试{test_shape[1:]}")

    print("✓ 数据维度检查通过")
    # 检查标签分布
    train_labels = train_batch[-1]
    test_labels = test_batch[-1]
    print(f"训练batch标签分布: {torch.bincount(train_labels)}")
    print(f"测试batch标签分布: {torch.bincount(test_labels)}")


def initialize_model_safely(model, train_loader, device, args):
    """安全地初始化模型，避免动态初始化的问题"""
    print("=== 模型初始化 ===")

    # 获取一个batch用于初始化
    sample_batch = next(iter(train_loader))

    model.eval()  # 设置为评估模式进行初始化
    with torch.no_grad():
        if args.feature_organization in ['reverse_m+gasf_m+gadf_m', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_p+gadf_p']:
            inputs1, inputs2, inputs3, _ = sample_batch
            inputs1, inputs2, inputs3 = (
                inputs1.to(device), inputs2.to(device), inputs3.to(device)
            )
            # 只用一个样本进行初始化
            _ = model(inputs1[:1], inputs2[:1], inputs3[:1])
        else:
            inputs1, inputs2, _ = sample_batch
            inputs1, inputs2 = inputs1.to(device), inputs2.to(device)
            _ = model(inputs1[:1], inputs2[:1])

    print("✓ 模型初始化完成")
    return model


def get_data_loader(args):
    if args.feature_organization in ['reverse_m+gasf_m+gadf_m', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_p+gadf_p']:
        # 3视图数据加载器
        file1_name, file2_name, file3_name = 'reverse', 'gasf', 'gadf'
        data_loader = DatasetLoader_3view(
            data1_path=f"preprocess/processed_data/{args.user}_users/data/{file1_name}",
            data2_path=f"preprocess/processed_data/{args.user}_users/data/{file2_name}",
            data3_path=f"preprocess/processed_data/{args.user}_users/data/{file3_name}",
            label_path=f"preprocess/processed_data/{args.user}_users/labels",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
        )
    elif args.feature_organization in ['reverse_m+gasf_m', 'reverse_p+gasf_p', 'reverse_m+gadf_m', 'reverse_p+gadf_p', 'reverse_m+gadf_p']:
        # 2视图数据加载器
        if 'gasf' in args.feature_organization:
            file1_name, file2_name = 'reverse', 'gasf'
        else:  # 'gadf' in args.feature_organization
            file1_name, file2_name = 'reverse', 'gadf'

        data_loader = DatasetLoader_2view(
            data1_path=f"preprocess/processed_data/{args.user}_users/data/{file1_name}",
            data2_path=f"preprocess/processed_data/{args.user}_users/data/{file2_name}",
            label_path=f"preprocess/processed_data/{args.user}_users/labels",
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory
        )
    else:
        raise ValueError(f"Unsupported feature_organization: {args.feature_organization}")

    return data_loader


def main():
    # 初始化日志与参数
    logger.info('=> PyTorch Version: {}'.format(torch.__version__))
    args = parse_args()
    device, pin_memory = init_device(args.seed, args.cpu, args.gpu, args.cpu_affinity)

    # 初始化数据加载器
    data_loader = get_data_loader(args)  # 使用修复后的函数
    train_loader, test_loader = data_loader.data_load()

    # 数据一致性检查
    validate_data_consistency(train_loader, test_loader, args)

    # 初始化模型与优化器
    model = init_model(args)
    model.to(device)

    # 安全初始化模型（解决动态初始化问题）
    model = initialize_model_safely(model, train_loader, device, args)

    criterion = nn.CrossEntropyLoss().to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # 评估模式
    if args.evaluate:
        checkpoint = torch.load(os.path.join('model_pt', args.resume), map_location=device)
        saved_args_dict = checkpoint['args']
        from argparse import Namespace
        saved_args = Namespace(**saved_args_dict)

        model = init_model(saved_args)
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)

        test_loss, test_accuracy, total_labels_0, correct_labels_0, all_labels, all_preds = evaluate_and_test_model(
            model, test_loader, criterion, device, saved_args)

        print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}%")
        precision, recall, f1, avg_tpr, avg_fpr = StatUtils.calculate_metrics(all_labels, all_preds)
        print(f"Precision: {precision:.4f}")
        print(f"TPR (Recall): {avg_tpr:.4f}")
        print(f"FPR: {avg_fpr:.4f}")
        kappa = StatUtils.calculate_kappa(all_labels, all_preds)
        print(f"Cohen's Kappa: {kappa:.4f}")
        return

    # 调度器
    scheduler = (
        FakeLR(optimizer) if args.scheduler == 'const' else
        WarmUpCosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader),
                                T_warmup=30 * len(train_loader), eta_min=7e-5)
    )

    csv_path = f"./storage_csv/range_{args.range}_{args.model}_cl{args.user}_bz{args.batch_size}_epo{args.epochs}_lr{args.lr}_{args.feature_organization}.csv"

    # 保存结果的列表
    all_results = []
    best_accuracy = 0.0

    # 保存表头
    header = [
        "Epoch", "Train_Loss", "Train_Accuracy", "Train_Labels_0_Count", "Train_Labels_0_Pred_Count", "Train_Time(s)",
        "Test_Loss", "Test_Accuracy", "Test_Labels_0_Count", "Test_Labels_0_Pred_Count", "Test_Time(s)",
        "Test_kappa", "Test_precision", "Test_recall", "Test_f1", "Test_avg_tpr", "Test_avg_fpr"
    ]

    for epoch in range(args.epochs):
        print(f"Epoch [{epoch + 1}/{args.epochs}]")

        # 训练阶段 - 一次遍历收集所有指标
        (train_loss, train_accuracy, total_labels_0_train, correct_labels_0_train,
         all_train_labels, all_train_preds), train_time = StatUtils.measure_time(
            train_one_epoch_with_metrics)(model, train_loader, criterion, optimizer, device, args)

        # 计算训练指标
        train_precision, _, _, train_tpr, train_fpr = StatUtils.calculate_metrics(
            all_train_labels, all_train_preds)

        # 测试阶段 - 只在测试集上评估一次
        (test_loss, test_accuracy, total_labels_0_test, correct_labels_0_test,
         all_test_labels, all_test_preds), test_time = StatUtils.measure_time(
            evaluate_and_test_model)(model, test_loader, criterion, device, args)

        # 计算测试指标
        test_precision, test_recall, test_f1, test_avg_tpr, test_avg_fpr = StatUtils.calculate_metrics(
            all_test_labels, all_test_preds)
        test_kappa = StatUtils.calculate_kappa(all_test_labels, all_test_preds)

        # 将当前epoch的训练和测试结果合并到一行
        all_results.append([
            epoch + 1,
            train_loss, train_accuracy, total_labels_0_train, correct_labels_0_train, train_time,
            test_loss, test_accuracy, total_labels_0_test, correct_labels_0_test, test_time,
            test_kappa, test_precision, test_recall, test_f1, test_avg_tpr, test_avg_fpr
        ])

        # 保存最佳模型
        if args.save_pt:
            best_accuracy = save_best_model(model, args, test_accuracy, best_accuracy, './model_pt')

        # 更新学习率
        if args.scheduler != 'const':
            scheduler.step()

    # 保存结果到CSV文件
    StatUtils.save_epoch_results_to_csv(all_results, csv_path, header)

    # 绘制曲线图
    train_losses = [x[1] for x in all_results]
    test_losses = [x[6] for x in all_results]
    train_accuracies = [x[2] for x in all_results]
    test_accuracies = [x[7] for x in all_results]

    StatUtils.save_loss_accuracy_plots(
        train_losses, test_losses, train_accuracies, test_accuracies, args.epochs
    )

    # 最终测试 - 使用最佳模型
    if args.save_pt and best_accuracy > 0:
        print(f"\n=== 使用最佳模型进行最终测试 (准确率: {best_accuracy:.4f}%) ===")
        # 这里可以加载最佳模型进行最终测试

    print(f"训练完成！最佳测试准确率: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()