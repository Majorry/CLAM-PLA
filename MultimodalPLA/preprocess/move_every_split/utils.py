import os
import numpy as np
import torch
from parser import parse_args
from scipy.interpolate import interp1d

#---------------------------Normalization the data---------------------------

args = parse_args()


def normalize_with_minmax_per_channel(data, min_val, max_val):
    """
    修复后的通道级min-max归一化函数
    支持numpy数组输入，自动转换为PyTorch张量处理
    """
    # 如果输入是numpy数组，转换为PyTorch张量
    if isinstance(data, np.ndarray):
        data = torch.tensor(data, dtype=torch.float32)

    # 确保min_val和max_val是张量且与data在同一设备
    if isinstance(min_val, np.ndarray):
        min_val = torch.tensor(min_val, dtype=data.dtype)
    if isinstance(max_val, np.ndarray):
        max_val = torch.tensor(max_val, dtype=data.dtype)

    # 将min_val和max_val移动到与data相同的设备
    min_val = min_val.to(data.device) if data.device != min_val.device else min_val
    max_val = max_val.to(data.device) if data.device != max_val.device else max_val

    # 调整形状以匹配广播规则 (1, 通道数, 1)
    min_val = min_val.view(1, -1, 1)
    max_val = max_val.view(1, -1, 1)

    # 防止除零错误
    range_val = torch.where(max_val == min_val, 1e-8, max_val - min_val)

    # 执行归一化
    normalized = (data - min_val) / range_val
    return normalized


def interpolate_data(data, target_length):

    samples, channels, original_length = data.shape
    interpolated = np.zeros((samples, channels, target_length))

    # 创建原始索引
    x = np.linspace(0, original_length - 1, original_length)
    # 创建目标索引
    x_new = np.linspace(0, original_length - 1, target_length)

    for i in range(samples):
        for j in range(channels):
            # 三次样条插值
            f = interp1d(x, data[i, j], kind='cubic', axis=0)
            interpolated[i, j] = f(x_new)

    return interpolated


def paa_transform(data, output_size):
    """
    分段聚合近似 (PAA)
    输入: [samples, channels, original_length] (e.g., 8464)
    输出: [samples, channels, output_size]    (e.g., 92)
    """
    samples, channels, n = data.shape

    # 检查能否整除 (8464 / 92 = 92, 刚好整除)
    if n % output_size != 0:
        # 如果不能整除，通常需要使用 np.array_split 或插值，
        # 但针对你的 8464 -> 92 场景，可以直接 reshape
        raise ValueError(f"原始长度 {n} 无法被目标长度 {output_size} 整除")

    segment_size = n // output_size

    # 1. 重塑维度以便计算均值
    # shape 变为: [samples, channels, output_size, segment_size]
    reshaped = data.reshape(samples, channels, output_size, segment_size)

    # 2. 在最后一个维度(segment内)求均值
    paa_data = np.mean(reshaped, axis=3)

    return paa_data


def gasf_transform(data, image_size=92):
    """
    带PAA的标准 Gramian Angular Summation Fields (GASF)
    输入形状: [样本数, 通道数, 8464]
    输出形状: [样本数, 通道数, 92, 92]
    """
    # 1. PAA 降维 (8464 -> 92)
    # 必须先降维，否则计算量太大
    data_paa = paa_transform(data, image_size)

    # 2. 归一化到 [-1, 1]
    # 既然输入已经是 [0, 1]，直接使用公式: x_new = 2 * x - 1
    data_paa = 2 * data_paa - 1

    # 【重要】数值稳定性处理：截断超出 [-1, 1] 范围的值
    # 浮点数误差可能导致出现 1.000001，这会让 arccos 产生 NaN
    data_paa = np.clip(data_paa, -1, 1)

    # 3. 计算角度 phi = arccos(x)
    phi = np.arccos(data_paa)

    # 4. 生成 GASF
    # 利用广播机制计算外和: GASF = cos(phi_i + phi_j)
    # phi shape: [B, C, N], 我们需要扩展维度来做加法
    # phi_i: [B, C, N, 1]
    # phi_j: [B, C, 1, N]
    phi_i = np.expand_dims(phi, axis=-1)
    phi_j = np.expand_dims(phi, axis=-2)

    gasf = np.cos(phi_i + phi_j)

    return gasf


def gadf_transform(data, image_size=92):
    """
    带PAA的标准 Gramian Angular Difference Fields (GADF)
    输入形状: [样本数, 通道数, 8464]
    输出形状: [样本数, 通道数, 92, 92]
    """
    # 1. PAA 降维 (8464 -> 92)
    data_paa = paa_transform(data, image_size)

    # 2. 归一化到 [-1, 1]
    # 既然输入已经是 [0, 1]，直接使用公式: x_new = 2 * x - 1
    data_paa = 2 * data_paa - 1

    # 【重要】数值稳定性处理
    data_paa = np.clip(data_paa, -1, 1)

    # 3. 计算角度 phi = arccos(x)
    phi = np.arccos(data_paa)

    # 4. 生成 GADF
    # GADF = sin(phi_i - phi_j)
    phi_i = np.expand_dims(phi, axis=-1)
    phi_j = np.expand_dims(phi, axis=-2)

    gadf = np.sin(phi_i - phi_j)

    return gadf


def compute_phase_diff_keep_length(data):
    """
    对相位数据进行时间维度差分，保持原始长度
    第一个位置保留原始值，其余位置为相邻差分
    :param data: numpy array, shape (N, C, T)
    :return: 差分后的数据, shape (N, C, T)
    """
    # 原始第一个值
    first_val = data[..., :1]   # shape (N, C, 1)
    # 差分（长度 T-1）
    diff_part = np.diff(data, axis=-1)
    # 拼接：第一个值 + 差分部分
    diff_data = np.concatenate([first_val, diff_part], axis=-1)
    return diff_data


def flip_odd_rows(train_data, test_data):
    # 如果是 numpy.ndarray 转为 torch.Tensor
    if isinstance(train_data, np.ndarray):
        train_data = torch.tensor(train_data)
    if isinstance(test_data, np.ndarray):
        test_data = torch.tensor(test_data)

    def transform(data):
        transformed = data.clone()  # 避免原地修改
        _, _, H, _ = transformed.shape
        for row in range(1, H, 2):  # 处理奇数行
            transformed[:, :, row, :] = torch.flip(transformed[:, :, row, :], dims=[-1])
        return transformed

    train_data = transform(train_data)
    test_data = transform(test_data)

    print('aaaaaaaaflip', train_data.shape, test_data.shape)
    return train_data, test_data
def standardize_per_channel(data, train_mean, train_std):
    if not isinstance(train_mean, torch.Tensor):
        train_mean = torch.tensor(train_mean, dtype=data.dtype, device=data.device).view(1, -1, 1)
    if not isinstance(train_std, torch.Tensor):
        train_std = torch.tensor(train_std, dtype=data.dtype, device=data.device).view(1, -1, 1)

    standardized_data = (data - train_mean) / (train_std + 1e-8)
    return standardized_data

#---------------------------Compute magnitude---------------------------
def compute_magnitude(data):
    if data.shape[1] != 2:
        raise ValueError("输入数据的第二维 channels 必须为 2 (实部和虚部)。")

    real_part = data[:, 0, :]  # 提取实部
    imag_part = data[:, 1, :]  # 提取虚部

    # 计算幅度
    magnitude = torch.sqrt(real_part ** 2 + imag_part ** 2)  # 幅度计算
    # 将幅度的维度调整为 (samples, 1, 8188)
    magnitude = magnitude.unsqueeze(1)  # 扩展为 (samples, 1, 8188)
    return magnitude
#---------------------------Compute phase---------------------------
def compute_phase(data):
    if data.shape[1] != 2:
        raise ValueError("输入数据的第二维 channels 必须为 2 (实部和虚部)。")

    real_part = data[:, 0, :]  # 提取实部
    imag_part = data[:, 1, :]  # 提取虚部
    # 计算相位
    phase = torch.atan2(imag_part, real_part)  # 相位计算
    # 将相位的维度调整为 (samples, 1, 8188)
    phase = phase.unsqueeze(1)  # 扩展为 (samples, 1, 8188)
    return phase

def save_data(train_data, test_data, file_name):

    data_output_folder = f'preprocess/processed_data/{args.user}_users/data/{file_name}'

    os.makedirs(data_output_folder, exist_ok=True)


    np.save(os.path.join(data_output_folder,
                         f'range{args.range}_user{args.user}_{args.data_split}_{args.feature_organization}_train_data.npy'),
            train_data)
    np.save(os.path.join(data_output_folder,
                         f'range{args.range}_user{args.user}_{args.data_split}_{args.feature_organization}_test_data.npy'),
            test_data)

    print("数据已保存到以下文件夹：")
    print(f"train_data: {train_data.shape}")
    print(f"test_data: {test_data.shape}")

def save_label(train_label, test_label):

    label_output_folder = f'preprocess/processed_data/{args.user}_users/labels'
    os.makedirs(label_output_folder, exist_ok=True)

    np.save(os.path.join(label_output_folder,
                         f'range{args.range}_user{args.user}_{args.data_split}_{args.feature_organization}_train_labels.npy'),
            train_label.cpu().numpy())
    np.save(os.path.join(label_output_folder,
                         f'range{args.range}_user{args.user}_{args.data_split}_{args.feature_organization}_test_labels.npy'),
            test_label.cpu().numpy())

    print(f"train_labels: {train_label.shape}")
    print(f"test_labels: {test_label.shape}")