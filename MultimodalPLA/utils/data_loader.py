from cProfile import label
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch
import numpy as np
import os

from utils.parser import parse_args

__all__ = ['MyDataset', 'DatasetLoader_2view', 'DatasetLoader_3view', 'PreFetcher']

args = parse_args()

class PreFetcher:
# 数据预加载
    def __init__(self, loader):
        self.ori_loader = loader
        self.len = len(loader)
        self.stream = torch.cuda.Stream()
        self.next_input = None

    def preload(self):
        try:
            #这里的next指的是将预加载的数据输入到next方法中，加快计算
            self.next_input = next(self.loader)
            #如果没有预加载数据触发异常
        except StopIteration:
            self.next_input = None
            return
# 创建cuda流上下文管理器，就是允许异步操作的，提高效率
        with torch.cuda.stream(self.stream):
    # 把next_input都设置为GPU运行
            for idx, tensor in enumerate(self.next_input):
                self.next_input[idx] = tensor.cuda(non_blocking=True)

    def __len__(self):
        return self.len

    def __iter__(self):
        self.loader = iter(self.ori_loader)
        self.preload()
        return self

    def __next__(self):
        # 确保当前流（即 torch.cuda.current_stream()）在执行当前操作之前等待 self.stream 完成。
        # 这确保了数据传输不会在 GPU 操作之间造成冲突。
        torch.cuda.current_stream().wait_stream(self.stream)
        input = self.next_input
        if input is None:
            raise StopIteration
        for tensor in input:
            tensor.record_stream(torch.cuda.current_stream())
        self.preload()
        return input

if args.feature_organization in ['reverse_m+gasf_m+gadf_m', 'reverse_p+gasf_p+gadf_p', 'reverse_m+gasf_p+gadf_p']:

    class MyDataset(Dataset):
        def __init__(self, data1, data2, data3, labels):
            """
            自定义数据集，用于加载训练或测试数据。
            """
            super(MyDataset, self).__init__()
            assert len(data1) == len(data2) == len(data3) == len(labels), "数据和标签长度不匹配"

            self.data1 = torch.tensor(data1, dtype=torch.float32)
            self.data2 = torch.tensor(data2, dtype=torch.float32)
            self.data3 = torch.tensor(data3, dtype=torch.float32)

            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return self.data1[idx], self.data2[idx], self.data3[idx], self.labels[idx]

else:

    class MyDataset(Dataset):
        def __init__(self, data1, data2, labels):
            """
            自定义数据集，用于加载训练或测试数据。
            """
            super(MyDataset, self).__init__()
            assert len(data1) == len(data2) ==  len(labels), "数据和标签长度不匹配"

            self.data1 = torch.tensor(data1, dtype=torch.float32)
            self.data2 = torch.tensor(data2, dtype=torch.float32)

            self.labels = torch.tensor(labels, dtype=torch.long)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return self.data1[idx], self.data2[idx], self.labels[idx]

class DatasetLoader_2view:
    def __init__(self, data1_path, data2_path, label_path, batch_size, num_workers, pin_memory):
        """
        初始化数据加载器，负责加载训练和测试数据并返回 DataLoader。
        """
        assert os.path.isdir(data1_path), f"数据路径不存在: {data1_path}"
        assert os.path.isdir(label_path), f"标签路径不存在: {label_path}"

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        file_name = f'range{args.range}_user{args.user}_{args.data_split}_{args.feature_organization}'

        # 加载训练数据和标签
        train_data1_path = os.path.join(data1_path, f"{file_name}_train_data.npy")
        train_data2_path = os.path.join(data2_path, f"{file_name}_train_data.npy")

        train_labels_path = os.path.join(label_path, f"{file_name}_train_labels.npy")

        assert os.path.isfile(train_data1_path), f"找不到文件: {train_data1_path}"
        assert os.path.isfile(train_data2_path), f"找不到文件: {train_data2_path}"

        assert os.path.isfile(train_labels_path), f"找不到文件: {train_labels_path}"

        train_data1 = np.load(train_data1_path)
        train_data2 = np.load(train_data2_path)

        train_labels = np.load(train_labels_path)

        # 加载测试数据和标签
        test_data1_path = os.path.join(data1_path, f"{file_name}_test_data.npy")
        test_data2_path = os.path.join(data2_path, f"{file_name}_test_data.npy")

        test_labels_path = os.path.join(label_path, f"{file_name}_test_labels.npy")

        assert os.path.isfile(test_data1_path), f"找不到文件: {test_data1_path}"
        assert os.path.isfile(test_data2_path), f"找不到文件: {test_data2_path}"

        assert os.path.isfile(test_labels_path), f"找不到文件: {test_labels_path}"

        test_data1 = np.load(test_data1_path)
        test_data2 = np.load(test_data2_path)

        test_labels = np.load(test_labels_path)

        self.train_dataset = MyDataset(train_data1, train_data2, train_labels)
        self.test_dataset= MyDataset(test_data1, test_data2, test_labels)

        # 打印标签信息
        print("Train Labels:", torch.unique(torch.tensor(train_labels)))
        print("Test Labels:", torch.unique(torch.tensor(test_labels)))
        print("标签类型:", torch.tensor(train_labels).dtype)
        print("标签的前32的数值:", train_labels[:32])



    def data_load(self):

        train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=True
        )
        test_loader = DataLoader(
            self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=False
        )

        # 如果启用 pin_memory，则使用 PreFetcher
        if self.pin_memory:
            train_loader = PreFetcher(train_loader)
            test_loader = PreFetcher(test_loader)

        return train_loader, test_loader




class DatasetLoader_3view:
    def __init__(self, data1_path, data2_path, data3_path, label_path, batch_size, num_workers, pin_memory):
        """
        初始化数据加载器，负责加载训练和测试数据并返回 DataLoader。
        """
        assert os.path.isdir(data1_path), f"数据路径不存在: {data1_path}"
        assert os.path.isdir(label_path), f"标签路径不存在: {label_path}"

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        file_name = f'range{args.range}_user{args.user}_{args.data_split}_{args.feature_organization}'

        # 加载训练数据和标签
        train_data1_path = os.path.join(data1_path, f"{file_name}_train_data.npy")
        train_data2_path = os.path.join(data2_path, f"{file_name}_train_data.npy")
        train_data3_path = os.path.join(data3_path, f"{file_name}_train_data.npy")

        train_labels_path = os.path.join(label_path, f"{file_name}_train_labels.npy")

        assert os.path.isfile(train_data1_path), f"找不到文件: {train_data1_path}"
        assert os.path.isfile(train_data2_path), f"找不到文件: {train_data2_path}"
        assert os.path.isfile(train_data3_path), f"找不到文件: {train_data3_path}"

        assert os.path.isfile(train_labels_path), f"找不到文件: {train_labels_path}"

        train_data1 = np.load(train_data1_path)
        train_data2 = np.load(train_data2_path)
        train_data3 = np.load(train_data3_path)
        train_labels = np.load(train_labels_path)

        # 加载测试数据和标签
        test_data1_path = os.path.join(data1_path, f"{file_name}_test_data.npy")
        test_data2_path = os.path.join(data2_path, f"{file_name}_test_data.npy")
        test_data3_path = os.path.join(data3_path, f"{file_name}_test_data.npy")

        test_labels_path = os.path.join(label_path, f"{file_name}_test_labels.npy")

        assert os.path.isfile(test_data1_path), f"找不到文件: {test_data1_path}"
        assert os.path.isfile(test_data2_path), f"找不到文件: {test_data2_path}"
        assert os.path.isfile(test_data3_path), f"找不到文件: {test_data3_path}"

        assert os.path.isfile(test_labels_path), f"找不到文件: {test_labels_path}"

        test_data1 = np.load(test_data1_path)
        test_data2 = np.load(test_data2_path)
        test_data3 = np.load(test_data3_path)

        test_labels = np.load(test_labels_path)

        self.train_dataset = MyDataset(train_data1, train_data2, train_data3, train_labels)
        self.test_dataset= MyDataset(test_data1, test_data2, test_data3, test_labels)

        # 打印标签信息
        print("Train Labels:", torch.unique(torch.tensor(train_labels)))
        print("Test Labels:", torch.unique(torch.tensor(test_labels)))
        print("标签类型:", torch.tensor(train_labels).dtype)
        print("标签的前32的数值:", train_labels[:32])



    def data_load(self):

        train_loader = DataLoader(
            self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=True
        )
        test_loader = DataLoader(
            self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
            pin_memory=self.pin_memory, shuffle=False
        )

        # 如果启用 pin_memory，则使用 PreFetcher
        if self.pin_memory:
            train_loader = PreFetcher(train_loader)
            test_loader = PreFetcher(test_loader)

        return train_loader, test_loader