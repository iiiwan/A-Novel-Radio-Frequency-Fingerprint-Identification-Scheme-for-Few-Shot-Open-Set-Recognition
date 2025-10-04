from RFFI_data_prepare.dataset_preparation import ChannelIndSpectrogram, awgn, awgn1
from torch.utils.data import Dataset
import h5py
import numpy as np


class MyDataset(Dataset):
    # 初始化函数，得到数据
    def __init__(self, data_path, channels, SNR=None, isTest=False):
        # Read data from .mat file
        mat_data = h5py.File(data_path, mode='r')
        read_data = np.transpose(mat_data['dev_data'][:])
        read_label = np.transpose(mat_data['dev_label'][:])
        label = np.squeeze(read_label.astype(np.int64))
        data = np.zeros([read_data.shape[0], read_data.shape[1]], dtype=complex)
        index_data = 0
        for i in read_data:
            data_temp = np.zeros([1, read_data.shape[1]], dtype=complex)
            index_data_temp = 0
            for t in i:
                data_temp[0][index_data_temp] = complex(t[0], t[1])
                index_data_temp = index_data_temp + 1
            data[index_data] = data_temp
            index_data = index_data + 1
        # add awgn noise
        if SNR is not None and isTest is not False:
            data = awgn(data, SNR)
        elif SNR is not None:
            data = awgn1(data, SNR)
        # Data and label has been extracted
        ChannelIndSpectrogramObj = ChannelIndSpectrogram()
        ch_ind_spec = ChannelIndSpectrogramObj.channel_ind_spectrogram(data, channel=channels)
        self.data = ch_ind_spec

        if isTest:
            self.label = label - 31  # 测试集的标签从31开始的
        else:
            self.label = label - 1  # 验证集的标签从0开始的

    # index是根据batchsize划分数据后得到的索引，最后将data和对应的labels进行一起返回
    def __getitem__(self, index):
        data = self.data[index]
        labels = self.label[index]
        return data, labels

    # 该函数返回数据大小长度，目的是DataLoader方便划分，如果不知道大小，DataLoader会一脸懵逼
    def __len__(self):
        return len(self.data)
