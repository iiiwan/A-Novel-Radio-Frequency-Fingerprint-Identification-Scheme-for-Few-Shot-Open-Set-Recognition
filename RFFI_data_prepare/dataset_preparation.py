import cmath

import numpy as np
import h5py
from matplotlib import pyplot as plt
from numpy import sum, sqrt
from numpy.random import standard_normal, uniform
from scipy import signal


# In[]
def awgn1(data, snr_range):
    pkt_num = 30 * 1000
    SNRdB = uniform(snr_range[0], snr_range[-1], pkt_num)
    np.random.seed(10)
    i = 0
    for num_id in range(30):
        for test_num in range(1000):
            s = data[num_id * 1500 + 500 + test_num]
            # SNRdB = uniform(snr_range[0],snr_range[-1])
            # SNR_linear = 10 ** (SNRdB[pktIdx] / 10)python fasd
            SNR_linear = 10 ** (SNRdB[i] / 10)
            P = sum(abs(s) ** 2) / len(s)
            N0 = P / SNR_linear
            n = sqrt(N0 / 2) * (standard_normal(len(s)) + 1j * standard_normal(len(s)))
            data[num_id * 1500 + 500 + test_num] = s + n
            i = i + 1
    return data


# def awgn(data, snr_range):
#     pkt_num = data.shape[0]
#     # SNRdB = uniform(snr_range[0], snr_range[-1], pkt_num)
#     np.random.seed(10)
#     for num_id in range(10):
#         for test_num in range(200):
#             s = data[num_id * 600 + 400 + test_num]
#             # SNRdB = uniform(snr_range[0],snr_range[-1])
#             # SNR_linear = 10 ** (SNRdB[pktIdx] / 10)
#             SNR_linear = 10 ** (snr_range / 10)
#             P = sum(abs(s) ** 2) / len(s)
#             N0 = P / SNR_linear
#             n = sqrt(N0 / 2) * (standard_normal(len(s)) + 1j * standard_normal(len(s)))
#             data[num_id * 600 + 400 + test_num] = s + n
#     # for pktIdx in range(pkt_num):
#     #     s = data[pktIdx]
#     #     # SNRdB = uniform(snr_range[0],snr_range[-1])
#     #     # SNR_linear = 10 ** (SNRdB[pktIdx] / 10)
#     #     SNR_linear = 10 ** (snr_range / 10)
#     #     P = sum(abs(s) ** 2) / len(s)
#     #     N0 = P / SNR_linear
#     #     n = sqrt(N0 / 2) * (standard_normal(len(s)) + 1j * standard_normal(len(s)))
#     #     data[pktIdx] = s + n
#
#     return data
def awgn(data, snr_range):
    pkt_num = data.shape[0]
    # SNRdB = uniform(snr_range[0], snr_range[-1], pkt_num)
    for pktIdx in range(pkt_num):
        s = data[pktIdx]
        # SNRdB = uniform(snr_range[0],snr_range[-1])
        SNR_linear = 10 ** (snr_range / 10)
        P = sum(abs(s) ** 2) / len(s)
        N0 = P / SNR_linear
        n = sqrt(N0 / 2) * (standard_normal(len(s)) + 1j * standard_normal(len(s)))
        data[pktIdx] = s + n

    return data


class LoadDataset():
    def __init__(self, ):
        self.dataset_name = 'data'
        self.labelset_name = 'label'

    def _convert_to_complex(self, data):
        '''Convert the loaded data to complex IQ samples.'''
        num_row = data.shape[0]
        num_col = data.shape[1]
        data_complex = np.zeros([num_row, round(num_col / 2)], dtype=complex)

        data_complex = data[:, :round(num_col / 2)] + 1j * data[:, round(num_col / 2):]
        return data_complex

    def load_iq_samples(self, file_path, dev_range, pkt_range):
        '''
        Load IQ samples from a dataset.
        
        INPUT:
            FILE_PATH is the dataset path.
            
            DEV_RANGE specifies the loaded device range.
            
            PKT_RANGE specifies the loaded packets range.
            
        RETURN:
            DATA is the loaded complex IQ samples.
            
            LABEL is the true label of each received packet.
        '''

        f = h5py.File(file_path, 'r')
        label = f[self.labelset_name][:]
        label = label.astype(int)
        label = np.transpose(label)
        label = label - 1

        label_start = int(label[0]) + 1
        label_end = int(label[-1]) + 1
        num_dev = label_end - label_start + 1
        num_pkt = len(label)
        num_pkt_per_dev = int(num_pkt / num_dev)

        print('Dataset information: Dev ' + str(label_start) + ' to Dev ' +
              str(label_end) + ', ' + str(num_pkt_per_dev) + ' packets per device.')

        sample_index_list = []

        for dev_idx in dev_range:
            sample_index_dev = np.where(label == dev_idx)[0][pkt_range].tolist()
            sample_index_list.extend(sample_index_dev)

        data = f[self.dataset_name][sample_index_list]
        data = self._convert_to_complex(data)

        label = label[sample_index_list]

        f.close()
        return data, label + 1  # 总是少一位，故此处+1


class ChannelIndSpectrogram():
    def __init__(self, ):
        pass

    def _normalization(self, data):
        ''' Normalize the signal.'''
        s_norm = np.zeros(data.shape, dtype=complex)

        for i in range(data.shape[0]):
            sig_amplitude = np.abs(data[i])
            rms = np.sqrt(np.mean(sig_amplitude ** 2))
            s_norm[i] = data[i] / rms
            # test_ii = np.real(s_norm[i])
            # plt.plot(test_ii)
            # plt.show()

        return s_norm

    def differential_constellation(self, data):
        """
        differential constellation trace operation.
        """
        s_norm = np.zeros(data.shape, dtype=complex)

        for i in range(data.shape[0]):
            y1 = data[i]
            y2 = np.append(data[i][9:8192], np.zeros(9))
            y2 = np.conj(y2)
            s_norm[i] = y1 * y2
            # test_ii = np.real(s_norm[i])
            # plt.plot(test_ii)
            # plt.show()
        return s_norm

    def _spec_crop(self, x):
        """Crop the generated channel independent spectrogram."""
        num_row = x.shape[0]
        x_cropped = x[round(num_row * 0.3):round(num_row * 0.7)]

        return x_cropped

    def _gen_single_channel_ind_spectrogram(self, sig, win_len=256, overlap=128):
        '''
        _gen_single_channel_ind_spectrogram converts the IQ samples to a channel
        independent spectrogram according to set window and overlap length.
        
        INPUT:
            SIG is the complex IQ samples.
            
            WIN_LEN is the window length used in STFT.
            
            OVERLAP is the overlap length used in STFT.
            
        RETURN:
            
            CHAN_IND_SPEC_AMP is the generated channel independent spectrogram.
        '''
        # Short-time Fourier transform (STFT).
        f, t, spec = signal.stft(sig,
                                 window='boxcar',
                                 nperseg=win_len,
                                 noverlap=overlap,
                                 nfft=win_len,
                                 return_onesided=False,
                                 padded=False,
                                 boundary=None)
        # plt.pcolormesh(t, f, np.abs(spec))
        # plt.title('STFT Magnitude')
        # plt.ylabel('Frequency [Hz]')
        # plt.xlabel('Time [sec]')
        # plt.show()
        # FFT shift to adjust the central frequency.
        spec = np.fft.fftshift(spec, axes=0)

        # # Generate channel independent spectrogram.
        chan_ind_spec = spec[:, 1:] / spec[:, :-1]

        # Take the logarithm of the magnitude.
        chan_ind_spec_amp = np.log10(np.abs(chan_ind_spec) ** 2)
        chan_ind_spec_phase = np.angle(chan_ind_spec)
        # fig = plt.figure(figsize=(4, 3))
        #
        # # # 添加一个子图并绘制矩阵图
        # ax = fig.add_subplot(111)
        #
        # ax.matshow(chan_ind_spec_phase, cmap=plt.cm.GnBu, aspect='auto')  # 这里设置颜色为红色，也可以设置其他颜色
        # plt.axis("off")
        # plt.savefig(f'./image/p2.png', bbox_inches='tight', dpi=600)
        # plt.show()
        # New method
        # amp = np.log10(np.abs(spec))
        # phase = np.log10(np.absolute(np.angle(spec)))
        # chan_ind_spec_amp = amp[:, 1:] - amp[:, :-1]
        # chan_ind_spec_phase = phase[:, 1:] - phase[:, :-1]
        return chan_ind_spec_amp, chan_ind_spec_phase

    def channel_ind_spectrogram(self, data, channel):
        '''
        channel_ind_spectrogram converts IQ samples to channel independent 
        spectrogram.
        
        INPUT:
            DATA is the IQ samples.
            
        RETURN:
            DATA_CHANNEL_IND_SPEC is channel independent spectrogram.
        '''

        # Normalize the IQ samples.
        data = self._normalization(data)
        # data = self.differential_constellation(data)

        # Calculate the size of channel independent spectrograms.
        num_sample = data.shape[0]
        num_row = int(256 * 0.4)
        # num_column = int(np.floor((data.shape[1] - 256) / 128 + 1) - 1)  # 62 STFT后应该是63，由于使用channel_independence为62
        # num_row = int(256)  # 不经过裁剪
        num_column = int(np.floor((data.shape[1] - 256) / 128 + 1) - 1)  # 应为 63，由于使用channel_independence为 62

        data_channel_ind_spec = np.zeros([num_sample, channel, num_row, num_column])

        # Convert each packet (IQ samples) to a channel independent spectrogram.
        for i in range(num_sample):
            chan_ind_spec_amp, chan_ind_spec_phase = self._gen_single_channel_ind_spectrogram(data[i])
            chan_ind_spec_amp = self._spec_crop(chan_ind_spec_amp)
            chan_ind_spec_phase = self._spec_crop(chan_ind_spec_phase)
            if channel == 2:
                data_channel_ind_spec[i, 0, :, :] = chan_ind_spec_amp
                data_channel_ind_spec[i, 1, :, :] = chan_ind_spec_phase
            else:
                data_channel_ind_spec[i, 0, :, :] = chan_ind_spec_amp

        return data_channel_ind_spec.squeeze()
