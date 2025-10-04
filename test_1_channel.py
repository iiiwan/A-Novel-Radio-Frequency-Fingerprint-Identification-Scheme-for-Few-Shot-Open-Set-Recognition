from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch
import torch.nn as nn
from models.resnet import ResNet
from models.rsnet import rsnet18
from tqdm import tqdm
import torch.optim as optim
from data_read.MyDataset import MyDataset
from data_read.CategoriesSampler import CategoriesSampler
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from few_shot_open_set import set_forward_loss
import numpy as np

"""
用于测试在不同信道条件下的情况
"""


def eval_model(resnet_model, test_dataset, channels, N_shot):
    resnet_model.eval()
    K_way = 5
    Unsee_way = 5
    N_query = 100
    eval_step = 100
    test_sampler = CategoriesSampler(test_dataset, eval_step, K_way, N_shot, N_query, Unsee_way, True)
    test_loader = DataLoader(dataset=test_dataset, batch_sampler=test_sampler,
                             num_workers=0, pin_memory=True)
    with torch.no_grad():
        progress_bar = tqdm(test_loader)
        total_loss = 0
        total_acc = []
        total_roc = []
        t = 0
        for i, batch_data in enumerate(progress_bar):
            imgs, _ = batch_data[0].cuda(), batch_data[1]
            imgs = imgs.to(dtype=torch.float32)
            if channels == 1:
                imgs = imgs.unsqueeze(1)
            loss, acc, roc = set_forward_loss(resnet_model, K_way, N_shot, N_query, Unsee_way, imgs)
            total_loss = total_loss + loss.item()
            total_acc.append(acc.item())
            total_roc.append(roc)

            t = t + 1
        total_roc = np.array(total_roc)
        total_acc = np.array(total_acc)
        np.save('MNLOS_roc.npy', total_roc)
        np.save('MNLOS_acc.npy', total_acc)

        print(
            f'total_loss is {total_loss / t}, total_acc is {total_acc.mean()}±{total_acc.std()}, '
            f'total_roc is {total_roc.mean()}±{total_roc.std()}')


if __name__ == '__main__':
    channels = 1

    # test_data_path = 'LoRa_data/testing_los_data.mat'  # LOS
    # test_data_path = 'LoRa_data/testing_nlos_data.mat' #NLOS
    # test_data_path = 'LoRa_data/testing_move_los_data.mat' #MLOS
    test_data_path = 'LoRa_data/testing_move_nlos_data.mat'  # MNLOS

    N_shot = 5
    test_dataset = MyDataset(data_path=test_data_path, channels=channels, isTest=True,no_channel=True)
    print('<==Finish Data Loading, begin your trip==>')

    resnet_model = torch.load(f'store_model/rsnet18_{N_shot}_shot_channel_1.pt').cuda()
    # resnet_model = torch.load(f'store_model/resnet_{N_shot}_shot.pt').cuda()

    while True:
        eval_model(resnet_model, test_dataset, channels, N_shot)
        a = input('if satisfied, input y. Or others: ')
        if a == 'y':
            break
