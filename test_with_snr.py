import numpy as np

from torch.utils.data import DataLoader
import torch
from tqdm import tqdm
from data_read.MyDataset import MyDataset
from data_read.CategoriesSampler_snr import CategoriesSampler
from few_shot_open_set import set_forward_loss
from models.test_tsne import plot_tense
import time

"""
用于测试不同的SNR下
"""


def plot_tense_embed(toal_z, K_way, Unsee_way, N_query):
    z_unsee = toal_z[-Unsee_way * N_query:].view(Unsee_way, N_query, -1)
    z_see = toal_z[:K_way * (N_shot + N_query)].view(K_way, N_shot + N_query,
                                                     -1)  # shape = (K_way,N_shot+N_query,1600)
    query_z = z_see[:, N_shot:].contiguous().view(K_way * N_query,
                                                  -1).cpu().numpy()  # Query set的向量化表示 shape=(K_way*N_query,1600)
    query_z_unsee = z_unsee.view(Unsee_way * N_query, -1).cpu().numpy()
    labels1 = torch.arange(1, K_way + 1).view(K_way, 1).expand(K_way,
                                                               N_query).long().contiguous().view(
        -1).numpy()

    labels2 = np.zeros(Unsee_way * N_query, dtype=np.int64)
    labels_true = np.append(labels1, labels2)
    latent_list_1 = np.concatenate((query_z, query_z_unsee), axis=0)
    plot_tense(latent_list_1, labels_true)


def eval_model(resnet_model, test_dataset, channels, N_shot):
    resnet_model.eval()
    K_way = 10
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
        start = time.perf_counter()
        for i, batch_data in enumerate(progress_bar):
            imgs, _ = batch_data[0].cuda(), batch_data[1]
            imgs = imgs.to(dtype=torch.float32)
            if channels == 1:
                imgs = imgs.unsqueeze(1)
            # toal_z, total_sigma = resnet_model(imgs)  # 用于plot, no other usgae
            # plot_tense_embed(toal_z, K_way, Unsee_way, N_query)

            loss, acc, roc = set_forward_loss(resnet_model, K_way, N_shot, N_query, Unsee_way, imgs)

            total_loss = total_loss + loss.item()
            total_acc.append(acc.item())
            total_roc.append(roc)

            t = t + 1
        total_roc = np.array(total_roc)
        total_acc = np.array(total_acc)
        # np.save('Rsnet_roc.npy', total_roc)
        # np.save('Rsnet_acc.npy', total_acc)
        end = time.perf_counter()
        print(f'Run time is {(end - start) / ((K_way + Unsee_way) * N_query * eval_step)}s')
        print(
            f'total_loss is {total_loss / t}, total_acc is {total_acc.mean()}±{total_acc.std()}, '
            f'total_roc is {total_roc.mean()}±{total_roc.std()}')


if __name__ == '__main__':
    channels = 2

    test_data_path = 'LoRa_data/testing_data_no_channel_snr_30.mat'
    N_shot = 10
    test_dataset = MyDataset(data_path=test_data_path, channels=channels, isTest=True)
    print('<==Finish Data Loading, begin your trip==>')

    # resnet_model = torch.load(f'store_model/no_loss_rsnet18_{N_shot}_shot.pt').cuda()
    # resnet_model = torch.load(f'store_model/rsnet18_{N_shot}_shot.pt').cuda()
    # resnet_model = torch.load(f'store_model/resnet_new_{N_shot}_shot.pt').cuda()  # 这个其实是CNN 除了NEW
    # resnet_model = torch.load(f'store_model/cnn_new_{N_shot}_shot.pt').cuda()  #这个其实是Resnet 除了NEW
    resnet_model = torch.load(f'store_model/snr_{N_shot}_shot.pt').cuda()
    while True:
        eval_model(resnet_model, test_dataset, channels, N_shot)
        a = input('if satisfied, input y. Or others: ')
        if a == 'y':
            break
