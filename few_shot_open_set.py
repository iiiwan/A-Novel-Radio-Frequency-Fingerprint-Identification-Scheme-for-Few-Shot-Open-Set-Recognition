import numpy as np

from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch
import torch.nn as nn
from models.resnet import ResNet
from models.rsnet import rsnet18
from models.cnn import CNN
from models.resnet_new import ResNet_new
from models.cnn_new import CNN_new
from tqdm import tqdm
import torch.optim as optim
from data_read.MyDataset import MyDataset
from data_read.CategoriesSampler import CategoriesSampler
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


def get_center(support_z, support_sigma):
    temp = torch.mul(support_z, support_sigma)
    sum_temp = torch.sum(temp, dim=1)
    sum_sigma = torch.sum(support_sigma, dim=1)
    return torch.div(sum_temp, sum_sigma)


def calculate_ROC(K_way, N_query, Unsee_way, anomaly_score):
    labels = [1] * (K_way * N_query) + [0] * (Unsee_way * N_query)
    fpr, tpr, _ = roc_curve(labels, anomaly_score)
    roc_auc = auc(fpr, tpr)
    return roc_auc


def cal_euc_distance(query_z, center, sigma, K_way, N_query, Unsee_way=0):
    """
        计算query_z与center的距离
        query_z : (K_way*N_query,z_dim)
        center : (K_way,z_dim)
    """
    z_dim = 512
    if Unsee_way == 0:
        center = center.unsqueeze(0).expand(
            K_way * N_query, K_way, z_dim)  # (K_way*N_query,K_way,z_dim)
        sigma = sigma.unsqueeze(0).expand(
            K_way * N_query, K_way, z_dim)  # (K_way*N_query,K_way,z_dim)
        query_z = query_z.unsqueeze(1).expand(
            K_way * N_query, K_way, z_dim)  # (K_way*N_query,K_way,z_dim)
        query_z_center = torch.sub(query_z, center)

    else:
        center = center.unsqueeze(0).expand(
            Unsee_way * N_query, K_way, z_dim)  # (K_way*N_query,K_way,z_dim)
        sigma = sigma.unsqueeze(0).expand(
            Unsee_way * N_query, K_way, z_dim)  # (K_way*N_query,K_way,z_dim)
        query_z = query_z.unsqueeze(1).expand(
            Unsee_way * N_query, K_way, z_dim)  # (K_way*N_query,K_way,z_dim)
        query_z_center = torch.sub(query_z, center)

    # return torch.sqrt(torch.pow(query_z - center, 2).sum(2))  # (K_way*N_query,K_way)

    return torch.sqrt(torch.mul(torch.mul(query_z_center, sigma), query_z_center).sum(2))


def loss_acc(query_z, query_z_unsee, center, sigma, K_way, N_query, Unsee_way):
    """
        计算loss和 acc
        query_z : (K_way*N_query,z_dim)
        center : (K_way,z_dim)
    """
    # 计算see-set的损失和准确率
    total_distance = []
    target_inds = torch.arange(0, K_way).view(K_way, 1).expand(
        K_way, N_query).long().cuda()  # shape=(K_way, N_query)
    distance = cal_euc_distance(query_z, center, sigma, K_way, N_query)  # (K_way*N_query,K_way)

    # total_distance.extend(torch.max(F.softmax(-distance, dim=1), 1).values.tolist())
    total_distance.extend(torch.max(-distance, 1).values.tolist())

    predict_label = torch.argmin(distance, dim=1)  # (K_way*N_query) 预测出来的label
    acc = torch.eq(target_inds.contiguous().view(-1),
                   predict_label).float().mean()  # 准确率

    loss1 = F.log_softmax(-distance, dim=1).view(K_way,
                                                 N_query, K_way)  # (K_way,N_query,K_way)
    loss1 = - \
        loss1.gather(dim=2, index=target_inds.unsqueeze(2)).view(-1).mean()

    # 计算unsee-set损失
    distance = cal_euc_distance(query_z_unsee, center, sigma, K_way, N_query, Unsee_way)  # (K_way*N_query,K_way)
    loss2 = F.softmax(-distance, dim=1) * F.log_softmax(-distance, dim=1)

    # total_distance.extend(torch.max(F.softmax(-distance, dim=1), 1).values.tolist())
    total_distance.extend(torch.max(-distance, 1).values.tolist())

    loss2 = loss2.sum(dim=1)
    l_open = loss2.mean()
    loss = loss1 + 0.5 * l_open  # 0.5
    # loss = loss1
    roc = calculate_ROC(K_way, N_query, Unsee_way, total_distance)

    return loss, acc, roc


def set_forward_loss(model_net, K_way, N_shot, N_query, Unsee_way, sample_datas):
    """
        sample_datas： shape(K_way*(N_shot+N_query),3,84,84)
    """
    toal_z, total_sigma = model_net(
        sample_datas)  # shape=(K_way*(N_shot+N_query),z_dim) ，将support set和query set都进行向量化表示
    z_unsee = toal_z[-Unsee_way * N_query:].view(Unsee_way, N_query, -1)
    z_see = toal_z[:K_way * (N_shot + N_query)].view(K_way, N_shot + N_query,
                                                     -1)  # shape = (K_way,N_shot+N_query,1600)
    support_z = z_see[:, :N_shot]  # support set的向量化表示 shape=(K_way,N_shot,1600)
    query_z = z_see[:, N_shot:].contiguous().view(K_way * N_query, -1)  # Query set的向量化表示 shape=(K_way*N_query,1600)
    query_z_unsee = z_unsee.view(Unsee_way * N_query, -1)

    # 获取sigma
    sigma_see = total_sigma[:K_way * (N_shot + N_query)].view(K_way, N_shot + N_query,
                                                              -1)  # shape = (K_way,N_shot+N_query,1600)
    support_sigma = sigma_see[:, :N_shot]  # support set的向量化表示 shape=(K_way,N_shot,1600)

    center = get_center(support_z, support_sigma)  # 计算support set的向量均值，shape=(K_way,1600)

    return loss_acc(query_z, query_z_unsee, center, torch.mean(support_sigma, dim=1), K_way, N_query, Unsee_way)


def eval_model(resnet_model, test_dataset, channels, N_shot):
    resnet_model.eval()
    K_way = 8
    Unsee_way = 2
    N_query = 100
    eval_step = 64
    test_sampler = CategoriesSampler(test_dataset, eval_step, K_way, N_shot, N_query, Unsee_way, True)
    test_loader = DataLoader(dataset=test_dataset, batch_sampler=test_sampler,
                             num_workers=0, pin_memory=True)
    with torch.no_grad():
        progress_bar = tqdm(test_loader)
        total_loss = 0
        total_acc = 0
        total_roc = 0
        t = 0
        for i, batch_data in enumerate(progress_bar):
            imgs, _ = batch_data[0].cuda(), batch_data[1]
            imgs = imgs.to(dtype=torch.float32)
            if channels == 1:
                imgs = imgs.unsqueeze(1)
            loss, acc, roc = set_forward_loss(resnet_model, K_way, N_shot, N_query, Unsee_way, imgs)
            total_loss = total_loss + loss.item()
            total_acc = total_acc + acc.item()
            total_roc = total_roc + roc
            t = t + 1
        print(f'total_loss is {total_loss / t}, total_acc is {total_acc / t}, total_roc is {total_roc / t}')
        resnet_model.train()


if __name__ == '__main__':
    channels = 2
    train_data_path = 'LoRa_data/training_data_all.mat'
    test_data_path = 'LoRa_data/testing_move_nlos_data.mat'
    # Input into class
    train_dataset = MyDataset(data_path=train_data_path, channels=channels)
    test_dataset = MyDataset(data_path=test_data_path, channels=channels, isTest=True)
    print('<==Finish Data Loading, begin your trip==>')
    K_way = 5
    Unsee_way = 2
    N_shot = 10
    N_query = 100
    epoch_size = 64
    epochs = 200
    train_sampler = CategoriesSampler(train_dataset, epoch_size, K_way, N_shot, N_query, Unsee_way)
    train_loader = DataLoader(dataset=train_dataset, batch_sampler=train_sampler,
                              num_workers=0, pin_memory=True)

    # Model, optimizer, scheduler
    # resnet_model = ResNet(input_layer=2).cuda()
    # resnet_model = rsnet18(input_layer=channels).cuda()
    # resnet_model = CNN(input_layer=2).cuda()
    resnet_model = ResNet_new(input_layer=2).cuda()
    # resnet_model = CNN_new(input_layer=2).cuda()

    optimizer = torch.optim.Adam(resnet_model.parameters(), lr=0.0001)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, 20, gamma=0.5, last_epoch=-1)
    for epoch in range(epochs):
        progress_bar = tqdm(train_loader)
        total_loss = 0
        total_acc = 0
        total_roc = 0
        print("第%d个epoch的学习率：%f" % (epoch, optimizer.param_groups[0]['lr']))
        for i, batch_data in enumerate(progress_bar):
            imgs, _ = batch_data[0].cuda(), batch_data[1]
            imgs = imgs.to(dtype=torch.float32)
            if channels == 1:
                imgs = imgs.unsqueeze(1)
            loss, acc, roc = set_forward_loss(resnet_model, K_way, N_shot, N_query, Unsee_way, imgs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss = total_loss + loss.item()
            total_acc = total_acc + acc.item()
            total_roc = total_roc + roc
            progress_bar.set_description('Epoch ' + str(epoch))
            progress_bar.set_postfix(loss=loss.item(), acc=acc.item(), roc=roc, per_loss=total_loss / (i + 1),
                                     per_acc=total_acc / (i + 1), per_roc=total_roc / (i + 1))
        scheduler.step()
        eval_model(resnet_model, test_dataset, channels, N_shot)
    torch.save(resnet_model, f'store_model/resnet_new_{N_shot}_shot.pt')
