import torch

import numpy as np

"""
用于测试在不同信道条件下的情况
"""


class CategoriesSampler():
    """
        目的是为了随机产生K_way*(N_support+N_query)个图片对应的index
    """

    def __init__(self, data, n_batch, K_way, N_shot, N_query, Unsee_way, isTest=False):
        self.n_batch = n_batch
        self.K_way = K_way
        self.N_shot = N_shot
        self.N_query = N_query
        self.Unsee_way = Unsee_way
        self.isTest = isTest
        labels = data.label  # [0,0,0,0,1,1,1,1,2,2,2,2……]
        self.index = []  # 记录label对应的索引位置
        for i in range(max(labels) + 1):
            ind = np.argwhere(labels == i).reshape(-1)
            self.index.append(torch.from_numpy(ind))

    def __len__(self):
        return self.n_batch

    def __iter__(self):

        for i_batch in range(self.n_batch):
            batch1 = []
            batch2 = []
            classes = torch.randperm(len(self.index))[
                      :self.K_way + self.Unsee_way]  # 随机选择K个类别构成support set,query set,unsee_set
            if self.isTest:  # Testing
                # 构建see_set
                for c in classes[:self.K_way]:
                    # Support set
                    l = self.index[c][:400]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]  400是因为前400个是支持集
                    pos = torch.randperm(len(l))[:self.N_shot]  # 如 pos = [4,1,0]
                    support_set = l[pos]
                    # Query set
                    l = self.index[c][400:]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]
                    pos = torch.randperm(len(l))[:self.N_query]  # 如 pos = [4,1,0]
                    query_set = l[pos]
                    see_set = torch.cat((support_set, query_set), 0)
                    batch1.append(see_set)  # 如 l[pos] = [9,6,5]
                # 构建usee_set
                for c in classes[self.K_way:]:
                    l = self.index[c][400:]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]
                    pos = torch.randperm(len(l))[:self.N_query]  # 如 pos = [4,1,0]
                    batch2.append(l[pos])  # 如 l[pos] = [9,6,5]
            # else:
            #     # 构建see_set
            #     for c in classes[:self.K_way]:
            #         l = self.index[c]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]
            #         pos = torch.randperm(len(l))[:self.N_shot + self.N_query]  # 如 pos = [4,1,0]
            #         batch1.append(l[pos])  # 如 l[pos] = [9,6,5]
            #     # 构建usee_set
            #     for c in classes[self.K_way:]:
            #         l = self.index[c]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]
            #         pos = torch.randperm(len(l))[:self.N_query]  # 如 pos = [4,1,0]
            #         batch2.append(l[pos])  # 如 l[pos] = [9,6,5]
            else:
                for c in classes[:self.K_way]:
                    # Support set
                    l = self.index[c][:500]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]  400是因为前400个是支持集
                    pos = torch.randperm(len(l))[:self.N_shot]  # 如 pos = [4,1,0]
                    support_set = l[pos]
                    # Query set
                    l = self.index[c][500:]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]
                    pos = torch.randperm(len(l))[:self.N_query]  # 如 pos = [4,1,0]
                    query_set = l[pos]
                    see_set = torch.cat((support_set, query_set), 0)
                    batch1.append(see_set)  # 如 l[pos] = [9,6,5]
                # 构建usee_set
                for c in classes[self.K_way:]:
                    l = self.index[c][500:]  # 类别c对应的图片数组的索引，如 l = [5,6,7,8,9]
                    pos = torch.randperm(len(l))[:self.N_query]  # 如 pos = [4,1,0]
                    batch2.append(l[pos])  # 如 l[pos] = [9,6,5]
            batch1 = torch.stack(batch1).reshape(-1)
            batch2 = torch.stack(batch2).reshape(-1)
            batch = torch.cat((batch1, batch2), 0)
            yield batch
