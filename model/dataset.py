import random
import pandas as pd
from tqdm import tqdm
import json

import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
from torch_geometric.utils import coalesce

class EduDataset(Dataset):
    def __init__(self, path, dataset):
        self.path = path
        self.name = dataset

        self.train_df = self._load_interactions(f'{self.path}/train.txt')
        self.valid_df = self._load_interactions(f'{self.path}/valid.txt')
        self.test_df = self._load_interactions(f'{self.path}/test.txt')
        train_pos_df = pd.concat((self.train_df, self.valid_df))
        test_pos_df = pd.concat((self.train_df, self.valid_df, self.test_df))

        self.n_users = test_pos_df['userid'].max() + 1
        self.m_items = test_pos_df['itemid'].max() + 1
        self.train_edges = len(self.train_df)
        self.valid_edges = len(self.valid_df)
        self.test_edges = len(self.test_df)
        print(f"{self.name}: #users={self.n_users}, #items={self.m_items}, #train={self.train_edges}, #valid={self.valid_edges}, #test={self.test_edges}")

        all_items = set(range(0, self.m_items))
        self.train_neg_dict = {}
        user_group = train_pos_df.groupby('userid')
        for u, v in tqdm(user_group, desc='Build Neg Dict in Training', leave=False):
            pos_items = set(v['itemid'].to_list())
            neg_items = all_items - pos_items
            self.train_neg_dict[u] = list(neg_items)
        
        self.test_pos_dict = {}
        user_group = self.test_df.groupby('userid')
        for u, v in tqdm(user_group, desc='Build Pos Dict in Test', leave=False):
            self.test_pos_dict[u] = v['itemid'].to_list()

        self.test_neg_dict = {}
        user_group = test_pos_df.groupby('userid')
        for u, v in tqdm(user_group, desc='Build Neg Dict in Test', leave=False):
            pos_items = set(v['itemid'].to_list())
            neg_items = all_items - pos_items
            self.test_neg_dict[u] = list(neg_items)

    def _load_interactions(self, file_name):
        inter_list = list()
        with open(file_name, 'r') as f:
            lines = f.readlines()
            for line in tqdm(lines, desc=f'读取 {file_name}', leave=False):
                line = line.strip().split(',')
                uid = int(line[0])
                items = list(map(int, line[1:]))
                for iid in items:
                    inter_list.append([uid, iid])
        df = pd.DataFrame(inter_list, columns=['userid', 'itemid'])
        return df
    
    def get_graph(self):
        data_df = self.train_df.copy() 
        data_df['itemid'] = data_df['itemid'].apply(lambda x: x + self.n_users)
        src = data_df.loc[:, 'userid'].to_list() + data_df.loc[:, 'itemid'].to_list()
        tgt = data_df.loc[:, 'itemid'].to_list() + data_df.loc[:, 'userid'].to_list()
        edge_index = [src, tgt]
        edge_index = torch.LongTensor(edge_index)
        edge_index = coalesce(edge_index)
        graph = Data(edge_index=edge_index.contiguous(), num_nodes=self.n_users + self.m_items)
        return graph
    
    def get_user_segments(self):
        all_user_ids, all_item_ids, all_seg_ids, seg_user_ids = [], [], [], []
        seg_ptr, user_ptr = [0], [0]
        global_seg_id = 0
        segid_map = {}

        segment_file = f'{self.path}/user_segments_train_75%.json'
        with open(segment_file, 'r') as f:
            user_segments = json.load(f)
            for uid in tqdm(sorted([int(key) for key in user_segments.keys()]), desc='Load user segment', leave=False):
                seg_dict = user_segments[str(uid)]
                user_item_count = 0
                for local_seg_id in sorted([int(key) for key in seg_dict.keys()]):
                    item_ids = seg_dict[str(local_seg_id)]

                    all_item_ids.extend(item_ids)
                    all_seg_ids.extend(len(item_ids) * [global_seg_id])
                    all_user_ids.extend(len(item_ids) * [uid])

                    seg_user_ids.append(uid)
                    seg_ptr.append(seg_ptr[-1] + len(item_ids))
                    segid_map[(uid, local_seg_id)] = global_seg_id
                    global_seg_id += 1
                    user_item_count += 1
                user_ptr.append(user_ptr[-1] + user_item_count)

        all_user_ids = torch.tensor(all_user_ids, dtype=torch.long)
        all_item_ids = torch.tensor(all_item_ids, dtype=torch.long)
        all_seg_ids = torch.tensor(all_seg_ids, dtype=torch.long)
        seg_user_ids = torch.tensor(seg_user_ids, dtype=torch.long)
        seg_ptr = torch.tensor(seg_ptr, dtype=torch.long)
        user_ptr = torch.tensor(user_ptr, dtype=torch.long)
        print(f"seg_user_ids: {len(seg_user_ids)}, seg_ptr: {seg_ptr.shape}, {seg_ptr[0]}~{seg_ptr[-1]}, user_ptr: {user_ptr.shape}, {user_ptr[0]}~{user_ptr[-1]}")

        output_file = f'{self.path}/segid_map.json'
        with open(output_file, 'w') as f:
            json.dump({f"{k[0]}_{k[1]}": v for k, v in segid_map.items()}, f)
        return all_user_ids, all_item_ids, all_seg_ids, seg_user_ids, seg_ptr, user_ptr

    def get_train_loader(self, batch_size=1024) -> DataLoader:
        dataset = TrainDataset(self.valid_df, self.train_neg_dict)
        loader = DataLoader(dataset, shuffle=True, batch_size=batch_size, pin_memory=True, num_workers=8)
        return loader
    
    def get_test_data(self):
        item_list, negative_list = [], []
        test_user = list(self.test_pos_dict.keys())
        for user in test_user:
            pos_items = self.test_pos_dict[user]
            neg_items = self.test_neg_dict[user]
            item_list.append(pos_items)
            negative_list.append(neg_items)
        test_user = torch.tensor(test_user, dtype=torch.long)
        return test_user, item_list, negative_list
    
class TrainDataset(Dataset):
    def __init__(self, df, neg_dict):
        self.neg_dict = neg_dict      
        self.train_cf = df.values
    
    def generate_cf_neg(self, u):
        neg_items = self.neg_dict[u]
        neg_item = random.choice(neg_items)
        return neg_item
            
    def __len__(self):
        return len(self.train_cf)
    
    def __getitem__(self, index):
        user = self.train_cf[index][0]
        pos = self.train_cf[index][1]
        neg = self.generate_cf_neg(user)
        return user, pos, neg
    