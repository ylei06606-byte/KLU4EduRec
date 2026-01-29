import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import LGConv
from torch_geometric.utils import dropout_edge, add_self_loops
from torch_scatter import segment_csr

from model.metric import all_ranking

class LLM4EduRec(nn.Module):
    def __init__(self, config, edge_index, device):
        super(LLM4EduRec, self).__init__()
        self.device = device
        self.weight_decay = config.wd
        self.n_users = config.n_users
        self.m_items = config.m_items
        self.embed_size = config.embed_size
        self.n_layers = config.n_layers
        self.node_drop = config.node_drop
        self.edge_drop = config.edge_drop
        self.mode = config.mode
        self.add_self_loops = config.add_self_loops

        self.item_fusion_func = config.item_fusion_func
        self.item_temperature = config.item_temp
        self.item_loss_reg = config.item_loss_reg

        self.user_segments_type = config.user_segments_type
        self.user_fusion_func = config.user_fusion_func
        self.user_temperature = config.user_temp
        self.user_loss_reg = config.user_loss_reg

        if self.mode in ['user_se', 'both'] and self.user_segments_type == 'knowseg':
            self.seg_know_agg = config.seg_know_agg
            self.seg_agg = config.seg_agg
            self.segment_index_dict = config.segment_index_dict
        

        self.user_ID_embedding = nn.Embedding(self.n_users, self.embed_size)
        self.item_ID_embedding = nn.Embedding(self.m_items, self.embed_size)
        if self.mode in ['item_se', 'user_se', 'both']:
            self.item_LLM_embedding = nn.Embedding.from_pretrained(config.pretrained_item_embeddings)
            self.item_LLM_embedding.weight.requires_grad = False
            self.item_SE_adapter = self.get_adapter(config.item_LLM_emb_dim)
            if self.mode in ['item_se', 'both']:
                self.item_fusion_net = self.get_fusion_func(self.item_fusion_func)
        
        if self.mode in ['user_se', 'both']:
            self.user_LLM_embedding = nn.Embedding.from_pretrained(config.pretrained_user_embeddings)
            self.user_LLM_embedding.weight.requires_grad = False
            self.user_BE_adapter = self.get_adapter(config.user_LLM_emb_dim)
            self.user_fusion_net = self.get_fusion_func(self.user_fusion_func)
            if self.user_segments_type == 'knowseg':
                if self.seg_know_agg == 'att':
                    self.seg_know_agg_net = nn.ModuleList([
                        nn.Linear(self.embed_size, self.embed_size),
                        nn.Linear(self.embed_size, self.embed_size)
                    ])
                if self.seg_agg == 'rnn':
                    self.seg_agg_net = nn.GRU(self.embed_size, self.embed_size, batch_first=True)                

        self.conv_layers = torch.nn.ModuleList([
            LGConv(normalize=True) for _ in range(self.n_layers)
        ])

        if self.add_self_loops:
            edge_index, _ = add_self_loops(edge_index)
        self.edge_index = edge_index

        if self.node_drop > 0:
            self.dropout = nn.Dropout(p=self.node_drop)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def get_adapter(self, llm_dim):
        adapter = nn.Sequential(
            nn.Linear(llm_dim, int(llm_dim/2)),
            nn.Linear(int(llm_dim/2), self.embed_size),
            nn.LayerNorm(self.embed_size)
        )
        return adapter

    def get_fusion_func(self, func):
        if func == 'gating':
            return nn.Sequential(
                nn.Linear(self.embed_size, self.embed_size),
                nn.Sigmoid()
            )
        elif func == 'concat':
            return nn.Sequential(
                nn.Linear(self.embed_size * 2, self.embed_size),
                nn.ReLU()
            )
        elif func == 'attention':
            return nn.MultiheadAttention(self.embed_size, num_heads=1, batch_first=True)
        return None
            
    def fusion_emb(self, ST_emb, SE_emb, func_name, fusion_func=None):
        if func_name == 'add':
            out_emb = ST_emb + SE_emb 
        elif func_name == 'gating':
            g = fusion_func(ST_emb)
            out_emb = ST_emb + g * SE_emb
        elif func_name == 'concat':
            out_emb = fusion_func(torch.cat([ST_emb, SE_emb], dim=1))
        elif func_name == 'attention':
            out_emb, _ = fusion_func(ST_emb, SE_emb, SE_emb)
        else:
            raise "invalid item fusion function"
        return out_emb

    def aggregate_segment_knowledge(self, index_dict, item_SE, seg_BE=None):
        item_ids = index_dict['item_ids']
        seg_ids = index_dict['seg_ids']
        seg_ptr = index_dict['seg_ptr']

        item_SE_seg = item_SE[item_ids]
        if self.seg_know_agg == 'mean':
            seg_KE = segment_csr(item_SE_seg, seg_ptr, reduce='mean')
        elif self.seg_know_agg == 'att':
            assert seg_BE is not None, "Segment behavior embedding is required for attention-based knowledge aggregation"
            WQ, WK = self.seg_know_agg_net
            seg_BE_query = WQ(seg_BE)
            item_SE_key = WK(item_SE)
            scores = (seg_BE_query[seg_ids] * item_SE_key[item_ids]).sum(dim=1, keepdim=True) / (self.embed_size ** 0.5)
            scores_max = segment_csr(scores, seg_ptr, reduce='max')
            scores_stable = scores - scores_max[seg_ids]
            scores_exp = torch.exp(scores_stable)
            scores_exp_sum = segment_csr(scores_exp, seg_ptr, reduce='sum')
            alpha = scores_exp / scores_exp_sum[seg_ids]
            seg_KE = segment_csr(alpha * item_SE_seg, seg_ptr, reduce='sum')
        else:
            raise "invalid segment knowledge aggregation method"
        return seg_KE
    
    def fuse_segment_semantic(self, seg_BE, seg_KE):
        seg_SE = seg_BE + seg_KE
        return seg_SE

    def aggregate_segment_semantic(self, index_dict, seg_SE):
        if self.seg_agg == 'mean':
            user_ptr = index_dict['user_ptr']
            user_SE = segment_csr(seg_SE, user_ptr, reduce='mean')
        
        elif self.seg_agg == 'rnn':
            user_ids = index_dict['seg_users']
            counts = torch.bincount(user_ids)
            max_len = counts.max().item()

            N = user_ids.size(0)
            global_pos = torch.arange(N, device=self.device)
            first_pos = torch.full((self.n_users,), N, device=self.device)
            first_pos.scatter_reduce_(0, user_ids, global_pos, reduce='amin')
            pos = global_pos - first_pos[user_ids]
            
            seg_pad = torch.zeros((self.n_users, max_len, self.embed_size), device=self.device)
            mask = torch.zeros((self.n_users, max_len), device=self.device)
            seg_pad[user_ids, pos] = seg_SE
            mask[user_ids, pos] = 1

            lengths = counts.cpu()
            packed_input = nn.utils.rnn.pack_padded_sequence(seg_pad, lengths, batch_first=True, enforce_sorted=False)
            packed_output, hidden = self.seg_agg_net(packed_input)
            last_h = hidden.squeeze(0)
            user_SE = F.normalize(last_h, p=2, dim=1)
        else:
            raise "invalid segment aggregation method"
        return user_SE

    def forward(self):
        user_SE, item_SE = None, None
        user_ID = self.user_ID_embedding.weight
        item_ID = self.item_ID_embedding.weight

        if self.mode in ['user_se', 'item_se', 'both']:
            item_LLM_emb = self.item_LLM_embedding.weight
            item_LLM_emb = F.normalize(item_LLM_emb, p=2, dim=1)
            item_SE = self.item_SE_adapter(item_LLM_emb)
            item_SE = F.normalize(item_SE, p=2, dim=1)

        if self.mode in ['user_se', 'both']:
            user_LLM_emb = self.user_LLM_embedding.weight
            user_LLM_emb = F.normalize(user_LLM_emb, p=2, dim=1)
            user_seg_BE = self.user_BE_adapter(user_LLM_emb)
            user_seg_BE = F.normalize(user_seg_BE, p=2, dim=1)

            user_seg_KE = self.aggregate_segment_knowledge(self.segment_index_dict, item_SE, user_seg_BE)
            user_seg_SE = self.fuse_segment_semantic(user_seg_BE, user_seg_KE)
            user_SE = self.aggregate_segment_semantic(self.segment_index_dict, user_seg_SE)

        x = torch.cat([user_ID, item_ID], dim=0)
        if self.node_drop > 0:
            x = self.dropout(x)
        if self.edge_drop > 0:
            edge_index, _ = dropout_edge(self.edge_index, force_undirected=True, p=self.edge_drop, training=self.training)
        else:
            edge_index = self.edge_index

        out = [x]
        for layer in self.conv_layers:
            x = layer(x, edge_index)
            out.append(x)
        out = torch.stack(out, dim=1).mean(dim=1)
        user_ST, item_ST = torch.split(out, [self.n_users, self.m_items])

        if self.mode in ['item_se', 'both']:
            x_SE = torch.cat([user_ID, item_SE], dim=0)
            out_SE = [x_SE]
            for layer in self.conv_layers:
                x_SE = layer(x_SE, edge_index)
                out_SE.append(x_SE)
            out_SE = torch.stack(out_SE, dim=1).mean(dim=1)
            user_ST_from_SE, item_SE = torch.split(out_SE, [self.n_users, self.m_items])
            item_out = self.fusion_emb(item_ST, item_SE, self.item_fusion_func, self.item_fusion_net)
        else:
            item_out = item_ST
        
        if self.mode in ['user_se', 'both']:
            user_out = self.fusion_emb(user_ST, user_SE, self.user_fusion_func, self.user_fusion_net)
        else:
            user_out = user_ST
        return user_out, item_out, user_ST, item_ST, user_SE, item_SE

    def calculate_loss(self, user, pos_item, neg_item):
        all_users, all_items, user_ST, item_ST, user_SE, item_SE = self.forward()
        user_emb = all_users[user]
        pos_emb = all_items[pos_item]
        neg_emb = all_items[neg_item]
        user_emb_ego = self.user_ID_embedding(user)
        pos_emb_ego = self.item_ID_embedding(pos_item)
        neg_emb_ego = self.item_ID_embedding(neg_item)

        pos_score = torch.mul(user_emb, pos_emb).sum(dim=1)
        neg_score = torch.mul(user_emb, neg_emb).sum(dim=1)
        bpr_loss = -torch.log(torch.sigmoid(pos_score - neg_score)).mean()
        if torch.isnan(bpr_loss):
            raise ValueError('BPR loss is nan')
        loss = bpr_loss

        reg_loss = (1/2)*(user_emb_ego.norm(2).pow(2) + 
                           pos_emb_ego.norm(2).pow(2) + 
                           neg_emb_ego.norm(2).pow(2))/float(len(user))
        if torch.isnan(reg_loss):
            raise ValueError('Regularization loss is nan')
        loss += self.weight_decay * reg_loss

        if self.mode in ['item_se', 'both'] and item_SE is not None and self.item_loss_reg > 0:
            batch_items = torch.cat([pos_item, neg_item], dim=0).unique()
            logits = torch.matmul(item_ST[batch_items], item_SE[batch_items].t()) / self.item_temperature
            labels = torch.arange(len(batch_items)).to(self.device)
            item_align_loss = F.cross_entropy(logits, labels)
            if torch.isnan(item_align_loss):
                raise ValueError('Item alignment loss is nan')
            loss += self.item_loss_reg * item_align_loss
        
        if self.mode in ['user_se', 'both'] and user_SE is not None and self.user_loss_reg > 0:
            batch_items = torch.cat([pos_item, neg_item], dim=0).unique()
            logits = torch.matmul(user_ST[user], user_SE[user].t()) / self.user_temperature
            labels = torch.arange(len(user)).to(self.device)
            user_align_loss = F.cross_entropy(logits, labels)
            if torch.isnan(user_align_loss):
                raise ValueError('User alignment loss is nan')
            loss += self.user_loss_reg * user_align_loss      

        return loss
    
    def compute_all_ranking(self, user, item, negatives):
        all_users, all_items, _, _, _, _ = self.forward()
        user_embs = all_users[user]
        item_embs = all_items
        rating = torch.matmul(user_embs, item_embs.t())
        rec, pre, ndcg, mrr, all_user_metrics = all_ranking(item, negatives, rating.detach().cpu().numpy(), topk_list=[5, 10, 20])
        return rec, pre, ndcg, mrr, all_user_metrics
