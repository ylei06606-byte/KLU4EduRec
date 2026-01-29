import multiprocessing as mp
import numpy as np
import math
from collections import defaultdict

def largest_indices(ary, n):
    """Returns the n largest indices from a numpy array."""
    flat = ary.flatten()
    indices = np.argpartition(flat, -n)[-n:]
    indices = indices[np.argsort(-flat[indices])]
    return np.unravel_index(indices, ary.shape)

def get_idcg(length):
    idcg = 0.0
    for i in range(length):
        idcg = idcg + math.log(2) / math.log(i + 2)
    return idcg


def _init(_target, _negatives, _predictions, _topk_list):
    global target, negatives, topk_list, predictions
    target = _target
    negatives = _negatives
    topk_list = _topk_list
    predictions = _predictions


def get_one_performance(_uid):
    u = _uid
    metrics = {}
    pos_index = list(target[u])
    pos_length = len(pos_index)
    neg_index = list(negatives[u])
    neg_length = len(neg_index)
    pos_index.extend(neg_index)

    pre_one = predictions[u][pos_index]
    indices = largest_indices(pre_one, topk_list[-1])
    indices = list(indices[0])
    for topk in topk_list:
        hit_value, dcg_value, mrr_value = 0, 0, 0
        for idx in range(topk):
            ranking = indices[idx]
            if ranking < pos_length:
                hit_value += 1
                dcg_value += math.log(2) / math.log(idx + 2)
                mrr_value += 1 / (idx + 1)
        rec_cur = hit_value / pos_length
        pre_cur = hit_value / topk
        ndcg_cur = dcg_value / get_idcg(pos_length)
        mrr_cur = 0 if hit_value == 0 else mrr_value / hit_value
        metrics[topk] = {'recall': rec_cur, 'precision': pre_cur, 'ndcg': ndcg_cur, 'mrr': mrr_cur}
    user_metrics = {u: [pos_length, neg_length, metrics[5]['recall'], metrics[10]['recall'], metrics[5]['ndcg'], metrics[10]['ndcg'], metrics[10]['mrr']]}
    return metrics, user_metrics

def all_ranking(target, negatives, predictions, topk_list=[5, 10]):
    rec_topk_list = defaultdict(list)
    pre_topk_list = defaultdict(list)
    ndcg_topk_list = defaultdict(list)
    mrr_topk_list = defaultdict(list)
    rec_out, pre_out, ndcg_out, mrr_out = {}, {}, {}, {}
    all_user_metrics = {}

    with mp.Pool(processes=20, initializer=_init, initargs=(target, negatives, predictions, topk_list)) as pool:
        all_metrics = pool.map(get_one_performance, range(len(target)))
    for one_metrics in all_metrics:
        for topk in topk_list:
            rec_topk_list[topk].append(one_metrics[0][topk]['recall'])
            pre_topk_list[topk].append(one_metrics[0][topk]['precision'])
            ndcg_topk_list[topk].append(one_metrics[0][topk]['ndcg'])
            mrr_topk_list[topk].append(one_metrics[0][topk]['mrr'])
        all_user_metrics.update(one_metrics[1])
    for topk in topk_list:
        rec_out[topk] = np.mean(rec_topk_list[topk])
        pre_out[topk] = np.mean(pre_topk_list[topk])
        ndcg_out[topk] = np.mean(ndcg_topk_list[topk])
        mrr_out[topk] = np.mean(mrr_topk_list[topk])
    return rec_out, pre_out, ndcg_out, mrr_out, all_user_metrics