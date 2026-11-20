"""Bridge between the datasets and the model classes copied from ID-GRec (taxsem/models/lightgcn.py, simgcl.py)."""

from types import SimpleNamespace

import torch

from taxsem.models.lightgcn import LightGCN
from taxsem.models.simgcl import SimGCL

MODELS = {"LightGCN": LightGCN, "SimGCL": SimGCL}
LOSS_NAMES = {"LightGCN": ("bpr", "reg"), "SimGCL": ("bpr", "reg", "ssl")}
# parameter names in configs/<Model>.txt -> configuration keys of ID-GRec
IDGREC_KEYS = {"embedding_size": "embedding_size", "layers": "GCN_layer", "reg_lambda": "reg_lambda",
               "learning_rate": "learn_rate", "batch_size": "batch_size", "ssl_lambda": "ssl_lambda",
               "epsilon": "epsilon", "temperature": "temperature"}


def graph_data(dataset):
    """The minimal object an ID-GRec model needs: num_users, num_items, num_nodes, user_item_net (train)."""
    return SimpleNamespace(num_users=dataset.num_users, num_items=dataset.num_items,
                           num_nodes=dataset.num_users + dataset.num_items, user_item_net=dataset.train,
                           path=str(dataset.directory))


def idgrec_config(params):
    return {IDGREC_KEYS[k]: str(v) for k, v in params.items() if k in IDGREC_KEYS}


def build(model_name, dataset, params, device):
    """Build an ID-GRec model. The only change from ID-GRec: the adjacency matrix is converted to a torch CSR tensor
    after it is built (the same sparse product, about 1.85x faster on Amazon-Book; float summation-order differences
    of ~1e-7)."""
    model = MODELS[model_name](idgrec_config(params), graph_data(dataset), device)
    model.Graph = model.Graph.to_sparse_csr()
    return model.to(device)


@torch.no_grad()
def final_vectors(model):
    """Scoring vectors: aggregate() without noise (LightGCN: mean of layers 0..L; SimGCL: mean of layers 1..L)."""
    model.eval()
    users, items = model.aggregate()
    return users.detach(), items.detach()
