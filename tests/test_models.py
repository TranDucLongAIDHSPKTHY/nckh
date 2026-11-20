import numpy as np
import scipy.sparse as sp
import torch

from taxsem.data.dataset import Dataset
from taxsem.models import backbones
from taxsem.models import graph as data_graph

GROUPS = {"long_tail_1_10": [1, 10]}


def toy(users=7, items=9, seed=0):
    rng = np.random.default_rng(seed)
    u, i = np.nonzero(rng.random((users, items)) < 0.4)
    return Dataset.from_arrays("toy", users, items, {"train": (u.astype(np.int64), i.astype(np.int64))}, GROUPS)


def idgrec_original_adjacency(data):
    """The original ID-GRec construction (dok/lil), without the cache."""
    adjacency = sp.dok_matrix((data.num_nodes, data.num_nodes), dtype=np.float32).tolil()
    R = data.user_item_net.todok()
    adjacency[:data.num_users, data.num_users:] = R
    adjacency[data.num_users:, :data.num_users] = R.T
    adjacency = adjacency.todok()
    row_sum = np.array(adjacency.sum(axis=1))
    with np.errstate(divide="ignore"):
        d_inv = np.power(row_sum, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    degree = sp.diags(d_inv)
    return degree.dot(adjacency).dot(degree).tocsr()


def test_adjacency_matches_idgrec():
    data = backbones.graph_data(toy())
    ours = data_graph.sparse_adjacency_matrix(data).toarray()
    original = idgrec_original_adjacency(data).toarray()
    np.testing.assert_allclose(ours, original, rtol=0, atol=1e-7)


def params(model):
    base = {"embedding_size": 4, "layers": 2, "learning_rate": 0.001, "reg_lambda": 1e-4, "batch_size": 4}
    if model == "SimGCL":
        base.update(ssl_lambda=0.5, epsilon=0.05, temperature=0.2)
    return base


def test_final_vectors_layer_means():
    data = toy()
    adjacency = torch.as_tensor(data_graph.sparse_adjacency_matrix(backbones.graph_data(data)).toarray())
    for name, include_zero in (("LightGCN", True), ("SimGCL", False)):
        torch.manual_seed(0)
        model = backbones.build(name, data, params(name), torch.device("cpu"))
        users, items = backbones.final_vectors(model)
        x = torch.cat([model.user_embedding.weight, model.item_embedding.weight]).detach().double()
        layers = [x] if include_zero else []
        for _ in range(2):
            x = adjacency.double() @ x
            layers.append(x)
        expected = torch.stack(layers).mean(0)
        np.testing.assert_allclose(torch.cat([users, items]).double().numpy(), expected.numpy(), atol=1e-6)


def test_training_step_runs_and_losses_named():
    data = toy()
    for name in ("LightGCN", "SimGCL"):
        model = backbones.build(name, data, params(name), torch.device("cpu"))
        losses = model(torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([2, 3]))
        assert len(losses) == len(backbones.LOSS_NAMES[name])
        sum(losses).backward()
        assert model.user_embedding.weight.grad is not None
