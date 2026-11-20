# Adapted from ID-GRec (https://github.com/BlueGhostYi/ID-GRec, commit 85a2b15, Yi Zhang et al.) with the
# authors' permission, for non-commercial research purposes (see NOTICE.md):
# utility/utility_data/data_graph.py (sparse_adjacency_matrix) and utility/utility_function/tools.py
# (convert_sp_mat_to_sp_tensor, verbatim).
# Changes to sparse_adjacency_matrix: (1) no pre_A.npz cache is read or written in the data folder, so that the
# graph of an older split can never be reused by mistake; (2) the adjacency is built with sp.bmat instead of
# dok/lil (much faster on Amazon-Book). The resulting matrix is identical to the original
# (tests/test_models.py::test_adjacency_matches_idgrec).
import numpy as np
import scipy.sparse as sp
import torch


def sparse_adjacency_matrix(data):
    R = sp.csr_matrix(data.user_item_net, dtype=np.float32)
    adjacency_matrix = sp.bmat([[None, R], [R.T, None]], format="csr", dtype=np.float32)
    if adjacency_matrix.shape != (data.num_nodes, data.num_nodes):
        raise ValueError("The adjacency matrix does not match the number of nodes")

    row_sum = np.array(adjacency_matrix.sum(axis=1))
    with np.errstate(divide="ignore"):
        d_inv = np.power(row_sum, -0.5).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    degree_matrix = sp.diags(d_inv)

    norm_adjacency = degree_matrix.dot(adjacency_matrix).dot(degree_matrix).tocsr()
    return norm_adjacency


def convert_sp_mat_to_sp_tensor(sp_mat):
    """
        coo.row: x in user-item graph
        coo.col: y in user-item graph
        coo.data: [value(x,y)]
    """
    coo = sp_mat.tocoo().astype(np.float32)
    row = torch.Tensor(coo.row).long()

    col = torch.Tensor(coo.col).long()
    index = torch.stack([row, col])
    value = torch.FloatTensor(coo.data)
    # from a sparse matrix to a sparse float tensor
    sp_tensor = torch.sparse.FloatTensor(index, value, torch.Size(coo.shape))
    return sp_tensor
