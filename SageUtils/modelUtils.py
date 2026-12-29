import numpy as np
import pandas as pd
from torch import nn
import torch as th
import torch.nn.functional as F
import dgl.function as fn

class SAGELayer(nn.Module):
    def __init__(self, ndim_in, edims, ndim_out, activation):
        super(SAGELayer, self).__init__()
        ### force to outut fix dimensions
        self.W_msg = nn.Linear(ndim_in + edims, ndim_out)
        ### apply weight
        self.W_apply = nn.Linear(ndim_in + ndim_out, ndim_out)
        self.activation = activation

    def message_func(self, edges):
        return {'m': self.W_msg(th.cat([edges.src['h'], edges.data['h']], 2))}

    def forward(self, g_dgl, nfeats, efeats):
        with g_dgl.local_scope():
            g = g_dgl
            g.ndata['h'] = nfeats
            g.edata['h'] = efeats
            # Eq4
            g.update_all(self.message_func, fn.mean('m', 'h_neigh'))
            # Eq5
            g.ndata['h'] = F.relu(self.W_apply(th.cat([g.ndata['h'], g.ndata['h_neigh']], 2)))
            return g.ndata['h']


class SAGE(nn.Module):
    def __init__(self, ndim_in, ndim_out, edim, activation, dropout):
        super(SAGE, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGELayer(ndim_in, edim, 128, activation))
        self.layers.append(SAGELayer(128, edim, ndim_out, activation))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, g, nfeats, efeats):
        for i, layer in enumerate(self.layers):
            if i != 0:
                nfeats = self.dropout(nfeats)
            nfeats = layer(g, nfeats, efeats)
        return nfeats.sum(1)

class MLPPredictor(nn.Module):
    def __init__(self, in_features, out_classes):
        super().__init__()
        self.W = nn.Linear(in_features * 2, out_classes)

    def apply_edges(self, edges):
        h_u = edges.src['h']
        h_v = edges.dst['h']
        score = self.W(th.cat([h_u, h_v], 1))
        return {'score': score}

    def forward(self, graph, h):
        with graph.local_scope():
            graph.ndata['h'] = h
            graph.apply_edges(self.apply_edges)
            return graph.edata['score']

class Model(nn.Module):
    def __init__(self, ndim_in, ndim_out, edim, activation, output_dim, dropout):
        super().__init__()
        self.gnn = SAGE(ndim_in, ndim_out, edim, activation, dropout)
        self.pred = MLPPredictor(ndim_out, output_dim)
    def forward(self, g, nfeats, efeats):
        h = self.gnn(g, nfeats, efeats)
        return self.pred(g, h)

class EdgeFeatureMLPPredictor(nn.Module):
    """
    Corresponds to the 'normal' model implementation in the paper.
    However, it returns the final classification logits and edge embeddings separately.
    """
    def __init__(self, in_features, out_classes):
        super().__init__()
        self.W = nn.Linear(in_features * 2, out_classes)

    def apply_edges(self, edges):
        h_u = edges.src['h']
        h_v = edges.dst['h']
        edge_h = th.cat([h_u, h_v], 1)
        score = self.W(edge_h)
        return {'score': score, 'edge_h': edge_h}

    def forward(self, graph, h):
        with graph.local_scope():
            graph.ndata['h'] = h
            graph.apply_edges(self.apply_edges)
            return graph.edata['score'], graph.edata['edge_h']

class EdgeFeatureModel(nn.Module):
    """
    Corresponds to the 'normal' model implementation in the paper. 
    However, it returns the final classification logits and edge embeddings separately.
    """
    def __init__(self, ndim_in, ndim_out, edim, activation, output_dim, dropout):
        super().__init__()
        self.gnn = SAGE(ndim_in, ndim_out, edim, activation, dropout)
        self.pred = EdgeFeatureMLPPredictor(ndim_out, output_dim)

    def forward(self, g, nfeats, efeats):
        features = self.gnn(g, nfeats, efeats)
        predictions, edge_features = self.pred(g, features)
        return predictions, edge_features


class CachedGNNExpert:
    """
    A wrapper class for a pre-trained GNN model that caches predictions for faster inference.
    It assumes that the input data frame has a 'row_id' column that corresponds to the indices of the predictions.
    """
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        # trustee passes a pandas DataFrame
        if not isinstance(X, pd.DataFrame): raise TypeError("Expected a pandas DataFrame.")

        # get the original training-flow IDs
        row_ids = X['row_id'].to_numpy(dtype=np.int32)
        return self.predictions[row_ids]

    # -- model for batched training

class SAGELayerBatched(nn.Module):
    """
    Variation of the original model implementation that is compatible with batched training.
    """
    def __init__(self, ndim_in, edims, ndim_out):
        super().__init__()
        self.W_msg = nn.Linear(ndim_in + edims, ndim_out)
        self.W_apply = nn.Linear(ndim_in + ndim_out, ndim_out)

    def message_func(self, edges):
        return {
            'm': self.W_msg(th.cat([edges.src['h'], edges.data['h']], dim=1))
        }

    def forward(self, block, nfeats, efeats):
        with block.local_scope():
            block.srcdata['h'] = nfeats
            block.edata['h'] = efeats

            block.update_all(self.message_func, fn.mean('m', 'h_neigh'))

            # Features of destination nodes.
            h_dst = nfeats[:block.num_dst_nodes()]
            # Aggregated neighbor information.
            h_neigh = block.dstdata['h_neigh']

            return F.relu(self.W_apply(th.cat([h_dst, h_neigh], dim=1)))

class SageBatched(nn.Module):
    """
        Variation of the original model implementation that is compatible with batched training.
        """
    def __init__(self, ndim_in, ndim_out, edim, dropout):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(SAGELayerBatched(ndim_in, edim, 128))
        self.layers.append(SAGELayerBatched(128, edim, ndim_out))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, blocks, nfeats, efeats):
        for i, layer in enumerate(self.layers):
            if i != 0:
                nfeats = self.dropout(nfeats)
            nfeats = layer(blocks[i], nfeats, efeats[i])

        return nfeats

class MLPPredictorBatched(nn.Module):
    """
        Variation of the original model implementation that is compatible with batched training.
        """
    def __init__(self, node_features, num_classes):
        super().__init__()
        self.W = nn.Linear(2 * node_features, num_classes)

    def forward(self, seeds, node_embeddings):
        src = seeds[:, 0].long()
        dst = seeds[:, 1].long()

        h_src = node_embeddings[src]
        h_dst = node_embeddings[dst]

        h = th.cat([h_src, h_dst], dim=1)
        return self.W(h)

class ModelBatched(nn.Module):
    """
        Variation of the original model implementation that is compatible with batched training.
        """
    def __init__(self, ndim_out, edge_dim, num_classes, dropout):
        super().__init__()
        self.gnn = SageBatched(ndim_in=1, ndim_out=ndim_out, edim=edge_dim, dropout=dropout)
        self.pred = MLPPredictorBatched(node_features=ndim_out, num_classes=num_classes)
        self.device = None

    def forward(self, blocks, edge_features, seeds):
        if self.device is None: self.device = next(self.parameters()).device
        # All original node features were ones.
        # Generate the required features for this batch.
        nfeats = th.ones((blocks[0].num_src_nodes(), 1), device=self.device)
        # Compute node embeddings using sampled blocks.
        h = self.gnn(blocks, nfeats, edge_features)
        # Predict the labels of the individual edges.
        return self.pred(seeds, h)