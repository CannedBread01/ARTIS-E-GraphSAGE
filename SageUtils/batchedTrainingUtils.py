import gc

import numpy as np
import torch as th
import yaml
from pathlib import Path
import dgl.graphbolt as gb

BOT_IOT_FEATURE_DIM = 55


def create_dataset_disk_files(base_path, split_name, src_nodes, dst_nodes, features, labels, uniques):
    """
    create the necessary files for a dataset on disk, including graph structure, edge features, labels, and metadata
    :param base_path: The base path where the dataset files will be stored
    :param split_name: The name of the data split (e.g., 'train', 'test')
    :param src_nodes: The source nodes of the graph
    :param dst_nodes: The destination nodes of the graph
    :param features: The edge features
    :param labels: The labels for the edges
    :param uniques: The unique nodes in the graph
    :return:
    """
    base_dir = Path(base_path)
    base_dir.mkdir(parents=True, exist_ok=True)

    num_classes = np.unique(labels).shape[0]
    num_edges = features.shape[0]
    num_nodes = len(uniques)
    feature_dim = features.shape[1]

    # store all edge features
    all_features = np.lib.format.open_memmap(base_dir / "all_edge_features.npy",mode='w+',dtype=np.float32,shape=(num_edges * 2, feature_dim))
    all_features[0:num_edges] = features[0:num_edges]
    all_features[num_edges:2 * num_edges] = features[0:num_edges]
    all_features.flush()

    # store graph topology
    graph_src = np.concatenate([src_nodes, dst_nodes])
    graph_dst = np.concatenate([dst_nodes, src_nodes])
    graph_edges = np.stack([graph_src, graph_dst], axis=0)
    gb.numpy_save_aligned(base_dir / f"{split_name}_graph_edges.npy", graph_edges)

    # store seeds and indexes
    seeds = np.column_stack([graph_src, graph_dst])
    gb.numpy_save_aligned(base_dir / f"{split_name}_seeds.npy",seeds)
    gb.numpy_save_aligned(base_dir / f"{split_name}_indexes.npy",np.arange(num_edges * 2))

    # store graph edge features
    graph_feature_path = base_dir / f"{split_name}_graph_edge_features.npy"
    graph_features = np.lib.format.open_memmap(graph_feature_path, mode='w+', dtype=np.float32,
                                               shape=(2 * num_edges, feature_dim))
    graph_features[0:num_edges] = features[0:num_edges]
    graph_features[num_edges:2 * num_edges] = features[0:num_edges]
    graph_features.flush()

    del graph_features, all_features
    gc.collect()

    # store labels
    gb.numpy_save_aligned(base_dir / f"{split_name}_labels.npy", np.concatenate([labels, labels]))

    # store meta data
    metadata = {
        'graph': {
            'nodes': [{'num': int(num_nodes)}],
            'edges': [
                {
                    'format': 'numpy',
                    'path': f'{split_name}_graph_edges.npy'
                }
            ]
        },
        'feature_data': [
            {
                'domain': 'edge',
                'name': 'feat',
                'format': 'numpy',
                'in_memory': False,
                'path': f'{split_name}_graph_edge_features.npy'
            }
        ],
        'tasks': [
            {
                'name': 'edge_classification',
                'num_classes': int(num_classes),
                'train_set': [
                    {
                        'data': [
                            {
                                'name': 'seeds',
                                'format': 'numpy',
                                'path': f'{split_name}_seeds.npy'
                            },
                            {
                                'name': 'labels',
                                'format': 'numpy',
                                'path': f'{split_name}_labels.npy'
                            },
                            {
                                'name': 'indexes',
                                'format': 'numpy',
                                'path': f'{split_name}_indexes.npy'
                            }
                        ]
                    }
                ],

            }
        ]
    }

    with open(base_dir / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f, sort_keys=False)


def load_dataset_from_disk(dataset_path, cache_size=5, pin_cache_memory=True):
    """
    loads a dataset from disk and returns the feature store, graph, and task for use in batched training or evaluation
    :param dataset_path: path to the dataset directory containing the metadata.yaml file
    :param cache_size: the maximum size of the cache in GB for the feature store
    :param pin_cache_memory: should the cache memory be pinned for faster access (default: True)
    :return: the feature store, graph, and task
    """
    dataset = gb.OnDiskDataset(str(dataset_path), include_original_edge_id=True).load()

    feature_store = dataset.feature
    graph = dataset.graph
    task = dataset.tasks[0]

    edge_key = ("edge", None, "feat")
    original_feature = feature_store._features[edge_key]

    feature_store._features[edge_key] = gb.cpu_cached_feature(
    original_feature,
    max_cache_size_in_bytes=cache_size * 1024**3,
    policy="sieve",
    pin_memory=pin_cache_memory
    )
    return feature_store, graph, task

def create_dataloader(item_set, graph, feature_store, batch_size=4096, fanouts=[15,15], device = "cuda:0"):
    datapipe = gb.ItemSampler(item_set, batch_size=batch_size, shuffle=False)
    datapipe = datapipe.sample_neighbor(graph, fanouts)

    #datapipe = datapipe.transform(partial(gb.exclude_seed_edges, include_reverse_edges=True))
    datapipe = datapipe.fetch_feature(feature_store, edge_feature_keys=["feat"])
    datapipe = datapipe.copy_to(device)
    return gb.DataLoader(datapipe, num_workers=0, persistent_workers=True)

def run_epoch(dataloader, model, training=False, criterion=None, optimizer=None):
    if training: model.train()
    else: model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    total_labels = np.array([])
    total_predictions = np.array([])

    for i,batch in enumerate(dataloader):
        blocks = batch.blocks
        # Edge features for each GNN layer.
        edge_features = [layer_features['feat'] for layer_features in batch.edge_features]

        labels = batch.labels.long()
        seeds = batch.compacted_seeds.long()
        with th.set_grad_enabled(training):
            predictions = model(blocks, edge_features, seeds)

            if training:
                loss = criterion(predictions, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_labels = np.concatenate([total_labels, labels.cpu().numpy()])
        total_predictions = np.concatenate([total_predictions, predictions.argmax(dim=1).cpu().numpy()])

        batch_size = labels.shape[0]
        total_correct += (predictions.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size
        if training: total_loss += loss.item() * batch_size

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy, total_predictions, total_labels