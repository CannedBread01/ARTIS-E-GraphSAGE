import dgl
import matplotlib.pyplot as plt
import numpy as np
import itertools
import torch as th
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def compute_accuracy(pred, labels):
    return (pred.argmax(1) == labels).float().mean().item()


def plot_confusion_matrix(cm,
                          target_names,
                          title='Confusion matrix',
                          cmap=None,
                          normalize=True):

    accuracy = np.trace(cm) / float(np.sum(cm))
    misclass = 1 - accuracy

    if cmap is None:
        cmap = plt.get_cmap('Blues')
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(12, 12))
    plt.imshow(cm, interpolation='nearest', cmap=cmap,vmin=0, vmax=1)
    plt.title(title)
    plt.colorbar()

    if target_names is not None:
        tick_marks = np.arange(len(target_names))
        plt.xticks(tick_marks, target_names, rotation=45)
        plt.yticks(tick_marks, target_names)


    thresh = cm.max() / 1.5 if normalize else cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        if normalize:
            plt.text(j, i, "{:0.4f}".format(cm[i, j]),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
        else:
            plt.text(j, i, "{:,}".format(cm[i, j]),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label\naccuracy={:0.4f}; misclass={:0.4f}'.format(accuracy, misclass))
    plt.show()



def factorize_edges(df, src_col, dst_col):
    """
    replaces the source and destination columns with integer codes,
    and returns the codes and unique values for later use, as well as the modified data frame
    :param df: data frame to modify
    :param src_col: column name of the source column
    :param dst_col: column name of the destination column
    :return: tuple of (modified data frame, codes, unique values)
    """
    n_edges = len(df)
    codes, uniques = pd.factorize(pd.concat([df[src_col], df[dst_col]], ignore_index=True))

    df[src_col] = codes[:n_edges]
    df[dst_col] = codes[n_edges:]
    return df, codes, uniques


def build_graph_structure(df, feat_cols, num_nodes):
    """
    :param df: data frame representing the graph structure, with source and destination columns ('IPV4_SRC_ADDR','IPV4_DST_ADDR')
    :param feat_cols: list of feature columns to use as edge features
    :param num_nodes: number of nodes in the graph
    :return: tuple of (graph (not populated with features), source nodes, destination nodes, edge features, labels)
    """
    src = df['IPV4_SRC_ADDR'].to_numpy(dtype=np.int32)
    dst = df['IPV4_DST_ADDR'].to_numpy(dtype=np.int32)

    x = df[feat_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    g = dgl.graph((src, dst), num_nodes=num_nodes, idtype=th.int32)
    return g, src, dst, x, y

def create_graph(dataset, feature_columns, add_reverse_edges=True):
    X_train, _, uniques = factorize_edges(dataset, 'IPV4_SRC_ADDR', 'IPV4_DST_ADDR')
    graph, _, _, features, labels = build_graph_structure(X_train, feature_columns, len(uniques))
    graph.edata['h'] = th.from_numpy(features)
    graph.ndata['h'] = th.ones(graph.num_nodes(), graph.edata['h'].shape[1])
    graph.edata['label'] = th.from_numpy(labels)
    if add_reverse_edges: graph = dgl.add_reverse_edges(graph, copy_edata=True)

    graph.ndata['h'] = th.ones(graph.num_nodes(), graph.edata['h'].shape[1])
    graph.ndata['h'] = th.reshape(graph.ndata['h'], (graph.ndata['h'].shape[0], 1, graph.ndata['h'].shape[1]))
    graph.edata['h'] = th.reshape(graph.edata['h'], (graph.edata['h'].shape[0], 1, graph.edata['h'].shape[1]))

    return graph

def evaluate_predictions(y_pred, y_true):
    """
    Calculate and print classification metrics from prediction and ground-truth arrays.
    :param y_pred: labels predicted by the model
    :param y_true: ground truth labels
    :return:
    """
    y_pred = np.asarray(y_pred)
    y_true = np.asarray(y_true)

    if y_pred.shape != y_true.shape:
        raise ValueError(f"Shape mismatch: y_pred {y_pred.shape} vs y_true {y_true.shape}")

    accuracy = accuracy_score(y_true, y_pred)

    # Calculate False Acceptance Rate (FAR)
    cm = confusion_matrix(y_true, y_pred)
    far_per_class = []

    for i in range(len(cm)):
        false_acceptances = np.sum(cm[:, i]) - cm[i, i]
        true_negatives = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]

        far = false_acceptances / (false_acceptances + true_negatives) if (
                                                                                      false_acceptances + true_negatives) > 0 else 0
        far_per_class.append(far)

    far = np.mean(far_per_class)

    print('[Prediction Metrics]')
    print(f"Accuracy            : {accuracy:.4f}")
    print(f"Precision (micro)   : {precision_score(y_true, y_pred, average='micro', zero_division=0):.4f}")
    print(f"Recall (micro)      : {recall_score(y_true, y_pred, average='micro', zero_division=0):.4f}")
    print(f"F1 Score (micro)    : {f1_score(y_true, y_pred, average='micro', zero_division=0):.4f}")
    print(f"Precision (macro)   : {precision_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Recall (macro)      : {recall_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"F1 Score (macro)    : {f1_score(y_true, y_pred, average='macro', zero_division=0):.4f}")
    print(f"Precision (weighted): {precision_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Recall (weighted)   : {recall_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1 Score (weighted) : {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"FAR                 : {far:.4f}")
