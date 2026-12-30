import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from trustee import ClassificationTrustee
from sklearn import tree
from SageUtils.modelUtils import CachedGNNExpert
from SageUtils.utils import evaluate_predictions


def run_TRUSTEE(edges, labels, feature_columns, max_tree_depth=4):

    edges = edges[feature_columns]
    edges['row_id'] = np.arange(len(edges), dtype=np.int32)

    feature_indices = np.array(edges.columns.get_indexer(feature_columns), dtype=np.int32)

    expert_model = CachedGNNExpert(labels)
    trustee = ClassificationTrustee(expert=expert_model)
    trustee.fit(X=edges[feature_columns + ['row_id']], y=labels, use_features=feature_indices, max_depth=max_tree_depth)
    dt, pruned_dt, agreement, fidelity = trustee.explain()
    return dt, pruned_dt, agreement, fidelity

def display_TRUSTEE_results(dt, agreement, fidelity, feature_columns):
    print("[TRUSTEE Results]")
    print("internal decision tree agreement: ", agreement)
    print("matched fidelity with expert model: ", fidelity)
    print("[FEATURE IMPORTANCE]")
    importances = pd.Series(dt.feature_importances_, index=feature_columns)
    ranked_features = importances.sort_values(ascending=False)
    for feature, importance in ranked_features.items():
        if importance > 0: print(f"- {feature}: {importance}")
def plot_decision_tree(dt, feature_names = None, class_names = True):
    plt.figure(figsize=(20, 10))

    tree.plot_tree(
        dt,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.show()

def evaluate_decision_tree(dt, data, labels):
    predictions = dt.predict(data)
    evaluate_predictions(predictions, labels)