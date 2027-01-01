# Preliminary Findings

## Findings:
- approach doesn't have great transferability between datasets (accuracy drop by 20pp)
- randomizing the source IP address changes the topology of the graph 
	- visual comparison of graphs 
	- comparison of distribution of node degrees 
- ran TRUSTEE one one Netflow dataset (binary case)
	- high agreement & fidelity with model (>0.98)
	- most relevant features according to TRUSTEE: `"PROTOCOL", "L7_PROTO", "TCP_FLAGS"`
	- ablation experiment: removing the above features drops accuracy from 0.98 to 0.52
## Likely true, but needs confirmation/solution:
- label leakage through encoder fitting for features: `"PROTOCOL", "L7_PROTO", "TCP_FLAGS"`
	- hinted at by TRUSTEE
- information leakage through scaling the whole dataset and then splitting it
	- it is done the wrong way (scale then split) in the standard BoT-IoT implementation 
	- they do it the right way (split then scale) in the other datasets 
- per edge classification not really possible as edge embedding is a combination of the two node embeddings
	- ie. flows between the same two nodes will have the same embeddings and therefor same classification
	- we have ~180k edge embeddings, but only ~40k are unique 
## To investigate:
- how does the decision tree from TRUSTEE perform on the dataset?
- does randomizing the source IP addresses even affect information leakage?
	- try without randomization and run TRUSTEE on it 
- does the custom & faster graph creation match the original implementation?
- how to address dataset class imbalance?

### Graph Impact Analysis (NF-BoT-IoT):
|                      | OG (Bin) | Random (Bin) | Isolated (Bin) | Shuffled (Bin) | OG (Multi) | Random (Multi) | Isoalted (Multi) | Shuffled (Multi) |
| -------------------- | -------- | ------------ | -------------- | -------------- | ---------- | -------------- | ---------------- | ---------------- |
| Accuracy             | 93.87    | 93.74        | 92.81          | 92.97          | 79.03      | 78.62          | 77.80            | 72.58            |
| Precision (micro)    | 93.87    | 93.74        | 92.81          | 92.97          | 79.03      | 78.62          | 77.80            | 72.58            |
| Recall (micro)       | 93.87    | 93.74        | 92.81          | 92.97          | 79.03      | 78.62          | 77.80            | 72.58            |
| F1 Score (micro)     | 93.87    | 93.74        | 92.81          | 92.97          | 79.03      | 78.62          | 77.80            | 72.58            |
| Precision (macro)    | 63.04    | 63.46        | 62.10          | 61.59          | 46.94      | 48.41          | 43.20            | 40.01            |
| Recall (macro)       | 92.79    | 96.63        | 95.93          | 91.72          | 69.30      | 76.49          | 63.63            | 71.93            |
| F1 Score (macro)     | 68.81    | 69.54        | 67.56          | 66.75          | 52.08      | 53.45          | 45.51            | 41.85            |
| Precision (weighted) | 98.09    | 98.30        | 98.23          | 98.00          | 85.90      | 86.83          | 86.17            | 85.30            |
| Recall (weighted)    | 93.87    | 93.74        | 92.81          | 92.97          | 79.03      | 78.62          | 77.80            | 72.58            |
| F1 Score (weighted)  | 95.48    | 95.44        | 94.86          | 94.91          | 81.13      | 81.03          | 79.93            | 76.24            |
| FAR                  | 7.21     | 3.37         | 4.07           | 8.28           | 4.75       | 4.62           | 4.93             | 6.05             |

### Graph Embedding Analysis (NF-BoT-IoT):


|                      | OG (Bin) | One-Hot (Bin) | OG (Multi) | One-Hot (Multi) |
| -------------------- | -------- | ------------- | ---------- | --------------- |
| Accuracy             | 93.87    | 93.74         | 77.80      | 72.58           |
| Precision (micro)    | 93.87    | 93.74         | 77.80      | 72.58           |
| Recall (micro)       | 93.87    | 93.74         | 77.80      | 72.58           |
| F1 Score (micro)     | 93.87    | 93.74         | 77.80      | 72.58           |
| Precision (macro)    | 63.04    | 63.46         | 43.20      | 40.01           |
| Recall (macro)       | 92.79    | 96.63         | 63.63      | 71.93           |
| F1 Score (macro)     | 68.81    | 69.54         | 45.51      | 41.85           |
| Precision (weighted) | 98.09    | 98.30         | 86.17      | 85.30           |
| Recall (weighted)    | 93.87    | 93.74         | 77.80      | 72.58           |
| F1 Score (weighted)  | 95.48    | 95.44         | 79.93      | 76.24           |
| FAR                  | 7.21     | 3.37          | 4.93       | 6.05            |
