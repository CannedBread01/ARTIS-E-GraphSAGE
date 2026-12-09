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