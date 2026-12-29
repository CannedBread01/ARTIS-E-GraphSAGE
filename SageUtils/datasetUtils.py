import pandas as pd
import socket
import struct
import random
import numpy as np
from sklearn.preprocessing import LabelEncoder


def load_ton_iot_dataset(file_path, randomize_ip=False, seed = None, use_multiclass=False):
    """
    loads and preprocesses the bot-iot dataset
    :param use_multiclass: use multiclass labels if True, otherwise use binary labels
    :param file_path: path to the dataset file
    :param randomize_ip: if True, randomizes the source IP addresses in the dataset
    :param seed: seed for the random number generator (used for reproducibility when randomizing IPs)
    :return: preprocessed dataset, ground truth labels
    """
    columns_to_exclude = ['ts','http_uri','weird_name','weird_addl','weird_notice','dns_query',
                       'ssl_subject','ssl_issuer','http_user_agent']
    data = pd.read_csv(file_path, usecols=lambda col: col not in columns_to_exclude)
    df = data.drop(data[(data.type == 'mitm') & (data.type > 'ransomware')].index)
    mitm = data[data['type'] == 'mitm']
    ransomware = data[data['type'] == 'ransomware']
    df = df.sample(frac=0.1, random_state=seed)
    data = pd.concat([df, mitm, ransomware], axis=0, ignore_index=True)

    data.drop(columns=columns_to_exclude, inplace=True, errors='ignore')
    if use_multiclass:
        label_mapping = {
            'normal': 0,
            'scanning': 1,
            'ddos': 2,
            'dos': 3,
            'xss': 4,
            'password': 5,
            'ransomware': 6,
            'backdoor': 7,
            'injection': 8,
            'mitm': 8,
        }
        data.drop(columns=['label'], inplace=True)
        data.rename(columns={"type": "label"}, inplace=True)
        data['label'] = data['label'].map(label_mapping)
    else:
        data.drop(columns=['type'], inplace=True)
        data.rename(columns={"attack": "label"}, inplace=True)

    data['src_ip'] = data.src_ip.apply(str)
    data['src_port'] = data.src_port.apply(str)
    data['dst_ip'] = data.dst_ip.apply(str)
    data['dst_port'] = data.dst_port.apply(str)
    if randomize_ip:
        random.seed(seed)
        data['src_ip'] = data.src_ip.apply(
            lambda x: socket.inet_ntoa(struct.pack('>I', random.randint(0xac100001, 0xac1f0001))))

    data['IPV4_SRC_ADDR'] = data['src_ip'] + ':' + data['src_port']
    data['IPV4_DST_ADDR'] = data['dst_ip'] + ':' + data['dst_port']
    data.drop(columns=['src_ip', 'src_port', 'dst_ip', 'dst_port'], inplace=True)



    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.replace('-', np.nan, inplace=True)
    for col in data.columns:
        if pd.api.types.is_string_dtype(data[col]):
            data[col] = data[col].fillna(np.nan)
        else:
            data[col] = data[col].fillna(0)
    label_ground_truth = data["label"]
    display(data.head(10))
    return data, label_ground_truth

def load_bot_iot_dataset(file_path, randomize_ip=False, seed = None, use_multiclass=False):
    """
    loads and preprocesses the bot-iot dataset
    :param use_multiclass: use multiclass labels if True, otherwise use binary labels
    :param file_path: path to the dataset file
    :param randomize_ip: if True, randomizes the source IP addresses in the dataset
    :param seed: seed for the random number generator (used for reproducibility when randomizing IPs)
    :return: preprocessed dataset, ground truth labels
    """
    data = pd.read_csv(file_path, engine='pyarrow')

    data.drop(columns=['subcategory','pkSeqID','stime','flgs','state','proto','seq'], inplace=True, errors='ignore')
    if use_multiclass:
        label_mapping = {
            'Normal': 0,
            'DDoS': 1,
            'DoS': 2,
            'Reconnaissance': 3,
            'Theft': 4
        }
        data.drop(columns=['attack'], inplace=True)
        data.rename(columns={"category": "label"}, inplace=True)
        data['label'] = data['label'].map(label_mapping)
    else:
        data.drop(columns=['category'], inplace=True)
        data.rename(columns={"attack": "label"}, inplace=True)

    data['saddr'] = data.saddr.apply(str)
    data['sport'] = data.sport.apply(str)
    data['daddr'] = data.daddr.apply(str)
    data['dport'] = data.dport.apply(str)
    if randomize_ip:
        random.seed(seed)
        data['saddr'] = data.saddr.apply(
            lambda x: socket.inet_ntoa(struct.pack('>I', random.randint(0xac100001, 0xac1f0001))))

    data['IPV4_SRC_ADDR'] = data['saddr'] + ':' + data['sport']
    data['IPV4_DST_ADDR'] = data['daddr'] + ':' + data['dport']
    data.drop(columns=['sport', 'dport', 'saddr', 'daddr'], inplace=True)


    data = pd.get_dummies(data, columns=['flgs_number', 'state_number', 'proto_number'])
    data = data.reset_index()
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.fillna(0, inplace=True)
    label_ground_truth = data["label"]
    data.drop(columns=['index'], inplace=True)
    return data, label_ground_truth

def load_netflow_dataset(file_path, randomize_ip=False, seed = None, use_multiclass=False):
    """
        loads and preprocesses a netflow dataset
        :param use_multiclass: use multiclass labels if True, otherwise use binary labels
        :param file_path: path to the dataset file
        :param randomize_ip: if True, randomizes the source IP addresses in the dataset
        :param seed: seed for the random number generator (used for reproducibility when randomizing IPs)
        :return: preprocessed dataset, ground truth labels
        """
    data = pd.read_csv(file_path)

    if randomize_ip:
        random.seed(seed)
        data['IPV4_SRC_ADDR'] = data.IPV4_SRC_ADDR.apply(
            lambda x: socket.inet_ntoa(struct.pack('>I', random.randint(0xac100001, 0xac1f0001))))

    data['IPV4_SRC_ADDR'] = data.IPV4_SRC_ADDR.apply(str)
    data['L4_SRC_PORT'] = data.L4_SRC_PORT.apply(str)
    data['IPV4_DST_ADDR'] = data.IPV4_DST_ADDR.apply(str)
    data['L4_DST_PORT'] = data.L4_DST_PORT.apply(str)

    data['IPV4_SRC_ADDR'] = data['IPV4_SRC_ADDR'] + ':' + data['L4_SRC_PORT']
    data['IPV4_DST_ADDR'] = data['IPV4_DST_ADDR'] + ':' + data['L4_DST_PORT']
    data.drop(columns=['L4_SRC_PORT', 'L4_DST_PORT'], inplace=True)

    if use_multiclass:
        data.drop(columns=['Label'], inplace=True)
        data.rename(columns={"Attack": "label"}, inplace=True)
        le = LabelEncoder()
        le.fit_transform(data.label.values)
        data['label'] = le.transform(data['label'])
    else:
        data.drop(columns=['Attack'], inplace=True)
        data.rename(columns={"Label": "label"}, inplace=True)
    label_ground_truth = data.label
    data.drop(columns=['label'], inplace=True)

    return data, label_ground_truth


def isolate_dataset(data):
    """
    Isolates the flows in the dataset by replacing the source and destination IP addresses with unique integer IDs.
    :param data: dataframe containing the dataset with 'IPV4_SRC_ADDR' and 'IPV4_DST_ADDR' columns
    :return: dataframe with isolated flows
    """
    node_IDs = np.concatenate([data['IPV4_SRC_ADDR'], data['IPV4_DST_ADDR']])
    node_IDs = np.arange(len(node_IDs))
    data['IPV4_SRC_ADDR'] = node_IDs[:len(data)]
    data['IPV4_DST_ADDR'] = node_IDs[len(data):]
    return data


def shuffle_dataset(data, SEED, column_to_shuffle='IPV4_DST_ADDR'):
    """
    Shuffles the values in the specified column of the dataset.
    :param data: dataframe containing the dataset
    :param SEED: seed for the random number generator
    :param column_to_shuffle: the name of the column to shuffle (default is 'IPV4_DST_ADDR')
    :return: dataframe with the specified column shuffled
    """
    np.random.seed(SEED)
    data['IPV4_DST_ADDR'] = np.random.permutation(data[column_to_shuffle].values)
    return data