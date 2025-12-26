from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.transforms import RandomLinkSplit


def prep_data():
    dataset = Planetoid(
        root='../data/Planetoid',
        name='Cora',
        transform=NormalizeFeatures()
    )
    data = dataset[0]
    return data


def random_split(data):
    splitter = RandomLinkSplit(
        is_undirected=True,
        add_negative_train_samples=True,
    )
    train_data, val_data, test_data = splitter(data)
    return train_data, val_data, test_data