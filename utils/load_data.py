from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
dataset = Planetoid(root='../data/Planetoid', name='Cora', transform=NormalizeFeatures())
