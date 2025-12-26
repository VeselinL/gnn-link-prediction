import torch
from torch_geometric.transforms import RandomLinkSplit
from sklearn.metrics import roc_auc_score
from models.gcn_model import GCN
from models.graphsage_model import GraphSAGE


def train_epoch(model, optimizer, criterion, data):
    model.train()
    optimizer.zero_grad()
    z = model.encode(data.x, data.edge_index)
    out = model.decode(z, data.edge_label_index)
    loss = criterion(out, data.edge_label)
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def evaluate(model, data):
    model.eval()
    z = model.encode(data.x, data.edge_index)
    out = model.decode(z, data.edge_label_index)
    return roc_auc_score(data.edge_label.cpu().numpy(), out.sigmoid().cpu().numpy())


def multiple_runs(data, hidden_channels=128, out_channels=64, num_runs=50, lr=0.01, epochs=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using: {device}")
    splitter = RandomLinkSplit(
        num_val=0.1,
        num_test=0.1,
        is_undirected=True,
        add_negative_train_samples=True
    )

    all_test_acc = []

    for run in range(num_runs):
        train_data, val_data, test_data = splitter(data)

        train_data, val_data, test_data = train_data.to(device), val_data.to(device), test_data.to(device)

        model = GraphSAGE(data.num_features, hidden_channels, out_channels).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.BCEWithLogitsLoss()

        # training loop
        for epoch in range(epochs):
            loss = train_epoch(model, optimizer, criterion, train_data)
        train_acc = evaluate(model, train_data)
        val_acc = evaluate(model, val_data)
        test_acc = evaluate(model, test_data)

        all_test_acc.append(test_acc)

        print(f"Run {run+1}/{num_runs} - Train ROC-AUC: {train_acc:.4f}, Validation ROC-AUC: {val_acc:.4f}, Test ROC-AUC: {test_acc:.4f}")

    print(f"\nAverage test accuracy over {num_runs} runs: {sum(all_test_acc)/num_runs:.4f}")
