from train import multiple_runs
from utils.prep_data import prep_data


def sweep_hidden_output_sizes(data, hidden_sizes, output_sizes, num_runs=50, lr=0.01, epochs=100):
    for hidden in hidden_sizes:
        for output in output_sizes:
            print(f"Hidden size: {hidden}, Output size: {output}")
            multiple_runs(data, hidden, output, num_runs, lr, epochs)
            print()


data = prep_data()
sweep_hidden_output_sizes(data, [32],[32])
