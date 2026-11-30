import torch

from rlsolver.methods.PIGNN.data import DRegDataset


def test_seeded_dataset_samples_a_reproducible_sequence_of_graphs():
    args = dict(d=3, num_graphs=4, num_nodes=20, seed=42)
    dataset = DRegDataset(**args)
    replay = DRegDataset(**args)

    assert any(
        not torch.equal(graph.edge_index, dataset[0].edge_index)
        for graph in dataset[1:]
    )
    for graph, expected in zip(dataset, replay):
        assert torch.equal(graph.edge_index, expected.edge_index)
