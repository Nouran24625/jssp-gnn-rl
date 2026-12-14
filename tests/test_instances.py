import numpy as np
import pytest

from jssp.instances import (
    Instance, TrainSampler, assert_disjoint, make_split, parse_orlib, parse_taillard,
)

ROOT = 320230066


def test_generator_is_seeded_and_valid():
    a, b = make_split("test", 6, 6, 5, ROOT), make_split("test", 6, 6, 5, ROOT)
    assert [i.hash() for i in a] == [i.hash() for i in b]
    for inst in a:
        assert inst.times.min() >= 1 and inst.times.max() <= 99
        assert all(sorted(row) == list(range(6)) for row in inst.machines.tolist())


def test_splits_are_disjoint():
    splits = {s: make_split(s, 10, 10, 100, ROOT) for s in ("val", "test", "gen")}
    assert_disjoint(splits)


def test_assert_disjoint_catches_overlap():
    val = make_split("val", 6, 6, 3, ROOT)
    with pytest.raises(AssertionError):
        assert_disjoint({"val": val, "test": [val[1]]})


def test_train_sampler_rejects_held_out():
    first = TrainSampler(6, 6, ROOT, 0, []).sample()
    sampler = TrainSampler(6, 6, ROOT, 0, [first])
    assert sampler.sample().hash() != first.hash()
    assert sampler.rejected == 1


def test_lower_bound():
    inst = Instance([[0, 1], [0, 1]], [[5, 1], [7, 1]])
    assert inst.lower_bound() == 12  # machine 0 carries 5 + 7


def test_invalid_instance_rejected():
    with pytest.raises(ValueError):
        Instance([[0, 0]], [[1, 1]])
    with pytest.raises(ValueError):
        Instance([[0, 1]], [[1, 0]])


def test_parse_orlib():
    inst = parse_orlib("# comment\n2 3\n 0 5  1 6  2 7\n 2 1  0 2  1 3\n")
    np.testing.assert_array_equal(inst.machines, [[0, 1, 2], [2, 0, 1]])
    np.testing.assert_array_equal(inst.times, [[5, 6, 7], [1, 2, 3]])


def test_parse_taillard():
    text = (
        "Nb of jobs, Nb of Machines, Time seed, Machine seed, Upper bound, Lower bound\n"
        "2 3 1 2 30 20\nTimes\n5 6 7\n1 2 3\nMachines\n1 2 3\n3 1 2\n"
    )
    inst = parse_taillard(text)
    np.testing.assert_array_equal(inst.machines, [[0, 1, 2], [2, 0, 1]])
    np.testing.assert_array_equal(inst.times, [[5, 6, 7], [1, 2, 3]])
