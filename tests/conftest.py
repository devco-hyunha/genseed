import pytest
import torch

from genseed.model.blt import BLT, Config
from genseed.model.sequence import default_sequence

torch.set_num_threads(1)


@pytest.fixture
def model():
    def build(**kwargs):
        torch.manual_seed(7)
        return BLT(default_sequence(), Config(width=16, **kwargs))
    return build
