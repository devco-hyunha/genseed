from dataclasses import replace

import pytest

from genseed.model.sequence import Rule, Sequence, assemble, default_sequence
from genseed.model.layout import assemble as assemble_layout


def test_sequence_layout_compatibility_import():
    assert assemble is assemble_layout


def test_layout_order_and_budget():
    sequence = Sequence((Rule("first", stop=1), Rule("second", stop=1),
                         Rule("repeat", start=1, every=1, shared=True)))
    layout = assemble(sequence, 16, 8)
    assert layout == assemble(sequence, 16, 8)
    assert layout.stages[0] == assemble(sequence.reversed(), 16, 8).stages[0][::-1]
    assert layout.stages[1][0].weight == layout.stages[3][0].weight
    assert len(assemble(default_sequence(32), 16, 40).stages) == 32
    with pytest.raises(ValueError):
        assemble(replace(sequence, edges=(("first", "first"),)), 16, 8)
    with pytest.raises(ValueError):
        assemble(sequence, 16, 4)
