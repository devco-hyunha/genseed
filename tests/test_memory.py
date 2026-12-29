import math
import random

import pytest

from genseed.model.memory import CandidateTable, RequestMemory


@pytest.mark.parametrize("decay", [0, 0.08])
def test_indexed_dictionary_matches_full_scan(decay):
    table = CandidateTable(decay)
    reference = {}
    rng = random.Random(7)
    observed = bytearray()
    for position in range(1200):
        observed.append(rng.choice(b"abcde"))
        for length in range(3, min(8, len(observed)) + 1):
            term = bytes(observed[-length:])
            count = min(32, 1 + reference.get(term, (0, 0))[0])
            reference[term] = count, position
            table.observe(term, position, 32, 0)
        cutoff = 0.015 * math.log1p(len(reference))
        matches = []
        removed = 0
        for term, (count, last) in tuple(reference.items()):
            strength = math.log1p(count) * math.exp(-decay * (position - last))
            if strength < cutoff:
                del reference[term]
                removed += 1
            elif observed.endswith(term[:-1]):
                matches.append((strength, term))
        assert table.prune(position, cutoff) == removed
        assert table.best(bytes(observed), position) == max(matches, default=None)


def test_shared_observation_preserves_independent_block_lifetimes():
    combined = RequestMemory(32, 0.08, 0.015)
    separate = {block: RequestMemory(32, 0.08, 0.015) for block in ("a", "b", "c")}
    peak = 0
    stream = b"abcdeabcdeabcabc" * 20
    for position in range(len(stream)):
        observed = stream[:position + 1]
        active = ["a", "b"] if position < 53 else ["a", "c"]
        if position >= 109:
            active.append("b")
        expected = []
        for block, memory in separate.items():
            expected.extend(memory.step([block] if block in active else [], observed))
        assert sorted(combined.step(active, observed)) == sorted(expected)
        peak = max(peak, sum(len(table) for memory in separate.values()
                             for table in memory.tables.values()))
    combined.close()
    for memory in separate.values():
        memory.close()
    assert combined.stats["peak_entries"] == peak
    for key in combined.stats.keys() - {"peak_entries"}:
        assert combined.stats[key] == sum(memory.stats[key] for memory in separate.values())
