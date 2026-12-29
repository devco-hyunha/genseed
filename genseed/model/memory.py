"""Request-local next-byte advice from previously observed n-grams."""
from collections import defaultdict
from dataclasses import dataclass
import heapq
import math


@dataclass
class Entry:
    count: int
    last: int
    strength: float


class CandidateTable:
    def __init__(self, decay):
        self.decay = decay
        self.entries = {}
        self.by_prefix = defaultdict(set)
        self.expiry = []

    def __len__(self):
        return len(self.entries)

    def priority(self, entry):
        # At a fixed position, every entry has the same time-dependent factor.
        if self.decay:
            return math.log(entry.strength) + self.decay * entry.last
        return entry.strength

    def observe(self, term, position, saturation, bonus):
        previous = self.entries.get(term)
        count = min(saturation, 1 + bonus + (previous.count if previous else 0))
        entry = Entry(count, position, math.log1p(count))
        self.entries[term] = entry
        self.by_prefix[term[:-1]].add(term)
        heapq.heappush(self.expiry, (self.priority(entry), term, position))
        return previous is None

    def score(self, entry, position):
        return entry.strength * math.exp(-self.decay * (position - entry.last))

    def prune(self, position, cutoff):
        removed = 0
        while self.expiry:
            _, term, last = self.expiry[0]
            entry = self.entries.get(term)
            if entry is None or entry.last != last:
                heapq.heappop(self.expiry)
                continue
            if self.score(entry, position) >= cutoff:
                break
            heapq.heappop(self.expiry)
            del self.entries[term]
            prefix = term[:-1]
            terms = self.by_prefix[prefix]
            terms.remove(term)
            if not terms:
                del self.by_prefix[prefix]
            removed += 1
        if len(self.expiry) > 2 * len(self.entries) + 64:
            self.expiry = [(self.priority(entry), term, entry.last)
                           for term, entry in self.entries.items()]
            heapq.heapify(self.expiry)
        return removed

    def best(self, observed, position):
        return max(((self.score(self.entries[term], position), term)
                    for size in range(2, min(7, len(observed)) + 1)
                    for term in self.by_prefix.get(observed[-size:], ())),
                   default=None)


class RequestMemory:
    def __init__(self, saturation, decay, threshold):
        self.tables = {}
        self.previous = {}
        self.stats = dict(created=0, hits=0, advised=0, decayed=0, reclaimed=0,
                          reclaim_target=0, peak_entries=0)
        self.saturation = saturation
        self.decay = decay
        self.threshold = threshold

    def release(self, block):
        table = self.tables.pop(block)
        self.stats["reclaim_target"] += len(table)
        self.stats["reclaimed"] += len(table)
        self.previous.pop(block, None)

    def close(self):
        for block in tuple(self.tables):
            self.release(block)

    def step(self, active, observed):
        position = len(observed) - 1
        active = set(active)
        for block in self.tables.keys() - active:
            self.release(block)
        # Blocks activated together observe the same bytes and have the same history.
        new_blocks = active - self.tables.keys()
        if new_blocks:
            table = CandidateTable(self.decay)
            self.tables.update(dict.fromkeys(new_blocks, table))
        groups = defaultdict(list)
        for block in sorted(active):
            groups[self.tables[block]].append(block)
        result = []
        for table, blocks in groups.items():
            count = len(blocks)
            prefix, prediction = self.previous.get(blocks[0], (b"", None))
            if prediction == observed[-1]:
                self.stats["hits"] += count
            for size in range(3, min(8, len(observed)) + 1):
                term = observed[-size:]
                bonus = int(prediction == observed[-1] and term[:-1] == prefix)
                if table.observe(term, position, self.saturation, bonus):
                    self.stats["created"] += count
            cutoff = self.threshold * math.log1p(len(table))
            self.stats["decayed"] += count * table.prune(position, cutoff)
            best = table.best(observed, position)
            if best:
                strength, term = best
                self.previous.update(dict.fromkeys(blocks, (term[:-1], term[-1])))
                self.stats["advised"] += count
                result.extend((block, term[-1], strength) for block in blocks)
            else:
                for block in blocks:
                    self.previous.pop(block, None)
        self.stats["peak_entries"] = max(self.stats["peak_entries"],
                                         sum(map(len, self.tables.values())))
        return result
