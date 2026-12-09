"""A keyed min-heap with bounded, non-destructive prefix reads."""
from heapq import heappop, heappush


class OrderedFrontier:
    def __init__(self):
        self.heap = []
        self.positions = {}

    def __len__(self):
        return len(self.heap)

    def _set(self, index, item):
        self.heap[index] = item
        self.positions[item[1]] = index

    def _rise(self, index, item):
        while index:
            parent = (index - 1) // 2
            if self.heap[parent] <= item:
                break
            self._set(index, self.heap[parent])
            index = parent
        self._set(index, item)

    def add(self, order, owner, value):
        if owner in self.positions:
            raise ValueError(f"Duplicate frontier owner: {owner}")
        item = (order, owner, value)
        self.heap.append(item)
        self._rise(len(self.heap) - 1, item)

    def discard(self, owner):
        index = self.positions.pop(owner, None)
        if index is None:
            return
        last = self.heap.pop()
        if index == len(self.heap):
            return
        if index and last < self.heap[(index - 1) // 2]:
            self._rise(index, last)
            return
        while 2 * index + 1 < len(self.heap):
            child = 2 * index + 1
            if child + 1 < len(self.heap) and self.heap[child + 1] < self.heap[child]:
                child += 1
            if self.heap[child] >= last:
                break
            self._set(index, self.heap[child])
            index = child
        self._set(index, last)

    def prefix(self, limit):
        if not self.heap:
            return
        roots = [(self.heap[0][:2], 0)]
        for _ in range(limit):
            if not roots:
                return
            _, index = heappop(roots)
            yield self.heap[index][2]
            for child in (2 * index + 1, 2 * index + 2):
                if child < len(self.heap):
                    heappush(roots, (self.heap[child][:2], child))
