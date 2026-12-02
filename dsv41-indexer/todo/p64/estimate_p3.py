"""Count P3 work per persistent block without assuming hardware time."""
from collections import Counter
from math import ceil

BLOCKS = 28
ROWS_PER_BATCH = 2048
PAIRS = 4 * ROWS_PER_BATCH // 8


def summarize(reverse_odd):
    tiles = Counter()
    visible = Counter()
    mapped = []
    for task in range(PAIRS):
        wave, block = divmod(task, BLOCKS)
        first = wave * BLOCKS
        width = min(BLOCKS, PAIRS - first)
        pair = first + width - 1 - block if reverse_odd and wave % 2 else task
        mapped.append(pair)
        lengths = [(pair * 8 + lane) % ROWS_PER_BATCH + 1 for lane in range(8)]
        tiles[block] += sum(ceil(max(lengths[g:g+4]) / 512) for g in (0, 4))
        visible[block] += sum(lengths)
    assert sorted(mapped) == list(range(PAIRS))
    print("odd waves reversed" if reverse_odd else "original",
          "score tiles", min(tiles.values()), max(tiles.values()),
          "visible elements", min(visible.values()), max(visible.values()))


if __name__ == "__main__":
    summarize(False)
    summarize(True)
