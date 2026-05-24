from typing import List, Tuple


def naive_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    valids: List[int] = [1] * len(actions)
    return actions, valids
