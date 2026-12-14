from src.scheduling.greedy_allocator import GreedyAllocator


def build_allocator(config):
    name = config['allocator']
    if name == 'greedy':
        return GreedyAllocator()
    raise ValueError(f'Unknown scheduling allocator: {name!r}')