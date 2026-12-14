from src.scheduling.greedy_allocator import GreedyAllocator


def build_allocator(config):
    name = config['allocator']
    if name == 'greedy':
        return GreedyAllocator()
    if name == 'hungarian':
        from src.scheduling.hungarian_allocator import HungarianAllocator

        return HungarianAllocator(config['batch_window_ticks'])
    if name == 'cbba':
        from src.scheduling.auction_cbba import CbbaAllocator

        return CbbaAllocator(**config['cbba'])
    raise ValueError(f'Unknown scheduling allocator: {name!r}')