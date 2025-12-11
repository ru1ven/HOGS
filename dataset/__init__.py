from .dexycb import DexYCBDataset
from .ho3d import HO3DDataset

def load_dataset(cfg, split='train', test_split='SDF', batchify=False):
    dataset_dict = {
        'ho3d' : HO3DDataset,
        'dexycb': DexYCBDataset,
    }
    if batchify:
        return dataset_dict[cfg.name](cfg, split, test_split, batchify)
    else:
        return dataset_dict[cfg.name](cfg, split, test_split)
