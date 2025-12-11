import torch.nn as nn

from models.deformer.rigid import get_rigid_deform
from models.deformer.non_rigid import get_non_rigid_deform

class Deformer(nn.Module):
    def __init__(self, cfg, metadata, metadata_obj,refine=False, type='hand'):
        super().__init__()
        self.cfg = cfg
        self.rigid = get_rigid_deform(cfg.rigid, metadata)

        if hasattr(self.cfg, 'non_rigid'):
            self.non_rigid = get_non_rigid_deform(cfg.non_rigid, metadata,metadata_obj,refine, type)
        else:
            print('non_rigid = None')
            self.non_rigid = None


def get_deformer(cfg, metadata,metadata_obj, refine=False):
    return Deformer(cfg, metadata,metadata_obj,refine)

def get_deformer_obj(cfg, metadata, metadata_obj, refine=False):
    #del cfg.non_rigid
    cfg.rigid.name = 'obj_deform'
    return Deformer(cfg, metadata,metadata_obj,refine,'obj')
