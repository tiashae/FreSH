from mmseg.registry import MODELS

KEY = 'imnet_backbone.'


def drop_reference(module, state_dict, prefix, local_metadata):
    for key in [k for k in state_dict if k.startswith(prefix + KEY)]:
        del state_dict[key]


def fill_reference(module, state_dict, prefix, *args):
    for key, value in module.imnet_backbone.state_dict(prefix=prefix + KEY).items():
        state_dict.setdefault(key, value)


def attach_reference(module, cfg):
    module.imnet_backbone = MODELS.build(cfg)
    for p in module.imnet_backbone.parameters():
        p.requires_grad_(False)
    module._register_state_dict_hook(drop_reference)
    module._register_load_state_dict_pre_hook(fill_reference, with_module=True)
