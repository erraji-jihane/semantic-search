"""config loading: configs/base.yaml, optionally overridden by one variant file.

a variant file holds only what differs from the base, e.g. configs/variants/encoder_gru.yaml
is the single line `encoder: {name: gru}`. nested blocks are merged key by key, so the
rest of the block (dim, freeze_embeddings, ...) stays as in the base.
"""

import yaml

from paths import CONFIG


def merge(base, override):
    """dicts merged recursively; override wins."""
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(variant=None):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    if variant:
        with open(variant) as f:
            cfg = merge(cfg, yaml.safe_load(f) or {})
    return cfg


if __name__ == "__main__":
    base = {"encoder": {"name": "bow", "dim": 256}, "seed": 0}
    got = merge(base, {"encoder": {"name": "gru"}})
    assert got == {"encoder": {"name": "gru", "dim": 256}, "seed": 0}, got
    assert base["encoder"]["name"] == "bow"  # the base is not modified
    print("merge check: OK")
