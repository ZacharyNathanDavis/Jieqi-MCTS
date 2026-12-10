"""Pinned action geometry for CPU data validation; no model imports."""
import hashlib
import json
from pathlib import Path

SCHEMA = 'jieqi_geometry_superset2550_jieqilab_order_v1'
SHA256 = 'ffb73f6bedb7ed1a164aa74019c8207ef759d79346a9b43f005292dc9b815c99'


def action_map(path=None):
    path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / 'search/tools/jieqi_action_map2550.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError('NBT3 action map hash mismatch')
    mapping = json.loads(raw)
    if mapping['schema'] != SCHEMA:
        raise ValueError('NBT3 action map schema mismatch')
    actions = mapping['compact_to_source90_target90']
    if (len(actions) != 2550 or any(type(a) is not int or not 0 <= a < 8100 for a in actions)
            or len(set(actions)) != 2550):
        raise ValueError('NBT3 action map size/uniqueness/range mismatch')
    return actions
