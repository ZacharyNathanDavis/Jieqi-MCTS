"""Typed weak tactical labels from actor-observed ROOT_EXTRA records only.

Neither exchange model is a win probability or an exact legal minimax value.
Internal rows never inherit their ancestor root's extra labels.
"""
import copy
import math
import numpy as np

SCHEMA = 'abj_weak_tactics_v1'
CP_SCALE = 100.0
LOSS_WEIGHTS = dict(see=.005, dark_threat_loss=.005)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def square(sq, side):
    require(type(sq) is int and 0 <= sq < 90, 'Tactical square outside board')
    require(type(side) is int and side in (0, 1), 'Invalid tactical actor')
    return (9 - sq // 9) * 9 + sq % 9 if side == 0 else sq


def normalize_cp(cp):
    require(math.isfinite(float(cp)), 'Nonfinite tactical score')
    return math.asinh(float(cp) / CP_SCALE)


def tactical_targets(extras, features_hex, side, *, actual_root):
    """Missing export -> no labels; corrupt or mismatched export -> reject."""
    raw = bytes.fromhex(features_hex)
    require(len(raw) == 260, 'Invalid tactical observer input size')
    board = np.unpackbits(np.frombuffer(raw[:180], dtype='u1'), bitorder='little').reshape(16, 90)
    require((board.sum(0) <= 1).all(), 'Overlapping observer pieces')
    own = board[:7].any(0) | board[14].astype(bool)
    enemy = board[7:14].any(0) | board[15].astype(bool)
    result = dict(schema=SCHEMA, see=[], dark_threat=[],
                  scale='asinh(cp/100)', observer_scope='actual_actor_root_only',
                  source='ABJ2_ROOT_EXTRA', approximate=True)
    if not actual_root:
        require(not extras, 'Root tactical extras attached to hypothetical/internal row')
        return result
    seen_moves, seen_squares = set(), set()
    for event in extras:
        if event['kind'] != 50:
            continue
        values = event['values']
        require(len(values) == 6 and all(type(x) is int for x in values), 'Malformed tactical extra payload')
        kind = values[0]
        if kind == 2:
            _, move, cp, capture, dark, reserved = values
            require(0 <= move < 16384 and reserved == 0, 'Invalid native SEE move/flags')
            source, target = square(move & 127, side), square((move >> 7) & 127, side)
            action = source * 90 + target
            require(source != target and own[source] and not own[target], 'SEE move not in actor observation')
            require(capture in (0, 1) and bool(capture) == bool(enemy[target]), 'SEE capture flag mismatch')
            require(dark in (0, 1) and bool(dark) == bool(board[14, source]), 'SEE dark flag mismatch')
            require(action not in seen_moves, 'Duplicate SEE action')
            require(-4000 <= cp <= 4000, 'SEE exceeds native threshold-search range')
            seen_moves.add(action)
            # The binary threshold search is clipped at +/-4000. A king
            # capture is a terminal rule event, not a material-exchange label.
            valid = -4000 < cp < 4000 and not bool(board[12, target])
            result['see'].append(dict(action=action, cp=cp, target=normalize_cp(cp),
                                      mask=valid, capture=bool(capture), dark_move=bool(dark)))
        elif kind == 3:
            _, native_square, status, cp, reserved1, reserved2 = values
            sq = square(native_square, side)
            require(reserved1 == reserved2 == 0 and bool(board[14, sq]), 'Threat label is not an actor dark piece')
            require(sq not in seen_squares and status in (0, 1, 2), 'Duplicate/invalid dark threat status')
            require(0 <= cp <= 900 and (status != 0 or cp == 0), 'Invalid expected dark loss')
            seen_squares.add(sq)
            # status=2 depends on native configurable thresholds; it is NOT
            # a separate good/bad move or calibrated threat-probability label.
            result['dark_threat'].append(dict(square=sq, cp=cp, target=normalize_cp(cp),
                                              status=status, attacked=status > 0, mask=True))
    if seen_moves or seen_squares:
        require(seen_squares == set(np.flatnonzero(board[14]).tolist()), 'Incomplete dark threat extra coverage')
    return result


def validate_saved(row):
    actual = row['sample_kind'] == 'actual_root'
    expected = tactical_targets(row.get('root_extras', []), row['features_hex'],
                                row['side'], actual_root=actual)
    # Linux/Windows libm may differ at the last bit of asinh. Permit rounding
    # only in normalized target fields; cp, actions, masks and provenance stay
    # exact. Original rows and saved labels are never modified by validation.
    actual = copy.deepcopy(row.get('tactical_supervision'))
    require(type(actual) is dict, 'Missing tactical label dictionary')
    for kind in ['see', 'dark_threat']:
        require(type(actual.get(kind)) is list and len(actual[kind]) == len(expected[kind]),
                'Tactical list coverage differs')
        for label, reference in zip(actual[kind], expected[kind]):
            target = label.get('target')
            require(type(target) is float and math.isfinite(target)
                    and abs(target - reference['target']) <= 1e-12,
                    'Tactical target differs beyond libm rounding')
            label['target'] = reference['target']
    require(actual == expected, 'Tactical labels differ from bound root export')
    return expected


def counters(rows):
    result = dict(see_labels=0, see_nonzero=0, see_negative=0,
                  dark_threat_labels=0, dark_attacked_labels=0, dark_positive_loss_labels=0,
                  tactical_roots=0)
    for row in rows:
        labels = row['tactical_supervision']
        result['tactical_roots'] += bool(labels['see'] or labels['dark_threat'])
        for label in labels['see']:
            result['see_labels'] += label['mask']
            result['see_nonzero'] += bool(label['mask'] and label['cp'] != 0)
            result['see_negative'] += bool(label['mask'] and label['cp'] < 0)
        for label in labels['dark_threat']:
            result['dark_threat_labels'] += label['mask']
            result['dark_attacked_labels'] += bool(label['mask'] and label['attacked'])
            result['dark_positive_loss_labels'] += bool(label['mask'] and label['cp'] > 0)
    return result
