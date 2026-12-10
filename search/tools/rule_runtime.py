"""Check the rule profile the engine actually loaded and iterate until its verdict."""
from itertools import count


def verify_rule_profile(profile, config):
    family = profile.get("family")
    clocks = {"tiantian_jieqi": ("120", "400", "1"),
              "mistboard_jieqi": ("80", "0", "0")}
    effective = (config.get("natural_plies"), config.get("move_limit_plies"),
                 profile.get("move_limit_enabled"))
    if (family not in clocks or effective != clocks[family] or profile.get("native_abj") != "0"
            or profile.get("repetition_enabled") != "1" or profile.get("natural_enabled") != "1"):
        raise ValueError(f"unsupported or inconsistent game rules: {profile}, {effective}")
    return family


def game_plies(limit):
    """Zero lets the referee decide when play is over. A positive guard aborts unfinished games."""
    if limit < 0:
        raise ValueError("move limit must be nonnegative")
    return range(limit) if limit else count()
