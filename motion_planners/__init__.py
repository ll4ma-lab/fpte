__all__ = ["CuroboMotionPlanner"]


def __getattr__(name: str):
    if name == "CuroboMotionPlanner":
        from .curobo_v2_motion_planner import CuroboMotionPlanner

        return CuroboMotionPlanner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
