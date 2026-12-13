"""Lazy Viser exports; plotting does not load MuJoCo bindings (VIS-007)."""

from importlib import import_module

_CONVERSIONS = (
    "create_primitive_mesh",
    "create_site_mesh",
    "get_body_name",
    "get_geom_texture_id",
    "get_site_name",
    "group_geoms_by_visual_compat",
    "is_fixed_body",
    "merge_geoms",
    "merge_sites",
    "mujoco_mesh_to_trimesh",
    "rotation_matrix_from_vectors",
)
_EXPORTS = {
    **{name: ("mjviser.conversions", name) for name in _CONVERSIONS},
    "RewardBarPanel": ("jsblab.viewer.viser.reward_bar_panel", "RewardBarPanel"),
    "MjlabViserScene": ("jsblab.viewer.viser.scene", "MjlabViserScene"),
    "ViserMujocoScene": ("jsblab.viewer.viser.scene", "MjlabViserScene"),
    "ViserTermPlotter": ("jsblab.viewer.viser.term_plotter", "ViserTermPlotter"),
    "ViserPlayViewer": ("jsblab.viewer.viser.viewer", "ViserPlayViewer"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, member = _EXPORTS[name]
    value = getattr(import_module(module), member)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
