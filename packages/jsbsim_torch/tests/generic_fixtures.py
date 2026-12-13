"""Synthetic configuration data shared by generic verification scripts."""


def force_spec(*, wind=False):
    spec = {
        "format": "generic-flight-model/v1",
        "model_id": "synthetic-force-verification-v1",
        "units": "SI",
        "controls": {"force": 1},
        "seed": 77,
        "mass": {
            "mass": 1.0,
            "cg": [0.0, 0.0, 0.0],
            "inertia": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "inertia_convention": "locked",
        },
        "environment": {"origin_altitude": 100.0, "terrain_altitude": 0.0},
        "parameters": {"tau": {"shape": [1], "value": [0.2]}},
        "components": [
            {
                "kind": "actuator",
                "name": "force_state",
                "width": 1,
                "tau": "parameter/tau",
                "lower": [-2.0],
                "upper": [2.0],
                "rate": [100.0],
                "command": "control/force",
            },
            {
                "kind": "point_loads",
                "name": "load",
                "axes": [[1.0, 0.0, 0.0]],
                "points": [[0.0, 0.0, 0.0]],
                "thrust": "output/force_state",
            },
        ],
    }
    if wind:
        spec["components"].append(
            {
                "kind": "gaussian_wind",
                "name": "gust",
                "tau": [2.0] * 3,
                "sigma": [3.0] * 3,
                "stream": 9,
                "period_steps": 3,
            }
        )
    return spec
