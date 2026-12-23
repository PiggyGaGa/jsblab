"""Basic-control terminations; relocated without numerical changes (ENV-017)."""

from .observations import observation


def altitude_limit(env, threshold_ft=1000.0):
    return observation(env)[:, -2].abs() > threshold_ft


def flight_envelope(
    env, command_name, altitude_ft, airspeed_m_s, max_bank_rad, max_pitch_rad
):
    """Envelope over the shared altitude, attitude and TAS observation fields."""
    sample = env.command_manager.get_term(command_name).flight_sample()
    altitude, pitch, roll = sample[:, :3].unbind(-1)
    speed = sample[:, 11]
    return (
        (altitude < altitude_ft[0])
        | (altitude > altitude_ft[1])
        | (speed < airspeed_m_s[0])
        | (speed > airspeed_m_s[1])
        | (roll.abs() > max_bank_rad)
        | (pitch.abs() > max_pitch_rad)
    )
