# Copyright 2025, The mjlab Developers
# SPDX-License-Identifier: Apache-2.0
"""Shared playback widgets extracted from mjlab's ViserPlayViewer.setup.

Source: ../mjlab/src/mjlab/viewer/viser/viewer.py. Only the MuJoCo-independent
Simulation folder is extracted; callbacks still enqueue BaseViewer actions.
SCP-023, VIS-001/004, TST-372/373.
"""


def create_playback_controls(server, viewer):
    import viser

    with server.gui.add_folder("Simulation"):
        pause_button = server.gui.add_button(
            "Play" if viewer.get_status().paused else "Pause",
            icon=viser.Icon.PLAYER_PLAY
            if viewer.get_status().paused
            else viser.Icon.PLAYER_PAUSE,
        )

        @pause_button.on_click
        def _(_event):
            viewer.request_toggle_pause()

        step_button = server.gui.add_button("Step", icon=viser.Icon.PLAYER_TRACK_NEXT)

        @step_button.on_click
        def _(_event):
            viewer.request_single_step()

        reset_button = server.gui.add_button("Reset Environment")

        @reset_button.on_click
        def _(_event):
            viewer.request_reset()

        speed_buttons = server.gui.add_button_group(
            "Speed", options=["Slower", "1x", "Faster"]
        )

        @speed_buttons.on_click
        def _(event):
            if event.target.value == "Slower":
                viewer.request_speed_down()
            elif event.target.value == "1x":
                viewer.request_reset_speed()
            else:
                viewer.request_speed_up()

    return pause_button, step_button
