# Backend assets

This directory contains a JSBSim v1.3.3 XML snapshot for standalone backend use,
with the upstream `aircraft/`, `engine/`, and `systems/` layout.
The same snapshot is available to tasks through
[jsblab.asset_zoo](../../../../jsblab/src/jsblab/asset_zoo/README.md).
Standalone callers can pass this directory as the asset root.

The backend's `models` layer owns input decoding, validation, and model
assembly. Its public import interface accepts caller-supplied resources.

See [snapshot provenance and file inventory](../../../../../requirements/23-generic-milestone.md#bundled-jsbsim-xml-snapshot).
The SHA-256 manifest covers the copied assets and attribution files.

Traceability includes SCP-007/014, BKE-008/012, FDM-008/009, ARC-011, and
TST-109/112/230/349.
