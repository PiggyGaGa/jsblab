# Backend assets

This directory contains a JSBSim v1.3.3 XML snapshot for standalone backend use,
with the upstream `aircraft/`, `engine/`, and `systems/` layout.
The initial snapshot was also copied for tasks through
[jsblab.asset_zoo](../../../../jsblab/src/jsblab/asset_zoo/README.md).
Standalone callers can pass this directory as the asset root. The backend and
task asset directories are independent copies: editing this directory does not
modify the default assets selected by jsblab tasks.

The backend's `models` layer owns input decoding, validation, and model
assembly. Its public import interface accepts caller-supplied resources.

See [snapshot provenance and file inventory](../../../../../requirements/23-generic-milestone.md#bundled-jsbsim-xml-snapshot).
CHG-083 removes the project-added fixed SHA-256 manifest. Valid XML edits and
supported reference changes do not require regenerating a checksum file or
matching the original upstream bytes. File digests are still recorded by the
loader for provenance/model identity; they do not enforce snapshot immutability.
XML parsing, supported-model semantics and path resolution still apply.

Traceability includes SCP-007/014, BKE-008/012, FDM-008/009, ARC-011, and
TST-109/112/230/349/395/396. TST-349 describes the historical import snapshot;
changed-loader verification is Pending user execution.
