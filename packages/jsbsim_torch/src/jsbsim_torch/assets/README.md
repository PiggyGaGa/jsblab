# Backend assets

This directory is reserved for generic backend examples and reference
fixtures, with their source metadata. Aircraft XML and model selection belong
to the application supplying the asset root. jsblab supplies its aircraft
catalog through [jsblab.asset_zoo](../../../../jsblab/src/jsblab/asset_zoo/README.md).

The backend's `models` layer owns input decoding, validation, and model
assembly. Its public import interface accepts caller-supplied resources.

Traceability includes SCP-007/014, BKE-008/012, FDM-008/009, ARC-011, and
TST-109/112/230.
