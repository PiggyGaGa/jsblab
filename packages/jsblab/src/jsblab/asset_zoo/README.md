# Flight model assets

The aircraft catalog maps model IDs to aircraft XML entry paths. The shared
backend reader resolves supported engine and thruster references from the XML,
including aircraft-local engine directories. Aircraft registration does not
freeze file contents or an expected dependency path list.

These assets began as a JSBSim v1.3.3 snapshot. Keep the supplied author/license
notices when editing or adding models and record local changes in experiment
metadata. The project-added JSBSim-SHA256SUMS file and mandatory snapshot-byte
comparison were removed in CHG-083; valid edits need no checksum regeneration.
Malformed XML, missing references and unsupported semantics still report their
normal errors.

jsblab training tasks use this directory by default. The backend's standalone
`jsbsim_torch/assets` directory is an independent copy; editing one does not
update the other. `load_aircraft(model_id, asset_root=...)` can select another
root for XML loading. It uses current file contents on each call.

The XML reader still records current source digests, and the powered model ID
uses those digests. Existing checkpoint/export model-identity checks are
separate from the removed fixed-manifest check: a previous policy may be
rejected after model files change, including byte-only edits. This change does
not disable that train/play/resume contract or claim old-policy equivalence.

Traceability: SCP-006/007/008/011/014/022, FDM-008/009, BKE-008/012,
TST-395/396 and CHG-083. See
[the asset/loading contract](../../../../../requirements/23-generic-milestone.md#xml-source-loading)
and [user-run verification](../../../../../tests/integration/README.md#editable-aircraft-assets).
