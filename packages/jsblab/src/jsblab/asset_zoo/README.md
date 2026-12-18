# Flight model assets

The aircraft catalog maps model IDs to resource descriptor XML entry paths.
Each descriptor references a JSBSim airframe and may declare a static visual
mesh. The shared backend reader resolves supported engine and thruster references from the airframe XML,
including aircraft-local engine directories. Aircraft registration does not
freeze file contents or an expected dependency path list.

These assets began as a JSBSim v1.3.3 snapshot. Keep the supplied author/license
notices when editing or adding models and record local changes in experiment
metadata. The project-added JSBSim-SHA256SUMS file and mandatory snapshot-byte
comparison were removed in CHG-083; valid edits need no checksum regeneration.
Malformed XML, missing references and unsupported semantics still report their
normal errors.

The C172P descriptor is `aircraft/c172p/model.xml`. Resource paths are
relative to its directory. The visual includes an origin in metres relative
to the fixed airframe FRD datum, an Euler rotation in radians from mesh-local
axes to FRD, and a positive uniform scale. The optional visual excludes
named source nodes when a static configuration requires that. Viser loads
the model once, uses Assimp's Python binding to import AC3D with its texture
files and hierarchy, and converts the static scene with trimesh to GLB bytes.
Existing GLB files can also be referenced directly.

The C172P mesh and PNG textures in `aircraft/c172p/Models/` come from
[c172p-team/c172p](https://github.com/c172p-team/c172p/tree/66ae50bd092ab2487caea3f53fbee7640920cdb9/Models)
and carry the upstream [GNU GPL v2 license](C172P-LICENSE). The upstream
[credits](https://github.com/c172p-team/c172p/blob/66ae50bd092ab2487caea3f53fbee7640920cdb9/Thanks)
attribute the propeller blade to a model by Syd Adams and Heiko Schulz
(HHS81) from the [c182s project](https://github.com/HHS81/c182s/).

`load_aircraft_asset(model_id, asset_root=...)` or
`load_aircraft_description(path, asset_root=...)` returns the resolved
physics and visual resources for another renderer to consume.

For example, to add a visual for the existing SGS glider, place a mesh (such
as `glider.obj`) beside `SGS.xml` in `aircraft/SGS/` and create `model.xml`:

```xml
<aircraft version="1">
  <jsbsim file="SGS.xml"/>
  <visual>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <geometry>
      <mesh file="glider.obj" scale="1"/>
    </geometry>
  </visual>
</aircraft>
```

Set the origin, rotation and scale for the actual mesh coordinate system.
Omit the visual element for aircraft without a source mesh. Register the
descriptor under `aircraft_catalog.json` as `"SGS": {"xml":
"aircraft/SGS/model.xml"}`. The common `AircraftEntityCfg(aircraft="SGS")`
resolves the visual for a supplied native runtime. Compatible physics
profiles inherit the same resource selection, for example
`PistonAircraftCfg(aircraft="c172p")`. The task config references the
registered aircraft ID, and the existing `play <task-id> --viewer viser`
command uses the visual declared in its descriptor.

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
TST-395/396/398/399 and CHG-083/085/086. See
[the asset/loading contract](../../../../../requirements/23-generic-milestone.md#xml-source-loading)
and [user-run verification](../../../../../tests/integration/README.md#editable-aircraft-assets).
