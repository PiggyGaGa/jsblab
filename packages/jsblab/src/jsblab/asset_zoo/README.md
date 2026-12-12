# Aircraft assets

`jsblab.asset_zoo` owns the aircraft catalog, aircraft XML and its referenced
files, and the corresponding model configuration. A task selects an aircraft
configuration and supplies its XML entry point and asset root to the
`jsbsim_torch.models` importer. Task-specific initial conditions and MDP
settings belong to the task configuration.

The catalog preserves the JSBSim asset layout for the C172P example.

```text
asset_zoo/
├── aircraft/
│   └── c172p/
│       └── c172p.xml
└── engine/
    ├── eng_io320.xml
    └── prop_75in2f.xml
```

Record the upstream source paths, revision, and licensing with the aircraft
assets. Resolve packaged paths from the asset root so that the configuration
works in an installed package.

See [aircraft asset ownership](../../../../../requirements/23-generic-milestone.md#aircraft-asset-ownership)
and [C172P source files](../../../../../requirements/12-first-aircraft-and-tasks.md).
Traceability includes SCP-007/014/021, FDM-007–009, ARC-011, BKE-012, and
TST-112/230.
