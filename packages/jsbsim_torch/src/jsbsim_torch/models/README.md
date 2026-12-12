# Model construction

Parse and validate model descriptions at construction, keeping XML/JSON work outside the physics hot path. expressions.py handles the explicit function/property/table XML subset with source digests. assembly.py builds strict SI component specifications, named signal widths, effective parameters and independent configured runtimes. initialization.py consumes attributed, converted offline initial/trim records and requires complete named memory.

Unknown fields and unsupported semantics raise errors. This layer is not a complete fdm_config/property-tree loader or native trim solver. Custom pure component APIs remain available without dynamic executable loading from configuration.

Contracts: [3D tables](../../../../../requirements/16-three-dimensional-tables.md) and [assembly/initialization](../../../../../requirements/17-generic-runtime-and-models.md). Progress and verification belong in [the status ledger](../../../../../requirements/implementation-status.md).

Traceability: FDM-007–009, BKE-006/019/025/026, ARC-011; TST-223/326–328 and importer regression; CHG-022.
