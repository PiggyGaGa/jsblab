# Model construction

Parse and validate model descriptions at construction, keeping XML/JSON work outside the physics hot path. expressions.py handles the explicit function/property/table XML subset with source digests. assembly.py builds strict SI component specifications, named signal widths, effective parameters and independent configured runtimes. initialization.py consumes attributed, converted offline initial/trim records and requires complete named memory.

Unknown fields and unsupported semantics raise errors. This layer is not a complete fdm_config/property-tree loader or native trim solver. Custom pure component APIs remain available without dynamic executable loading from configuration.

The point_contact kind uses explicit local-plane geometry and fixed SI material parameters, with current-CG/RK-stage evaluation and existing reset/checkpoint semantics. See [ground contact](../../../../../requirements/19-generic-ground-contact.md). Traceability: BKE-029, FDM-008/012, TST-225/332, CHG-026.

Optional root fuel declares fixed reservoir geometry/material, explicit co-moving-removal semantics, initial contents and named demand signals. It treats root mass as dry carrier values and derives gross properties through the runtime provider. See [fuel assembly](../../../../../requirements/21-fuel-and-variable-mass.md). Traceability: BKE-030–032, FDM-008/010, TST-227/338, CHG-035.

Contracts: [3D tables](../../../../../requirements/16-three-dimensional-tables.md) and [assembly/initialization](../../../../../requirements/17-generic-runtime-and-models.md). Progress and verification belong in [the status ledger](../../../../../requirements/implementation-status.md).

Traceability: FDM-007–009, BKE-006/019/025/026, ARC-011; TST-223/326–328 and importer regression; CHG-022.
