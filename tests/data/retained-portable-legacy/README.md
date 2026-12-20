# Legacy retained portable sources

These synthetic fixtures were written by the production implementation qualified
at `bf8cff6a`, before typed frozen-source documents were introduced. The fixture
builder adds the same 24 portable/storage property cases to foreign node/edge
sources, including exact float bits, temporal values and an effective-time source
selection. The journal includes a complete imported baseline plus retained-group
and nested evidence records. There is no user graph content.

`provenance.json` records file sizes/hashes, the old production source fingerprint,
fixture checkout/test-source hash and preserved old reader executable hash. The
test source included new conformance cases but production source bytes still
matched bf8cff6a when these files were written and read.

Do not regenerate these fixtures with the current writer: their old content IDs
are an independent compatibility oracle. The archive is read directly; tests copy
the journal to a temporary directory before opening a durable owner. This prevents
recovery or future tail handling from changing a checked-in fixture.
