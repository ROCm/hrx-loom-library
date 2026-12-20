# Sparse decoder checks

[Projection](projection_test.loom) checks native BF16 and wide inputs, F32 publication, and the last partial matrix tile. Each model runs [feature capture](dflash_test.loom) with its own geometry and expected stream policy. Neither check loads a checkpoint.
