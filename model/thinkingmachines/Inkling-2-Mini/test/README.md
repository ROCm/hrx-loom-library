# Inkling numerical checks

The embedding scenario replays one device command at five live row counts.
Synthetic GGML blocks give a closed-form reference for every channel and
make an out-of-range write visible in the inactive rows.

The attention projection scenario uses distinct input streams and five
overlapping windows onto a weight table. A single nonzero coefficient per
weight row gives an exact result for every output channel. Empty epochs
and the unused tail of a partially filled panel preserve the output sentinel.

```sh
python dev.py test --target=//model/thinkingmachines/Inkling-2-Mini/test/... -- --config=amdgpu
```

The draft context scenario sends two sessions to different physical pages.
Four distinct features and sparse Q8 weights give independent expectations
for every published key, value, and recurrent feature. The single-matrix
projection is checked alongside the pair. The same command covers empty,
singleton, and partial eight-row panels, including untouched cache layers.
