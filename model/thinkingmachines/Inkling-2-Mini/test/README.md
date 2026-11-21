# Inkling numerical checks

The embedding scenario replays one device command at five live row counts.
Synthetic GGML blocks give a closed-form reference for every channel and
make an out-of-range write visible in the inactive rows.

```sh
python dev.py test --target=//model/thinkingmachines/Inkling-2-Mini/test/... -- --config=amdgpu
```
