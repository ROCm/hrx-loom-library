# Weight preparation

A weight policy runs once when the model binds a parameter. It receives the key requested by the command program and can look up a different tensor in the checkpoint. Returning zero binds the indexed bytes directly.

`weights::widen_bf16` reads a BF16 SafeTensors entry in the current source scope and binds an F32 result. Supply the physical shape in file order. For a trained 3-by-2 table, this call binds its 2-by-3 transpose.

```c++
return weights::widen_bf16<weights::Order::transpose, 3, 2>(physical_key);
```

`contiguous` preserves element order for any positive static shape. `transpose` and `reverse_transpose` take matrices. For physical rows `[a,b], [c,d], [e,f]`, the latter produces `[e,c,a], [f,d,b]`. The policy checks the dtype, each extent, and the payload length against the declared shape before staging the data. The tensor must fit in a signed 32-bit element count.

All shapes and orders share one GPU command. The loader stages a 16-byte layout descriptor followed by the original BF16 bytes. The command widens directly into the memory bound to the consumer. Inference reads that F32 binding for the lifetime of the prepared model.
