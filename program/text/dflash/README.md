# DFlash2 proposal blocks

[Proposal packing](proposal.loom) assigns each generating span a block of one anchor and masked positions. A block can be wider than the reserved space in the target packet. Publication copies only the reserved prefix back to that span. The target independently samples and commits the accepted prefix.

[Attention](attention.loom) reads the accepted context through the session's page map. Keys and values from a proposal block stay private to that block. The model supplies the head geometry, rotary step, and whether positions see the entire block or only earlier and current positions.

[Grouped convolution](convolution.loom) and [candidate selection](chain.loom) share the prepared block width. The checkpoint binding supplies the vocabulary policy and a decoder for rows of the two transition codebooks. See [Qwen3.8-27B](../../../model/Qwen/Qwen3.8-27B/program/kernel/dflash_chain.loom) for a packed codebook.
