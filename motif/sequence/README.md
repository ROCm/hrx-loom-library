# Sequence carriers

These motifs interpret sequence work records and retained-state coordinates
shared by model compositions. They expose the producer's layout directly;
allocation, publication, request scheduling, and completion ownership stay
with the composition. They contain no launch, target, or configuration choice.

[`sequence_publish_verified_prefix`](verification.loom) reads an anchor followed
by proposed token IDs and the target's draw after each input. It writes into
the caller's output view. Given proposals `A B C` and draws `A B X`, it
publishes `A B X` and returns three. The caller can commit the state computed
from the anchor, `A`, and `B`, then use `X` as the next input. When all three
proposals match, the fourth target draw supplies a bonus token if there is
output credit. An EOS draw ends the prefix immediately. Dense token arrays and
interleaved records both expose the token ID in the first word of each row.

[`qwen3_8/`](qwen3_8/) carries the packed epochs, token/media records, and
retained row/page coordinates shared by the dense Qwen3.8 and Flash-Next
programs. Its layout is a concrete model-family contract, not a universal
serving protocol.
