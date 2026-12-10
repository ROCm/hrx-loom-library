# Inkling numerical checks

The embedding scenario replays one device command at five live row counts.
Synthetic GGML blocks give a closed-form reference for every channel and
make an out-of-range write visible in the inactive rows.

The publisher activation scenario checks complete packed rows and the untouched buffer tail for both expert widths. It exercises both NVFP4 scale choices, MXFP8 midpoint ties, signed zero, and BF16 subnormal values. The routed case forces one workgroup to process several assignments. [Activation checks](publisher_activation_test.loom)

The target attention checks walk all 48 visits against the three passes
through the checkpoint's twelve-layer core. They also enumerate the live
packet sizes that fit each tested token and span capacity to find the largest
prompt or verification workspace. This covers the small-packet shard
expansion and the two-shard minimum for wide verification.

The attention projection scenario uses distinct input streams and five
overlapping windows onto a weight table. A single nonzero coefficient per
weight row gives an exact result for every output channel. Empty epochs
and the unused tail of a partially filled panel preserve the output sentinel.

The causal prompt scenario puts two requests in one 32-row tile and one
live row in the following tile. It checks every attention head against
the closed-form mean including the learned sink, for both the sliding
window and full history. The first inactive row must retain its sentinel.

The distant-history scenario uses repeated physical pages with distinct
values per head, channel, and position. Two query bands see different
numbers of pages. It checks every partial sum and denominator, including
the sink, and the untouched state of a request with no earlier history.
The same prompt and preparation scenarios run with the default BF16 history
and the compact binding. Page publication checks a fork spanning two physical
pages in each format, including the rejected token and the adjacent draft state.

```sh
python dev.py test --target=//model/thinkingmachines/Inkling-2-Mini/test/... -- --config=amdgpu
```

The target vocabulary test gathers nonconsecutive hidden rows into a short window. Equal maxima occur on successive visits by one lane, on different lanes, and in different vocabulary partitions. The last vocabulary entry wins a second row. It checks the scattered token IDs, every gathered BF16 element, and the buffers retained across an empty window.

The draft context scenario sends two sessions to different physical pages.
Four distinct features and sparse Q8 weights give independent expectations
for every published key, value, and recurrent feature. The single-matrix
projection is checked alongside the pair. The same command covers empty,
singleton, and partial eight-row panels, including untouched cache layers.

The draft block scenario compacts two nonadjacent resident sessions into
neighboring rows. A signal in the eighth tentative value must reach all eight
positions without changing either session's cache. The same oracle covers a
full prefix on one or two attention shards, a three-token window, and an
empty packet.

The VM epoch cases exercise the service's actual plan and feedback records.
They cover a full decoding panel, a prompt sharing the panel, external
proposals, limited output credit, and feedback updating only its resident.
An epoch of 23 residents exercises all 161 available guess positions. A
separate token-limited case checks the storage bounds between full panels.
The draft block tests also check that unequal guess depths pack consecutive
features while preserving the following output row.

The feedback scenario packs known prompts, external continuations, and trained
proposals together. The expected counts and token IDs cover early and late
mismatches, all proposals accepted, EOS, and output credit. Inactive records
and unfilled token slots retain their sentinels.

The sampling scenario sends a greedy request, a sampled prompt, and a
sampled verifier through one packet. It checks the absolute positions and
the two words of the Philox seed against independent draws. A partial target
score window and a shortened draft leave the remaining output slots untouched.

The proposal selection scenario supplies all 1,563 vocabulary shards with
known scores. It places ties both within a lane and across shards. One
decoding request, nine decoding requests, and nine sharing a longer prompt
exercise the different offer lengths, including a request with only two
available guesses. The oracle checks the chosen words, depths, and probability
accumulated at each stopping point.

The packet scenarios write thirteen target rows into the eight-position
recurrent ring and read back both a fork and a resumed request. They check
the full retained rows, parent state, and guard regions. Shortening two
offers on either side of a prompt also checks an overlapping token copy,
external guesses, and the rebuilt prediction offsets.

## Image-conditioned conversations

With a pixel-capable Inkling registration running, `python3 vision_check.py URL MODEL red.png blue.png green.png` checks ordered and repeated images, references to earlier turns, and new uploads after checkpoint restore. Supply a red landscape, a blue portrait, and a green image. The test sends the original image bytes over the chat endpoint. Add repeated `--read IMAGE "TEXT"` arguments to check a printed sign in several encodings, including EXIF-rotated JPEG and transparent PNG. It varies just the eighth picture at the registration limit and checks the diagnostic for a ninth. Its two recall requests fork the same checkpoint and verify the server's exact cached-token count.

Add `--photo-pair astronaut.png astronaut chelsea.png cat` to exercise two actual photographs at their original sizes. The expected words stay in the client. It sends the photos in each order, saves the conversation before the assistant has named either subject, then asks about the first and second photograph on separate forks. Each fork must reuse every saved prompt position and name the requested subject. Supply local images showing distinct animals or people with recognizable occupations.

The first sign also exercises the publisher's default effort, explicit high, a numeric value, and an equivalent nested setting. Default and high must yield the same greedy reply, including its reasoning. Conflicting request and template settings must yield a client error.

The epoch scenario places an image prompt immediately after a request that keeps two of four speculative rows. It compares every decoder input channel, including the inactive tail, through both ordinary and adapter embeddings. A host case exercises a feature offset in the upper half of a 32-bit packet.

The merger scenario dispatches the same image projection for one and 65 live rows. Each output is a known row mean. A bitwise check covers the live values and every inactive row after them.

The attention scenario spans a full tile and one more live key. A single nonzero query/key pair gives a closed-form row mean for every head and channel. It checks the partially filled tile, transposed values, and the untouched row after the output. The HTTP checks exercise the full trained encoder and text decoder, including a checkpoint saved before the assistant has named either picture.
