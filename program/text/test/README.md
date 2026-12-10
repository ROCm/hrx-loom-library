# Text service checks

The allocation check compares all eleven service records in binding order. Its inputs include an absent buffer, different alignments, and both partial and full clears. One clear length exceeds four GiB.

The cache geometry check compares the bytes a model returns for a private cache and for two pooled regions. It writes the regions out of order and includes origins above four GiB.

The resident origin check starts with populated rows, applies sparse fork events
in reverse row order, and compares the entire table. Each event changes the read
origin, write origin, and fork position of its named row. An empty batch
preserves the table. The cache placement case sets the KV and page-map
origins on a live row and checks its recurrent state, fork position, and
zeroed neighbors. The same VM program runs for Qwen and Inkling.

The private-view checks exercise dense and empty attention ranges, 64-bit origins and lengths, a skipped resident, and guards around a subview. The VM benchmark creates the same four-range directory used at registration and growth.

The streaming output checks follow an answer across two cursor calls. They verify that a checkpoint's trained separator is hidden, the complete tool opener stays available to its parser, and finalizing an unfinished custom opener returns all remaining bytes. The checked benchmark measures the ordinary content span preceding a tool call.
