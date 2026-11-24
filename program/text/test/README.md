# Text service ownership tests

The resident origin check starts with populated rows, applies sparse fork events
in reverse row order, and compares the entire table. Each event changes the read
origin, write origin, and fork position of its named row. An empty batch
preserves the table. The same VM program runs for Qwen and Inkling.
