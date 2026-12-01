# Muse decoder checks

The [input case](input_test.loom) builds two Q8_0 vocabulary rows in memory and requests them in reverse order. A small negative value in the last channel makes the two normalization steps distinguishable. An extra output element on each destination checks the write boundary. The fixture runs through the same device-counted launch as a prompt.
