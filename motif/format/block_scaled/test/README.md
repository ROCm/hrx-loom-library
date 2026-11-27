# Block-scale checks

The VM case checks the FP32 multiplier used when applying an E8M0 scale
after a dot product. It covers the smallest subnormal multiplier, the
normal exponent range, and the reserved NaN code. Inkling’s publisher
expert checks exercise the same scale reader with trained weight layouts.
