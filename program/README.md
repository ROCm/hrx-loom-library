# Shared programs

Programs compose model-independent execution contracts: host service policy,
command schedules, and the adapters that connect them to kernel entry points.
They use `loom_library` providers and can depend on motifs, kernels, and other
programs. A model supplies its identity, parameter layout, preparation, and
selected stages; shared programs cannot depend back on a model package.

[`text/`](text/) contains text-service programs. These are executable service
adapters with explicit host imports and ownership contracts. Their source and
bytecode providers participate in the same model-card link index as numerical
providers, so installed tools can use them without a repository build.

[Audio playback](audio/) owns streaming sample clocks, resident waveform history, and pitch-preserving overlap processing for audio producers.

[Speech batch preparation](speech/batch.h) gives a model the selected requests and their work. Its packing function returns the device payload and the plan used to complete the batch.
