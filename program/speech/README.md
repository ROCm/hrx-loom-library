# Speech service programs

A model links the `batch` provider as a control input and implements the `speech.batch.pack` template. Each selected member identifies a resident row and a byte range in the shared offers buffer. The model returns the payload to upload and a plan to keep until completion. The two results may share storage. See [batch.h](batch.h).
