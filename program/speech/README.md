# Speech service programs

A speech model links [service.cxx](service.cxx) as a control input. It
implements the batch packing and forward templates for speech ABI 3.
The model owns stage registration, numerical state, and result interpretation.

## Pack and execute a batch

* `speech.batch.pack` reads a resident row, the packed work range, and
  the variable state range of each request. Return a payload for upload
  and a plan retained through the batch's final completion. Both can
  share storage. See [batch.h](batch.h).
* `speech.forward` receives the plan and a borrowed [execution
  context](execution.h). Call `execution.dispatch(stage)` for each stage
  and `execution.feedback(origin, length)` for the output bytes to read
  back. The service orders the commands and makes the bytes available
  to the model's completion callback.

The batch ordinal selects an offer. The resident row identifies that
request's persistent state and stays the same across batches.

## Select a speaker checkpoint

Single and ordered selections both use
`speech::Voices` and `speech::PreparedRequest`. The view contains the
registered voices in request order. `speech::voice(i, voices)` borrows
the published encoding at position `i`. Return that position as
`checkpoint_voice` to request its device checkpoint, or return `-1`
to condition directly on the encodings. See [request.h](request.h).

## Address variable request state

The cold entry receives the context limit and declares the maximum
variable bytes per request and the number of equal-sized planes.
`speech::PreparedRequest` specifies the initial bytes across all planes.
`speech_prepare_work_v3` returns the replacement host state and can
request a larger live prefix before the next batch.

Each `Member` gives the current `state_offset` and `state_length` in
the stream binding. Fixed rows leave both zero. For variable rows,
divide the extent by the plane count to obtain the byte stride.
Growth can move the range and change its stride. Read both fields
for each batch and access only the live prefix. Use the same geometry
for checkpoint transfers and numerical stages.
