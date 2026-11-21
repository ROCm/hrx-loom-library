# Inkling 2 Mini

Inkling's text decoder owns 24 sets of layer weights. The six-layer prelude
runs once, the twelve-layer core runs three times, and the six-layer coda
runs once. Each of the 48 visits owns its own attention and convolution
history. DSpark consumes four target features and shares the target's input
embedding and vocabulary projection. [Publisher configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/config.json)

The [device programs](program/) and [numerical checks](test/) can be built
independently while the text service is under development.
