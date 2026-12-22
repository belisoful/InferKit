"""A stand-in for gradio, which MIDI-3D's `scripts/inference_midi.py` imports and never calls. Attribute
access raises, so a run that reaches gradio fails at the call."""


def __getattr__(name):
    raise RuntimeError(f"gradio.{name} is a stand-in: the MIDI-3D oracle runs no interface")
