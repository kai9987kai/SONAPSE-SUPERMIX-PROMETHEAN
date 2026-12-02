"""Heterogeneous neuron types (PROMPT §5C/§5D). All are batched NumPy layers with explicit
input/output contracts; none needs autograd, so they can be trained by the forward-only trainers."""
from .units import LIFLayer, DualSomaLayer, step_act, sign_act, NeuronContract
