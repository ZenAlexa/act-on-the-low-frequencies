"""Send the two lowest cosine rows of an action chunk; certify executing a received prefix."""

import hashlib

import numpy as np

import fpe
from pairgap import DecisionGraph, clopper_pearson_lower, clopper_pearson_upper

# FPE: the policy predicts 8 steps x 7 action dimensions; the message carries 2 lowest rows.
rng = np.random.default_rng(0)
chunk = np.cumsum(rng.normal(0.0, 0.05, size=(8, 7)), axis=0)
binding = hashlib.sha256(chunk.tobytes()).hexdigest()  # ties the message to this chunk

code = fpe.encode(chunk, binding=binding)  # cosine rows along time, rounded at scale 10
message = code.message(2)  # the bytes sent to the robot
received = fpe.decode(message, binding=binding)  # missing rows set to zero, 8 steps rebuilt

error = np.linalg.norm(received.chunk - code.quantized_full_chunk)
print(f"bits per message: k=2 {code.bits(2)}, k=4 {code.bits(4)}, full code {code.bits(8)}")
print(f"executed chunk {received.chunk.shape}, "
      f"error to the quantized full code {error:.4f}, "
      f"norm of the rows left out {code.residual(2):.4f}")

# PairGap: options 0 and 1 are candidate 1's received prefix and its full code in flight,
# options 2 and 3 those of candidate 2. Each sampled edge has 64 rollouts, and the online
# error 0.025 splits over one absolute and one paired edge.
n, online = 64, 0.025
absolute = clopper_pearson_upper(0, n, online / 2)  # prefix 1 failed on none of its seeds
paired = clopper_pearson_upper(0, n, online / 4) - clopper_pearson_lower(1, n, online / 4)
depth = clopper_pearson_upper(3, 448, 0.025)  # other states: prefix failed, full code won

graph = DecisionGraph(lower=[0, 0, 0, 0], upper=[absolute, 1, 1, 1])
graph.constrain(2, 0, paired)  # mu_0 - mu_2 <= paired, from 64 shared seeds of both prefixes
graph.constrain(1, 0, depth)  # mu_0 - mu_1 <= depth, full code 1 into prefix 1
graph.constrain(3, 2, depth)
certificate = graph.certificate([0])
names = ["z", "prefix 1", "full 1", "prefix 2", "full 2"]
path = " -> ".join(names[vertex] for vertex in certificate.paths[certificate.challenger])
regret = float(certificate.upper_regret)
print(f"worst-case regret of executing prefix 1: {regret:.4f}, witness path {path}")
