"""Generate fc_32_16_4.safetensors: a fully connected network with random weights.

Topology: input[1,32] -> Linear(32->16) -> ReLU -> Linear(16->4) -> output[1,4]
Weights use He-uniform init; biases are small uniform values in [-0.1, 0.1]
so the bias path is exercised. Seeded for reproducibility.

Weights are stored in PyTorch nn.Linear layout, [out_features, in_features],
so each layer computes y = x @ W.T + b. safetensors holds only tensors, so the
topology is recorded in the file's string metadata.
"""

import json

import numpy as np
from safetensors.numpy import save_file

N_IN, N_HIDDEN, N_OUT = 32, 16, 4
SEED = 42


def main():
    rng = np.random.default_rng(SEED)

    def he_uniform(fan_in, fan_out):
        limit = np.sqrt(6.0 / fan_in)
        return rng.uniform(-limit, limit, (fan_in, fan_out)).astype(np.float32)

    # Drawn as [in, out], then transposed to [out, in]
    W1 = he_uniform(N_IN, N_HIDDEN)
    B1 = rng.uniform(-0.1, 0.1, N_HIDDEN).astype(np.float32)
    W2 = he_uniform(N_HIDDEN, N_OUT)
    B2 = rng.uniform(-0.1, 0.1, N_OUT).astype(np.float32)

    tensors = {
        "fc1.weight": np.ascontiguousarray(W1.T),
        "fc1.bias": B1,
        "fc2.weight": np.ascontiguousarray(W2.T),
        "fc2.bias": B2,
    }

    metadata = {
        "format": "libnn-fc",
        "weight_layout": "out_in",
        "layers": json.dumps([
            {"name": "fc1", "type": "linear", "in": N_IN, "out": N_HIDDEN, "activation": "relu"},
            {"name": "fc2", "type": "linear", "in": N_HIDDEN, "out": N_OUT, "activation": "none"},
        ]),
    }

    save_file(tensors, "fc_32_16_4.safetensors", metadata=metadata)


if __name__ == "__main__":
    main()
