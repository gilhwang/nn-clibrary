#include <stdio.h>
#include <nn.h>
#include <models.h>

void nn_get_model(Model* model_p, const char* filename)
{
    printf("Reading the model from %s...\n", filename);

    // TODO: replace by reading from actual model file layer
    model_p->num_inputs = 32;
    model_p->num_outputs = 4;
    model_p->num_layers = 2;
    model_p->num_neurons_per_layer[0] = 16;
    model_p->num_neurons_per_layer[1] = 4;
    model_p->activation_per_layer[0] = NN_ACTIVATION_RELU;
    model_p->activation_per_layer[1] = NN_ACTIVATION_RELU;
    model_p->weights[0] = fc_32_16_4_params;
    model_p->weights[1] = fc_32_16_4_params + 528;
    model_p->biases[0] = fc_32_16_4_params + 512;
    model_p->biases[1] = fc_32_16_4_params + 592;

    // Print model information
    printf("MODEL INFO: num_inputs=%u, num_outputs=%u, "
           "num_layers=%u, num_neurons_per_layer = [%u, %u], "
           "activation_per_layer = [%u, %u]\n",
           model_p->num_inputs,
           model_p->num_outputs,
           model_p->num_layers,
           model_p->num_neurons_per_layer[0],
           model_p->num_neurons_per_layer[1],
           model_p->activation_per_layer[0],
           model_p->activation_per_layer[1]);
}

static inline float nn_relu(float x)
{
    if (x >= 0) {
        return x;
    }
    else {
        return 0;
    }
}

void nn_run_inference(Model* model_p, float* input, float* output)
{
    // Layer 1 pass
    float out_l1[16] = {0};
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 32; j++) {
            out_l1[i] += input[j] * model_p->weights[0][i * 32 + j];
        }
        out_l1[i] += model_p->biases[0][i];
        out_l1[i] = nn_relu(out_l1[i]);
    }

    // Layer 2 pass
    float out_l2[4] = {0};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 16; j++) {
            out_l2[i] += out_l1[j] * model_p->weights[1][i * 16 + j];
        }
        out_l2[i] += model_p->biases[1][i];
    }

    for (int i = 0; i < 4; i++) {
        output[i] = out_l2[i];
    }
}