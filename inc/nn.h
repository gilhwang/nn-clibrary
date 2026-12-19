#ifndef NN_H
#define NN_H

#include <inttypes.h>

/* Constants */
#define MAX_NUM_LAYERS 2

/* Type definitions */
typedef int16_t Activation;
#define NN_ACTIVATION_RELU 0
// TODO: add more

typedef struct {
    uint16_t num_inputs;
    uint16_t num_outputs;
    uint16_t num_layers;
    uint16_t num_neurons_per_layer[MAX_NUM_LAYERS];
    Activation activation_per_layer[MAX_NUM_LAYERS];
    float* weights[MAX_NUM_LAYERS];
    float* biases[MAX_NUM_LAYERS];
} Model;

/* Function declarations */
void nn_get_model(Model* model_p, const char* filename);
void nn_run_inference(Model* model_p, float* input, float* output);

#endif