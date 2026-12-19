#include <stdio.h>
#include <nn.h>
#include <models.h>

/* Constants */
#define MAIN_EXIT_CODE_SUCCESS 0
#define MAIN_EXIT_CODE_FAIL -1

#define NUM_TRIALS 1000

int main()
{
    // Receive modelfile
    Model model;
    const char* filename = "TEMP_HARDCODED";
    nn_get_model(&model, filename);

    float* totalInputs = inputs_1000x32;
    float totalOutputs[NUM_TRIALS * 4] = {0};

    for (int i = 0; i < NUM_TRIALS; i++) {
        float* input = &totalInputs[i * 32];
        float output[4] = {0, 0, 0, 0};
        nn_run_inference(&model, input, output);
        for (int j = 0; j < 4; j++) {
            totalOutputs[i * 4 + j] = output[j];
        }
    }

    for (int i = 0; i < NUM_TRIALS; i++) {
        printf("TEST [%d]: input={", i);
        for (int j = 0; j < 32; j++) {
            if (j != 32) printf("%f, ", totalInputs[i * 32 + j]);
            else printf("%f", totalInputs[i * 32 + j]);
        }
        printf("}, outputs={");
        for (int j = 0; j < 4; j++) {
            if (j != 32) printf("%f, ", totalOutputs[i * 4 + j]);
            else printf("%f", totalOutputs[i * 4 + j]);
        }
        printf("}\n");
    }


    return 0;
}