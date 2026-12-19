/*
 * Tests for nn_get_model / nn_run_inference against the fc_32_16_4 model.
 *
 * Runs every set in inputs_1000x32 through the model and compares the result
 * with expected_outputs_1000x32 (reference computed in float64, then rounded to
 * float32). A float32 implementation differs slightly from the reference
 * because of accumulation order and rounding, so values are compared with
 * |actual - expected| <= ABS_TOL + REL_TOL * |expected|.
 */

#include <math.h>
#include <stdio.h>

#include <models.h>
#include <nn.h>

#define ABS_TOL 1e-5f
#define REL_TOL 1e-5f

/* Report at most this many individual mismatches, then only the summary. */
#define MAX_REPORTED_MISMATCHES 10

static int g_failed_checks = 0;

#define CHECK_EQ_UINT(actual, expected)                                         \
    do {                                                                        \
        unsigned long a_ = (unsigned long)(actual);                             \
        unsigned long e_ = (unsigned long)(expected);                           \
        if (a_ != e_) {                                                         \
            printf("  FAIL %s:%d: %s == %lu, expected %lu\n", __FILE__,         \
                   __LINE__, #actual, a_, e_);                                  \
            g_failed_checks++;                                                  \
        }                                                                       \
    } while (0)

static int test_model_shape(void)
{
    int before = g_failed_checks;
    Model model;
    nn_get_model(&model, "fc_32_16_4");

    CHECK_EQ_UINT(model.num_inputs, INPUTS_1000X32_NUM_FEATURES);
    CHECK_EQ_UINT(model.num_outputs, EXPECTED_OUTPUTS_1000X32_NUM_OUTPUTS);
    CHECK_EQ_UINT(model.num_layers, 2);
    CHECK_EQ_UINT(model.num_neurons_per_layer[0], 16);
    CHECK_EQ_UINT(model.num_neurons_per_layer[1], 4);

    return g_failed_checks == before;
}

static int test_inference_matches_expected_outputs(void)
{
    Model model;
    nn_get_model(&model, "fc_32_16_4");

    int mismatched_sets = 0;
    int reported = 0;
    float max_abs_err = 0.0f;
    int max_err_set = -1;
    int max_err_out = -1;

    for (int s = 0; s < EXPECTED_OUTPUTS_1000X32_NUM_SETS; s++) {
        float* input = &inputs_1000x32[s * INPUTS_1000X32_NUM_FEATURES];
        const float* expected =
            &expected_outputs_1000x32[s * EXPECTED_OUTPUTS_1000X32_NUM_OUTPUTS];
        float output[EXPECTED_OUTPUTS_1000X32_NUM_OUTPUTS] = {0};

        nn_run_inference(&model, input, output);

        int set_ok = 1;
        for (int k = 0; k < EXPECTED_OUTPUTS_1000X32_NUM_OUTPUTS; k++) {
            float err = fabsf(output[k] - expected[k]);
            /* !(err <= tol) also catches NaN. */
            if (!(err <= ABS_TOL + REL_TOL * fabsf(expected[k]))) {
                set_ok = 0;
            }
            if (!(err <= max_abs_err)) {
                max_abs_err = err;
                max_err_set = s;
                max_err_out = k;
            }
        }

        if (!set_ok) {
            mismatched_sets++;
            if (reported < MAX_REPORTED_MISMATCHES) {
                reported++;
                printf("  FAIL set %d: got {", s);
                for (int k = 0; k < EXPECTED_OUTPUTS_1000X32_NUM_OUTPUTS; k++) {
                    printf("%s%.7g", k ? ", " : "", output[k]);
                }
                printf("}, expected {");
                for (int k = 0; k < EXPECTED_OUTPUTS_1000X32_NUM_OUTPUTS; k++) {
                    printf("%s%.7g", k ? ", " : "", expected[k]);
                }
                printf("}\n");
            }
        }
    }

    printf("  %d/%d sets match; max abs error %g (set %d, output %d)\n",
           EXPECTED_OUTPUTS_1000X32_NUM_SETS - mismatched_sets,
           EXPECTED_OUTPUTS_1000X32_NUM_SETS, max_abs_err, max_err_set,
           max_err_out);

    return mismatched_sets == 0;
}

typedef struct {
    const char* name;
    int (*fn)(void);
} TestCase;

int main(void)
{
    const TestCase tests[] = {
        {"test_model_shape", test_model_shape},
        {"test_inference_matches_expected_outputs",
         test_inference_matches_expected_outputs},
    };
    const int num_tests = (int)(sizeof(tests) / sizeof(tests[0]));
    int num_failed = 0;

    for (int i = 0; i < num_tests; i++) {
        printf("[ RUN  ] %s\n", tests[i].name);
        int ok = tests[i].fn();
        printf("[ %s ] %s\n", ok ? " OK " : "FAIL", tests[i].name);
        if (!ok) num_failed++;
    }

    printf("\n%d/%d tests passed\n", num_tests - num_failed, num_tests);
    return num_failed == 0 ? 0 : 1;
}
