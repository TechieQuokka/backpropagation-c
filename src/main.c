#include "../include/neural_network.h"

int main(void) {
    NeuralNetwork nn;

    /* ====================================================================== */
    /* Using example data from documentation */
    /* ====================================================================== */

    /* Input values */
    double x1 = 0.05;
    double x2 = 0.10;

    /* Target output (ground truth) */
    double target_o1 = 0.01;
    double target_o2 = 0.99;

    /* Initial weights (same as documentation) */
    double w1 = 0.15, w2 = 0.20;
    double w3 = 0.25, w4 = 0.30;
    double w5 = 0.40, w6 = 0.45;
    double w7 = 0.50, w8 = 0.55;

    /* Learning rate */
    double learning_rate = 0.5;

    /* Training iterations */
    int max_iterations = 10000;
    int print_interval = 1000;  /* Print every 1000 iterations */

    /* ====================================================================== */
    /* Initialize Neural Network */
    /* ====================================================================== */

    printf("========================================\n");
    printf("Forward & Backpropagation in C\n");
    printf("========================================\n");
    printf("\n[Initial Settings]\n");
    printf("Input: x1 = %.2f, x2 = %.2f\n", x1, x2);
    printf("Target: target_o1 = %.2f, target_o2 = %.2f\n", target_o1, target_o2);
    printf("Learning rate: eta = %.1f\n", learning_rate);
    printf("Max iterations: %d\n\n", max_iterations);

    init_network(&nn, w1, w2, w3, w4, w5, w6, w7, w8);

    /* ====================================================================== */
    /* Initial Forward Propagation (Before Training) */
    /* ====================================================================== */

    printf("========================================\n");
    printf("Initial Forward Propagation (Before Training)\n");
    printf("========================================\n");

    forward_propagation(&nn, x1, x2, target_o1, target_o2);
    print_network(&nn);

    /* ====================================================================== */
    /* Start Training */
    /* ====================================================================== */

    printf("========================================\n");
    printf("Training Started\n");
    printf("========================================\n\n");

    int i;
    for (i = 1; i <= max_iterations; i++) {
        /* Forward propagation */
        forward_propagation(&nn, x1, x2, target_o1, target_o2);

        /* Print intermediate results */
        if (i == 1 || i % print_interval == 0 || i == max_iterations) {
            print_training_result(&nn, i);
        }

        /* Backpropagation and weight update */
        backpropagation(&nn, learning_rate);

        /* Early stopping if error is small enough */
        if (nn.error_total < 0.0001) {
            printf("\nTarget error reached! (Iteration %d)\n", i);
            break;
        }
    }

    /* ====================================================================== */
    /* Final Results */
    /* ====================================================================== */

    printf("\n========================================\n");
    printf("Training Completed - Final Results\n");
    printf("========================================\n");

    /* Final forward propagation */
    forward_propagation(&nn, x1, x2, target_o1, target_o2);
    print_network(&nn);

    /* ====================================================================== */
    /* Verification with Documentation (1 iteration) */
    /* ====================================================================== */

    printf("========================================\n");
    printf("Comparison with Documentation (1 iteration)\n");
    printf("========================================\n\n");

    /* Re-initialize network */
    init_network(&nn, 0.15, 0.20, 0.25, 0.30, 0.40, 0.45, 0.50, 0.55);

    /* Initial forward propagation */
    forward_propagation(&nn, x1, x2, target_o1, target_o2);
    printf("Before training error: E_total = %.6f (docs: 0.242512)\n", nn.error_total);
    printf("Before training output: o1 = %.6f (docs: 0.606439)\n", nn.output_out[0]);
    printf("                        o2 = %.6f (docs: 0.630439)\n\n", nn.output_out[1]);

    /* 1 iteration of backpropagation */
    backpropagation(&nn, learning_rate);

    /* Forward propagation with updated weights */
    forward_propagation(&nn, x1, x2, target_o1, target_o2);

    printf("After 1 iteration weights:\n");
    printf("  w5 = %.6f (docs: 0.363917)\n", nn.w5);
    printf("  w6 = %.6f (docs: 0.408666)\n", nn.w6);
    printf("  w7 = %.6f (docs: 0.511301)\n", nn.w7);
    printf("  w8 = %.6f (docs: 0.561370)\n\n", nn.w8);

    printf("  w1 = %.6f (docs: 0.149905)\n", nn.w1);
    printf("  w2 = %.6f (docs: 0.199810)\n", nn.w2);
    printf("  w3 = %.6f (docs: 0.249751)\n", nn.w3);
    printf("  w4 = %.6f (docs: 0.299502)\n\n", nn.w4);

    printf("After 1 iteration error: E_total = %.6f (docs: 0.232127)\n\n", nn.error_total);

    printf("========================================\n");
    printf("Program Terminated\n");
    printf("========================================\n");

    return 0;
}
