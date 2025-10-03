#include "../include/neural_network.h"

/* ========================================================================== */
/* Activation Function Implementation */
/* ========================================================================== */

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

double sigmoid_derivative(double sigmoid_x) {
    return sigmoid_x * (1.0 - sigmoid_x);
}

/* ========================================================================== */
/* Neural Network Initialization */
/* ========================================================================== */

void init_network(NeuralNetwork *nn,
                  double w1, double w2, double w3, double w4,
                  double w5, double w6, double w7, double w8) {
    /* Initialize weights */
    nn->w1 = w1;
    nn->w2 = w2;
    nn->w3 = w3;
    nn->w4 = w4;
    nn->w5 = w5;
    nn->w6 = w6;
    nn->w7 = w7;
    nn->w8 = w8;

    /* Initialize error */
    nn->error_total = 0.0;
}

/* ========================================================================== */
/* Forward Propagation */
/* ========================================================================== */

void forward_propagation(NeuralNetwork *nn,
                         double x1, double x2,
                         double target1, double target2) {
    /* Store input values */
    nn->inputs[0] = x1;
    nn->inputs[1] = x2;

    /* Store target values */
    nn->targets[0] = target1;
    nn->targets[1] = target2;

    /* ====================================================================== */
    /* Step 1: Input Layer -> Hidden Layer */
    /* ====================================================================== */

    /* Hidden neuron 1 (h1): z1 = w1*x1 + w2*x2 */
    nn->hidden_z[0] = nn->w1 * nn->inputs[0] + nn->w2 * nn->inputs[1];
    /* h1 = sigma(z1) */
    nn->hidden_out[0] = sigmoid(nn->hidden_z[0]);

    /* Hidden neuron 2 (h2): z2 = w3*x1 + w4*x2 */
    nn->hidden_z[1] = nn->w3 * nn->inputs[0] + nn->w4 * nn->inputs[1];
    /* h2 = sigma(z2) */
    nn->hidden_out[1] = sigmoid(nn->hidden_z[1]);

    /* ====================================================================== */
    /* Step 2: Hidden Layer -> Output Layer */
    /* ====================================================================== */

    /* Output neuron 1 (o1): z3 = w5*h1 + w6*h2 */
    nn->output_z[0] = nn->w5 * nn->hidden_out[0] + nn->w6 * nn->hidden_out[1];
    /* o1 = sigma(z3) */
    nn->output_out[0] = sigmoid(nn->output_z[0]);

    /* Output neuron 2 (o2): z4 = w7*h1 + w8*h2 */
    nn->output_z[1] = nn->w7 * nn->hidden_out[0] + nn->w8 * nn->hidden_out[1];
    /* o2 = sigma(z4) */
    nn->output_out[1] = sigmoid(nn->output_z[1]);

    /* ====================================================================== */
    /* Step 3: Calculate Error */
    /* ====================================================================== */
    nn->error_total = calculate_error(nn);
}

/* ========================================================================== */
/* Error Calculation (MSE) */
/* ========================================================================== */

double calculate_error(NeuralNetwork *nn) {
    double error = 0.0;
    int i;

    /* E_total = sum of (1/2) * (target - output)^2 */
    for (i = 0; i < OUTPUT_SIZE; i++) {
        double diff = nn->targets[i] - nn->output_out[i];
        error += 0.5 * diff * diff;
    }

    return error;
}

/* ========================================================================== */
/* Backpropagation */
/* ========================================================================== */

void backpropagation(NeuralNetwork *nn, double learning_rate) {
    /* ====================================================================== */
    /* Step 1: Update Output Layer Weights (w5, w6, w7, w8) */
    /* ====================================================================== */

    /* Calculate delta for output neuron 1 (o1) */
    /* delta_o1 = -(target_o1 - o1) * o1 * (1 - o1) */
    double delta_o1 = -(nn->targets[0] - nn->output_out[0]) *
                      sigmoid_derivative(nn->output_out[0]);

    /* Calculate delta for output neuron 2 (o2) */
    /* delta_o2 = -(target_o2 - o2) * o2 * (1 - o2) */
    double delta_o2 = -(nn->targets[1] - nn->output_out[1]) *
                      sigmoid_derivative(nn->output_out[1]);

    /* Update weight w5 */
    /* dE/dw5 = delta_o1 * h1 */
    double grad_w5 = delta_o1 * nn->hidden_out[0];
    nn->w5 -= learning_rate * grad_w5;

    /* Update weight w6 */
    /* dE/dw6 = delta_o1 * h2 */
    double grad_w6 = delta_o1 * nn->hidden_out[1];
    nn->w6 -= learning_rate * grad_w6;

    /* Update weight w7 */
    /* dE/dw7 = delta_o2 * h1 */
    double grad_w7 = delta_o2 * nn->hidden_out[0];
    nn->w7 -= learning_rate * grad_w7;

    /* Update weight w8 */
    /* dE/dw8 = delta_o2 * h2 */
    double grad_w8 = delta_o2 * nn->hidden_out[1];
    nn->w8 -= learning_rate * grad_w8;

    /* ====================================================================== */
    /* Step 2: Update Hidden Layer Weights (w1, w2, w3, w4) */
    /* ====================================================================== */

    /* Calculate delta for hidden neuron 1 (h1) */
    /* dE/dh1 = delta_o1 * w5 + delta_o2 * w7 */
    double delta_h1 = (delta_o1 * nn->w5 + delta_o2 * nn->w7) *
                      sigmoid_derivative(nn->hidden_out[0]);

    /* Calculate delta for hidden neuron 2 (h2) */
    /* dE/dh2 = delta_o1 * w6 + delta_o2 * w8 */
    double delta_h2 = (delta_o1 * nn->w6 + delta_o2 * nn->w8) *
                      sigmoid_derivative(nn->hidden_out[1]);

    /* Update weight w1 */
    /* dE/dw1 = delta_h1 * x1 */
    double grad_w1 = delta_h1 * nn->inputs[0];
    nn->w1 -= learning_rate * grad_w1;

    /* Update weight w2 */
    /* dE/dw2 = delta_h1 * x2 */
    double grad_w2 = delta_h1 * nn->inputs[1];
    nn->w2 -= learning_rate * grad_w2;

    /* Update weight w3 */
    /* dE/dw3 = delta_h2 * x1 */
    double grad_w3 = delta_h2 * nn->inputs[0];
    nn->w3 -= learning_rate * grad_w3;

    /* Update weight w4 */
    /* dE/dw4 = delta_h2 * x2 */
    double grad_w4 = delta_h2 * nn->inputs[1];
    nn->w4 -= learning_rate * grad_w4;
}

/* ========================================================================== */
/* Output Functions */
/* ========================================================================== */

void print_network(NeuralNetwork *nn) {
    printf("\n========================================\n");
    printf("Neural Network State\n");
    printf("========================================\n");

    printf("\n[Input Layer]\n");
    printf("x1 = %.6f, x2 = %.6f\n", nn->inputs[0], nn->inputs[1]);

    printf("\n[Hidden Layer Weights]\n");
    printf("w1 = %.6f, w2 = %.6f\n", nn->w1, nn->w2);
    printf("w3 = %.6f, w4 = %.6f\n", nn->w3, nn->w4);

    printf("\n[Hidden Layer Output]\n");
    printf("z1 = %.6f -> h1 = %.6f\n", nn->hidden_z[0], nn->hidden_out[0]);
    printf("z2 = %.6f -> h2 = %.6f\n", nn->hidden_z[1], nn->hidden_out[1]);

    printf("\n[Output Layer Weights]\n");
    printf("w5 = %.6f, w6 = %.6f\n", nn->w5, nn->w6);
    printf("w7 = %.6f, w8 = %.6f\n", nn->w7, nn->w8);

    printf("\n[Output Layer Output]\n");
    printf("z3 = %.6f -> o1 = %.6f (target: %.2f)\n",
           nn->output_z[0], nn->output_out[0], nn->targets[0]);
    printf("z4 = %.6f -> o2 = %.6f (target: %.2f)\n",
           nn->output_z[1], nn->output_out[1], nn->targets[1]);

    printf("\n[Error]\n");
    printf("E_total = %.6f\n", nn->error_total);

    printf("========================================\n\n");
}

void print_training_result(NeuralNetwork *nn, int iteration) {
    printf("Iteration %4d: Error = %.6f, o1 = %.6f, o2 = %.6f\n",
           iteration, nn->error_total,
           nn->output_out[0], nn->output_out[1]);
}
