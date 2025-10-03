#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <math.h>
#include <stdio.h>

/* Neural Network Architecture Constants */
#define INPUT_SIZE 2      /* Input layer neurons: x1, x2 */
#define HIDDEN_SIZE 2     /* Hidden layer neurons: h1, h2 */
#define OUTPUT_SIZE 2     /* Output layer neurons: o1, o2 */

/* Neural Network Structure */
typedef struct {
    /* Input values */
    double inputs[INPUT_SIZE];

    /* Hidden layer */
    double hidden_z[HIDDEN_SIZE];      /* Hidden layer weighted sum (z1, z2) */
    double hidden_out[HIDDEN_SIZE];    /* Hidden layer output (h1, h2) */

    /* Output layer */
    double output_z[OUTPUT_SIZE];      /* Output layer weighted sum (z3, z4) */
    double output_out[OUTPUT_SIZE];    /* Output layer output (o1, o2) */

    /* Weights */
    double w1, w2, w3, w4;  /* Input -> Hidden weights */
    double w5, w6, w7, w8;  /* Hidden -> Output weights */

    /* Target values (ground truth) */
    double targets[OUTPUT_SIZE];

    /* Error */
    double error_total;

} NeuralNetwork;

/* Function Prototypes */

/**
 * Sigmoid activation function
 * sigma(x) = 1 / (1 + e^(-x))
 */
double sigmoid(double x);

/**
 * Derivative of sigmoid function
 * sigma'(x) = sigma(x) * (1 - sigma(x))
 */
double sigmoid_derivative(double sigmoid_x);

/**
 * Initialize neural network
 * Set weights to specified values
 */
void init_network(NeuralNetwork *nn,
                  double w1, double w2, double w3, double w4,
                  double w5, double w6, double w7, double w8);

/**
 * Forward Propagation
 * Calculate from input -> hidden -> output
 */
void forward_propagation(NeuralNetwork *nn,
                         double x1, double x2,
                         double target1, double target2);

/**
 * Calculate error (MSE: Mean Squared Error)
 * E_total = (1/2) * sum((target - output)^2)
 */
double calculate_error(NeuralNetwork *nn);

/**
 * Backpropagation
 * Calculate gradients and update weights (output -> input direction)
 */
void backpropagation(NeuralNetwork *nn, double learning_rate);

/**
 * Print network state (for debugging)
 */
void print_network(NeuralNetwork *nn);

/**
 * Print training result
 */
void print_training_result(NeuralNetwork *nn, int iteration);

#endif /* NEURAL_NETWORK_H */
