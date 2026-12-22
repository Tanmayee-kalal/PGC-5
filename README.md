# Experiment 5: Neural Network Layers in CUDA

**Course:** Parallel and GPU Computing

## 1. Project Overview

This experiment implements and benchmarks custom CUDA C++ kernels for feed-forward neural network inference.

The project develops three GPU kernels from scratch: Dense Matrix Multiplication with Bias, ReLU Activation and Sigmoid Activation. The implementation compares CPU and GPU execution to understand the benefits of GPU acceleration in neural network computations.

A two-layer neural network is implemented using CUDA and evaluated for execution time, speedup and numerical correctness.

## 2. Objectives

- Implement neural network layers using CUDA C++.
- Develop custom matrix multiplication with bias kernel.
- Implement ReLU and Sigmoid activation functions.
- Understand CUDA thread blocks and grid dimensions.
- Compare CPU and GPU execution times.
- Measure kernel-only and end-to-end execution latency.
- Verify GPU output against CPU reference results.
- Analyze GPU acceleration and memory transfer overhead.

## 3. Technologies Used

- **CUDA C++:** GPU kernel implementation.
- **C++:** CPU reference implementation.
- **NVIDIA GPU:** Parallel computation.
- **NVCC:** CUDA compiler.
- **Python:** Performance chart generation.
- **Visual Studio:** C++ compilation environment.

## 4. Implementation Details

### A. Matrix Multiplication with Bias

The `matrixMulBiasKernel` performs matrix multiplication and adds a bias vector to the resulting matrix.

### B. ReLU Activation

The `reluKernel` applies the ReLU activation function:

ReLU(x) = max(0, x)

### C. Sigmoid Activation

The `sigmoidKernel` applies the Sigmoid activation function:

Sigmoid(x) = 1 / (1 + e^(-x))

### D. Neural Network Architecture

A two-layer feed-forward neural network is implemented:

- Input layer: 128 features
- Hidden layer: 64 neurons
- Output layer: 10 neurons
- Batch size: 256

The hidden layer uses ReLU activation, while the output layer uses Sigmoid activation.

### E. Correctness Verification

The GPU implementation is compared with a CPU reference implementation to verify numerical accuracy. All three standalone kernel unit tests passed.

## 5. Performance Analysis

The experiment compares CPU execution, GPU kernel-only execution and GPU end-to-end execution.

| Metric | CPU | GPU |
|---|---:|---:|
| Execution Time | 1.154830 ms | 0.027536 ms |
| Kernel Speedup | 1.00× | 41.94× |
| End-to-End GPU Time | — | 0.114065 ms |
| End-to-End Speed
