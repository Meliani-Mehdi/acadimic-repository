#include <iostream>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define N 1024  // Vector size
#define M 512   // Matrix size (M x M)

__global__ void vectorAdd(const float* A, const float* B, float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

__global__ void matrixAdd(const float* A, const float* B, float* C, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < width && col < width) {
        int idx = row * width + col;
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void matrixMul(const float* A, const float* B, float* C, int width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < width && col < width) {
        float sum = 0.0f;
        for (int k = 0; k < width; k++) {
            sum += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = sum;
    }
}

__global__ void reductionSum(const float* input, float* output, int n) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? input[i] : 0.0f;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}

void runKernelTests() {
    // Vector Addition
    int sizeVec = N * sizeof(float);
    float* h_A = new float[N];
    float* h_B = new float[N];
    float* h_C = new float[N];

    for (int i = 0; i < N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    float* d_A, * d_B, * d_C;
    cudaMalloc((void**)&d_A, sizeVec);
    cudaMalloc((void**)&d_B, sizeVec);
    cudaMalloc((void**)&d_C, sizeVec);

    cudaMemcpy(d_A, h_A, sizeVec, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeVec, cudaMemcpyHostToDevice);

    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);

    cudaEvent_t start, stop;
    float milliseconds = 0;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    vectorAdd <<<grid, block >>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);

    cudaMemcpy(h_C, d_C, sizeVec, cudaMemcpyDeviceToHost);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Vector Add Time: " << milliseconds << " ms" << std::endl;

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;

    // Matrix Addition
    int sizeMat = M * M * sizeof(float);
    h_A = new float[M * M];
    h_B = new float[M * M];
    h_C = new float[M * M];

    for (int i = 0; i < M * M; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    cudaMalloc((void**)&d_A, sizeMat);
    cudaMalloc((void**)&d_B, sizeMat);
    cudaMalloc((void**)&d_C, sizeMat);

    cudaMemcpy(d_A, h_A, sizeMat, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeMat, cudaMemcpyHostToDevice);

    dim3 block2D(16, 16);
    dim3 grid2D((M + block2D.x - 1) / block2D.x, (M + block2D.y - 1) / block2D.y);

    cudaEventRecord(start);
    matrixAdd <<<grid2D, block2D >>>(d_A, d_B, d_C, M);
    cudaEventRecord(stop);

    cudaMemcpy(h_C, d_C, sizeMat, cudaMemcpyDeviceToHost);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Matrix Add Time: " << milliseconds << " ms" << std::endl;

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;

    // Matrix Multiplication
    h_A = new float[M * M];
    h_B = new float[M * M];
    h_C = new float[M * M];

    for (int i = 0; i < M * M; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    cudaMalloc((void**)&d_A, sizeMat);
    cudaMalloc((void**)&d_B, sizeMat);
    cudaMalloc((void**)&d_C, sizeMat);

    cudaMemcpy(d_A, h_A, sizeMat, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeMat, cudaMemcpyHostToDevice);

    cudaEventRecord(start);
    matrixMul <<<grid2D, block2D >>>(d_A, d_B, d_C, M);
    cudaEventRecord(stop);

    cudaMemcpy(h_C, d_C, sizeMat, cudaMemcpyDeviceToHost);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Matrix Mul Time: " << milliseconds << " ms" << std::endl;

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;

    // Reduction
    h_A = new float[N];
    h_C = new float[(N + block.x - 1) / block.x];

    for (int i = 0; i < N; i++) {
        h_A[i] = 1.0f;
    }

    cudaMalloc((void**)&d_A, sizeVec);
    cudaMalloc((void**)&d_C, ((N + block.x - 1) / block.x) * sizeof(float));

    cudaMemcpy(d_A, h_A, sizeVec, cudaMemcpyHostToDevice);

    cudaEventRecord(start);
    reductionSum <<<grid, block, block.x * sizeof(float)>>> (d_A, d_C, N);
    cudaEventRecord(stop);

    cudaMemcpy(h_C, d_C, ((N + block.x - 1) / block.x) * sizeof(float), cudaMemcpyDeviceToHost);

    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Reduction Sum Time: " << milliseconds << " ms" << std::endl;

    cudaFree(d_A); cudaFree(d_C);
    delete[] h_A; delete[] h_C;
}

int main() {
    runKernelTests();
    return 0;
}

