
#include <iostream>
#include <cuda_runtime.h>
#include <cmath>

using namespace std;

__global__ void flash_attention_1(float* Q, float* K, float* V, float* O,
    int N, int dk, int dv, int br, int bc)
{
    __shared__ float Qs[16][64]; // query tile
    __shared__ float Ks[16][64]; // key tile
    __shared__ float Ss[16][16]; // computation of tiles Qs and Ks

    int row = threadIdx.x / 16;
    int col = threadIdx.x % 16;

    // Each thread loads 4 elements from Q and K
    int t = threadIdx.x;
    int idx1 = t, idx2 = t + 256, idx3 = t + 512, idx4 = t + 768;

    int r1 = idx1 / dk, r2 = idx2 / dk, r3 = idx3 / dk, r4 = idx4 / dk;
    int k1 = idx1 % dk, k2 = idx2 % dk, k3 = idx3 % dk, k4 = idx4 % dk;

    // Global query rows
    int rg1 = blockIdx.x * br + r1;
    int rg2 = blockIdx.x * br + r2;
    int rg3 = blockIdx.x * br + r3;
    int rg4 = blockIdx.x * br + r4;

    // Loading Q
    Qs[r1][k1] = (rg1 < N) ? Q[rg1 * dk + k1] : 0.0f;
    Qs[r2][k2] = (rg2 < N) ? Q[rg2 * dk + k2] : 0.0f;
    Qs[r3][k3] = (rg3 < N) ? Q[rg3 * dk + k3] : 0.0f;
    Qs[r4][k4] = (rg4 < N) ? Q[rg4 * dk + k4] : 0.0f;

    __syncthreads();

    // Online softmax variables
    __shared__ float m[16];       // Running maximum
    __shared__ float l[16];       // Running denominator
    __shared__ float alpha[16];   // Rescaling factor
    __shared__ float a[16][64];   // Running accumulator

    // Initialize online softmax variables
    if (col == 0)
    {
        m[row] = -INFINITY;
        l[row] = 0.0f;
        alpha[row] = 1.0f;
    }

    // Initialize accumulator
    a[row][col] = 0.0f;
    a[row][col + 16] = 0.0f;
    a[row][col + 32] = 0.0f;
    a[row][col + 48] = 0.0f;

    __syncthreads();

    int query_row = blockIdx.x * br + row;

    // K/V iteration loop
    int num_tiles = (N + bc - 1) / bc;

    for (int j = 0; j < num_tiles; ++j)
    {
        // Global key rows
        rg1 = j * bc + r1;
        rg2 = j * bc + r2;
        rg3 = j * bc + r3;
        rg4 = j * bc + r4;

        // Loading K
        Ks[r1][k1] = (rg1 < N) ? K[rg1 * dk + k1] : 0.0f;
        Ks[r2][k2] = (rg2 < N) ? K[rg2 * dk + k2] : 0.0f;
        Ks[r3][k3] = (rg3 < N) ? K[rg3 * dk + k3] : 0.0f;
        Ks[r4][k4] = (rg4 < N) ? K[rg4 * dk + k4] : 0.0f;

        __syncthreads();

        // QK^T computation
        float score = 0.0f;

        for (int i = 0; i < dk; ++i)
        {
            score += Qs[row][i] * Ks[col][i];
        }

        int key_row = j * bc + col;

        Ss[row][col] = (query_row < N && key_row < N)
            ? score / sqrtf((float)dk)
            : -INFINITY;

        __syncthreads();

        // Online softmax: update running maximum and denominator
        // Only one thread per query row performs this update
        if (col == 0)
        {
            if (query_row < N)
            {
                float old_m = m[row];
                float new_m = old_m;

                // Find maximum in current score tile
                for (int i = 0; i < bc; ++i)
                {
                    if (Ss[row][i] > new_m)
                    {
                        new_m = Ss[row][i];
                    }
                }

                // Rescaling factor
                float scale = expf(old_m - new_m);

                // Compute current tile's exponential sum
                float tile_sum = 0.0f;

                for (int i = 0; i < bc; ++i)
                {
                    tile_sum += expf(Ss[row][i] - new_m);
                }

                // Update running denominator
                l[row] = scale * l[row] + tile_sum;

                // Store updated maximum and rescaling factor
                m[row] = new_m;
                alpha[row] = scale;
            }
        }

        __syncthreads();

        // Update running weighted-value accumulator
        // Each thread handles 4 output dimensions

        if (query_row < N)
        {
            int d0 = col;
            int d1 = col + 16;
            int d2 = col + 32;
            int d3 = col + 48;

            // Rescale previous accumulator ONCE per tile
            a[row][d0] *= alpha[row];
            a[row][d1] *= alpha[row];
            a[row][d2] *= alpha[row];
            a[row][d3] *= alpha[row];

            // Add contribution from current KV tile
            for (int i = 0; i < bc; ++i)
            {
                int v_row = j * bc + i;

                if (v_row < N)
                {
                    float p = expf(Ss[row][i] - m[row]);

                    a[row][d0] += p * V[v_row * dv + d0];
                    a[row][d1] += p * V[v_row * dv + d1];
                    a[row][d2] += p * V[v_row * dv + d2];
                    a[row][d3] += p * V[v_row * dv + d3];
                }
            }
        }

        __syncthreads();
    }

    // Final normalization and output
    if (query_row < N)
    {
        O[query_row * dv + col] =
            a[row][col] / l[row];

        O[query_row * dv + col + 16] =
            a[row][col + 16] / l[row];

        O[query_row * dv + col + 32] =
            a[row][col + 32] / l[row];

        O[query_row * dv + col + 48] =
            a[row][col + 48] / l[row];
    }
}


int main()
{
    // Keeping values same initially for simplicity
    constexpr int N = 1024;
    constexpr int dk = 64;
    constexpr int dv = 64;
    constexpr int br = 16;
    constexpr int bc = 16;

    float* K = new float[N * dk];
    float* Q = new float[N * dk];
    float* V = new float[N * dv];

    for (int i = 0; i < N * dk; ++i)
    {
        K[i] = i % 13;
        Q[i] = i % 16;
    }

    for (int i = 0; i < N * dv; ++i)
        V[i] = i % 14;

    dim3 blocks((N + br - 1) / br);
    dim3 thread_per_block(256);

    float* dK, * dQ, * dV, * O;

    cudaMalloc(reinterpret_cast<void**>(&dK), N * dk * sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&dQ), N * dk * sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&dV), N * dv * sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&O), N * dv * sizeof(float));

    cudaMemcpy(dK, K, N * dk * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dQ, Q, N * dk * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V, N * dv * sizeof(float), cudaMemcpyHostToDevice);

    flash_attention_1 << <blocks, thread_per_block >> > (
        dQ, dK, dV, O,
        N, dk, dv, br, bc
        );

    cudaDeviceSynchronize();

    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess)
        cout << cudaGetErrorString(err) << endl;

    cudaFree(dK);
    cudaFree(dQ);
    cudaFree(dV);
    cudaFree(O);

    delete[] K;
    delete[] Q;
    delete[] V;

    return 0;
}
