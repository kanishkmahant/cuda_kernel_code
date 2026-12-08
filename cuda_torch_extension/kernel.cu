#include <cuda_runtime.h>
#include <iostream>
using namespace std;

//#define TILE 16
//__global__ void tiled_matmul(float* a, float* b, float* c, int N) 
//{
//	__shared__ float tileA[TILE][TILE];
//	__shared__ float tileB[TILE][TILE];
//
//	int ty = threadIdx.y;
//	int tx = threadIdx.x;
//
//	int row = blockIdx.y * blockDim.y + threadIdx.y;
//	int col = blockIdx.x * blockDim.x + threadIdx.x;
//
//		float val = 0.0f;
//		for (int phase = 0; phase < (N + TILE - 1) / TILE; ++phase)
//		{
//			int k = phase * TILE;
//			if (row < N && k + tx < N) {
//				tileA[ty][tx] = a[row * N + phase * TILE + tx];
//			}
//			else tileA[ty][tx] = 0.0f;
//
//			if (k + ty < N && col < N) {
//				tileB[ty][tx] = b[(k + ty) * N + col];
//			}
//			else tileB[ty][tx] = 0.0f;
//			__syncthreads();
//
//			for (int i = 0; i < TILE; ++i)
//			{
//				val += tileA[ty][i] * tileB[i][tx];
//			}
//			__syncthreads();
//		}
//		if(row < N && col < N)
//		c[row * N + col] = val;
//	
//}

	//float a[1000][1000];
	//float b[1000][1000];
	//float c[1000][1000];

	//

	//for(int i = 0; i < 1000; ++i) 
	//{
	//	for(int j = 0; j < 1000; ++j) 
	//	{
	//		a[i][j] = i * j/2.0f;
	//		b[i][j] = i * j;
	//	}
	//}

	//float* da, * db, * dc;

	//cudaMalloc(&da, 1000 * 1000 * sizeof(float));
	//cudaMalloc(&db, 1000 * 1000 * sizeof(float));
	//cudaMalloc(&dc, 1000 * 1000 * sizeof(float));

	//cudaMemcpy((void*)da, a, 1000*1000*sizeof(float), cudaMemcpyHostToDevice);
	//cudaMemcpy((void*)db, b, 1000*1000*sizeof(float), cudaMemcpyHostToDevice);


	//dim3 blocksize(16, 16);
	//dim3 grid((1000 + blocksize.x - 1) / blocksize.x, (1000 + blocksize.y - 1) / blocksize.y);

	//tiled_matmul << <grid, blocksize >> > (da, db, dc, 1000);

	//cudaMemcpy(reinterpret_cast<void*>(c), dc, 1000 * 1000 * sizeof(float), cudaMemcpyDeviceToHost);

	//printf("%f ", c[10][10]);

	//cudaFree(da);
	//cudaFree(db);
	//cudaFre