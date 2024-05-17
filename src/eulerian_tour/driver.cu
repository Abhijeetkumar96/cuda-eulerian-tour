/******************************************************************************
* Functionality: Eulerian Tour
 ******************************************************************************/

//---------------------------------------------------------------------
// Standard Libraries
//---------------------------------------------------------------------
#include <set>
#include <cuda_runtime.h>

//---------------------------------------------------------------------
// Project Specific Libraries
//---------------------------------------------------------------------
#include "common/Timer.hpp"
#include "common/cuda_utility.cuh"

#include "eulerian_tour/connected/euler_tour.cuh"
#include "eulerian_tour/disconnected/euler_tour.cuh"

#define DEBUG
// #define CHECKER

//---------------------------------------------------------------------
// CUDA Kernels
//---------------------------------------------------------------------
__global__
void update_rep_map(int* d_roots, int* d_rep_map, int num_comp) {
	unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid < num_comp) {
        printf("tid: %d, unique_rep: %d, rep_map pos: %d\n", tid, d_roots[tid], tid);
    	d_rep_map[d_roots[tid]] = tid;
    }
}

__global__ 
void find_roots(const int* parent, int* roots, int* d_num_comp, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (parent[idx] == idx) {
            int pos = atomicAdd(d_num_comp, 1); 
            roots[pos] = idx; 
        }
    }
}

void euler(const std::vector<int>& parent, const int h_num_comp, const std::vector<int>& roots) {

	// 2 parent arrays
	int* d_rep = nullptr;
	int* d_parent = nullptr;

	int* d_rep_map = nullptr;
	int* d_roots = nullptr;
	int* d_num_comp = nullptr;

	int num_vert	= 	parent.size();
    int root = roots[0];
	size_t size = num_vert * sizeof(int);

	CUDA_CHECK(cudaMalloc(&d_rep, size), "Failed to allocate memory for d_parent");
    CUDA_CHECK(cudaMalloc(&d_parent, size), "Failed to allocate memory for d_parent");
    CUDA_CHECK(cudaMalloc(&d_roots, size), "Failed to allocate memory for d_roots");
    CUDA_CHECK(cudaMalloc(&d_rep_map, size), "Failed to allocate memory for d_rep_map");
    CUDA_CHECK(cudaMallocManaged((void**)&d_num_comp, sizeof(int)), "Failed to allocate d_num_comp");

    CUDA_CHECK(cudaMemcpy(d_parent, parent.data(), size, cudaMemcpyHostToDevice), "Failed to copy d_parent to device");
    CUDA_CHECK(cudaMemcpy(d_rep, d_parent, size, cudaMemcpyDeviceToDevice), "Failed to copy d_parent to device");
	
	// 1. find all unique representatives
    *d_num_comp = 0;

    int block_size = 1024;
    int num_blocks = (num_vert + block_size - 1) / block_size;

    // 2. calculate num_components and identify the roots
    find_roots<<<num_blocks, block_size>>>(d_parent, d_roots, d_num_comp, num_vert);
    CUDA_CHECK(cudaDeviceSynchronize(), "Failed to synchronize find_roots kernel");

	int num_comp = *d_num_comp;
    std::cout << "num_comp: " << num_comp << std::endl;
	assert(h_num_comp == num_comp);
	
	// 3. Do pointer jumping over parent array to update representative array.
	pointer_jumping(d_rep, num_vert);
    
    #ifdef DEBUG
		std::cout << "After doing pointer_jumping:\n";
		print_device_array(d_rep, num_vert);
	#endif

	num_blocks = (num_comp + block_size - 1) / block_size;
	std::cout << "num_blocks: " << num_blocks << " and block_size: " << block_size << " for update_rep_map.\n";
	// 4. update representative mapping array
	update_rep_map<<<num_blocks, block_size>>>(d_roots, d_rep_map, num_comp);
	CUDA_CHECK(cudaDeviceSynchronize(), "Failed to synchronize after update_rep_map");

    #ifdef DEBUG
        std::cout << "d_roots array:\n";
        print_device_array(d_roots, num_comp);

		std::cout << "d_rep_map array from driver:\n";
		print_device_array(d_rep_map, num_vert);
	#endif
    
    int *d_first = nullptr;
    int *d_last = nullptr;

    // Declare the pointer outside of the if-else block
    mce::EulerianTour* mce_euler_mag = nullptr;
    sce::EulerianTour* sce_euler_mag = nullptr;
    
    // 5. Find the eulerian Tour 
    if(h_num_comp > 1) {
    	std::cout << "Started Multi-component eulerian Tour.\n";
    	std::cout << "num_comp: " << num_comp << "\n";
        mce_euler_mag = new mce::EulerianTour(num_vert, num_comp);
        // if the tree is not connected, then it is forest
        // find the Euler tour for the forest (mce is multi-component eulerian tour)
        mce::cal_first_last(d_parent, d_roots, d_rep, d_rep_map, num_vert, num_comp, mce_euler_mag); 
        // d_first = mce_euler_mag->d_new_first;
        // d_last  = mce_euler_mag->d_new_last;

        std::cout << "Multi-component eulerian Tour over without errors.\n";
    } else {
        // sce::EulerianTour sce_euler_mag(num_vert);
        sce_euler_mag = new sce::EulerianTour(num_vert);
        // Find the Euler tour for the tree (sce is single-component eulerian tour)
        auto start = std::chrono::high_resolution_clock::now();
        sce::cal_first_last(root, d_parent, sce_euler_mag);
        // d_first = sce_euler_mag->new_first;
        // d_last  = sce_euler_mag->new_last;
    }

    // Free the memory allocated for euler_mag 
    if(mce_euler_mag)
    	delete mce_euler_mag;
    if(sce_euler_mag)
    	delete sce_euler_mag;

    CUDA_CHECK(cudaFree(d_roots), 	 "Failed to free d_roots");
    CUDA_CHECK(cudaFree(d_num_comp), "Failed to free d_num_comp");
}

// ====[ End of driver Code ]====