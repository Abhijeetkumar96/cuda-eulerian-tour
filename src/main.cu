#include <vector>
#include <random>
#include <chrono>
#include <fstream>
#include <iostream>

#include "serial_rst/spanning_tree.hpp"

#include "common/graph.hpp"
#include "common/cuda_utility.cuh"
#include "common/Timer.hpp"

#include "eulerian_tour/driver.cuh"

// #define DEBUG

bool    checker             = false;
bool    g_verbose           = false;  // Whether to display i/o to console
long    maxThreadsPerBlock  = 0;

int validate(int*, int);

int main(int argc, char* argv[]) {
    if(argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_graph> <delete_batch>" << std::endl;
        return EXIT_FAILURE;
    }

    cuda_init(2);
    
    std::string filename = argv[1];
    
    graph G(filename);

    std::cout << "\n\n";
    std::cout << "filename: " << extract_filename(filename) << std::endl;
    
    std::cout << "numVertices : " << G.numVert << ", numEdges : " << G.numEdges << std::endl;

    // g_verbose = true;
    
    std::vector<int> parent(G.numVert);
    std::vector<int> roots;

    std::random_device rd;  // Obtain a random number from hardware
    std::mt19937 gen(rd()); // Seed the generator
    std::uniform_int_distribution<> distr(0, G.numVert - 1); // Define the range
    int root = distr(gen); // Generate a random number within the range

    root = 16;
    std::cout << "Root: " << root << std::endl;
    bool _flag = true;

    int numComp = -1;

    if(_flag) {
        // std::cout << "\t\tBFS Started...\n";
        numComp = bfs(G.vertices, G.edges, root, parent, roots);
    }
    else {
        // std::cout << "\t\tDFS Started...\n";
        numComp = dfs(G.vertices, G.edges, root, parent, roots);
    }

    std::cout <<"Number of components in the input graph : " << numComp << std::endl;

    g_verbose = true;
    // std::vector<int> k_parent = {3,1,0,14,0,0,0,0,8,3,2,0,13,14,19,2,13,17,9,19};
    if(g_verbose) {
        std::cout << "\nParent array from main function:\n";
        int j = 0;
        for(auto i : parent) 
            std::cout << "parent[" << j++ << "] = " << i << std::endl;
        std::cout << std::endl;
    }

    euler(parent, numComp, roots);

    return EXIT_SUCCESS; 
}