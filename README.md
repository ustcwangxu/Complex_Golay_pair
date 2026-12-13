# Complex_Golay_pair
1. The project is for exhaustive search for complex Golay pairs
cgolay32even.cpp is for even n<=32, l is used for multithreading, 1<=l<=n/2 -1.
cgolay32odd.cpp is for odd n<32,cgolay64odd.cpp is for odd 32<n<64,  l is used for multithreading, 1<l<n/2 -1.
2. The c++ code provided is running on a ubuntu machine, the gcc version and compile command are as follows:
gcc version 13.3.0
compile command:g++ -std=c++23 -O3 -fopenmp -march=native -o cgolay.out cgolay32even.cpp
3. in ./CGP_inequiv the running result for the  exhaustive search for complex Golay pairs of length  4<=n=33 and 35 is given, only inequivlent pairs are recorded
4. allsequence.m is a matlab program that decode the log file and generate all sequences and pairs of complex Golay pairs for a given length


