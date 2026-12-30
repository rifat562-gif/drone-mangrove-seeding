#!/bin/sh
# compiles the C parts (gcc with OpenMP). Run inside the folder "routing".
F="-O3 -march=native -ffast-math -fopenmp -shared -fPIC"
gcc -O3 -march=native -ffast-math -shared -fPIC corner.c -o libcorner.so -lm      # route search with corner costs
gcc $F pgvrp3.c -o libpgvrp3.so -lm
gcc $F pgvrp3_half.c -o libpgvrp3_half.so -lm    # listed search with a cost table in half precision (needs AVX-512)
gcc $F cost_half.c -o libcost_half.so -lm
sed 's/#define MAXD 64/#define MAXD 128/; s/double f\[64\], g\[64\]/double f[128], g[128]/' pgvrp3.c > pgvrp3_72.c   # 72 options (list72.py)
gcc $F pgvrp3_72.c -o libpgvrp3_72.so -lm
gcc $F pgvrp.c  -o libpgvrp.so -lm
gcc $F pgvrp2.c -o libpgvrp2.so -lm
gcc $F pgd.c    -o libpgd.so -lm
gcc $F leg.c    -o libleg.so -lm
gcc $F leg.c    -o libleg2.so -lm
gcc $F cost.c   -o libcost.so -lm
gcc $F dp.c     -o libdp.so -lm
gcc $F free2.c  -o libfree2.so -lm
gcc $F free4.c -o libfree4.so -lm      # lower bounds for several weights at once
gcc -O3 -march=native -fno-math-errno -fopenmp -shared -fPIC dualtab.c -o libdualtab.so -lm      # second computation of the certified leg times
gcc $F cert_b.c -o libcertb.so -lm
gcc -O3 -march=native -fno-math-errno -fopenmp -shared -fPIC supp2.c -o libsupp2.so -lm
gcc $F op.c     -o libop.so -lm
gcc $F free2big.c -o libfree2big.so -lm
g++ -O3 -march=native -fno-math-errno -fopenmp -shared -fPIC supp3.cpp -o libsupp3.so -lm   # needs AVX-512
g++ -O3 -march=native -fopenmp -shared -fPIC exactcells.cpp -o libexactcells.so   # needs AVX-512
sed 's/n_=20,K_=10/n_=6,K_=3/' exactcells.cpp > exactcells_small.cpp && g++ -O3 -march=native -fopenmp -shared -fPIC exactcells_small.cpp -o libexactcells_small.so   # for exactcells_test.py
g++ $F sub20.cpp -o libsub20.so -lm
g++ $F dvop/op3.cpp -o dvop/libop3.so -lm
mkdir -p ctab figures
