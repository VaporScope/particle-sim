

# GPU particle simulator (CUDA)

Particles follow the mouse. Press C to switch between CPU and GPU.
RTX 5060 Ti vs Ryzen 7 7800X3D, physics time per step:

| Particles | CPU (ms) | GPU (ms) | GPU speedup |
|---|---|---|---|
| 10,000 | 0.006 | 0.045 | 0.1x |
| 100,000 | 0.046 | 0.046 | 1.0x |
| 500,000 | 0.219 | 0.064 | 3.4x |
| 2,000,000 | 0.681 | 0.121 | 5.6x |

The CPU wins on small workloads because of GPU launch overhead.
Times cover physics only. Drawing is done on the CPU.

Build (needs CUDA and libsdl2-dev):
`nvcc -O3 -Xcompiler -fopenmp particles.cu -o particles -lSDL2 -lgomp`
