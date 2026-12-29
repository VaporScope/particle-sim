// GPU particle simulator. Particles are pulled towards the mouse.
//   ./particles         open a window (C = switch CPU/GPU, Esc = quit)
//   ./particles bench   compare CPU and GPU speed
#include <SDL2/SDL.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

const int WIDTH = 1280, HEIGHT = 720;
const float DT = 1.0f / 60.0f;  // time passed in one step

struct Particle { float x, y, vx, vy; };

#define CHECK(call)                                             \
    do {                                                        \
        cudaError_t err = (call);                               \
        if (err != cudaSuccess) {                               \
            printf("GPU error: %s\n", cudaGetErrorString(err)); \
            exit(1);                                            \
        }                                                       \
    } while (0)

// The physics for ONE particle. The CPU and the GPU both use this same code.
__host__ __device__ void move(Particle& p, float mouseX, float mouseY) {
    float dx = mouseX - p.x, dy = mouseY - p.y;
    float dist = sqrtf(dx * dx + dy * dy) + 20.0f;  // +20 avoids dividing by ~0
    p.vx = (p.vx + 600.0f * dx / dist * DT) * 0.995f;  // pull, then a little friction
    p.vy = (p.vy + 600.0f * dy / dist * DT) * 0.995f;
    p.x += p.vx * DT;
    p.y += p.vy * DT;
    if (p.x < 0) { p.x = 0; p.vx = -p.vx; }  // bounce off the edges
    if (p.x > WIDTH - 1) { p.x = WIDTH - 1; p.vx = -p.vx; }
    if (p.y < 0) { p.y = 0; p.vy = -p.vy; }
    if (p.y > HEIGHT - 1) { p.y = HEIGHT - 1; p.vy = -p.vy; }
}

// GPU: each thread moves one particle.
__global__ void moveKernel(Particle* p, int n, float mouseX, float mouseY) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) move(p[i], mouseX, mouseY);
}

// CPU: one loop, shared between all processor threads.
void moveCPU(std::vector<Particle>& p, float mouseX, float mouseY) {
    #pragma omp parallel for
    for (int i = 0; i < (int)p.size(); i++) move(p[i], mouseX, mouseY);
}

void moveGPU(Particle* p, int n, float mouseX, float mouseY) {
    moveKernel<<<(n + 255) / 256, 256>>>(p, n, mouseX, mouseY);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());  // wait, so that timing is honest
}

std::vector<Particle> makeParticles(int n) {
    std::vector<Particle> p(n);
    srand(1);
    for (auto& q : p)
        q = {(float)(rand() % WIDTH), (float)(rand() % HEIGHT), 0.0f, 0.0f};
    return p;
}

double now() {  // milliseconds
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void benchmark() {
    const int steps = 200;
    FILE* csv = fopen("results.csv", "w");
    if (!csv) { printf("Cannot write results.csv\n"); exit(1); }
    fprintf(csv, "particles,cpu_ms,gpu_ms\n");
    printf("%10s %12s %12s %9s\n", "particles", "CPU ms/step", "GPU ms/step", "speedup");
    for (int n : {10000, 100000, 500000, 2000000}) {
        std::vector<Particle> cpu = makeParticles(n);
        Particle* gpu;
        CHECK(cudaMalloc(&gpu, n * sizeof(Particle)));
        CHECK(cudaMemcpy(gpu, cpu.data(), n * sizeof(Particle), cudaMemcpyHostToDevice));
        moveCPU(cpu, 640, 360);  // warm-up, not timed
        moveGPU(gpu, n, 640, 360);

        double t = now();
        for (int i = 0; i < steps; i++) moveCPU(cpu, 640, 360);
        double cpuMs = (now() - t) / steps;
        t = now();
        for (int i = 0; i < steps; i++) moveGPU(gpu, n, 640, 360);
        double gpuMs = (now() - t) / steps;

        printf("%10d %12.3f %12.3f %8.1fx\n", n, cpuMs, gpuMs, cpuMs / gpuMs);
        fprintf(csv, "%d,%.4f,%.4f\n", n, cpuMs, gpuMs);
        CHECK(cudaFree(gpu));
    }
    fclose(csv);
    printf("Saved results.csv\n");
}

void window() {
    const int n = 500000;
    const size_t bytes = n * sizeof(Particle);
    std::vector<Particle> cpu = makeParticles(n);
    Particle* gpu;
    CHECK(cudaMalloc(&gpu, bytes));
    CHECK(cudaMemcpy(gpu, cpu.data(), bytes, cudaMemcpyHostToDevice));

    if (SDL_Init(SDL_INIT_VIDEO) != 0) { printf("SDL error: %s\n", SDL_GetError()); exit(1); }
    SDL_Window* win = SDL_CreateWindow("Particles", SDL_WINDOWPOS_CENTERED,
                                       SDL_WINDOWPOS_CENTERED, WIDTH, HEIGHT, 0);
    SDL_Renderer* ren = win ? SDL_CreateRenderer(win, -1, 0) : nullptr;
    SDL_Texture* tex = ren ? SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888,
                                               SDL_TEXTUREACCESS_STREAMING, WIDTH, HEIGHT) : nullptr;
    if (!tex) { printf("SDL error: %s\n", SDL_GetError()); exit(1); }

    std::vector<Uint32> pixels(WIDTH * HEIGHT);
    bool useGPU = true, running = true;
    int frames = 0;
    double last = now(), simTime = 0;

    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) running = false;
            if (e.type != SDL_KEYDOWN) continue;
            if (e.key.keysym.sym == SDLK_ESCAPE) running = false;
            if (e.key.keysym.sym == SDLK_c) {  // hand the particles over
                if (useGPU) CHECK(cudaMemcpy(cpu.data(), gpu, bytes, cudaMemcpyDeviceToHost));
                else CHECK(cudaMemcpy(gpu, cpu.data(), bytes, cudaMemcpyHostToDevice));
                useGPU = !useGPU;
            }
        }
        int mx, my;
        SDL_GetMouseState(&mx, &my);

        double t = now();
        if (useGPU) moveGPU(gpu, n, mx, my);
        else moveCPU(cpu, mx, my);
        simTime += now() - t;

        // Drawing is done by the CPU in both modes. First fetch the positions.
        if (useGPU) CHECK(cudaMemcpy(cpu.data(), gpu, bytes, cudaMemcpyDeviceToHost));
        memset(pixels.data(), 0, pixels.size() * sizeof(Uint32));
        for (const Particle& p : cpu)
            pixels[(int)p.y * WIDTH + (int)p.x] += 0x00102040;  // brighter where crowded
        SDL_UpdateTexture(tex, nullptr, pixels.data(), WIDTH * sizeof(Uint32));
        SDL_RenderCopy(ren, tex, nullptr, nullptr);
        SDL_RenderPresent(ren);

        frames++;
        if (now() - last >= 500) {
            char title[128];
            snprintf(title, sizeof(title), "%s | %d particles | physics %.2f ms | %.0f FPS",
                     useGPU ? "GPU" : "CPU", n, simTime / frames, frames * 1000 / (now() - last));
            SDL_SetWindowTitle(win, title);
            frames = 0;
            simTime = 0;
            last = now();
        }
    }
    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();
    CHECK(cudaFree(gpu));
}

int main(int argc, char** argv) {
    if (argc > 1 && strcmp(argv[1], "bench") == 0) benchmark();
    else window();
    return 0;
}
