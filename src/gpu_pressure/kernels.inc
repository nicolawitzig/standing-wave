R"GPU(
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define KERNEL kernel
#define ARG(i,t,n) device t* n [[buffer(i)]]
#define IDS , uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]
#define INDEX
#define LOCAL threadgroup
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define VEC4(x,y,z,w) float4(x,y,z,w)
#else
#define KERNEL __kernel
#define ARG(i,t,n) __global t* n
#define IDS
#define INDEX uint i=get_global_id(0), lane=get_local_id(0), group=get_group_id(0);
#define LOCAL __local
#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
#define VEC4(x,y,z,w) (float4)(x,y,z,w)
#endif

typedef struct { uint count, density, minimum, maximum; float h, derivativeScale, dt, tolerance; } Params;
typedef struct { uint iterations, done; float meanError; } Progress;
#define ARGS ARG(0,const float4,pos), ARG(1,const float2,material), ARG(2,const uint,offsets), \
    ARG(3,const uint,ids), ARG(4,float4,gradient), ARG(5,float4,velocity), ARG(6,float,coeff), \
    ARG(7,float,sums), ARG(8,const Params,p), ARG(9,Progress,state), ARG(10,const float4,wall) IDS

// Cache m_j * grad_i(W_ij) on the directed edges of the neighbour graph (Eq. 4).
KERNEL void buildGradients(ARGS) {
    INDEX
    if (i >= p->count) return;
    for (uint edge=offsets[i]; edge<offsets[i+1]; ++edge) {
        uint j = ids[edge];
        float4 neighbor = j < p->count ? pos[j] : wall[j - p->count];
        float3 r = pos[i].xyz - neighbor.xyz;
        float dist = length(r);
        float q = dist / p->h;
        float deriv = q <= 0.5f ? 18*q*q - 12*q : -6*(1-q)*(1-q);
        float scale = dist > 0 && q < 1 ? neighbor.w * p->derivativeScale * deriv / dist : 0;
        gradient[edge] = VEC4(r.x*scale, r.y*scale, r.z*scale, 0);
    }
}

inline void sumGroup(LOCAL float* scratch, uint lane, float value) {
    scratch[lane] = value;
    SYNC;
    for (uint stride=32; stride>0; stride/=2) {
        if (lane < stride) scratch[lane] += scratch[lane+stride];
        SYNC;
    }
}

// Algorithms 4/5: residual (Eqs. 80/82), then dt * pressure / rho^2 (Eqs. 79/81).
KERNEL void estimate(ARGS) {
    INDEX
    LOCAL float scratch[64];
    if (state->done) return;
    float error = 0;
    if (i < p->count) {
        float rate = 0;
        for (uint edge=offsets[i]; edge<offsets[i+1]; ++edge) {
            uint j = ids[edge];
            float4 vj = j < p->count ? velocity[j] : VEC4(0,0,0,0);
            rate += dot(velocity[i].xyz - vj.xyz, gradient[edge].xyz);
        }
        float residual = p->density ? material[i].x + p->dt * rate : rate;
        error = isfinite(residual) ? max(residual, 0.0f) : INFINITY;
        coeff[i] = error * material[i].y / (p->density ? p->dt : 1.0f);
    }
    sumGroup(scratch, lane, error);
    if (lane == 0) sums[group] = scratch[0];
}

KERNEL void checkError(ARGS) {
    INDEX
    LOCAL float scratch[64];
    if (state->done) return;
    float error = 0;
    uint groups = (p->count-1)/64 + 1;
    for (uint k=lane; k<groups; k+=64) error += sums[k];
    sumGroup(scratch, lane, error);
    if (lane == 0) {
        state->meanError = scratch[0] / p->count;
        state->done = !isfinite(state->meanError) || state->iterations >= p->maximum ||
                      (state->iterations >= p->minimum && state->meanError <= p->tolerance);
        if (!state->done) state->iterations++;
    }
}

KERNEL void correct(ARGS) {
    INDEX
    if (state->done || i >= p->count) return;
    float3 delta = VEC4(0,0,0,0).xyz;
    for (uint edge=offsets[i]; edge<offsets[i+1]; ++edge)
        delta -= (coeff[i] + (ids[edge] < p->count ? coeff[ids[edge]] : 0.0f)) * gradient[edge].xyz;
    velocity[i].xyz += delta;
}
)GPU"
