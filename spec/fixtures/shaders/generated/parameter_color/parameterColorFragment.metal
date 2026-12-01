#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

struct ParameterColorParameters_std140
{
    float4 color;
};

struct parameterColorFragment_out
{
    float4 entryPointParam_parameterColorFragment [[color(0)]];
};

fragment parameterColorFragment_out parameterColorFragment(constant ParameterColorParameters_std140& parameters [[buffer(9)]])
{
    parameterColorFragment_out out = {};
    out.entryPointParam_parameterColorFragment = parameters.color;
    return out;
}

