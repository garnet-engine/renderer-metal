// Spec fixture: draws its parameter colour.
import garnet.mesh3d;

struct ParameterColorParameters {
    [Color] float4 color;
};

[[vk::binding(9, 0)]] ConstantBuffer<ParameterColorParameters> parameters;

[shader("fragment")]
float4 parameterColorFragment(Varyings input) : SV_Target {
    return parameters.color;
}
