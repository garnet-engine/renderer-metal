// Spec fixture: discards the half of the surface left of x = 0 in world
// space and draws the rest as (0, tint red, tint blue).
import garnet.mesh3d;

[shader("fragment")]
float4 leftCutoutFragment(Varyings input) : SV_Target {
    if (input.worldPosition.x < 0.0) discard;
    return float4(0.0, draw.tint.r, draw.tint.b, 1.0);
}
