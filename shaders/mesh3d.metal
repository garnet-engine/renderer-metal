#include <metal_stdlib>
using namespace metal;

struct Mesh3DVertex {
    float4 position [[position]];
    float3 world_position;
    float3 object_position;
    float3 color;
    float2 uv;
    float3 normal;
    float4 vertex_color;
};

vertex Mesh3DVertex mesh3d_vertex(uint index [[vertex_id]],
                                uint instance [[instance_id]],
                                device const packed_float3 *positions [[buffer(0)]],
                                constant float4x4 *models [[buffer(1)]],
                                constant float4x4 &view_projection [[buffer(2)]],
                                constant float4 &color [[buffer(3)]],
                                device const float2 *uvs [[buffer(4)]],
                                device const packed_float3 *normals [[buffer(5)]],
                                constant float4 &attributes [[buffer(6)]],
                                device const float4 *joint_indices [[buffer(7)]],
                                device const float4 *joint_weights [[buffer(8)]],
                                constant float4x4 *joints [[buffer(9)]],
                                device const float4 *vertex_colors [[buffer(10)]],
                                constant float4 &outline [[buffer(11)]]) {
    float4 point = float4(float3(positions[index]), 1.0);
    float4x4 model = models[instance];
    if (attributes.z > 0.0) {
        uint4 index_set = uint4(joint_indices[index]);
        float4 weights = joint_weights[index];
        float4x4 skin = joints[index_set.x] * weights.x + joints[index_set.y] * weights.y +
                        joints[index_set.z] * weights.z + joints[index_set.w] * weights.w;
        model = model * skin;
    }
    float2 uv = attributes.x > 0.0 ? uvs[index] : float2(0.0);
    float3 normal = float3(0.0);
    if (attributes.y > 0.0) {
        float3 x = model[0].xyz, y = model[1].xyz, z = model[2].xyz;
        float3x3 cofactor(cross(y,z), cross(z,x), cross(x,y));
        normal = sign(dot(x, cofactor[0])) * (cofactor * float3(normals[index]));
    }
    float4 world = model * point;
    float4 tint = attributes.w > 0.0 ? vertex_colors[index] : float4(1.0);
    float4 clip = view_projection * world;
    // Screen-space outline shells (Material3D#outline_pixels): push the vertex
    // across the screen along its projected normal by outline.x target pixels
    // (outline.yz is one pixel in NDC), scaled by the object-space normal's
    // length; beyond view distance outline.w the width thins with distance.
    if (outline.x > 0.0 && attributes.y > 0.0 && clip.w > 0.0) {
        float4 along = view_projection * float4(normal, 0.0);
        float2 screen = (along.xy * clip.w - clip.xy * along.w) / outline.yz;
        float extent = length(screen);
        if (extent > 1e-12)
            clip.xy += screen / extent * outline.x * length(float3(normals[index])) * outline.yz *
                       (outline.w > 0.0 ? min(clip.w, outline.w) : clip.w);
    }
    return {clip, world.xyz, point.xyz, color.xyz, uv, normal, tint};
}

float3 mesh3d_normal(Mesh3DVertex input) {
    // Metal framebuffer Y increases downwards. This gives a viewer-facing
    // flat normal even with nonuniform model scale.
    return normalize(cross(dfdy(input.world_position), dfdx(input.world_position)));
}

// GARNET_PHYSICAL_LIGHT

float3 cubeShadowCoordinates(float3 offset, float4x4 viewInfo, float2 extent) {
    float3 a = abs(offset);
    float3 face;
    int slot;
    if (a.x >= a.y && a.x >= a.z) {
        bool positive = offset.x >= 0.0;
        slot = positive ? 0 : 1;
        face = float3(positive ? offset.z : -offset.z, offset.y, a.x);
    } else if (a.y >= a.z) {
        bool positive = offset.y >= 0.0;
        slot = positive ? 2 : 3;
        face = float3(-offset.x, positive ? -offset.z : offset.z, a.y);
    } else {
        bool positive = offset.z >= 0.0;
        slot = positive ? 4 : 5;
        face = float3(positive ? -offset.x : offset.x, offset.y, a.z);
    }
    float near = viewInfo[0].w, range = viewInfo[1].w;
    if (face.z < near || face.z > range) return float3(0.0, 0.0, -1.0);
    float2 margin = float2(1.5, 1.0) / extent;
    float2 uv = clamp(face.xy * float2(0.5, -0.5) / face.z + 0.5, margin, 1.0 - margin);
    uv = (uv + float2(float(slot % 3), float(slot / 3))) / float2(3.0, 2.0);
    return float3(uv, range / (range - near) * (1.0 - near / face.z));
}

fragment float4 mesh3d_lit(Mesh3DVertex input [[stage_in]],
                          texture2d<float> base [[texture(0)]],
                          texture2d<float> shadow_map [[texture(1)]],
                          sampler filtering [[sampler(0)]],
                          sampler shadow_sampler [[sampler(1)]],
                          constant float4 &material [[buffer(0)]],
                          constant float2 &surface [[buffer(1)]],
                          constant float4 *uv_transform [[buffer(2)]],
                          constant float4 *environment [[buffer(3)]],
                          constant float4x4 &shadow_view [[buffer(5)]],
                          constant float4 &shadow [[buffer(6)]],
                          constant float4 *physical [[buffer(7)]],
                          texture2d<float> metallicRoughnessMap [[texture(2)]],
                          sampler metallicRoughnessMapSampler [[sampler(2)]],
                          texture2d<float> normalMap [[texture(3)]],
                          sampler normalMapSampler [[sampler(3)]],
                          texture2d<float> occlusionMap [[texture(4)]],
                          sampler occlusionMapSampler [[sampler(4)]],
                          texture2d<float> emissiveMap [[texture(5)]],
                          sampler emissiveMapSampler [[sampler(5)]],
                          constant float4 *diffuse_probe [[buffer(8)]],
                          constant float4 *spot_cones [[buffer(9)]],
                          texture2d<float> specular_image [[texture(6)]],
                          sampler specular_sampler [[sampler(6)]],
                          constant float4 *bound_shadow [[buffer(10)]],
                          constant float4 &clip_plane [[buffer(11)]],
                          constant float4x4 &inv_view_projection [[buffer(12)]],
                          constant float4 &scene_depth_params [[buffer(13)]],
                          constant float4 *cascade_shadow [[buffer(14)]],
                          depth2d<float> scene_depth [[texture(7)]],
                          bool front [[front_facing]]) {
    if (dot(clip_plane.xyz, input.world_position) + clip_plane.w < 0.0) discard_fragment();
    float3 point = float3(input.uv, 1.0);
    float2 uv = float2(dot(uv_transform[0].xyz, point), dot(uv_transform[1].xyz, point));
    float4 texel = base.sample(filtering, uv);
    float alpha = material.x * texel.a * input.vertex_color.a;
    if (material.y == 1.0 && alpha < material.z) discard_fragment();
    if (shadow.z == 2.0) return float4(input.color, 1.0);
    if (shadow.z == 1.0) {
        float3 encoded = fract(clamp(input.position.z, 0.0, 0.99999994) * float3(1.0, 255.0, 65025.0));
        encoded.xy -= encoded.yz / 255.0;
        return float4(encoded, 1.0);
    }
    if (material.y != 2.0) alpha = 1.0;
    if (material.y == 2.0 && scene_depth_params.z > 0.0) {
        float2 limit = float2(scene_depth.get_width() - 1, scene_depth.get_height() - 1);
        float sceneD = scene_depth.read(uint2(clamp(floor(input.position.xy), float2(0.0), limit)));
        if (sceneD < 1.0) {
            float2 ndc = input.position.xy * scene_depth_params.xy * 2.0 - 1.0;
            ndc.y *= scene_depth_params.w;
            float4 sceneWorld = inv_view_projection * float4(ndc, sceneD, 1.0);
            float delta = length(sceneWorld.xyz / sceneWorld.w - input.world_position);
            alpha *= smoothstep(0.0, scene_depth_params.z, delta);
        }
    }
    if (surface.x > 0.0) {
        texel.rgb = texel.a > 0.0 ? texel.rgb / texel.a : float3(0.0);
    }
    float3 normal = dot(input.normal, input.normal) > 0.0 ?
        (front ? 1.0 : -1.0) * normalize(input.normal) : mesh3d_normal(input);
    float3 mappedEmission = physical[1].rgb;
    float metallic = physical[0].y;
    float roughness = physical[0].z;
    float ambientOcclusion = 1.0;
    if (physical[2].x > 0.0) {
        float3 factors = metallicRoughnessMap.sample(metallicRoughnessMapSampler, input.uv).rgb;
        roughness *= factors.g;
        metallic *= factors.b;
    }
    if (physical[2].y > 0.0) {
        float3 encoded = normalMap.sample(normalMapSampler, input.uv).rgb;
        normal = garnetMappedNormal(normal, dfdx(input.world_position), dfdy(input.world_position),
                                     dfdx(input.uv), dfdy(input.uv), encoded, physical[0].w);
    }
    if (physical[2].z > 0.0)
        ambientOcclusion = mix(1.0, occlusionMap.sample(occlusionMapSampler, input.uv).r, physical[1].w);
    if (physical[2].w > 0.0)
        mappedEmission *= emissiveMap.sample(emissiveMapSampler, input.uv).rgb;
    float3 albedo = input.color * texel.rgb * input.vertex_color.rgb;
    float3 to_eye = environment[2].xyz - input.world_position;
    float3 eye = to_eye * rsqrt(max(dot(to_eye, to_eye), 0.000001f));
    float3 light = environment[0].rgb;
    float3 probe = garnetDiffuseProbe(normal, diffuse_probe[0].rgb, diffuse_probe[1].rgb,
        diffuse_probe[2].rgb, diffuse_probe[3].rgb, diffuse_probe[4].rgb, diffuse_probe[5].rgb);
    float3 reflected = (light + probe) * albedo * (1.0 - metallic) * ambientOcclusion;
    if (physical[0].x > 0.0 && environment[21].z > 0.0)
        reflected += ambientOcclusion * garnetSpecularEnvironment(specular_image, specular_sampler, normal, eye, albedo,
            metallic, roughness, environment[21].z, 0.0);
    float visibility = 1.0;
    bool directional_shadow = shadow.w == 1.0 || shadow.w == 3.0 || shadow.w == 4.0 || shadow.w == 5.0;
    if (shadow.w == 2.0) {
        float2 extent = float2(shadow_map.get_width(), shadow_map.get_height());
        float3 q = cubeShadowCoordinates(input.world_position - shadow_view[3].xyz, shadow_view, extent);
        float depth = dot(shadow_map.sample(shadow_sampler, q.xy).rgb, float3(1.0, 1.0/255.0, 1.0/65025.0));
        visibility = q.z - shadow.x > depth ? 1.0 - shadow.y : 1.0;
    } else if (shadow.w == 4.0 || shadow.w == 5.0) {
        float4x4 cv0 = float4x4(cascade_shadow[0], cascade_shadow[1], cascade_shadow[2], cascade_shadow[3]);
        float4x4 cv1 = float4x4(cascade_shadow[4], cascade_shadow[5], cascade_shadow[6], cascade_shadow[7]);
        float4x4 cv2 = float4x4(cascade_shadow[8], cascade_shadow[9], cascade_shadow[10], cascade_shadow[11]);
        visibility = garnetCascadeVisibility(shadow_map, shadow_sampler, input.world_position,
            cv0, cv1, cv2, cascade_shadow[12], cascade_shadow[13], cascade_shadow[14],
            float2(shadow_map.get_width(), shadow_map.get_height()), 0.0);
    } else if (directional_shadow) {
        float4 projected = shadow_view * float4(input.world_position, 1.0);
        float3 q = projected.xyz / projected.w;
        if (projected.w > 0.0 && all(abs(q.xy) <= 1.0) && q.z >= 0.0 && q.z <= 1.0) {
            float2 uv = q.xy * float2(0.5,-0.5) + 0.5;
            float2 texel_size = 1.0 / float2(shadow_map.get_width(), shadow_map.get_height());
            int radius = shadow.w == 3.0 ? 1 : 0;
            float blocked = 0.0;
            for (int y = -radius; y <= radius; y++) {
                for (int x = -radius; x <= radius; x++) {
                    float depth = dot(shadow_map.sample(shadow_sampler, uv + float2(x, y) * texel_size).rgb, float3(1.0, 1.0/255.0, 1.0/65025.0));
                    blocked += q.z - shadow.x > depth ? 1.0 : 0.0;
                }
            }
            visibility = 1.0 - shadow.y * blocked / (radius == 1 ? 9.0 : 1.0);
        }
    }
    for (int i = 0; i < int(environment[0].w); i++) {
        float4 source = environment[4 + 2*i];
        float3 to_light = source.w > 0.0 ? source.xyz - input.world_position : source.xyz;
        float distance = max(length(to_light), 1e-6);
        float gain = source.w > 0.0 ? max(1.0 - distance / source.w, 0.0) : 1.0;
        float4 beam = spot_cones[i];
        gain *= garnetSpotGain(beam.xyz, environment[5 + 2*i].w, beam.w, to_light / distance);
        bool caster = (directional_shadow && source.w == 0.0) ||
            (shadow.w == 2.0 && source.w > 0.0 && length(source.xyz - shadow_view[3].xyz) < 1e-4);
        float occlusion = caster ? visibility : 1.0;
        if (caster) visibility = 1.0;
        int slot = i * 6;
        float4 settings = bound_shadow[slot + 5];
        if (settings.z == 4.0 || settings.z == 5.0) {
            float4x4 cv0 = float4x4(cascade_shadow[0], cascade_shadow[1], cascade_shadow[2], cascade_shadow[3]);
            float4x4 cv1 = float4x4(cascade_shadow[4], cascade_shadow[5], cascade_shadow[6], cascade_shadow[7]);
            float4x4 cv2 = float4x4(cascade_shadow[8], cascade_shadow[9], cascade_shadow[10], cascade_shadow[11]);
            occlusion *= garnetCascadeVisibility(shadow_map, shadow_sampler, input.world_position,
                cv0, cv1, cv2, cascade_shadow[12], cascade_shadow[13], cascade_shadow[14],
                float2(shadow_map.get_width(), shadow_map.get_height()), 0.0);
        } else if (settings.z > 0.0) {
            float4x4 view = float4x4(bound_shadow[slot], bound_shadow[slot+1], bound_shadow[slot+2], bound_shadow[slot+3]);
            occlusion *= garnetBoundVisibility(shadow_map, shadow_sampler, input.world_position, view, bound_shadow[slot+4], settings,
                float2(shadow_map.get_width(), shadow_map.get_height()), 0.0);
        }
        float3 radiance = environment[5 + 2*i].rgb * gain * gain * occlusion;
        float3 direction = to_light / distance;
        if (physical[0].x > 0.0)
            reflected += radiance * garnetPhysicalLight(albedo, normal, eye, direction, metallic, roughness);
        else
            light += radiance * max(dot(normal, direction), 0.0);
    }
    float3 rgb = material.w > 0.0 ? albedo : (physical[0].x > 0.0 ? reflected + mappedEmission : albedo * light);
    float height = input.world_position.y - environment[3].x;
    float fog = environment[1].w * length(input.world_position - environment[2].xyz) *
        exp(clamp(-height * environment[2].w, -20.0, 20.0));
    // The fog lit by the first directional light, scattered toward the eye
    // (Henyey-Greenstein phase, scaled so even scattering is 1).
    float3 fogOffset = input.world_position - environment[2].xyz;
    float3 fogView = fogOffset / max(length(fogOffset), 1e-6);
    float3 fogColor = environment[1].rgb;
    if (environment[3].y > 0.0) {
        for (int i = 0; i < int(environment[0].w); i++) {
            if (environment[4 + 2*i].w != 0.0) continue;
            float g = environment[3].z;
            float c = dot(fogView, normalize(length(environment[22].xyz) > 0.0 ? environment[22].xyz : environment[4 + 2*i].xyz));
            fogColor += environment[5 + 2*i].rgb * environment[3].y * (1.0 - g*g) / pow(max(1.0 + g*g - 2.0*g*c, 1e-4), 1.5);
            break;
        }
    }
    rgb = mix(rgb, fogColor, 1.0 - exp(-fog * fog));
    float local_fog = environment[20].w * length(input.world_position - environment[2].xyz) *
        exp(clamp(-(input.world_position.y - environment[21].x) * environment[21].y, -20.0, 20.0));
    rgb = mix(rgb, environment[20].rgb, 1.0 - exp(-local_fog * local_fog));
    return float4(rgb * alpha, alpha);
}
