module Garnet::Metal::Execution
  class Shader3D < Resource
    getter handle : M::RenderPipelineState
    getter blended : M::RenderPipelineState
    getter additive : M::RenderPipelineState
    getter format : Graphics::ColorFormat

    def initialize(device, @handle, @blended, @additive, @format)
      super(device)
    end

    def close : Nil
      return if @released
      @handle.close
      @blended.close
      @additive.close
      @released = true
    end
  end

  class Device
    private MESH_3D_SOURCE = {{ read_file("#{__DIR__}/../../../shaders/mesh3d.metal") }}.sub(
      "// GARNET_PHYSICAL_LIGHT",
      "#define vec2 float2\n#define vec3 float3\n#define vec4 float4\n#define mat4 float4x4\n#define inversesqrt rsqrt\n" + Graphics::PHYSICAL_LIGHT_SOURCE + "\n#undef inversesqrt\n#undef mat4\n#undef vec4\n#undef vec3\n#undef vec2")

    # Edge lines (Graphics::Edges3D): a full-screen triangle that reads the
    # opaque draws' depth and blends ink over the color target.
    private EDGES_3D_SOURCE = "#include <metal_stdlib>\nusing namespace metal;\n" \
      "#define vec2 float2\n#define vec3 float3\n#define vec4 float4\n#define mat4 float4x4\n" +
      Graphics::EDGES_GLSL + "\n#undef mat4\n#undef vec4\n#undef vec3\n#undef vec2\n" + <<-MSL
      struct EdgeVertex { float4 position [[position]]; };
      vertex EdgeVertex garnet_edge_vertex(uint id [[vertex_id]]) {
          float2 corner = float2(float((id << 1) & 2), float(id & 2));
          return {float4(corner * 2.0 - 1.0, 0.0, 1.0)};
      }
      static float garnet_edge_depth(depth2d<float> depth, float2 q) {
          float2 limit = float2(depth.get_width() - 1, depth.get_height() - 1);
          return depth.read(uint2(clamp(q, float2(0.0), limit)));
      }
      // values: eye (w = depth step), settings, premultiplied color, pixel size.
      fragment float4 garnet_edge_fragment(EdgeVertex input [[stage_in]], depth2d<float> depth [[texture(0)]],
                                           constant float4x4 &inverse_view_projection [[buffer(0)]],
                                           constant float4 *values [[buffer(1)]]) {
          float2 q = floor(input.position.xy);
          float2 x = float2(1.0, 0.0), y = float2(0.0, 1.0);
          float c = values[1].x, d = values[1].y;
          float4 crease = float4(garnet_edge_depth(depth, q - x * c), garnet_edge_depth(depth, q + x * c),
                                 garnet_edge_depth(depth, q - y * c), garnet_edge_depth(depth, q + y * c));
          float4 contour = float4(garnet_edge_depth(depth, q - x * d), garnet_edge_depth(depth, q + x * d),
                                  garnet_edge_depth(depth, q - y * d), garnet_edge_depth(depth, q + y * d));
          float line = garnetEdgeLine(q, garnet_edge_depth(depth, q), crease, contour, inverse_view_projection,
                                      values[0], values[3].xy, -1.0, values[1]);
          if (line <= 0.0) discard_fragment();
          return values[2] * line;
      }
      MSL

    # Screen-space horizon ambient occlusion + bilateral blur (Graphics::SSAO3D).
    private SSAO_3D_SOURCE = "#include <metal_stdlib>\nusing namespace metal;\n" \
      "#define vec2 float2\n#define vec3 float3\n#define vec4 float4\n#define mat4 float4x4\n#define inversesqrt rsqrt\n" +
      Graphics::SSAO_GLSL + "\n#undef inversesqrt\n#undef mat4\n#undef vec4\n#undef vec3\n#undef vec2\n" + <<-MSL
      struct SsaoVertex { float4 position [[position]]; };
      vertex SsaoVertex garnet_ssao_vertex(uint id [[vertex_id]]) {
          float2 corner = float2(float((id << 1) & 2), float(id & 2));
          return {float4(corner * 2.0 - 1.0, 0.0, 1.0)};
      }
      static float garnet_ssao_depth(depth2d<float> depth, float2 q) {
          float2 limit = float2(depth.get_width() - 1, depth.get_height() - 1);
          return depth.read(uint2(clamp(q, float2(0.0), limit)));
      }
      static float garnet_ssao_ao(texture2d<float> ao, float2 q) {
          float2 limit = float2(ao.get_width() - 1, ao.get_height() - 1);
          return ao.read(uint2(clamp(q, float2(0.0), limit))).r;
      }
      // values: eye (w = samples), settings (radius, intensity, bias, distance), pixel size (xy).
      fragment float4 garnet_ssao_raw_fragment(SsaoVertex input [[stage_in]], depth2d<float> depth [[texture(0)]],
                                               constant float4x4 &inverse_view_projection [[buffer(0)]],
                                               constant float4 *values [[buffer(1)]]) {
          float2 q = floor(input.position.xy);
          float dC = garnet_ssao_depth(depth, q);
          if (dC >= 1.0) return float4(0.0, 0.0, 0.0, 1.0);
          float2 pixel = values[2].xy;
          float3 pos = garnetSsaoWorld(dC, q, inverse_view_projection, pixel, -1.0);
          float4 dLRDU = float4(garnet_ssao_depth(depth, q + float2(-1.0, 0.0)),
                                garnet_ssao_depth(depth, q + float2(1.0, 0.0)),
                                garnet_ssao_depth(depth, q + float2(0.0, -1.0)),
                                garnet_ssao_depth(depth, q + float2(0.0, 1.0)));
          float3 normal = garnetSsaoNormal(q, dC, dLRDU, pos, values[0].xyz, inverse_view_projection, pixel, -1.0);
          float pixelRadius = garnetSsaoPixelRadius(q, dC, pos, values[1].x, inverse_view_projection, pixel, -1.0);
          float noise = garnetSsaoNoise(q);
          int count = int(values[0].w);
          float occSum = 0.0;
          for (int i = 0; i < 32; i++) {
              if (i >= count) break;
              float angle = (float(i) + noise) * (6.2831853 / float(count));
              float2 dir = float2(cos(angle), sin(angle));
              float maxOcc = 0.0;
              for (int s = 1; s <= 2; s++) {
                  float stepPx = pixelRadius * (float(s) - 0.5 + 0.5 * fract(noise * 7.13 + float(i) * 0.37)) * 0.5;
                  float2 sq = q + dir * max(stepPx, 1.0);
                  float sd = garnet_ssao_depth(depth, sq);
                  if (sd >= 1.0) continue;
                  float3 sp = garnetSsaoWorld(sd, sq, inverse_view_projection, pixel, -1.0);
                  maxOcc = max(maxOcc, garnetSsaoTap(sp, pos, normal, values[1].x, values[1].z));
              }
              occSum += maxOcc;
          }
          float ao = clamp((occSum / float(count)) * 2.0 * values[1].y, 0.0, 1.0);
          if (values[1].w > 0.0) {
              ao *= 1.0 - smoothstep(0.6 * values[1].w, values[1].w, length(pos - values[0].xyz));
          }
          return float4(ao, 0.0, 0.0, 1.0);
      }
      fragment float4 garnet_ssao_blur_fragment(SsaoVertex input [[stage_in]], depth2d<float> depth [[texture(0)]],
                                                texture2d<float> aoTex [[texture(1)]],
                                                constant float4x4 &inverse_view_projection [[buffer(0)]],
                                                constant float4 *values [[buffer(1)]]) {
          float2 q = floor(input.position.xy);
          float dC = garnet_ssao_depth(depth, q);
          if (dC >= 1.0) discard_fragment();
          float2 pixel = values[2].xy;
          float3 pos = garnetSsaoWorld(dC, q, inverse_view_projection, pixel, -1.0);
          float centerDist = length(pos - values[0].xyz);
          float depthSigma = max(values[1].x * 0.35, 0.05);
          float sum = 0.0;
          float total = 0.0;
          for (int dy = -2; dy <= 2; dy++) {
              for (int dx = -2; dx <= 2; dx++) {
                  float2 nq = q + float2(float(dx), float(dy));
                  float dn = garnet_ssao_depth(depth, nq);
                  if (dn >= 1.0) continue;
                  float3 pn = garnetSsaoWorld(dn, nq, inverse_view_projection, pixel, -1.0);
                  float dd = abs(length(pn - values[0].xyz) - centerDist) / depthSigma;
                  float w = exp(-0.125 * float(dx * dx + dy * dy) - dd * dd);
                  sum += garnet_ssao_ao(aoTex, nq) * w;
                  total += w;
              }
          }
          float occlusion = clamp(sum / max(total, 1e-5), 0.0, 1.0);
          if (occlusion <= 0.001) discard_fragment();
          return float4(0.0, 0.0, 0.0, occlusion);
      }
      MSL

    @edge_pipelines_3d = {} of Graphics::ColorFormat => M::RenderPipelineState
    @ssao_raw_pipeline_3d : M::RenderPipelineState?
    @ssao_blur_pipelines_3d = {} of Graphics::ColorFormat => M::RenderPipelineState
    @ssao_textures_3d = {} of Tuple(Int32, Int32) => Texture
    @default_shaders_3d = {} of Graphics::ColorFormat => Shader3D
    @depth_state_3d : M::DepthStencilState?
    @read_depth_state_3d : M::DepthStencilState?
    @depth_textures_3d = {} of Tuple(Int32, Int32) => Texture
    @scene_depth_textures_3d = {} of Tuple(Int32, Int32) => Texture
    @dummy_depth_texture_3d : Texture?
    @active_depth_3d : Texture?
    @active_scene_depth_3d : Texture?
    @active_ssao_3d : Texture?
    @samplers_3d = {} of Graphics::Sampler3D => M::SamplerState
    @material_shaders_3d = {} of Tuple(Graphics::Fragment3D, Graphics::ColorFormat) => Shader3D

    def compile_3d_shader(fragment_source : String, *, format = Graphics::ColorFormat::RGBA8) : Shader3D
      make_3d_shader(MESH_3D_SOURCE + "\n" + Graphics::LIGHTING_METAL + "\n" + fragment_source, "mesh3d_fragment", format)
    end

    # Encodes one 3D pass, or with *edges* / *ssao* multiple phases: opaque
    # draws (0), optional raw SSAO into scratch (3), screen-space depth overlays
    # (1), then remaining outline/blended draws (2).
    def render_3d(width : Int32, height : Int32, clear : Garnet::Color, format : Graphics::ColorFormat,
                  edges = false, ssao = false, scene_depth = false, destination : Texture? = nil,
                  & : M::RenderCommandEncoder, Int32 ->) : Texture
      M.autoreleasepool do
        check
        raise Graphics::Error.new("3D rendering during an active render pass") if @active_output
        if destination
          check_resource(destination)
          raise ArgumentError.new("3D render destination extent mismatch") unless destination.width == width && destination.height == height
        end
        output = destination || make_texture(width, height, false, true, hdr: format.hdr?)
        begin
          command = @queue.command_buffer.not_nil!
          depth_texture = depth_texture_3d(width, height)
          scene_depth_texture = scene_depth ? scene_depth_texture_3d(width, height) : dummy_depth_texture_3d
          depth_read = edges || ssao || scene_depth
          ao_texture = ssao ? ssao_texture_3d(width, height) : nil
          @active_depth_3d = depth_texture
          @active_scene_depth_3d = scene_depth_texture
          @active_ssao_3d = ao_texture
          phases = if ssao
                     [0, 3, 1, 2]
                   elsif edges
                     [0, 1, 2]
                   elsif scene_depth
                     [0, 2]
                   else
                     [0]
                   end
          phases.each do |phase|
            if phase == 2 && scene_depth
              blit_enc = command.blit_encoder
              blit_enc.copy_from_texture_to_texture(depth_texture.handle, scene_depth_texture.handle)
              blit_enc.end_encoding
            end
            pass = M::RenderPassDescriptor.new
            color = pass.color_attachments.object_at_indexed_subscript(0_u64)
            if phase == 3
              color.texture = ao_texture.not_nil!.handle
              color.load_action = M::LoadAction::DontCare
              color.store_action = M::StoreAction::Store
            else
              color.texture = output.handle
              color.load_action = phase == 0 ? M::LoadAction::Clear : M::LoadAction::Load
              color.store_action = M::StoreAction::Store
              color.clear_color = M::ClearColor.new(red: (clear.red * clear.alpha).to_f64,
                green: (clear.green * clear.alpha).to_f64, blue: (clear.blue * clear.alpha).to_f64, alpha: clear.alpha.to_f64)
            end
            if phase == 0 || phase == 2
              depth = pass.depth_attachment
              depth.texture = depth_texture.handle
              depth.load_action = phase == 0 ? M::LoadAction::Clear : M::LoadAction::Load
              depth.store_action = depth_read && phase == 0 ? M::StoreAction::Store : M::StoreAction::DontCare
              depth.clear_depth = 1.0
            end
            encoder = command.render_command_encoder_with_descriptor(pass).not_nil!
            begin
              yield encoder, phase
            ensure
              encoder.end_encoding
            end
          end
          complete(command)
          if (slot = @active_palette_slot) && slot < @palette_ring.size
            buf, cap, _ = @palette_ring[slot]
            @palette_ring[slot] = {buf, cap, command}
            @active_palette_slot = nil
          end
          output
        rescue error
          output.close unless destination
          raise error
        ensure
          @active_depth_3d = nil
          @active_scene_depth_3d = nil
          @active_ssao_3d = nil
          @active_palette_slot = nil
        end
      end
    end

    def draw_3d(encoder : M::RenderCommandEncoder, positions : Buffer, indices : Buffer, uvs : Buffer?, normals : Buffer?, colors : Buffer?,
                texture : Texture, premultiplied : Bool, batch : Graphics::DrawBatch3D,
                view_projection : Garnet::Math::Mat4, shader : Shader3D?, output : Graphics::Output3D,
                joints : Buffer?, weights : Buffer?, maps : Array(Tuple(Texture, Graphics::Sampler3D)),
                format : Graphics::ColorFormat, palette : Tuple(M::Buffer, UInt64)? = nil,
                outline : Tuple(Float32, Float32, Float32) = {0_f32, 0_f32, 0_f32},
                flip_cull : Bool = false,
                scene_depth_params : StaticArray(Float32, 4) = StaticArray[0_f32, 0_f32, 0_f32, -1_f32]) : Nil
      draw = batch.draw
      material = draw.material
      if output.color? && (program = material.program)
        source = program.metal || raise ArgumentError.new("Material requires a Metal shader artifact")
        shader = @material_shaders_3d[{program, format}] ||= compile_3d_shader(source, format: format)
      end
      shader ||= @default_shaders_3d[format] ||= make_3d_shader(MESH_3D_SOURCE, "mesh3d_lit", format)
      check_resource(shader)
      raise ArgumentError.new("Metal shader format must match the target") unless shader.format == format
      pipeline = case material.alpha
                 when .additive? then shader.additive
                 when .blend?    then shader.blended
                 else                 shader.handle
                 end
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_depth_stencil_state(depth_state_3d(write: material.depth_write?))
      encoder.set_front_facing_winding(flip_cull ? M::Winding::Clockwise : M::Winding::CounterClockwise)
      encoder.set_cull_mode(material.double_sided? ? M::CullMode::None : M::CullMode::Back)
      models = @model_floats
      batch.each_transform do |matrix, i|
        16.times { |k| models[i * 16 + k] = matrix.unsafe_fetch(k) }
      end
      rgba = StaticArray[draw.color.red, draw.color.green, draw.color.blue, draw.color.alpha]
      attributes = StaticArray[uvs ? 1_f32 : 0_f32, normals ? 1_f32 : 0_f32, draw.skin ? 1_f32 : 0_f32, colors ? 1_f32 : 0_f32]
      values = StaticArray[draw.color.alpha, material.alpha.value.to_f32, material.cutoff, material.unlit? ? 1_f32 : 0_f32]
      surface = StaticArray[premultiplied ? 1_f32 : 0_f32, 0_f32]
      uv_transform = material.uv_transform
      parameters = material.parameters
      encoder.set_vertex_buffer_offset_at_index(positions.handle, 0_u64, 0_u64)
      encoder.vertex_bytes(Bytes.new(models.to_unsafe.as(UInt8*), batch.size * 16 * sizeof(Float32)), 1_u64)
      encoder.vertex_bytes(Bytes.new(view_projection.to_unsafe.as(UInt8*), 64), 2_u64)
      encoder.vertex_bytes(Bytes.new(rgba.to_unsafe.as(UInt8*), 16), 3_u64)
      encoder.set_vertex_buffer_offset_at_index((uvs || positions).handle, 0_u64, 4_u64)
      encoder.set_vertex_buffer_offset_at_index((normals || positions).handle, 0_u64, 5_u64)
      encoder.vertex_bytes(Bytes.new(attributes.to_unsafe.as(UInt8*), 16), 6_u64)
      encoder.set_vertex_buffer_offset_at_index((joints || positions).handle, 0_u64, 7_u64)
      encoder.set_vertex_buffer_offset_at_index((weights || positions).handle, 0_u64, 8_u64)
      encoder.set_vertex_buffer_offset_at_index((colors || positions).handle, 0_u64, 10_u64)
      # Outline width in target pixels (scale * material width) and one pixel in NDC.
      extrude = StaticArray[material.outline_pixels * outline[0], outline[1], outline[2], material.outline_distance]
      encoder.vertex_bytes(Bytes.new(extrude.to_unsafe.as(UInt8*), 16), 11_u64)
      if draw.skin
        buffer, offset = palette || raise ArgumentError.new("Skinned draw without a staged joint palette")
        encoder.set_vertex_buffer_offset_at_index(buffer, offset, 9_u64)
      else
        encoder.set_vertex_buffer_offset_at_index(positions.handle, 0_u64, 9_u64)
      end
      encoder.set_fragment_texture_at_index(texture.handle, 0_u64)
      encoder.set_fragment_sampler_state_at_index(sampler_3d(material.sampler.for_levels(texture.levels)), 0_u64)
      encoder.fragment_bytes(Bytes.new(values.to_unsafe.as(UInt8*), 16), 0_u64)
      encoder.fragment_bytes(Bytes.new(surface.to_unsafe.as(UInt8*), 8), 1_u64)
      encoder.fragment_bytes(Bytes.new(uv_transform.to_unsafe.as(UInt8*), 32), 2_u64)
      encoder.fragment_bytes(Bytes.new(parameters.to_unsafe.as(UInt8*), 16), 4_u64)
      physical = material.physical_uniforms
      encoder.fragment_bytes(Bytes.new(physical.to_unsafe.as(UInt8*), 48), 7_u64)
      encoder.fragment_bytes(Bytes.new(scene_depth_params.to_unsafe.as(UInt8*), 16), 13_u64)
      encoder.set_fragment_texture_at_index(@active_scene_depth_3d.not_nil!.handle, 7_u64)
      maps.each_with_index do |(map, settings), index|
        encoder.set_fragment_texture_at_index(map.handle, (index + 2).to_u64)
        encoder.set_fragment_sampler_state_at_index(sampler_3d(settings.for_levels(map.levels)), (index + 2).to_u64)
      end
      encoder.draw_indexed_primitives_index_count_index_type_index_buffer_index_buffer_offset_instance_count(
        M::PrimitiveType::Triangle, draw.mesh.indices.size.to_u64, M::IndexType::UInt32, indices.handle, 0_u64, batch.size.to_u64)
    end

    # Draws the edge lines in phase 1 of `#render_3d`.
    def draw_edges_3d(encoder : M::RenderCommandEncoder, format : Graphics::ColorFormat, inverse_view_projection : Garnet::Math::Mat4,
                      values : StaticArray(Float32, 16)) : Nil
      pipeline = @edge_pipelines_3d[format] ||= M.autoreleasepool do
        library = @device.new_library(EDGES_3D_SOURCE)
        descriptor = M::RenderPipelineDescriptor.new
        descriptor.vertex_function = library.new_function("garnet_edge_vertex")
        descriptor.fragment_function = library.new_function("garnet_edge_fragment")
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = format.hdr? ? M::PixelFormat::RGBA16Float : M::PixelFormat::RGBA8Unorm
        attachment.blending_enabled = true
        attachment.source_rgb_blend_factor = M::BlendFactor::One
        attachment.source_alpha_blend_factor = M::BlendFactor::One
        attachment.destination_rgb_blend_factor = M::BlendFactor::OneMinusSourceAlpha
        attachment.destination_alpha_blend_factor = M::BlendFactor::OneMinusSourceAlpha
        @device.new_render_pipeline(descriptor)
      end
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_cull_mode(M::CullMode::None)
      encoder.set_fragment_texture_at_index(@active_depth_3d.not_nil!.handle, 0_u64)
      encoder.fragment_bytes(Bytes.new(inverse_view_projection.to_unsafe.as(UInt8*), 64), 0_u64)
      encoder.fragment_bytes(Bytes.new(values.to_unsafe.as(UInt8*), 64), 1_u64)
      encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
    end

    # Computes raw horizon ambient occlusion into `@active_ssao_3d` in phase 3.
    def draw_ssao_raw_3d(encoder : M::RenderCommandEncoder, inverse_view_projection : Garnet::Math::Mat4,
                         values : StaticArray(Float32, 12)) : Nil
      pipeline = @ssao_raw_pipeline_3d ||= M.autoreleasepool do
        library = @device.new_library(SSAO_3D_SOURCE)
        descriptor = M::RenderPipelineDescriptor.new
        descriptor.vertex_function = library.new_function("garnet_ssao_vertex")
        descriptor.fragment_function = library.new_function("garnet_ssao_raw_fragment")
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = M::PixelFormat::RGBA8Unorm
        @device.new_render_pipeline(descriptor)
      end
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_cull_mode(M::CullMode::None)
      encoder.set_fragment_texture_at_index(@active_depth_3d.not_nil!.handle, 0_u64)
      encoder.fragment_bytes(Bytes.new(inverse_view_projection.to_unsafe.as(UInt8*), 64), 0_u64)
      encoder.fragment_bytes(Bytes.new(values.to_unsafe.as(UInt8*), 48), 1_u64)
      encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
    end

    # Blurs raw AO bilaterally and darkens the color attachment in phase 1.
    def draw_ssao_blur_3d(encoder : M::RenderCommandEncoder, format : Graphics::ColorFormat,
                          inverse_view_projection : Garnet::Math::Mat4, values : StaticArray(Float32, 12)) : Nil
      pipeline = @ssao_blur_pipelines_3d[format] ||= M.autoreleasepool do
        library = @device.new_library(SSAO_3D_SOURCE)
        descriptor = M::RenderPipelineDescriptor.new
        descriptor.vertex_function = library.new_function("garnet_ssao_vertex")
        descriptor.fragment_function = library.new_function("garnet_ssao_blur_fragment")
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = format.hdr? ? M::PixelFormat::RGBA16Float : M::PixelFormat::RGBA8Unorm
        attachment.blending_enabled = true
        attachment.source_rgb_blend_factor = M::BlendFactor::One
        attachment.source_alpha_blend_factor = M::BlendFactor::One
        attachment.destination_rgb_blend_factor = M::BlendFactor::OneMinusSourceAlpha
        attachment.destination_alpha_blend_factor = M::BlendFactor::OneMinusSourceAlpha
        @device.new_render_pipeline(descriptor)
      end
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_cull_mode(M::CullMode::None)
      encoder.set_fragment_texture_at_index(@active_depth_3d.not_nil!.handle, 0_u64)
      encoder.set_fragment_texture_at_index(@active_ssao_3d.not_nil!.handle, 1_u64)
      encoder.fragment_bytes(Bytes.new(inverse_view_projection.to_unsafe.as(UInt8*), 64), 0_u64)
      encoder.fragment_bytes(Bytes.new(values.to_unsafe.as(UInt8*), 48), 1_u64)
      encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
    end

    private def ssao_texture_3d(width : Int32, height : Int32) : Texture
      key = {width, height}
      if existing = @ssao_textures_3d[key]?
        return existing
      end
      if @ssao_textures_3d.size >= 4
        oldest = @ssao_textures_3d.first_key
        @ssao_textures_3d.delete(oldest).try(&.close)
      end
      @ssao_textures_3d[key] = make_texture(width, height, false, true)
    end

    # Reused instance-transform staging for one batch and 4-slot shared ring
    # buffer for skinned joint palettes so consecutive in-flight passes never
    # overwrite each other or allocate new MTLBuffers every frame.
    @model_floats = Array(Float32).new(Graphics::DrawBatch3D::MAX_INSTANCES * 16, 0_f32)
    @palette_floats = [] of Float32
    @palette_offsets = [] of UInt64?
    @palette_ring = [] of Tuple(M::Buffer, Int32, M::CommandBuffer?)
    @palette_cursor = 0
    @active_palette_slot : Int32? = nil

    # Packs every skinned batch's joint palette for one pass into a single
    # shared ring-buffer slot, returning each batch's byte offset (256-byte aligned).
    def stage_palettes_3d(batches : Array(Graphics::DrawBatch3D)) : Tuple(M::Buffer?, Array(UInt64?))
      offsets = @palette_offsets
      offsets.clear
      floats = @palette_floats
      floats.clear
      batches.each do |batch|
        unless skin = batch.draw.skin
          offsets << nil
          next
        end
        (64 - floats.size % 64).times { floats << 0_f32 } unless floats.size % 64 == 0
        base = floats.size
        offsets << (base * sizeof(Float32)).to_u64
        skin.each_matrix_value { |_, value| floats << value }
      end
      return {nil, offsets} if floats.empty?
      byte_len = floats.size * sizeof(Float32)
      slot = @palette_cursor
      @palette_cursor = (@palette_cursor + 1) & 3
      buffer = if slot < @palette_ring.size
                 old_buf, old_cap, last_cmd = @palette_ring[slot]
                 if last_cmd
                   status = last_cmd.status
                   last_cmd.wait_until_completed unless status.completed? || status.error?
                 end
                 if old_cap >= byte_len
                   old_buf
                 else
                   old_buf.close
                   new_cap = {byte_len, old_cap * 2}.max
                   fresh = @device.new_buffer(new_cap.to_u64)
                   @palette_ring[slot] = {fresh, new_cap, nil}
                   fresh
                 end
               else
                 new_cap = {byte_len, 65536}.max
                 fresh = @device.new_buffer(new_cap.to_u64)
                 @palette_ring << {fresh, new_cap, nil}
                 slot = @palette_ring.size - 1
                 fresh
               end
      buffer.write(Bytes.new(floats.to_unsafe.as(UInt8*), byte_len))
      @active_palette_slot = slot
      {buffer, offsets}
    end

    def bind_shadow_3d(encoder, texture, matrix : Garnet::Math::Mat4, parameters : StaticArray(Float32, 4)) : Nil
      encoder.set_fragment_texture_at_index(texture.handle, 1_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, 1_u64)
      encoder.fragment_bytes(Bytes.new(matrix.to_unsafe.as(UInt8*), 64), 5_u64)
      encoder.fragment_bytes(Bytes.new(parameters.to_unsafe.as(UInt8*), 16), 6_u64)
    end

    def bind_specular_3d(encoder, texture : Texture) : Nil
      encoder.set_fragment_texture_at_index(texture.handle, 6_u64)
      encoder.set_fragment_sampler_state_at_index(sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat)), 6_u64)
    end

    private def make_3d_shader(source : String, fragment : String, format : Graphics::ColorFormat) : Shader3D
      check
      M.autoreleasepool do
        library = @device.new_library(source)
        descriptor = M::RenderPipelineDescriptor.new
        descriptor.vertex_function = library.new_function("mesh3d_vertex")
        descriptor.fragment_function = library.new_function(fragment)
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = format.hdr? ? M::PixelFormat::RGBA16Float : M::PixelFormat::RGBA8Unorm
        descriptor.depth_attachment_pixel_format = M::PixelFormat::Depth32Float
        opaque = @device.new_render_pipeline(descriptor)
        blended = nil.as(M::RenderPipelineState?)
        begin
          attachment.blending_enabled = true
          attachment.source_rgb_blend_factor = M::BlendFactor::One
          attachment.source_alpha_blend_factor = M::BlendFactor::One
          attachment.destination_rgb_blend_factor = M::BlendFactor::OneMinusSourceAlpha
          attachment.destination_alpha_blend_factor = M::BlendFactor::OneMinusSourceAlpha
          blended = @device.new_render_pipeline(descriptor)
          attachment.source_rgb_blend_factor = M::BlendFactor::One
          attachment.destination_rgb_blend_factor = M::BlendFactor::One
          attachment.source_alpha_blend_factor = M::BlendFactor::Zero
          attachment.destination_alpha_blend_factor = M::BlendFactor::One
          additive = @device.new_render_pipeline(descriptor)
          Shader3D.new(self, opaque, blended, additive, format)
        rescue error
          blended.try(&.close)
          opaque.close
          raise error
        end
      end
    end

    private def make_depth_texture_3d(width : Int32, height : Int32) : Texture
      descriptor = M::TextureDescriptor.new
      descriptor.width = width.to_u64
      descriptor.height = height.to_u64
      descriptor.pixel_format = M::PixelFormat::Depth32Float
      descriptor.storage_mode = M::StorageMode::Private
      descriptor.usage = M::TextureUsage::RenderTarget | M::TextureUsage::ShaderRead
      Texture.new(self, @device.new_texture(descriptor), width, height)
    end

    private def depth_texture_3d(width : Int32, height : Int32) : Texture
      key = {width, height}
      if existing = @depth_textures_3d[key]?
        return existing
      end
      if @depth_textures_3d.size >= 4
        oldest = @depth_textures_3d.first_key
        @depth_textures_3d.delete(oldest).try(&.close)
      end
      @depth_textures_3d[key] = make_depth_texture_3d(width, height)
    end

    private def scene_depth_texture_3d(width : Int32, height : Int32) : Texture
      key = {width, height}
      if existing = @scene_depth_textures_3d[key]?
        return existing
      end
      if @scene_depth_textures_3d.size >= 4
        oldest = @scene_depth_textures_3d.first_key
        @scene_depth_textures_3d.delete(oldest).try(&.close)
      end
      @scene_depth_textures_3d[key] = make_depth_texture_3d(width, height)
    end

    private def dummy_depth_texture_3d : Texture
      @dummy_depth_texture_3d ||= make_depth_texture_3d(1, 1)
    end

    private def depth_state_3d(write : Bool) : M::DepthStencilState
      if write
        @depth_state_3d ||= make_depth_state_3d(true)
      else
        @read_depth_state_3d ||= make_depth_state_3d(false)
      end
    end

    private def make_depth_state_3d(write : Bool) : M::DepthStencilState
      descriptor = M::DepthStencilDescriptor.new
      descriptor.depth_compare_function = M::CompareFunction::Less
      descriptor.depth_write_enabled = write
      @device.new_depth_stencil_state_with_descriptor(descriptor).not_nil!
    end

    private def sampler_3d(settings : Graphics::Sampler3D) : M::SamplerState
      @samplers_3d[settings] ||= begin
        descriptor = M::SamplerDescriptor.new
        descriptor.s_address_mode = address_mode_3d(settings.wrap_u)
        descriptor.t_address_mode = address_mode_3d(settings.wrap_v)
        descriptor.min_filter = settings.min.linear? ? M::SamplerMinMagFilter::Linear : M::SamplerMinMagFilter::Nearest
        descriptor.mag_filter = settings.mag.linear? ? M::SamplerMinMagFilter::Linear : M::SamplerMinMagFilter::Nearest
        descriptor.mip_filter = mip_filter(settings.mip)
        descriptor.max_anisotropy = settings.anisotropy.clamp(1, MAX_ANISOTROPY).to_u64
        if settings.mipmapped?
          descriptor.lod_min_clamp = settings.min_lod
          descriptor.lod_max_clamp = settings.max_lod
          # MTLSamplerDescriptor.lodBias needs macOS/iOS 26; older systems
          # sample without the bias.
          if settings.lod_bias != 0 && descriptor.responds_to_selector?("setLodBias:")
            descriptor.lod_bias = settings.lod_bias
          end
        end
        @device.new_sampler_state_with_descriptor(descriptor).not_nil!
      end
    end

    private def address_mode_3d(wrap : Graphics::Wrap3D) : M::SamplerAddressMode
      case wrap
      in .clamp?  then M::SamplerAddressMode::ClampToEdge
      in .repeat? then M::SamplerAddressMode::Repeat
      in .mirror? then M::SamplerAddressMode::MirrorRepeat
      end
    end

    private def close_3d : Nil
      @edge_pipelines_3d.each_value(&.close)
      @edge_pipelines_3d.clear
      @ssao_raw_pipeline_3d.try(&.close)
      @ssao_raw_pipeline_3d = nil
      @ssao_blur_pipelines_3d.each_value(&.close)
      @ssao_blur_pipelines_3d.clear
      @ssao_textures_3d.each_value(&.close)
      @ssao_textures_3d.clear
      @default_shaders_3d.each_value(&.close)
      @default_shaders_3d.clear
      @depth_state_3d.try(&.close)
      @read_depth_state_3d.try(&.close)
      @depth_textures_3d.each_value(&.close)
      @depth_textures_3d.clear
      @scene_depth_textures_3d.each_value(&.close)
      @scene_depth_textures_3d.clear
      @dummy_depth_texture_3d.try(&.close)
      @dummy_depth_texture_3d = nil
      @palette_ring.each { |(buf, _, _)| buf.close }
      @palette_ring.clear
      @samplers_3d.each_value(&.close)
      @material_shaders_3d.each_value(&.close)
      @material_shaders_3d.clear
    end
  end
end
