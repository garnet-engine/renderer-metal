module Garnet::Metal::Execution
  class Shader3D < Resource
    getter handle : M::RenderPipelineState
    getter blended : M::RenderPipelineState
    getter additive : M::RenderPipelineState
    getter multiply : M::RenderPipelineState
    getter format : Graphics::ColorFormat

    def initialize(device, @handle, @blended, @additive, @multiply, @format)
      super(device)
    end

    def close : Nil
      return if @released
      @handle.close
      @blended.close
      @additive.close
      @multiply.close
      @released = true
    end
  end

  class Device
    # Screen-pass and mesh pipelines by color format and sample count.
    @edge_pipelines_3d = {} of Tuple(Graphics::ColorFormat, Int32) => M::RenderPipelineState
    @ssao_raw_pipeline_3d : M::RenderPipelineState?
    @ssao_blur_pipelines_3d = {} of Tuple(Graphics::ColorFormat, Int32) => M::RenderPipelineState
    @ssao_textures_3d = {} of Tuple(Int32, Int32) => Texture
    @default_shaders_3d = {} of Tuple(Graphics::ColorFormat, Int32) => Shader3D
    @depth_state_3d : M::DepthStencilState?
    @read_depth_state_3d : M::DepthStencilState?
    @overdraw_depth_state_3d : M::DepthStencilState?
    @depth_textures_3d = {} of Tuple(Int32, Int32) => Texture
    @scene_depth_textures_3d = {} of Tuple(Int32, Int32) => Texture
    @dummy_depth_texture_3d : Texture?
    @active_depth_3d : Texture?
    @active_scene_depth_3d : Texture?
    @active_ssao_3d : Texture?
    @samplers_3d = {} of Graphics::Sampler3D => M::SamplerState
    @material_shaders_3d = {} of Tuple(Graphics::Vertex3D?, Graphics::Fragment3D?, Graphics::ColorFormat, Int32) => Shader3D
    # Multisampled color attachments by extent, sample count and format, and
    # multisampled depth attachments by extent and sample count.
    @msaa_colors_3d = {} of Tuple(Int32, Int32, Int32, Graphics::ColorFormat) => Texture
    @msaa_depths_3d = {} of Tuple(Int32, Int32, Int32) => Texture
    @vertex_function_3d : M::Function?
    @custom_vertex_functions_3d = {} of Graphics::Vertex3D => M::Function
    @zero_vertices_3d : M::Buffer?
    @zero_vertices_size_3d = 0

    # Vertex streams bind after the stage's own buffers (Draw3D at
    # `Mesh3D::BINDINGS["draw"]`, parameters at 9).
    VERTEX_BUFFER_BASE_3D   = 16_u64
    INSTANCE_BUFFER_SLOT_3D = VERTEX_BUFFER_BASE_3D + 10_u64
    # Position, UV set 0, normal, joints, weights, colour, UV sets 1-3, and tangent (location 9).
    VERTEX_STRIDES_3D = {12_u64, 8_u64, 12_u64, 16_u64, 16_u64, 16_u64, 8_u64, 8_u64, 8_u64, 16_u64}
    VERTEX_FORMATS_3D = {M::VertexFormat::Float3, M::VertexFormat::Float2, M::VertexFormat::Float3,
                         M::VertexFormat::Float4, M::VertexFormat::Float4, M::VertexFormat::Float4,
                         M::VertexFormat::Float2, M::VertexFormat::Float2, M::VertexFormat::Float2,
                         M::VertexFormat::Float4}
    # Constant-buffer offsets must be 256-byte aligned.
    UNIFORM_ALIGNMENT_3D = 256

    # The pipelines of fragment *program* (the built-in mesh3d fragment when
    # nil) and optional custom vertex *vertex* for *format* and *samples* per pixel.
    def shader_3d(program : Graphics::Fragment3D?, format : Graphics::ColorFormat, samples : Int32 = 1,
                  *, vertex : Graphics::Vertex3D? = nil) : Shader3D
      if program || vertex
        @material_shaders_3d[{vertex, program, format, samples}] ||= begin
          frag_source, frag_fn = if program
                                   {metal_source(program), program.metal_function}
                                 else
                                   entry = Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT
                                   {metal_source(entry), entry.metal_function}
                                 end
          make_3d_shader(frag_source, frag_fn, format, samples, vertex: vertex)
        end
      else
        entry = Graphics::Shaders::Mesh3D::MESH3D_FRAGMENT
        @default_shaders_3d[{format, samples}] ||= make_3d_shader(metal_source(entry), entry.metal_function, format, samples)
      end
    end

    # The largest sample count no greater than *requested* that this device
    # renders color and depth attachments with.
    def supported_msaa_3d(requested : Int32) : Int32
      Graphics::RenderTarget.supported_msaa(requested) { |count| @device.supports_texture_sample_count(count.to_u64) }
    end

    private def metal_source(program) : String
      {% if flag?(:ios) %} program.metal_ios {% else %} program.metal {% end %}
    end

    # Encodes one 3D pass, or with *edges* / *ssao* multiple phases: opaque
    # draws (0), optional raw SSAO into scratch (3), the SSAO blur (1) and
    # edge lines (4) over the color attachment, then remaining outline/blended
    # draws (2). Phases 1 and 4 share one encoder unless passes are timed.
    #
    # While `#timing?`, phases 0 and 2 are timed as *name*, 3 and 1 as
    # `ssao` and 4 as `edges`. *wireframe* rasterizes the mesh phases'
    # triangles as lines.
    #
    # With *samples* above 1, the phases draw into multisampled color and
    # depth attachments: the last phase resolves color into the output, and
    # the opaque phase resolves depth into the single-sampled texture that
    # SSAO, edge lines and scene-depth reads sample.
    def render_3d(width : Int32, height : Int32, clear : Garnet::Color, format : Graphics::ColorFormat,
                  edges = false, ssao = false, scene_depth = false, destination : Texture? = nil, samples : Int32 = 1,
                  name : String? = "scene", wireframe = false, & : M::RenderCommandEncoder, Int32 ->) : Texture
      M.autoreleasepool do
        check
        raise Graphics::Error.new("3D rendering during an active render pass") if @active_output
        drop_open_timing
        if destination
          check_resource(destination)
          raise ArgumentError.new("3D render destination extent mismatch") unless destination.width == width && destination.height == height
        end
        output = destination || make_texture(width, height, false, true, color_format: format)
        begin
          command = @queue.command_buffer.not_nil!
          depth_texture = depth_texture_3d(width, height)
          scene_depth_texture = scene_depth ? scene_depth_texture_3d(width, height) : dummy_depth_texture_3d
          depth_read = edges || ssao || scene_depth
          ao_texture = ssao ? ssao_texture_3d(width, height) : nil
          msaa_color = samples > 1 ? msaa_color_3d(width, height, samples, format) : nil
          msaa_depth = samples > 1 ? msaa_depth_3d(width, height, samples) : nil
          @active_depth_3d = depth_texture
          @active_scene_depth_3d = scene_depth_texture
          @active_ssao_3d = ao_texture
          phases = phases_3d(edges, ssao, scene_depth)
          merge_overlays = ssao && edges && !timing?
          phases.each do |phase|
            next if phase == 4 && merge_overlays
            if phase == 2 && scene_depth
              blit_enc = command.blit_encoder
              blit_enc.copy_from_texture_to_texture(depth_texture.handle, scene_depth_texture.handle)
              finish_encoder(blit_enc)
            end
            command, encoder = with_render_pass do |pass, color|
              if phase == 3
                color.texture = ao_texture.not_nil!.handle
                color.load_action = M::LoadAction::DontCare
                color.store_action = M::StoreAction::Store
              else
                color.texture = output.handle
                color.load_action = phase == 0 ? M::LoadAction::Clear : M::LoadAction::Load
                color.store_action = M::StoreAction::Store
                if multisampled = msaa_color
                  color.texture = multisampled.handle
                  color.resolve_texture = output.handle
                  color.store_action = phase == phases.last ? M::StoreAction::MultisampleResolve : M::StoreAction::Store
                end
                color.clear_color = M::ClearColor.new(red: (clear.red * clear.alpha).to_f64,
                  green: (clear.green * clear.alpha).to_f64, blue: (clear.blue * clear.alpha).to_f64, alpha: clear.alpha.to_f64)
              end
              if phase == 0 || phase == 2
                depth = pass.depth_attachment
                depth.texture = depth_texture.handle
                depth.load_action = phase == 0 ? M::LoadAction::Clear : M::LoadAction::Load
                depth.store_action = depth_read && phase == 0 ? M::StoreAction::Store : M::StoreAction::DontCare
                depth.clear_depth = 1.0
                if multisampled = msaa_depth
                  depth.texture = multisampled.handle
                  if depth_read && phase == 0
                    depth.store_action = M::StoreAction::StoreAndMultisampleResolve
                    depth.resolve_texture = depth_texture.handle
                    depth.depth_resolve_filter = M::MultisampleDepthResolveFilter::Sample0
                  end
                end
                depth.close
              end
              timed_encoder(command, pass, phase_name_3d(phase, name))
            end
            begin
              encoder.send("setTriangleFillMode:", Nil, M::TriangleFillMode::Lines.value) if wireframe && (phase == 0 || phase == 2)
              yield encoder, phase
              yield encoder, 4 if phase == 1 && merge_overlays
            ensure
              finish_encoder(encoder)
            end
          end
          if (slot = @active_uniform_slot_3d) && slot < @uniform_ring_3d.size
            buffer, capacity, _ = @uniform_ring_3d[slot]
            @uniform_ring_3d[slot] = {buffer, capacity, command}
          end
          complete(command)
          output
        rescue error
          output.close unless destination
          raise error
        ensure
          @active_depth_3d = nil
          @active_scene_depth_3d = nil
          @active_ssao_3d = nil
          @active_uniform_slot_3d = nil
        end
      end
    end

    # The phases `#render_3d` encodes, in order.
    private def phases_3d(edges : Bool, ssao : Bool, scene_depth : Bool) : Array(Int32)
      if ssao
        edges ? [0, 3, 1, 4, 2] : [0, 3, 1, 2]
      elsif edges
        [0, 4, 2]
      elsif scene_depth
        [0, 2]
      else
        [0]
      end
    end

    # The timed pass name of `#render_3d` *phase*, given the mesh phases' *name*.
    private def phase_name_3d(phase : Int32, name : String?) : String?
      case phase
      when 1, 3 then "ssao"
      when 4    then "edges"
      else           name
      end
    end

    # Draws *batch* with its packed Draw3D block at *uniforms* (a buffer and
    # offset from `#stage_uniforms_3d`) and its material parameters at *parameters*.
    def draw_3d(encoder : M::RenderCommandEncoder, batch : Graphics::DrawBatch3D, shader : Shader3D,
                streams : StaticArray(Buffer?, 10), indices : Buffer, texture : Texture,
                maps : Array(Tuple(Texture, Graphics::Sampler3D)), blank : Texture,
                lightmap : Tuple(Texture, Graphics::Sampler3D)?, uniforms : Tuple(M::Buffer, UInt64),
                parameters : Tuple(M::Buffer, UInt64)?, flip_cull : Bool = false, overdraw : Bool = false,
                *, morph_targets : Texture? = nil,
                instance_matrices : Tuple(M::Buffer, UInt64)? = nil) : Nil
      draw = batch.draw
      material = draw.material
      check_resource(shader)
      pipeline = case
                 when overdraw, material.alpha.additive? then shader.additive
                 when material.alpha.multiply?           then shader.multiply
                 when material.alpha.blend?              then shader.blended
                 else                                         shader.handle
                 end
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_depth_stencil_state(overdraw ? overdraw_depth_state_3d : depth_state_3d(write: material.depth_write?))
      encoder.set_front_facing_winding(flip_cull ? M::Winding::Clockwise : M::Winding::CounterClockwise)
      encoder.set_cull_mode(material.double_sided? ? M::CullMode::None : M::CullMode::Back)
      zeros = zero_vertices_3d({draw.mesh.vertex_count, batch.size * 4}.max)
      streams.each_with_index do |stream, location|
        encoder.set_vertex_buffer_offset_at_index(stream.try(&.handle) || zeros, 0_u64, VERTEX_BUFFER_BASE_3D + location)
      end
      if inst = instance_matrices
        encoder.set_vertex_buffer_offset_at_index(inst[0], inst[1], INSTANCE_BUFFER_SLOT_3D)
      else
        encoder.set_vertex_buffer_offset_at_index(zeros, 0_u64, INSTANCE_BUFFER_SLOT_3D)
      end
      bindings = Graphics::Shaders::Mesh3D::BINDINGS
      buffer, offset = uniforms
      encoder.set_vertex_buffer_offset_at_index(buffer, offset, bindings["draw"].to_u64)
      encoder.set_fragment_buffer_offset_at_index(buffer, offset, bindings["draw"].to_u64)
      if values = parameters
        encoder.set_vertex_buffer_offset_at_index(values[0], values[1], PARAMETER_BINDING_3D)
        encoder.set_fragment_buffer_offset_at_index(values[0], values[1], PARAMETER_BINDING_3D)
      end
      base = bindings["base"].to_u64
      encoder.set_fragment_texture_at_index(texture.handle, base)
      encoder.set_fragment_sampler_state_at_index(sampler_3d(material.sampler.for_levels(texture.levels)), base)
      encoder.set_fragment_texture_at_index(@active_scene_depth_3d.not_nil!.handle, bindings["sceneDepthImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, bindings["sceneDepthImage"].to_u64)
      maps.each_with_index do |(map, settings), index|
        slot = bindings[PHYSICAL_MAPS_3D[index]].to_u64
        samp = sampler_3d(settings.for_levels(map.levels))
        encoder.set_vertex_texture_at_index(map.handle, slot)
        encoder.set_vertex_sampler_state_at_index(samp, slot)
        encoder.set_fragment_texture_at_index(map.handle, slot)
        encoder.set_fragment_sampler_state_at_index(samp, slot)
      end
      # Textures this renderer does not fill yet read white, so a program
      # that declares them never samples an unbound slot.
      RESERVED_TEXTURES_3D.each do |slot|
        encoder.set_fragment_texture_at_index(blank.handle, slot)
        encoder.set_fragment_sampler_state_at_index(@nearest, slot)
      end
      if baked = lightmap
        slot = bindings["lightmapImage"].to_u64
        encoder.set_fragment_texture_at_index(baked[0].handle, slot)
        encoder.set_fragment_sampler_state_at_index(sampler_3d(baked[1].for_levels(baked[0].levels)), slot)
      end
      morph_slot = bindings["morphTargetsImage"].to_u64
      encoder.set_vertex_texture_at_index((morph_targets || blank).handle, morph_slot)
      encoder.set_vertex_sampler_state_at_index(@nearest, morph_slot)
      encoder.draw_indexed_primitives_index_count_index_type_index_buffer_index_buffer_offset_instance_count(
        M::PrimitiveType::Triangle, draw.mesh.indices.size.to_u64, M::IndexType::UInt32, indices.handle, 0_u64, batch.size.to_u64)
    end

    PHYSICAL_MAPS_3D     = {"metallicRoughnessMap", "normalMap", "occlusionMap", "emissiveMap"}
    PARAMETER_BINDING_3D = 9_u64

    # The fragment texture slots the 3D programs declare beyond the ones
    # `#draw_3d` and `#bind_frame_textures_3d` fill, which read white.
    RESERVED_TEXTURES_3D = Graphics::Shaders::Mesh3D::HLSL_REGISTERS.compact_map do |(name, kind, _, _)|
      next unless kind == :srv
      next if {"base", "sceneDepthImage", "shadowImage", "specularImage", "probeVolumeImage", "clusterDataImage",
               "morphTargetsImage", "reflectionProbeImage", "clusterGridImage"}.includes?(name) ||
              PHYSICAL_MAPS_3D.includes?(name)
      Graphics::Shaders::Mesh3D::BINDINGS[name].to_u64
    end.uniq!.sort!

    # A zero-filled buffer at least *vertices* × 16 bytes long, which stands
    # in for the vertex streams a mesh lacks.
    private def zero_vertices_3d(vertices : Int32) : M::Buffer
      needed = {vertices, 1}.max * 16
      if (existing = @zero_vertices_3d) && @zero_vertices_size_3d >= needed
        return existing
      end
      size = ::Math.pw2ceil(needed)
      buffer = @device.new_buffer(size.to_u64)
      buffer.write(Bytes.new(size))
      # Encoded commands keep the previous buffer alive until they complete.
      @zero_vertices_3d.try(&.close)
      @zero_vertices_size_3d = size
      @zero_vertices_3d = buffer
    end

    private alias EdgeShaders = Graphics::Shaders::Edges3D
    private alias SsaoShaders = Graphics::Shaders::Ssao3D

    # Draws the edge lines in phase 1 of `#render_3d`; *uniforms* is the
    # packed `EdgeUniforms` block.
    def draw_edges_3d(encoder : M::RenderCommandEncoder, format : Graphics::ColorFormat, uniforms : Bytes, samples : Int32 = 1) : Nil
      pipeline = @edge_pipelines_3d[{format, samples}] ||= screen_pipeline_3d(EdgeShaders::EDGES_VERTEX, EdgeShaders::EDGES_FRAGMENT,
        Device.color_pixel_format(format), blend: true, samples: samples)
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_cull_mode(M::CullMode::None)
      bind_screen_texture_3d(encoder, @active_depth_3d.not_nil!, EdgeShaders::BINDINGS["depthImage"])
      encoder.fragment_bytes(uniforms, EdgeShaders::BINDINGS["edges"].to_u64)
      encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
    end

    # Computes raw horizon ambient occlusion into `@active_ssao_3d` in phase 3;
    # *uniforms* is the packed `SsaoUniforms` block.
    def draw_ssao_raw_3d(encoder : M::RenderCommandEncoder, uniforms : Bytes) : Nil
      pipeline = @ssao_raw_pipeline_3d ||= screen_pipeline_3d(SsaoShaders::SSAO_VERTEX, SsaoShaders::SSAO_FRAGMENT,
        M::PixelFormat::RGBA8Unorm, blend: false)
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_cull_mode(M::CullMode::None)
      bind_screen_texture_3d(encoder, @active_depth_3d.not_nil!, SsaoShaders::BINDINGS["depthImage"])
      encoder.fragment_bytes(uniforms, SsaoShaders::BINDINGS["ssao"].to_u64)
      encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
    end

    # Blurs raw AO bilaterally and darkens the color attachment in phase 1.
    def draw_ssao_blur_3d(encoder : M::RenderCommandEncoder, format : Graphics::ColorFormat, uniforms : Bytes, samples : Int32 = 1) : Nil
      pipeline = @ssao_blur_pipelines_3d[{format, samples}] ||= screen_pipeline_3d(SsaoShaders::SSAO_VERTEX, SsaoShaders::SSAO_BLUR_FRAGMENT,
        Device.color_pixel_format(format), blend: true, samples: samples)
      encoder.set_render_pipeline_state(pipeline)
      encoder.set_cull_mode(M::CullMode::None)
      bind_screen_texture_3d(encoder, @active_depth_3d.not_nil!, SsaoShaders::BINDINGS["depthImage"])
      bind_screen_texture_3d(encoder, @active_ssao_3d.not_nil!, SsaoShaders::BINDINGS["aoImage"])
      encoder.fragment_bytes(uniforms, SsaoShaders::BINDINGS["ssao"].to_u64)
      encoder.draw_primitives_vertex_start_vertex_count(M::PrimitiveType::Triangle, 0_u64, 3_u64)
    end

    # A full-screen pass pipeline from generated entries, optionally blending
    # premultiplied output over the color attachment, for *samples* per pixel.
    private def screen_pipeline_3d(vertex, fragment, pixel_format : M::PixelFormat, blend : Bool, samples : Int32 = 1) : M::RenderPipelineState
      M.autoreleasepool do
        descriptor = M::RenderPipelineDescriptor.new
        raster_samples_3d(descriptor, samples)
        descriptor.vertex_function = @device.new_library(metal_source(vertex)).new_function(vertex.metal_function)
        descriptor.fragment_function = @device.new_library(metal_source(fragment)).new_function(fragment.metal_function)
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = pixel_format
        if blend
          attachment.blending_enabled = true
          attachment.source_rgb_blend_factor = M::BlendFactor::One
          attachment.source_alpha_blend_factor = M::BlendFactor::One
          attachment.destination_rgb_blend_factor = M::BlendFactor::OneMinusSourceAlpha
          attachment.destination_alpha_blend_factor = M::BlendFactor::OneMinusSourceAlpha
        end
        @device.new_render_pipeline(descriptor)
      end
    end

    private def bind_screen_texture_3d(encoder : M::RenderCommandEncoder, texture : Texture, binding : Int32) : Nil
      encoder.set_fragment_texture_at_index(texture.handle, binding.to_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, binding.to_u64)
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

    # A 4-slot ring of shared buffers for the per-draw uniform blocks of a
    # pass, so consecutive in-flight passes never overwrite each other or
    # allocate new MTLBuffers every frame.
    @uniform_ring_3d = [] of Tuple(M::Buffer, Int32, M::CommandBuffer?)
    @uniform_cursor_3d = 0
    @active_uniform_slot_3d : Int32? = nil

    # Copies *bytes* (blocks laid out at `UNIFORM_ALIGNMENT_3D` offsets) into
    # the next ring slot for the pass `#render_3d` encodes next.
    def stage_uniforms_3d(bytes : Bytes) : M::Buffer
      raise ArgumentError.new("No 3D uniforms to stage") if bytes.empty?
      slot = @uniform_cursor_3d
      @uniform_cursor_3d = (@uniform_cursor_3d + 1) & 3
      buffer = if slot < @uniform_ring_3d.size
                 old, capacity, last = @uniform_ring_3d[slot]
                 if last && !last.closed?
                   status = last.status
                   last.wait_until_completed unless status.completed? || status.error?
                 end
                 if capacity >= bytes.size
                   @uniform_ring_3d[slot] = {old, capacity, nil}
                   old
                 else
                   old.close
                   capacity = {bytes.size, capacity * 2}.max
                   fresh = @device.new_buffer(capacity.to_u64)
                   @uniform_ring_3d[slot] = {fresh, capacity, nil}
                   fresh
                 end
               else
                 capacity = {bytes.size, 262_144}.max
                 fresh = @device.new_buffer(capacity.to_u64)
                 @uniform_ring_3d << {fresh, capacity, nil}
                 slot = @uniform_ring_3d.size - 1
                 fresh
               end
      buffer.write(bytes)
      @active_uniform_slot_3d = slot
      buffer
    end

    # Binds the shadow atlas, specular environment, SH9 probe volume,
    # Forward+ extra-light table, reflection probe, and cluster grid lookup
    # shared by every draw of a pass.
    def bind_frame_textures_3d(encoder, shadow : Texture, specular : Texture,
                               probe_volume : Texture? = nil, cluster_data : Texture? = nil,
                               *, reflection_probe : Texture? = nil, cluster_grid : Texture? = nil) : Nil
      bindings = Graphics::Shaders::Mesh3D::BINDINGS
      repeat_u = sampler_3d(Graphics::Sampler3D.new(wrap_u: :repeat))
      encoder.set_fragment_texture_at_index(shadow.handle, bindings["shadowImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, bindings["shadowImage"].to_u64)
      encoder.set_fragment_texture_at_index(specular.handle, bindings["specularImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(repeat_u, bindings["specularImage"].to_u64)
      encoder.set_fragment_texture_at_index((probe_volume || shadow).handle, bindings["probeVolumeImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, bindings["probeVolumeImage"].to_u64)
      encoder.set_fragment_texture_at_index((cluster_data || shadow).handle, bindings["clusterDataImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, bindings["clusterDataImage"].to_u64)
      encoder.set_fragment_texture_at_index((reflection_probe || specular).handle, bindings["reflectionProbeImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(repeat_u, bindings["reflectionProbeImage"].to_u64)
      encoder.set_fragment_texture_at_index((cluster_grid || shadow).handle, bindings["clusterGridImage"].to_u64)
      encoder.set_fragment_sampler_state_at_index(@nearest, bindings["clusterGridImage"].to_u64)
    end

    private def make_3d_shader(source : String, fragment : String, format : Graphics::ColorFormat, samples : Int32,
                               *, vertex : Graphics::Vertex3D? = nil) : Shader3D
      check
      M.autoreleasepool do
        library = @device.new_library(source)
        descriptor = M::RenderPipelineDescriptor.new
        raster_samples_3d(descriptor, samples)
        descriptor.vertex_function = vertex ? custom_vertex_function_3d(vertex) : vertex_function_3d
        descriptor.fragment_function = library.new_function(fragment)
        descriptor.vertex_descriptor = vertex_descriptor_3d
        attachment = descriptor.color_attachments.object_at_indexed_subscript(0_u64)
        attachment.pixel_format = Device.color_pixel_format(format)
        descriptor.depth_attachment_pixel_format = M::PixelFormat::Depth32Float
        opaque = @device.new_render_pipeline(descriptor)
        blended = nil.as(M::RenderPipelineState?)
        additive = nil.as(M::RenderPipelineState?)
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
          attachment.source_rgb_blend_factor = M::BlendFactor::DestinationColor
          attachment.destination_rgb_blend_factor = M::BlendFactor::Zero
          attachment.source_alpha_blend_factor = M::BlendFactor::Zero
          attachment.destination_alpha_blend_factor = M::BlendFactor::One
          multiply = @device.new_render_pipeline(descriptor)
          Shader3D.new(self, opaque, blended, additive, multiply, format)
        rescue error
          additive.try(&.close)
          blended.try(&.close)
          opaque.close
          raise error
        end
      end
    end

    private def custom_vertex_function_3d(vertex : Graphics::Vertex3D) : M::Function
      @custom_vertex_functions_3d[vertex] ||= @device.new_library(metal_source(vertex)).new_function(vertex.metal_function)
    end

    # Sets the pipeline's rasterization sample count, which must match its
    # attachments' (metal.cr does not wrap `rasterSampleCount`).
    private def raster_samples_3d(descriptor : M::RenderPipelineDescriptor, samples : Int32) : Nil
      descriptor.send("setRasterSampleCount:", Nil, samples.to_u64) if samples > 1
    end

    private def msaa_color_3d(width : Int32, height : Int32, samples : Int32, format : Graphics::ColorFormat) : Texture
      key = {width, height, samples, format}
      if existing = @msaa_colors_3d[key]?
        return existing
      end
      if @msaa_colors_3d.size >= 4
        oldest = @msaa_colors_3d.first_key
        @msaa_colors_3d.delete(oldest).try(&.close)
      end
      pixel_format = Device.color_pixel_format(format)
      @msaa_colors_3d[key] = make_msaa_texture_3d(width, height, samples, pixel_format)
    end

    private def msaa_depth_3d(width : Int32, height : Int32, samples : Int32) : Texture
      key = {width, height, samples}
      if existing = @msaa_depths_3d[key]?
        return existing
      end
      if @msaa_depths_3d.size >= 4
        oldest = @msaa_depths_3d.first_key
        @msaa_depths_3d.delete(oldest).try(&.close)
      end
      @msaa_depths_3d[key] = make_msaa_texture_3d(width, height, samples, M::PixelFormat::Depth32Float)
    end

    # A multisampled render-target-only texture; passes resolve it rather than sample it.
    private def make_msaa_texture_3d(width : Int32, height : Int32, samples : Int32, pixel_format : M::PixelFormat) : Texture
      descriptor = M::TextureDescriptor.new
      descriptor.texture_type = M::TextureType::Type2DMultisample
      descriptor.width = width.to_u64
      descriptor.height = height.to_u64
      descriptor.sample_count = samples.to_u64
      descriptor.pixel_format = pixel_format
      descriptor.storage_mode = M::StorageMode::Private
      descriptor.usage = M::TextureUsage::RenderTarget
      Texture.new(self, @device.new_texture(descriptor), width, height)
    end

    private def vertex_function_3d : M::Function
      @vertex_function_3d ||= begin
        entry = Graphics::Shaders::Mesh3D::MESH3D_VERTEX
        @device.new_library(metal_source(entry)).new_function(entry.metal_function)
      end
    end

    private def vertex_descriptor_3d : M::VertexDescriptor
      descriptor = M::VertexDescriptor.new
      VERTEX_STRIDES_3D.each_with_index do |stride, location|
        attribute = descriptor.attributes.object_at_indexed_subscript(location.to_u64)
        attribute.format = VERTEX_FORMATS_3D[location]
        attribute.offset = 0_u64
        attribute.buffer_index = VERTEX_BUFFER_BASE_3D + location
        layout = descriptor.layouts.object_at_indexed_subscript(VERTEX_BUFFER_BASE_3D + location)
        layout.stride = stride
        layout.step_function = M::VertexStepFunction::PerVertex
        layout.step_rate = 1_u64
      end
      # Per-instance model matrix columns (locations 10..13) packed in one 64-byte stride buffer.
      4.times do |col|
        attribute = descriptor.attributes.object_at_indexed_subscript((10 + col).to_u64)
        attribute.format = M::VertexFormat::Float4
        attribute.offset = (col * 16).to_u64
        attribute.buffer_index = INSTANCE_BUFFER_SLOT_3D
      end
      inst_layout = descriptor.layouts.object_at_indexed_subscript(INSTANCE_BUFFER_SLOT_3D)
      inst_layout.stride = 64_u64
      inst_layout.step_function = M::VertexStepFunction::PerInstance
      inst_layout.step_rate = 1_u64
      descriptor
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

    # No depth test and no depth writes, so the Overdraw debug view counts
    # every fragment.
    private def overdraw_depth_state_3d : M::DepthStencilState
      @overdraw_depth_state_3d ||= make_depth_state_3d(false, M::CompareFunction::Always)
    end

    private def make_depth_state_3d(write : Bool, compare = M::CompareFunction::Less) : M::DepthStencilState
      descriptor = M::DepthStencilDescriptor.new
      descriptor.depth_compare_function = compare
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
      @overdraw_depth_state_3d.try(&.close)
      @depth_textures_3d.each_value(&.close)
      @depth_textures_3d.clear
      @scene_depth_textures_3d.each_value(&.close)
      @scene_depth_textures_3d.clear
      @dummy_depth_texture_3d.try(&.close)
      @dummy_depth_texture_3d = nil
      @msaa_colors_3d.each_value(&.close)
      @msaa_colors_3d.clear
      @msaa_depths_3d.each_value(&.close)
      @msaa_depths_3d.clear
      @uniform_ring_3d.each { |(buffer, _, _)| buffer.close }
      @uniform_ring_3d.clear
      @vertex_function_3d.try(&.close)
      @vertex_function_3d = nil
      @custom_vertex_functions_3d.each_value(&.close)
      @custom_vertex_functions_3d.clear
      @zero_vertices_3d.try(&.close)
      @zero_vertices_3d = nil
      @zero_vertices_size_3d = 0
      @samplers_3d.each_value(&.close)
      @material_shaders_3d.each_value(&.close)
      @material_shaders_3d.clear
    end
  end
end
