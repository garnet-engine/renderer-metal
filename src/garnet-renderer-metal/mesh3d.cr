module Garnet::Metal
  alias Shader3D = Execution::Shader3D

  class Renderer
    @batch_pool = Graphics::DrawBatch3D::Pool.new
    @prepared_3d = [] of Tuple(
      Graphics::DrawBatch3D,
      Execution::Buffer,
      Execution::Buffer,
      Execution::Buffer?,
      Execution::Buffer?,
      Execution::Buffer?,
      NativeTexture,
      Execution::Buffer?,
      Execution::Buffer?,
      Array(Tuple(Execution::Texture, Graphics::Sampler3D)),
    )
    @stage_batches_3d = [] of Graphics::DrawBatch3D
    @empty_bound_shadow = Array(Float32).new(Graphics::Environment3D::MAX_LIGHTS * 24, 0_f32)
    @empty_cascade_shadow = Array(Float32).new(60, 0_f32)

    private def supports_transient_3d? : Bool
      true
    end

    private def render_scene_3d(frame : Graphics::Frame3D) : Graphics::Texture
      frame_output(frame.target) { |destination| render_scene_3d_into(frame, destination) }
    end

    private def render_scene_3d_into(frame : Graphics::Frame3D, destination : Graphics::Texture?) : Graphics::Texture
      shadow_image, bound, cascades = shadow_inputs_3d(frame)
      shadow = frame.shadow.try { |settings| {settings, shadow_image} }
      render_3d(frame, frame.target, frame.view_projection, clear: frame.clear,
        environment: frame.environment, eye: frame.eye, shadow: shadow, output: frame.output, shadow_atlas: {shadow_image, bound},
        outline_scale: frame.outline_scale, edges: frame.edges.try { |edges| {edges, frame.inverse_view_projection} },
        ssao: frame.ssao.try { |ssao| {ssao, frame.inverse_view_projection} },
        clip_plane: frame.clip_plane_uniform, flip_cull: frame.flip_cull?,
        cascade_shadow: cascades, destination: destination)
    end

    # The source defines mesh3d_fragment(Mesh3DVertex [[stage_in]]) and returns float4.
    def compile_3d_shader(fragment_source : String, *, format = Graphics::ColorFormat::RGBA8) : Shader3D
      check
      @device.compile_3d_shader(fragment_source, format: format)
    end

    def render_3d(draws : Enumerable(Graphics::Draw3D), target : Graphics::RenderTarget,
                  view_projection : Garnet::Math::Mat4, clear : Garnet::Color = Garnet::Color.new(0_f32, 0_f32, 0_f32, 0_f32),
                  shader : Shader3D? = nil, environment : Graphics::Environment3D = Graphics::Environment3D::DEFAULT,
                  eye : Garnet::Math::Vec3 = Garnet::Math::Vec3.new,
                  shadow : Tuple(Graphics::Shadow3D, Graphics::Texture)? = nil, output = Graphics::Output3D::Color,
                  shadow_atlas : Tuple(Graphics::Texture, Array(Float32))? = nil, outline_scale : Number = 1_f32,
                  edges : Tuple(Graphics::Edges3D, Garnet::Math::Mat4)? = nil,
                  ssao : Tuple(Graphics::SSAO3D, Garnet::Math::Mat4)? = nil,
                  clip_plane : StaticArray(Float32, 4) = StaticArray[0_f32, 0_f32, 0_f32, 0_f32],
                  flip_cull : Bool = false,
                  cascade_shadow : Array(Float32)? = nil,
                  destination : Graphics::Texture? = nil) : Graphics::Texture
      check
      raise ArgumentError.new("3D camera matrix must be finite") unless view_projection.all?(&.finite?)
      outline_scale = outline_scale.to_f32
      raise ArgumentError.new("Expected a finite nonnegative 3D outline scale") unless outline_scale.finite? && outline_scale >= 0
      render_scope do
        mark = transient_targets.checkpoint
        begin
          edges = nil unless output.color?
          ssao = nil unless output.color?
          # Passes are encoded one after another, never nested, so they can
          # share the batches (done with once a pass is encoded).
          batches = Graphics::DrawBatch3D.collect(resolve_draws_3d(draws), @batch_pool)
          needs_scene_depth = output.color? && batches.any? { |b| b.draw.material.reads_scene_depth? }
          inv_vp = if needs_scene_depth
                     view_projection.inverse? || raise ArgumentError.new("Scene depth sampling needs an invertible camera")
                   else
                     view_projection.inverse? || Garnet::Math::Mat4.identity
                   end
          phases = (edges || ssao || needs_scene_depth) ? Graphics::DrawBatch3D.edge_phases(batches) : {batches, [] of Graphics::DrawBatch3D}
          # Materials without physical maps (most) share one list of blanks.
          blank_maps = nil
          prepared = @prepared_3d
          prepared.clear
          stage_batches = @stage_batches_3d
          stage_batches.clear
          {phases[0], phases[1]}.each do |phase_batches|
            phase_batches.each do |batch|
              draw = batch.draw
              mesh = draw.mesh
              joints = draw.skin.try { |pose| upload(pose.binding.joints, @floats) }
              weights = draw.skin.try { |pose| upload(pose.binding.weights, @floats) }
              maps = if draw.material.physical_maps.all?(&.nil?) && (blank = blank_maps)
                       blank
                     else
                       built = draw.material.physical_maps.map { |map| {prepare(map.try(&.texture) || Graphics::Drawing.white).handle,
                                                                       map.try(&.sampler) || Graphics::Sampler3D.new} }.to_a
                       blank_maps = built if draw.material.physical_maps.all?(&.nil?)
                       built
                     end
              prepared << {batch, upload(mesh.positions, @floats), upload(mesh.indices, @indices),
                           mesh.uvs.try { |uvs| upload(uvs, @floats) }, mesh.normals.try { |normals| upload(normals, @floats) },
                           mesh.colors.try { |colors| upload(colors, @floats) },
                           prepare(draw.material.texture || Graphics::Drawing.white), joints, weights, maps}
              stage_batches << batch
            end
          end
          lighting = environment.uniforms(eye)
          probe = environment.diffuse_probe_uniforms
          spots = environment.spot_uniforms
          scene_env = environment.scene_uniforms
          specular = prepare(environment.specular_environment.try(&.texture) || Graphics::Drawing.white)
          shadow_texture = prepare(shadow_atlas.try(&.[0]) || shadow.try(&.[1]) || Graphics::Drawing.white)
          bound = shadow_atlas.try(&.[1]) || @empty_bound_shadow
          raise ArgumentError.new("Invalid bound shadow uniform extent") unless bound.size == Graphics::Environment3D::MAX_LIGHTS * 24
          cascades = cascade_shadow || @empty_cascade_shadow
          raise ArgumentError.new("Invalid cascade shadow uniform extent") unless cascades.size == 60
          shadow_matrix = shadow.try(&.[0].shader_transform) || Garnet::Math::Mat4.identity
          shadow_params = StaticArray[shadow.try(&.[0].bias) || 0_f32, shadow.try(&.[0].strength) || 0_f32,
            output.value.to_f32, shadow.try(&.[0].shader_mode) || 0_f32]
          palette, palette_offsets = @device.stage_palettes_3d(stage_batches)
          split = phases[0].size
          dest_handle = destination.try { |value| prepare(value).handle }
          handle = @device.render_3d(target.width, target.height, clear, target.format, edges: !edges.nil?, ssao: !ssao.nil?,
            scene_depth: needs_scene_depth, destination: dest_handle) do |encoder, phase|
            if phase == 3
              style, inverse = ssao.not_nil!
              settings = style.settings
              values = StaticArray[eye.x, eye.y, eye.z, style.samples.to_f32,
                settings[0], settings[1], settings[2], settings[3],
                1_f32 / target.width, 1_f32 / target.height, 0_f32, 0_f32]
              @device.draw_ssao_raw_3d(encoder, inverse, values)
              next
            end
            if phase == 1
              if ao = ssao
                style, inverse = ao
                settings = style.settings
                values = StaticArray[eye.x, eye.y, eye.z, style.samples.to_f32,
                  settings[0], settings[1], settings[2], settings[3],
                  1_f32 / target.width, 1_f32 / target.height, 0_f32, 0_f32]
                @device.draw_ssao_blur_3d(encoder, target.format, inverse, values)
              end
              if edge = edges
                style, inverse = edge
                eye_at = eye
                settings = style.settings(outline_scale)
                color = style.premultiplied
                values = StaticArray[eye_at.x, eye_at.y, eye_at.z, style.depth_step, settings[0], settings[1], settings[2], settings[3],
                  color[0], color[1], color[2], color[3], 1_f32 / target.width, 1_f32 / target.height, 0_f32, 0_f32]
                @device.draw_edges_3d(encoder, target.format, inverse, values)
              end
              next
            end
            encoder.fragment_bytes(Bytes.new(lighting.to_unsafe.as(UInt8*), lighting.size * sizeof(Float32)), 3_u64)
            encoder.fragment_bytes(Bytes.new(probe.to_unsafe.as(UInt8*), probe.size * sizeof(Float32)), 8_u64)
            encoder.fragment_bytes(Bytes.new(spots.to_unsafe.as(UInt8*), spots.size * sizeof(Float32)), 9_u64)
            encoder.fragment_bytes(Bytes.new(bound.to_unsafe.as(UInt8*), bound.size * sizeof(Float32)), 10_u64)
            encoder.fragment_bytes(Bytes.new(clip_plane.to_unsafe.as(UInt8*), 16), 11_u64)
            encoder.fragment_bytes(Bytes.new(inv_vp.to_unsafe.as(UInt8*), 64), 12_u64)
            encoder.fragment_bytes(Bytes.new(cascades.to_unsafe.as(UInt8*), cascades.size * sizeof(Float32)), 14_u64)
            encoder.fragment_bytes(Bytes.new(scene_env.to_unsafe.as(UInt8*), 32), 15_u64)
            @device.bind_shadow_3d(encoder, shadow_texture.handle, shadow_matrix, shadow_params)
            @device.bind_specular_3d(encoder, specular.handle)
            prepared.each_with_index do |(batch, positions, indices, uvs, normals, colors, texture, joints, weights, maps), i|
              next if (phase == 0) != (i < split)
              range = palette_offsets[i].try { |offset| {palette.not_nil!, offset} }
              sd_params = StaticArray[1_f32 / target.width, 1_f32 / target.height, batch.draw.material.soft_depth, -1_f32]
              @device.draw_3d(encoder, positions, indices, uvs, normals, colors, texture.handle, texture.info.alpha_mode.premultiplied?,
                batch, view_projection, shader, output, joints, weights, maps, target.format, range,
                {output.depth? ? 0_f32 : outline_scale, 2_f32 / target.width, 2_f32 / target.height},
                flip_cull: flip_cull, scene_depth_params: sd_params)
            end
          end
          prepared.clear
          stage_batches.clear
          return destination if destination
          info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
            alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
          texture(track(handle, info))
        ensure
          @prepared_3d.clear
          @stage_batches_3d.clear
          transient_targets.release_since(mark)
        end
      end
    end
  end
end
