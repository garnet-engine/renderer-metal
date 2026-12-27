module Garnet::Metal
  alias Shader3D = Execution::Shader3D

  class Renderer
    @batch_pool = Graphics::DrawBatch3D::Pool.new
    @prepared_3d = [] of Tuple(
      Graphics::DrawBatch3D,
      StaticArray(Execution::Buffer?, 10),
      Execution::Buffer,
      NativeTexture,
      Array(Tuple(Execution::Texture, Graphics::Sampler3D)),
      Int32,
      Int32?,
      Int32?,
      Execution::Texture?,
    )
    @uniforms_3d = Graphics::Mesh3DUniforms.new
    @uniform_bytes_3d = IO::Memory.new
    @empty_bound_shadow = Array(Float32).new(Graphics::Environment3D::UNIFORM_MAX_LIGHTS * 24, 0_f32)
    @empty_cascade_shadow = Array(Float32).new(60, 0_f32)

    private def supports_transient_3d? : Bool
      true
    end

    # Pads *io* to the next uniform-buffer offset alignment and returns that offset.
    private def align_3d(io : IO::Memory) : Int32
      alignment = Execution::Device::UNIFORM_ALIGNMENT_3D
      ((alignment - io.pos % alignment) % alignment).times { io.write_byte(0_u8) }
      io.pos.to_i32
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
        cascade_shadow: cascades, destination: destination, msaa: frame.msaa, debug_view: frame.debug_view,
        pass_name: @timed_pass || frame.profile_label || pass_name_3d(frame),
        previous_view_projection: frame.previous_view_projection,
        probe_volume: frame.probe_volume,
        reflection_probe: frame.active_reflection_probe,
        cluster_grid: frame.cluster_grid)
    end

    # The GPU timing name of *frame*'s own passes.
    private def pass_name_3d(frame : Graphics::Frame3D) : String
      if frame.output.mask?
        "outline"
      elsif frame.clip_plane
        "reflection"
      else
        "scene"
      end
    end

    def render_3d(draws : Enumerable(Graphics::Draw3D), target : Graphics::RenderTarget,
                  view_projection : Garnet::Math::Mat4, clear : Garnet::Color = Garnet::Color.new(0_f32, 0_f32, 0_f32, 0_f32),
                  environment : Graphics::Environment3D = Graphics::Environment3D::DEFAULT,
                  eye : Garnet::Math::Vec3 = Garnet::Math::Vec3.new,
                  shadow : Tuple(Graphics::Shadow3D, Graphics::Texture)? = nil, output = Graphics::Output3D::Color,
                  shadow_atlas : Tuple(Graphics::Texture, Array(Float32))? = nil, outline_scale : Number = 1_f32,
                  edges : Tuple(Graphics::Edges3D, Garnet::Math::Mat4)? = nil,
                  ssao : Tuple(Graphics::SSAO3D, Garnet::Math::Mat4)? = nil,
                  clip_plane : StaticArray(Float32, 4) = StaticArray[0_f32, 0_f32, 0_f32, 0_f32],
                  flip_cull : Bool = false,
                  cascade_shadow : Array(Float32)? = nil,
                  destination : Graphics::Texture? = nil, msaa : Int32 = 1,
                  debug_view : Graphics::DebugView3D = Graphics::DebugView3D::Lit,
                  pass_name : String? = "scene",
                  previous_view_projection : Garnet::Math::Mat4? = nil,
                  probe_volume : Graphics::ProbeVolume3D? = nil,
                  reflection_probe : Graphics::ReflectionProbe3D? = nil,
                  cluster_grid : Graphics::ClusterGrid3D? = nil) : Graphics::Texture
      check
      debug_view = Graphics::DebugView3D::Lit unless output.color?
      unless Graphics::RenderTarget::MSAA_COUNTS.includes?(msaa)
        raise ArgumentError.new("MSAA sample count must be 1, 2, 4 or 8")
      end
      # Depth, velocity and normal-roughness frames never multisample.
      samples = (output.depth? || output.velocity? || output.normal_roughness?) ? 1 : @device.supported_msaa_3d(msaa)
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
          batches = Graphics::DrawBatch3D.collect(resolve_draws_3d(draws), @batch_pool,
            max_instances: Graphics::DrawBatch3D::STORAGE_MAX_INSTANCES)
          needs_scene_depth = output.color? && batches.any?(&.draw.material.reads_scene_depth?)
          inv_vp = if needs_scene_depth
                     view_projection.inverse? || raise ArgumentError.new("Scene depth sampling needs an invertible camera")
                   else
                     view_projection.inverse? || Garnet::Math::Mat4.identity
                   end
          phases = (edges || ssao || needs_scene_depth) ? Graphics::DrawBatch3D.edge_phases(batches) : {batches, [] of Graphics::DrawBatch3D}
          lighting = environment.uniforms(eye)
          specular = prepare(environment.specular_environment.try(&.texture) || Graphics::Drawing.white)
          refl_probe_tex = prepare(reflection_probe.try(&.environment) || Graphics::Drawing.white)
          shadow_texture = prepare(shadow_atlas.try(&.[0]) || shadow.try(&.[1]) || Graphics::Drawing.white)
          probe_texture = prepare(probe_volume.try(&.atlas_texture) || Graphics::Drawing.white)
          cluster_texture = prepare(environment.extra_lights_texture || Graphics::Drawing.white)
          cluster_grid_tex = prepare(
            (environment.extra_light_count > 0 && cluster_grid && cluster_grid.light_count > 0) ? cluster_grid.atlas_texture : Graphics::Drawing.white
          )
          bound = shadow_atlas.try(&.[1]) || @empty_bound_shadow
          raise ArgumentError.new("Invalid bound shadow uniform extent") unless bound.size == Graphics::Environment3D::UNIFORM_MAX_LIGHTS * 24
          cascades = cascade_shadow || @empty_cascade_shadow
          raise ArgumentError.new("Invalid cascade shadow uniform extent") unless cascades.size == 60
          shadow_params = StaticArray[shadow.try(&.[0].bias) || 0_f32, shadow.try(&.[0].strength) || 0_f32,
            output.value.to_f32, shadow.try(&.[0].shader_mode) || 0_f32]
          uniforms = @uniforms_3d.frame(view_projection: view_projection, environment: lighting,
            probe: environment.diffuse_probe_uniforms, spots: environment.spot_uniforms, bound_shadows: bound,
            cascade_shadows: cascades, scene_env: environment.scene_uniforms,
            shadow_view: shadow.try(&.[0].shader_transform) || Garnet::Math::Mat4.identity, shadow: shadow_params,
            clip_plane: clip_plane, inverse_view_projection: inv_vp, shadow_bottom_up: false, debug_view: debug_view,
            previous_view_projection: previous_view_projection, probe_volume: probe_volume,
            extra_light_count: environment.extra_light_count, reflection_probe: reflection_probe,
            cluster_grid: cluster_grid)
          staged = @uniform_bytes_3d
          staged.clear
          # Materials without physical maps (most) share one list of blanks.
          blank_maps = nil
          prewarm_textures_3d(phases)
          raise AbortedError.new if aborted?
          prepared = @prepared_3d
          prepared.clear
          {phases[0], phases[1]}.each do |phase_batches|
            phase_batches.each do |batch|
              draw = batch.draw
              mesh = draw.mesh
              material = draw.material
              maps = if material.physical_maps.all?(&.nil?) && (blank = blank_maps)
                       blank
                     else
                       built = material.physical_maps.map { |map| {prepare(map.try(&.texture) || Graphics::Drawing.white).handle,
                                                                   map.try(&.sampler) || Graphics::Sampler3D.new} }.to_a
                       blank_maps = built if material.physical_maps.all?(&.nil?)
                       built
                     end
              streams = StaticArray[upload(mesh.positions, @floats).as(Execution::Buffer?), mesh.uvs.try { |uvs| upload(uvs, @floats) },
                mesh.normals.try { |normals| upload(normals, @floats) },
                draw.skin.try { |pose| upload(pose.binding.joints, @floats) },
                draw.skin.try { |pose| upload(pose.binding.weights, @floats) },
                mesh.colors.try { |colors| upload(colors, @floats) },
                mesh.uv_set(1).try { |uvs| upload(uvs, @floats) },
                mesh.uv_set(2).try { |uvs| upload(uvs, @floats) },
                mesh.uv_set(3).try { |uvs| upload(uvs, @floats) },
                mesh.tangents.try { |tangents| upload(tangents, @floats) }]
              texture = prepare(material.texture || Graphics::Drawing.white)
              map_flags = StaticArray(Float32, 4).new { |index| material.physical_maps[index] ? 1_f32 : 0_f32 }
              no_outline = output.depth? || output.velocity? || output.normal_roughness?
              use_instance_buffer = batch.size > Graphics::DrawBatch3D::MAX_INSTANCES
              block = uniforms.draw(batch, uvs: !mesh.uvs.nil?, uv_sets: mesh.uv_set_count, normals: !mesh.normals.nil?, colors: !mesh.colors.nil?,
                premultiplied: texture.info.alpha_mode.premultiplied?, base_bottom_up: false, map_flags: map_flags,
                outline: StaticArray[no_outline ? 0_f32 : material.outline_pixels * outline_scale, 2_f32 / target.width,
                  2_f32 / target.height, material.outline_distance],
                scene_depth_params: StaticArray[1_f32 / target.width, 1_f32 / target.height, material.soft_depth, -1_f32],
                tangents: !mesh.tangents.nil?, instance_buffer: use_instance_buffer)
              offset = align_3d(staged)
              staged.write(block)
              parameter_offset = if (material.vertex || (output.color? && debug_view.lit? && material.program)) && (values = material.parameters)
                                   at = align_3d(staged)
                                   values.with_bytes { |bytes| staged.write(bytes) }
                                   at
                                 end
              instance_offset = if use_instance_buffer
                                  at = align_3d(staged)
                                  staged.write(batch.pack_instance_matrices)
                                  at
                                end
              morph_tex = mesh.morph_atlas_texture.try { |atlas| prepare(atlas).handle }
              prepared << {batch, streams, upload(mesh.indices, @indices), texture, maps, offset, parameter_offset, instance_offset, morph_tex}
            end
          end
          uniform_buffer = @device.stage_uniforms_3d(staged.to_slice) unless prepared.empty?
          split = phases[0].size
          dest_handle = destination.try { |value| prepare(value).handle }
          handle = @device.render_3d(target.width, target.height, clear, target.format, edges: !edges.nil?, ssao: !ssao.nil?,
            scene_depth: needs_scene_depth, destination: dest_handle, samples: samples, name: pass_name,
            wireframe: debug_view.wireframe?) do |encoder, phase|
            if phase == 3
              style, inverse = ssao.not_nil!
              @device.draw_ssao_raw_3d(encoder, style.uniforms(inverse, eye, target.width, target.height, -1_f32).bytes)
              next
            end
            if phase == 1
              style, inverse = ssao.not_nil!
              @device.draw_ssao_blur_3d(encoder, target.format, style.uniforms(inverse, eye, target.width, target.height, -1_f32).bytes, samples)
              next
            end
            if phase == 4
              style, inverse = edges.not_nil!
              block = style.uniforms(inverse, eye, outline_scale, target.width, target.height, -1_f32)
              @device.draw_edges_3d(encoder, target.format, block.bytes, samples)
              next
            end
            @device.bind_frame_textures_3d(encoder, shadow_texture.handle, specular.handle,
              probe_texture.handle, cluster_texture.handle,
              reflection_probe: refl_probe_tex.handle, cluster_grid: cluster_grid_tex.handle)
            prepared.each_with_index do |(batch, streams, indices, texture, maps, offset, parameter_offset, instance_offset, morph_tex), i|
              next if (phase == 0) != (i < split)
              # Auxiliary passes replace shading but keep the material silhouette.
              program = output.color? && debug_view.lit? ? batch.draw.material.program : nil
              vertex = batch.draw.material.vertex
              buffer = uniform_buffer.not_nil!
              @device.draw_3d(encoder, batch, @device.shader_3d(program, target.format, samples, vertex: vertex), streams, indices, texture.handle, maps,
                prepare(Graphics::Drawing.white).handle,
                batch.draw.material.lightmap.try { |lightmap| {prepare(lightmap.texture).handle, lightmap.sampler} },
                {buffer, offset.to_u64}, parameter_offset.try { |start| {buffer, start.to_u64} }, flip_cull: flip_cull,
                overdraw: debug_view.overdraw?, morph_targets: morph_tex,
                instance_matrices: instance_offset.try { |start| {buffer, start.to_u64} })
            end
          end
          prepared.clear
          return destination if destination
          info = Graphics::ImageInfo.new(target.width, target.height, color_space: Graphics::ColorSpace::Linear,
            alpha_mode: Graphics::AlphaMode::Premultiplied, format: target.format)
          texture(track(handle, info))
        ensure
          @prepared_3d.clear
          transient_targets.release_since(mark)
        end
      end
    end
  end
end
