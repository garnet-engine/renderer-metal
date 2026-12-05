require "spec"
require "../src/garnet-renderer-metal"

private alias GM = Garnet::Graphics

private def quad_mesh(*, tangents : Bool = false, morph : Bool = false) : GM::Mesh3D
  positions = GM::Stream(Float32).new([
    -1_f32, -1_f32, 0_f32,
    1_f32, -1_f32, 0_f32,
    1_f32, 1_f32, 0_f32,
    -1_f32, 1_f32, 0_f32,
  ])
  normals = GM::Stream(Float32).new([
    0_f32, 0_f32, 1_f32,
    0_f32, 0_f32, 1_f32,
    0_f32, 0_f32, 1_f32,
    0_f32, 0_f32, 1_f32,
  ])
  uvs = GM::Stream(Float32).new([
    0_f32, 0_f32,
    1_f32, 0_f32,
    1_f32, 1_f32,
    0_f32, 1_f32,
  ])
  indices = GM::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32])
  tan = tangents ? GM::Stream(Float32).new([
    1_f32, 0_f32, 0_f32, 1_f32,
    1_f32, 0_f32, 0_f32, 1_f32,
    1_f32, 0_f32, 0_f32, 1_f32,
    1_f32, 0_f32, 0_f32, 1_f32,
  ]) : nil
  morphs = morph ? [GM::MorphTarget3D.new(GM::Stream(Float32).new([
    0_f32, 0_f32, 0.5_f32,
    0_f32, 0_f32, 0.5_f32,
    0_f32, 0_f32, 0.5_f32,
    0_f32, 0_f32, 0.5_f32,
  ]))] : [] of GM::MorphTarget3D
  GM::Mesh3D.new(positions, indices, uvs: uvs, normals: normals, tangents: tan, morph_targets: morphs)
end

private def center_rgb(image : GM::Image) : Tuple(UInt8, UInt8, UInt8)
  px = image.width // 2
  py = image.height // 2
  off = py * image.row_stride + px * 4
  {image.pixels[off], image.pixels[off + 1], image.pixels[off + 2]}
end

describe "Garnet::Metal::Renderer Tier 1 Graphics" do
  it "exposes modern RendererFeatures and runs GPU compute shaders with storage readback" do
    renderer = Garnet::Metal::Renderer.new
    begin
      renderer.features.compute?.should be_true
      renderer.features.storage_buffers?.should be_true
      renderer.features.max_lights_per_view.should eq(256)
      renderer.features.max_instances_per_batch.should eq(4096)

      grid = GM::ClusterGrid3D.new(4, 4, 4)
      lights = [GM::Light3D.point(Garnet::Math::Vec3.new(0_f32, 0_f32, -5_f32), 20_f32)]
      pass, grid_buf, _index_buf = grid.build_compute_pass(
        lights, Garnet::Math::Mat4.identity, Garnet::Math::Mat4.perspective(1_f32, 1_f32, 0.1_f32, 100_f32),
        near: 0.1_f32, far: 100_f32
      )
      renderer.dispatch_compute(pass)
      bytes = renderer.readback_storage(grid_buf)
      bytes.size.should eq(grid_buf.byte_size)
      total_hits = (0...(bytes.size // 8)).sum do |idx|
        IO::ByteFormat::LittleEndian.decode(UInt32, bytes[idx * 8 + 4, 4]).to_i64
      end
      total_hits.should be > 0
    ensure
      renderer.close
    end
  end

  it "renders Forward+ extra lights beyond the 8 uniform light slots" do
    renderer = Garnet::Metal::Renderer.new
    begin
      mesh = quad_mesh
      # 8 zero-intensity lights in slots 0..7, then a bright red light in slot 12!
      lights = Array(GM::Light3D).new(16) do |idx|
        if idx == 12
          GM::Light3D.point(Garnet::Math::Vec3.new(0_f32, 0_f32, 2_f32), 10_f32,
            color: Garnet::Color.new(1_f32, 0_f32, 0_f32, 1_f32), intensity: 4_f32)
        else
          GM::Light3D.point(Garnet::Math::Vec3.new(50_f32, 50_f32, 50_f32), 1_f32, intensity: 0_f32)
        end
      end
      env = GM::Environment3D.new(ambient: Garnet::Color::BLACK, lights: lights)
      eye = Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
      vp = Garnet::Math::Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32) *
           Garnet::Math::Mat4.look_at(eye, Garnet::Math::Vec3.new, Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      frame = GM::Frame3D.new(
        [GM::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: GM::Material3D.new)],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::BLACK,
        environment: env, eye: eye
      )
      img = renderer.readback(renderer.render(frame))
      r, g, b = center_rgb(img)
      r.should be > 150
      g.should be < 20
      b.should be < 20
    ensure
      renderer.close
    end
  end

  it "renders GPU ProbeVolume3D SH9 irradiance, Alpha3D::Multiply, tangents, morphs, SSR, TAA, and MotionBlur3D" do
    renderer = Garnet::Metal::Renderer.new
    begin
      mesh = quad_mesh(tangents: true, morph: true)
      bounds = Garnet::Math::Bounds3D.new(Garnet::Math::Vec3.new(-2_f32, -2_f32, -2_f32), Garnet::Math::Vec3.new(2_f32, 2_f32, 2_f32))
      probes = GM::ProbeVolume3D.new(bounds, 2, 2, 2)
      probes.bake([] of GM::Light3D, ambient: Garnet::Color.new(0_f32, 0.8_f32, 0.2_f32, 1_f32))

      env = GM::Environment3D.new(ambient: Garnet::Color::BLACK, lights: [] of GM::Light3D)
      eye = Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
      vp = Garnet::Math::Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 10_f32) *
           Garnet::Math::Mat4.look_at(eye, Garnet::Math::Vec3.new, Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32))
      phys = GM::Material3D.new(physical: GM::PhysicalMaterial3D.new(metallic: 0_f32, roughness: 1_f32))
      frame = GM::Frame3D.new(
        [GM::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: phys, morph_weights: [0.5_f32])],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::BLACK,
        environment: env, eye: eye
      )
      frame.probe_volume = probes
      probe_img = renderer.readback(renderer.render(frame))
      r, g, b = center_rgb(probe_img)
      g.should be > 120
      r.should be < 20
      b.should be > 20

      # Alpha3D::Multiply over white background should darken to green.
      mul_mat = GM::Material3D.new(tint: Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32), alpha: GM::Alpha3D::Multiply, unlit: true)
      mul_frame = GM::Frame3D.new(
        [GM::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: mul_mat)],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::WHITE,
        environment: env, eye: Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
      )
      mul_img = renderer.readback(renderer.render(mul_frame))
      mr, mg, mb = center_rgb(mul_img)
      mr.should be < 20
      mg.should be > 200
      mb.should be < 20

      # Combined SSR (normal+roughness prepass) + TAA (velocity prepass) + MotionBlur3D
      post_frame = GM::Frame3D.new(
        [GM::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: GM::Material3D.new(unlit: true, tint: Garnet::Color.new(0.4_f32, 0.6_f32, 0.8_f32, 1_f32)))],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::BLACK,
        environment: env, eye: Garnet::Math::Vec3.new(0_f32, 0_f32, 3_f32)
      )
      post_frame.ssr = GM::SSR3D.new
      post_frame.taa = GM::TAA3D.new
      post_frame.motion_blur = GM::MotionBlur3D.new(0.5_f32)
      post_img = renderer.readback(renderer.render(post_frame))
      pr, pg, pb = center_rgb(post_img)
      pb.should be > pr
      pg.should be > pr

      # GPU MorphTarget3D vertex displacement: base quad is off-screen (x = 5..7),
      # morph target shifts it by -6 on X into the camera view at weight = 1.0.
      offscreen_pos = GM::Stream(Float32).new([
        5_f32, -1_f32, 0_f32, 7_f32, -1_f32, 0_f32, 7_f32, 1_f32, 0_f32, 5_f32, 1_f32, 0_f32,
      ])
      shift_delta = GM::Stream(Float32).new([
        -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32, -6_f32, 0_f32, 0_f32,
      ])
      morph_mesh = GM::Mesh3D.new(offscreen_pos, GM::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
        morph_targets: [GM::MorphTarget3D.new(shift_delta)])
      unlit_white = GM::Material3D.new(unlit: true, tint: Garnet::Color::WHITE)
      f_unmorphed = GM::Frame3D.new([GM::Draw3D.new(morph_mesh, Garnet::Math::Mat4.identity, material: unlit_white, morph_weights: [0_f32])],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye)
      center_rgb(renderer.readback(renderer.render(f_unmorphed)))[0].should eq(0_u8)
      f_morphed = GM::Frame3D.new([GM::Draw3D.new(morph_mesh, Garnet::Math::Mat4.identity, material: unlit_white, morph_weights: [1_f32])],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye)
      center_rgb(renderer.readback(renderer.render(f_morphed)))[0].should be > 200_u8

      # Box-projected cubemap ReflectionProbe3D on a mirror-like metallic quad.
      cube = GM::CubeMapData.solid(2, Garnet::Color.new(0_f32, 0.3_f32, 1_f32, 1_f32))
      refl_probe = GM::ReflectionProbe3D.new(bounds, cubemap: cube, intensity: 1.5_f32)
      mirror = GM::Material3D.new(physical: GM::PhysicalMaterial3D.new(metallic: 1_f32, roughness: 0.05_f32))
      refl_frame = GM::Frame3D.new([GM::Draw3D.new(mesh, Garnet::Math::Mat4.identity, material: mirror)],
        vp, GM::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: eye)
      refl_frame.reflection_probe = refl_probe
      rr, _rg, rb = center_rgb(renderer.readback(renderer.render(refl_frame)))
      rb.should be > 150_u8
      rr.should be < 20_u8
    ensure
      renderer.close
    end
  end
end
