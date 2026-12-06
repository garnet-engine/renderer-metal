require "spec"
require "../src/garnet-renderer-metal"

private alias G = Garnet::Graphics
private alias Mat4 = Garnet::Math::Mat4
private alias Vec3 = Garnet::Math::Vec3

{% if flag?(:darwin) %}
  private def solid_env_texture(r : UInt8, g : UInt8, b : UInt8) : G::Texture
    bytes = Bytes.new(4 * 2 * 4)
    (4 * 2).times do |i|
      bytes[i * 4] = r
      bytes[i * 4 + 1] = g
      bytes[i * 4 + 2] = b
      bytes[i * 4 + 3] = 255_u8
    end
    G::Texture.new(G::Image.new(4, 2, bytes))
  end

  private def quad_xy(half : Float32 = 0.25_f32) : G::Mesh3D
    G::Mesh3D.new(
      G::Stream(Float32).new([
        -half, -half, 0_f32,
        half, -half, 0_f32,
        half, half, 0_f32,
        -half, half, 0_f32,
      ]),
      G::Stream(UInt32).new([0_u32, 1_u32, 2_u32, 0_u32, 2_u32, 3_u32]),
      normals: G::Stream(Float32).new([0_f32, 0_f32, 1_f32] * 4)
    )
  end

  private def sample_rgba(image : G::Image, x : Int32, y : Int32) : Tuple(Int32, Int32, Int32, Int32)
    off = (y * image.width + x) * 4
    pixels = image.pixels
    {pixels[off].to_i, pixels[off + 1].to_i, pixels[off + 2].to_i, pixels[off + 3].to_i}
  end

  describe "Metal 3D GPU wiring" do
    it "keeps global specular sky intact outside ReflectionProbe3D bounds" do
      renderer = Garnet::Metal::Renderer.new
      begin
        mesh = quad_xy(0.6_f32)
        mirror = G::Material3D.new(
          tint: Garnet::Color::WHITE,
          physical: G::PhysicalMaterial3D.new(metallic: 1_f32, roughness: 0.05_f32)
        )
        # Left quad is inside the red reflection probe; right quad is outside and falls back to the blue sky.
        draws = [
          G::Draw3D.new(mesh, Mat4.identity.translate(-1_f32, 0_f32, 0_f32), material: mirror),
          G::Draw3D.new(mesh, Mat4.identity.translate(1_f32, 0_f32, 0_f32), material: mirror),
        ]
        sky = G::SpecularEnvironment3D.new(solid_env_texture(0_u8, 0_u8, 255_u8), intensity: 2_f32)
        env = G::Environment3D.new(ambient: Garnet::Color::BLACK, lights: [] of G::Light3D, specular_environment: sky)
        probe = G::ReflectionProbe3D.new(
          Garnet::Math::Bounds3D.new(Vec3.new(-2_f32, -1_f32, -1_f32), Vec3.new(-0.2_f32, 1_f32, 1_f32)),
          origin: Vec3.new(-1_f32, 0_f32, 0_f32),
          environment: solid_env_texture(255_u8, 0_u8, 0_u8),
          intensity: 2_f32,
          blend_distance: 0_f32,
          box_projection: false
        )
        view = Mat4.look_at(Vec3.new(0_f32, 0_f32, 4_f32), Vec3.zero, Vec3.new(0_f32, 1_f32, 0_f32))
        proj = Mat4.orthographic(4_f32, 2_f32, 0.1_f32, 20_f32)
        frame = G::Frame3D.new(draws, proj * view, G::RenderTarget.new(64, 32), Garnet::Color::BLACK,
          environment: env, eye: Vec3.new(0_f32, 0_f32, 4_f32))
        frame.reflection_probe = probe

        image = renderer.readback(renderer.render(frame))
        inside_r, _, inside_b, _ = sample_rgba(image, 16, 16)
        outside_r, _, outside_b, _ = sample_rgba(image, 48, 16)
        inside_r.should be > 120
        inside_b.should be < 30
        outside_b.should be > 120
        outside_r.should be < 30
      ensure
        renderer.close
      end
    end

    it "renders 48 instances in a single >32-instance batch using the per-instance vertex matrix stream" do
      renderer = Garnet::Metal::Renderer.new
      begin
        mesh = quad_xy(0.4_f32)
        material = G::Material3D.new(tint: Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32), unlit: true)
        # First 47 instances sit off-screen; instance #47 (index 47 > 32) sits at the origin.
        draws = Array(G::Draw3D).new(48) do |idx|
          x = idx == 47 ? 0_f32 : 50_f32 + idx.to_f32
          G::Draw3D.new(mesh, Mat4.identity.translate(x, 0_f32, 0_f32), material: material)
        end
        view = Mat4.look_at(Vec3.new(0_f32, 0_f32, 4_f32), Vec3.zero, Vec3.new(0_f32, 1_f32, 0_f32))
        proj = Mat4.orthographic(2_f32, 2_f32, 0.1_f32, 20_f32)
        frame = G::Frame3D.new(draws, proj * view, G::RenderTarget.new(32, 32), Garnet::Color::BLACK,
          environment: G::Environment3D.new(ambient: Garnet::Color::BLACK), eye: Vec3.new(0_f32, 0_f32, 4_f32))

        image = renderer.readback(renderer.render(frame))
        r, g, b, _ = sample_rgba(image, 16, 16)
        g.should be > 200
        r.should be < 20
        b.should be < 20
      ensure
        renderer.close
      end
    end

    it "evaluates Forward+ extra lights through ClusterGrid3D lookup" do
      renderer = Garnet::Metal::Renderer.new
      begin
        mesh = quad_xy(1_f32)
        # 8 zero-intensity uniform lights + 4 extra lights (extra #0 is bright green at the origin).
        lights = Array(G::Light3D).new(8) { G::Light3D.point(Vec3.new(0_f32, 0_f32, 100_f32), 1_f32, intensity: 0_f32) }
        lights << G::Light3D.point(Vec3.new(0_f32, 0_f32, 1.5_f32), 10_f32, Garnet::Color.new(0_f32, 1_f32, 0_f32, 1_f32), intensity: 2_f32)
        3.times { lights << G::Light3D.point(Vec3.new(50_f32, 0_f32, 1_f32), 2_f32, Garnet::Color::RED, intensity: 1_f32) }
        env = G::Environment3D.new(ambient: Garnet::Color::BLACK, lights: lights)

        view = Mat4.look_at(Vec3.new(0_f32, 0_f32, 4_f32), Vec3.zero, Vec3.new(0_f32, 1_f32, 0_f32))
        proj = Mat4.perspective((::Math::PI / 3.0).to_f32, 1_f32, 0.1_f32, 50_f32)
        grid = G::ClusterGrid3D.new(tiles_x: 4, tiles_y: 4, slices_z: 8, max_lights_per_cluster: 16)
        grid.assign_extra(env, view, proj, near: 0.1_f32, far: 50_f32)

        frame = G::Frame3D.new([G::Draw3D.new(mesh, Mat4.identity, material: G::Material3D.new)], proj * view,
          G::RenderTarget.new(32, 32), Garnet::Color::BLACK, environment: env, eye: Vec3.new(0_f32, 0_f32, 4_f32))
        frame.cluster_grid = grid

        image = renderer.readback(renderer.render(frame))
        r, g, b, _ = sample_rgba(image, 16, 16)
        g.should be > 140
        r.should be < 20
        b.should be < 20
      ensure
        renderer.close
      end
    end
  end
{% end %}
