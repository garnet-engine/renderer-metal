require "spec"
require "../src/garnet-renderer-metal"
require "garnet-scene"

describe "Metal Phase 1 3D Materials & Multi-Pass Post-Processing" do
  it "compiles and renders all Materials3D shaders, PlanarReflection, DepthOfField3D, Filmic/ACES ToneMap, and Vignette on Metal GPU" do
    renderer = Garnet::Metal::Renderer.new
    world = Garnet::World.new
    root = Garnet::Entity.new
    root << Garnet::Scene::Components::Scene3DRoot.new
    root << Garnet::Scene::Components::Environment3D.new(
      Garnet::Graphics::Environment3D.new(
        ambient: Garnet::Color.srgb(0.35_f32, 0.38_f32, 0.45_f32),
        lights: [Garnet::Graphics::Light3D.directional(Garnet::Math::Vec3.new(0.4_f32, 0.8_f32, 0.5_f32), intensity: 1.2_f32)],
        time: 1.5_f32,
        wind_direction: Garnet::Math::Vec3.new(1_f32, 0_f32, 0.3_f32),
        wind_strength: 0.8_f32,
        interactor: Garnet::Math::Vec3.new(0_f32, 0_f32, 0_f32),
        interactor_radius: 1.5_f32
      )
    )
    root << Garnet::Scene::Components::PlanarReflection3D.new(Garnet::Graphics::ClipPlane3D.new(Garnet::Math::Vec3.new(0_f32, 1_f32, 0_f32), 0_f32), width: 64, height: 64)

    tex = Garnet::Graphics::Drawing.white
    lin = Garnet::Graphics::Texture.new(Garnet::Graphics::Image.new(4, 4, Bytes.new(64, 128_u8), color_space: :linear))
    materials = [
      Garnet::Graphics::Materials3D.stylized_lit(tex, normal_height_map: lin, pom_depth: 0.03_f32, water_y: 0_f32),
      Garnet::Graphics::Materials3D.lit_sprite(tex),
      Garnet::Graphics::Materials3D.terrain_splat(tex, lin),
      Garnet::Graphics::Materials3D.stylized_water,
      Garnet::Graphics::Materials3D.foliage_wind(tex, :grass),
      Garnet::Graphics::Materials3D.fire_particle(:flame),
      Garnet::Graphics::Materials3D.light_shaft,
    ]
    materials.each_with_index do |mat, idx|
      ent = Garnet::Entity.new
      ent << Garnet::Scene::Components::Transform3D.new((idx - 3) * 0.6_f32, 0.5_f32, 0_f32)
      ent << Garnet::Scene::Components::MeshDrawable3D.new(Garnet::Graphics::Mesh3D::PLANE, mat)
      root << ent
    end

    lut_tex = Garnet::Graphics::Texture.new(Garnet::Graphics::ColorLUT.identity_image(8))
    cam = Garnet::Entity.new
    cam << Garnet::Scene::Components::Transform3D.new(0_f32, 1.5_f32, 6_f32)
    cam << Garnet::Scene::Components::Camera3D.perspective(1.0_f32, 0.1_f32, 60_f32)
    cam << Garnet::Scene::Components::PostProcess3D.new(
      bloom: Garnet::Graphics::Bloom.new(threshold: 0.8_f32, intensity: 0.3_f32),
      depth_of_field: Garnet::Scene::Components::DepthOfFieldConfig.new(focus_distance: 6_f32, near_radius: 2_f32, far_radius: 3_f32),
      tone_map: Garnet::Graphics::ToneMap.new(exposure: 1.0_f32, mode: :aces),
      vignette: Garnet::Graphics::Vignette.new(intensity: 0.25_f32, smoothness: 0.5_f32, roundness: 0.8_f32),
      color_lut: Garnet::Graphics::ColorLUT.new(lut_tex, 1.0_f32),
      antialias: Garnet::Graphics::Antialias.new
    )
    root << cam
    world.adopt(root)

    scene = Garnet::Scene.new
    target = Garnet::Graphics::RenderTarget.new(128, 96)
    drawing = Garnet::Graphics::Drawing.record do |canvas|
      scene.draw_3d(canvas, root, cam, target, Garnet::Math::Rect.new(0_f32, 0_f32, 128_f32, 96_f32), Garnet::Color.srgb(0.1_f32, 0.2_f32, 0.35_f32))
    end
    output = renderer.render(drawing, target)
    img = renderer.readback(output)
    img.width.should eq(128)
    img.height.should eq(96)
    # Verify non-zero rendered pixels
    img.bytes.any? { |b| b > 0_u8 }.should be_true
  ensure
    world.try &.close
    renderer.try &.close
  end
end
