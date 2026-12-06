require "spec"
require "../src/garnet-renderer-metal"

private alias Device = Garnet::Metal::Execution::Device

describe "Metal 3D texture slots" do
  it "fills every texture slot the 3D programs declare" do
    bindings = Garnet::Graphics::Shaders::Mesh3D::BINDINGS
    filled = {"base", "sceneDepthImage", "shadowImage", "specularImage", "probeVolumeImage", "clusterDataImage",
              "morphTargetsImage", "reflectionProbeImage", "clusterGridImage"}.map { |name| bindings[name].to_u64 }.to_a +
             Device::PHYSICAL_MAPS_3D.map { |name| bindings[name].to_u64 }.to_a + Device::RESERVED_TEXTURES_3D
    declared = Garnet::Graphics::Shaders::Mesh3D::HLSL_REGISTERS.compact_map { |(name, kind, _, _)| bindings[name].to_u64 if kind == :srv }
    filled.sort!.should eq(declared.uniq!.sort!)
  end
end
