#version 330

layout(std140) uniform garnet_block9
{
    vec4 color;
} parameters;

layout(location = 0) out vec4 entryPointParam_parameterColorFragment;

void main()
{
    entryPointParam_parameterColorFragment = parameters.color;
}

