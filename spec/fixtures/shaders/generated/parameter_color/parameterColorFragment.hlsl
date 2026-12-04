cbuffer ParameterColorParameters_std140 : register(b9, space0)
{
    float4 parameters_color : packoffset(c0);
};


static float4 entryPointParam_parameterColorFragment;

struct SPIRV_Cross_Output
{
    float4 entryPointParam_parameterColorFragment : SV_Target0;
};

void frag_main()
{
    entryPointParam_parameterColorFragment = parameters_color;
}

SPIRV_Cross_Output main()
{
    frag_main();
    SPIRV_Cross_Output stage_output;
    stage_output.entryPointParam_parameterColorFragment = entryPointParam_parameterColorFragment;
    return stage_output;
}
