#version 450 core

layout(std430, set = 0, binding = 5) readonly buffer ShadowMatrices {
    mat4 shadow_matrices[];
};

layout(std140, set = 1, binding = 0) uniform ObjectUniforms {
    mat4 model;
} objectUniforms;

layout(push_constant) uniform ShadowConstants {
    uint matrix_index;
} shadow_constants;

layout(location = 0) in vec3 inPosition;

void main() {
    gl_Position = shadow_matrices[shadow_constants.matrix_index] *
                  objectUniforms.model *
                  vec4(inPosition, 1.0);
}
