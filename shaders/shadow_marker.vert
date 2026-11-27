#version 450 core

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4  view_projection;
    mat4  sun_view_projection;
    vec3  camera_position;
    vec3  sun_direction;
    vec3  sun_color;
    vec3  ambient_light;
    uint  point_light_count;
    uint  spot_light_count;
    float heatmap_strength;
    float marker_radius;
    float cone_length;
    vec4  heatmap_bounds;
} scene_uniforms;

struct PointLight {
    vec3  position;
    float intensity;
    vec3  color;
    float padding;
};

struct SpotLight {
    vec3  position;
    float intensity;
    vec3  color;
    float cos_inner;
    vec3  direction;
    float cos_outer;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

layout(std430, set = 0, binding = 5) readonly buffer ShadowMatrices {
    mat4 shadow_matrices[];
};

layout(push_constant) uniform ShadowConstants {
    uint matrix_index;
} shadow_constants;

layout(location = 0) in vec3 inPosition;

void main() {
    uint index = uint(gl_InstanceIndex);

    vec3 center;

    if (index < scene_uniforms.point_light_count) {
        center = point_lights[index].position;
    } else {
        center = spot_lights[index - scene_uniforms.point_light_count].position;
    }

    vec3 world_position = center + inPosition * scene_uniforms.marker_radius;

    gl_Position = shadow_matrices[shadow_constants.matrix_index] * vec4(world_position, 1.0);
}
