#version 450 core

layout(location = 0) in vec3 inWorldPosition;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec3 inHeatColor;
layout(location = 3) in vec2 inUV;
layout(location = 4) in vec4 inSunShadowPosition;

layout(location = 0) out vec4 outColor;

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

layout(std140, set = 1, binding = 0) uniform ObjectUniforms {
    mat4  model;
    vec3  albedo;
    vec3  specular;
    float shininess;
    float emissive_strength;
} objectUniforms;

layout(set = 2, binding = 0) uniform sampler2D albedoTexture;
layout(set = 2, binding = 1) uniform sampler2D specularTexture;
layout(set = 2, binding = 2) uniform sampler2D emissiveTexture;

layout(push_constant) uniform SamplingConstants {
    int   mode;
    float time;
    float strength;
    float speed;
    vec3  tint;
    float tint_amount;
} sampling;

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

layout(set = 0, binding = 3) uniform sampler2DShadow sunShadowMap;
layout(set = 0, binding = 4) uniform sampler2DArrayShadow localShadowMaps;

layout(std430, set = 0, binding = 5) readonly buffer ShadowMatrices {
    mat4 shadow_matrices[];
};

const uint FIRST_POINT_LAYER = 8u;
const uint CUBE_FACE_COUNT = 6u;

float sunShadow() {
    vec3 p = inSunShadowPosition.xyz / inSunShadowPosition.w;
    if (p.z > 1.0) {
        return 1.0;
    }
    vec2 uv = p.xy * 0.5 + 0.5;
    return texture(sunShadowMap, vec3(uv, p.z));
}

float localShadow(uint layer) {
    vec4 clip = shadow_matrices[layer] * vec4(inWorldPosition, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    vec3 p = clip.xyz / clip.w;
    if (p.z > 1.0) {
        return 1.0;
    }
    vec2 uv = p.xy * 0.5 + 0.5;
    return texture(localShadowMaps, vec4(uv, float(layer), p.z));
}

uint cubeFace(vec3 d) {
    vec3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) {
        return d.x > 0.0 ? 0u : 1u;
    }
    if (a.y >= a.z) {
        return d.y > 0.0 ? 2u : 3u;
    }
    return d.z > 0.0 ? 4u : 5u;
}

vec3 sampleAlbedo(vec2 uv) {
    float t = sampling.time * sampling.speed;
    float s = sampling.strength;
    vec3 color;

    if (sampling.mode == 1) {
        vec2 offset = s * 0.06 * vec2(sin(uv.y * 18.0 + t * 2.0),
                                      cos(uv.x * 18.0 + t * 2.0));
        color = texture(albedoTexture, uv + offset).rgb;
    } else if (sampling.mode == 2) {
        vec2 d = uv - vec2(0.5);
        float r = length(d);
        float a = s * 6.0 * max(0.7 - r, 0.0) + 0.4 * t;
        mat2 rotation = mat2(cos(a), sin(a), -sin(a), cos(a));
        color = texture(albedoTexture, rotation * d + vec2(0.5)).rgb;
    } else if (sampling.mode == 3) {
        vec2 d = uv - vec2(0.5);
        float r = length(d);
        float segments = floor(3.0 + s * 3.0);
        float segment_angle = 6.28318530718 / segments;
        float a = atan(d.y, d.x) + 0.3 * t;
        a = mod(a, segment_angle);
        a = abs(a - 0.5 * segment_angle);
        color = texture(albedoTexture, vec2(0.5) + r * vec2(cos(a), sin(a))).rgb;
    } else if (sampling.mode == 4) {
        float shift = s * 0.04 * (0.5 + 0.5 * sin(t));
        float red = texture(albedoTexture, uv + vec2(shift, 0.0)).r;
        vec2 green_blue = texture(albedoTexture, uv - vec2(shift, 0.0)).gb;
        color = vec3(red, green_blue);
    } else if (sampling.mode == 5) {
        vec3 sum = vec3(0.0);
        vec2 direction = 0.05 * s * vec2(cos(t), sin(t));
        for (int i = 0; i < 8; ++i) {
            float k = float(i) / 7.0 * 2.0 - 1.0;
            sum += texture(albedoTexture, uv + direction * k).rgb;
        }
        color = sum / 8.0;
    } else if (sampling.mode == 6) {
        vec3 c = texture(albedoTexture, uv).rgb;
        float luma = dot(c, vec3(0.299, 0.587, 0.114));
        float threshold = 0.5 + 0.35 * sin(t);
        color = mix(c, vec3(step(threshold, luma)), clamp(s, 0.0, 1.0));
    } else {
        color = texture(albedoTexture, uv).rgb;
    }

    if (sampling.mode != 0) {
        float pulse = 0.5 + 0.5 * sin(t * 2.0);
        color *= mix(vec3(1.0), sampling.tint, sampling.tint_amount * pulse);
    }

    return color;
}

vec3 blinn_phong(vec3 n, vec3 v, vec3 l, vec3 E, vec3 Kd, vec3 Ks) {
    float cos_theta = max(dot(n, l), 0.0);
    if (cos_theta == 0.0) {
        return vec3(0.0);
    }

    vec3  h       = normalize(l + v);
    float cos_phi = max(dot(n, h), 0.0);
    float spec    = pow(cos_phi, objectUniforms.shininess);

    return E * (cos_theta * Kd + spec * Ks);
}

void main() {
    vec3 n = normalize(inWorldNormal);
    vec3 v = normalize(scene_uniforms.camera_position - inWorldPosition);

    vec3 Kd = sampleAlbedo(inUV) * objectUniforms.albedo *
              mix(vec3(1.0), inHeatColor, scene_uniforms.heatmap_strength);
    vec3 Ks = objectUniforms.specular * texture(specularTexture, inUV).rgb;
    vec3 emissive = texture(emissiveTexture, inUV).rgb * objectUniforms.emissive_strength;

    vec3 color = scene_uniforms.ambient_light * Kd;

    vec3 l_dir = -normalize(scene_uniforms.sun_direction);
    color += sunShadow() * blinn_phong(n, v, l_dir, scene_uniforms.sun_color, Kd, Ks);

    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        vec3  to_light = point_lights[i].position - inWorldPosition;
        float dist2 = max(dot(to_light, to_light), 1e-4);
        vec3  l     = to_light * inversesqrt(dist2);
        vec3 E = point_lights[i].color * point_lights[i].intensity / dist2;
        uint layer = FIRST_POINT_LAYER + i * CUBE_FACE_COUNT + cubeFace(-to_light);
        color += localShadow(layer) * blinn_phong(n, v, l, E, Kd, Ks);
    }

    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        vec3  to_light = spot_lights[i].position - inWorldPosition;
        float dist2    = max(dot(to_light, to_light), 1e-4);
        vec3  l        = to_light * inversesqrt(dist2);

        float cos_gamma = dot(-l, spot_lights[i].direction);

        float cone;
        if (spot_lights[i].cos_inner - spot_lights[i].cos_outer > 1e-5) {
            cone = smoothstep(spot_lights[i].cos_outer,
                              spot_lights[i].cos_inner,
                              cos_gamma);
        } else {
            cone = step(spot_lights[i].cos_outer, cos_gamma);
        }

        if (cone > 0.0) {
            vec3 E = spot_lights[i].color * spot_lights[i].intensity * cone / dist2;
            color += localShadow(i) * blinn_phong(n, v, l, E, Kd, Ks);
        }
    }

    color += emissive;

    outColor = vec4(color, 1.0);
}