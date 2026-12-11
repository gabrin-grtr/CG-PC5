#version 330 core

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 vertex_normal;
layout(location = 2) in vec2 vertex_uv;
layout(location = 3) in vec4 bone_indices;
layout(location = 4) in vec4 bone_weights;

uniform mat4 model_mat;
uniform mat4 view_mat;
uniform mat4 projection_mat;
uniform float time_sec;
uniform float wind_sway;
uniform int use_skinning;
uniform mat4 bone_mats[28];

out vec3 frag_pos;
out vec3 frag_normal;
out vec2 frag_uv;

void main()
{
    vec3 local_pos = position;
    vec3 local_nrm = vertex_normal;

    if (use_skinning == 1)
    {
        int i0 = clamp(int(bone_indices.x + 0.5), 0, 27);
        int i1 = clamp(int(bone_indices.y + 0.5), 0, 27);
        int i2 = clamp(int(bone_indices.z + 0.5), 0, 27);
        int i3 = clamp(int(bone_indices.w + 0.5), 0, 27);
        mat4 skin_mat = bone_mats[i0] * bone_weights.x
                      + bone_mats[i1] * bone_weights.y
                      + bone_mats[i2] * bone_weights.z
                      + bone_mats[i3] * bone_weights.w;
        local_pos = (skin_mat * vec4(position, 1.0)).xyz;
        vec3 sk_n = mat3(skin_mat) * vertex_normal;
        float nlen = length(sk_n);
        local_nrm = (nlen > 1e-5) ? (sk_n / nlen) : vec3(0.0, 1.0, 0.0);
    }

    vec4 world_pos = model_mat * vec4(local_pos, 1.0);
    if (wind_sway > 0.0)
    {
        float phase = world_pos.x * 0.65 + world_pos.z * 0.55 + world_pos.y * 0.9;
        world_pos.x += sin(time_sec * 2.1 + phase) * wind_sway;
        world_pos.z += cos(time_sec * 1.7 + phase * 1.1) * wind_sway * 0.85;
        world_pos.y += sin(time_sec * 3.0 + phase * 1.4) * (wind_sway * 0.25);
    }
    else if (wind_sway < 0.0)
    {
        float w = sin(world_pos.x * 1.4 + time_sec * 2.4) * cos(world_pos.z * 1.4 - time_sec * 1.9);
        world_pos.y += w * abs(wind_sway);
    }
    frag_pos = world_pos.xyz;
    frag_normal = mat3(transpose(inverse(model_mat))) * local_nrm;
    frag_uv = vertex_uv;
    gl_Position = projection_mat * view_mat * world_pos;
}
