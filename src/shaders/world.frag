#version 330 core

in vec3 frag_pos;
in vec3 frag_normal;
in vec2 frag_uv;

uniform vec3 base_color;
uniform vec3 emissive_color;
uniform float emissive_strength;
uniform vec3 light_dir;
uniform vec3 light_color;
uniform vec3 view_pos;
uniform int use_texture;
uniform sampler2D diffuse_tex;
uniform sampler2D grass_tex;
uniform sampler2D shadow_map;
uniform sampler2D sky_chaos_tex;
uniform vec2 uv_offset;
uniform float spec_strength;
uniform float shininess;
uniform float time_sec;
uniform float water_anim;
uniform float alpha_cutoff;
uniform float terrain_splat;
uniform float opacity;
uniform float unlit;
uniform float fog_factor;
uniform float use_shadow_map;
uniform float blob_shadow;
uniform float peace_ratio;
uniform float sky_crossfade;
uniform float pbr_atlas_mode;
uniform float fresnel_rim;

uniform int num_lights;
uniform vec4 light_positions[24];
uniform vec4 light_colors[24];

out vec4 final_color;

float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise(vec2 p)
{
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm2(vec2 p)
{
    float v = 0.0;
    v += 0.55 * vnoise(p);
    v += 0.30 * vnoise(p * 2.13 + 7.1);
    v += 0.15 * vnoise(p * 4.37 + 19.3);
    return v;
}

void main()
{
    if (blob_shadow > 0.5)
    {
        float d = length(frag_uv - vec2(0.5)) * 2.0;
        float a = smoothstep(1.0, 0.15, d) * opacity;
        if (a < 0.01)
        {
            discard;
        }
        final_color = vec4(0.04, 0.05, 0.07, a);
        return;
    }

    vec3 albedo = base_color;
    float out_alpha = 1.0;
    vec3 normal = normalize(frag_normal);
    float eff_spec = spec_strength;
    float eff_shine = shininess;
    vec3 atlas_self_glow = vec3(0.0);

    if (use_texture == 1)
    {
        if (water_anim > 0.5)
        {
            vec2 uv1 = frag_uv + vec2(time_sec * 0.09, time_sec * 0.05);
            vec2 uv2 = frag_uv * 1.35 + vec2(-time_sec * 0.06, time_sec * 0.08);
            vec3 t1 = texture(diffuse_tex, uv1).rgb;
            vec3 t2 = texture(diffuse_tex, uv2).rgb;
            float caustic = 0.88 + 0.16 * sin(frag_uv.x * 16.0 + time_sec * 2.6) * cos(frag_uv.y * 16.0 - time_sec * 2.1);
            albedo *= mix(t1, t2, 0.5) * caustic;
            normal = normalize(normal + vec3(
                0.18 * sin(frag_uv.x * 14.0 + time_sec * 2.8),
                0.0,
                0.18 * cos(frag_uv.y * 14.0 - time_sec * 2.3)
            ));
        }
        else
        {
            vec4 texel = texture(diffuse_tex, frag_uv + uv_offset);
            if (alpha_cutoff > 0.0 && texel.a < alpha_cutoff)
            {
                discard;
            }
            if (terrain_splat > 0.5)
            {
                float r = length(frag_pos.xz);
                float n = fbm2(frag_pos.xz * 0.16);
                float patch_in = smoothstep(13.8, 15.6, r) * (1.0 - smoothstep(18.0, 20.8, r));
                float patch_out = smoothstep(25.2, 27.6, r) * (1.0 - smoothstep(30.8, 32.5, r));
                float w_grass = clamp((patch_in + patch_out) * 0.85 + (n - 0.46) * 0.85, 0.0, 1.0);
                w_grass *= smoothstep(-0.18, -0.02, frag_pos.y);
                w_grass = smoothstep(0.22, 0.78, w_grass);
                vec3 grass_col = texture(grass_tex, frag_uv).rgb * vec3(0.55, 1.38, 0.48);
                vec3 mud_col = texel.rgb * vec3(0.84, 0.82, 0.78);
                albedo = mix(mud_col, grass_col, w_grass);
                out_alpha = texel.a;
            }
            else if (pbr_atlas_mode > 0.5)
            {
                albedo *= texel.rgb;
                float mat_smooth = clamp(texel.a / 0.88, 0.0, 1.0);
                eff_spec = mix(0.05, 0.72, mat_smooth);
                eff_shine = mix(7.0, 56.0, mat_smooth);
                float glow_mask = smoothstep(0.91, 0.99, texel.a);
                atlas_self_glow = texel.rgb * (glow_mask * 0.92);
                out_alpha = 1.0;
            }
            else
            {
                albedo *= texel.rgb;
                out_alpha = texel.a;
            }
        }
    }

    if (unlit > 0.5)
    {
        vec3 u_col = albedo + emissive_color * emissive_strength + atlas_self_glow;
        if (sky_crossfade > 0.5 && use_texture == 1)
        {
            vec3 c_chaos = texture(sky_chaos_tex, frag_uv + uv_offset).rgb;
            vec3 c_peace = texture(diffuse_tex, frag_uv + uv_offset).rgb;
            u_col = mix(c_chaos, c_peace, clamp(peace_ratio, 0.0, 1.0)) + emissive_color * emissive_strength;
        }
        if (fresnel_rim > 0.01)
        {
            vec3 vd = normalize(view_pos - frag_pos);
            float fr = pow(1.0 - abs(dot(normal, vd)), 2.2);
            u_col += emissive_color * (fr * fresnel_rim);
            out_alpha *= mix(0.35, 1.0, fr);
        }
        float cam_dist = length(view_pos - frag_pos);
        float fog = clamp((cam_dist - 62.0) / 110.0, 0.0, 0.45) * fog_factor;
        vec3 fog_color = mix(vec3(0.18, 0.14, 0.26), vec3(0.48, 0.68, 0.86), clamp(peace_ratio, 0.0, 1.0));
        final_color = vec4(mix(u_col, fog_color, fog), out_alpha * opacity);
        return;
    }

    float sun_vis = 1.0;
    if (use_shadow_map > 0.5)
    {
        vec2 s_uv = clamp((frag_pos.xz / 112.0) + 0.5, 0.002, 0.998);
        vec2 s_tex = texture(shadow_map, s_uv).rg;
        float low_vis = mix(s_tex.r, 1.0, smoothstep(3.4, 3.85, frag_pos.y));
        float high_vis = mix(s_tex.g, 1.0, smoothstep(4.8, 6.2, frag_pos.y));
        sun_vis = min(low_vis, high_vis);

        float r_xz = length(frag_pos.xz);
        if (r_xz > 31.3 && r_xz < 42.6 && frag_pos.y < 3.45)
        {
            float ang = mod(degrees(atan(frag_pos.z, frag_pos.x)) + 360.0, 90.0);
            float card_dist = min(ang, 90.0 - ang);
            if (card_dist < 18.2)
            {
                sun_vis = min(sun_vis, 0.24);
            }
        }
    }

    vec3 l_dir = normalize(-light_dir);
    // Iluminación envolvente suave (half-Lambert parcial en personajes) para leer volumen anatómico
    float raw_ndotl = dot(normal, l_dir);
    float wrap_diff = (pbr_atlas_mode > 0.5)
        ? pow(clamp(raw_ndotl * 0.68 + 0.32, 0.0, 1.0), 1.35)
        : max(raw_ndotl, 0.0);
    float diff = wrap_diff * sun_vis;
    vec3 fill_dir = normalize(vec3(0.50, 0.35, 0.65));
    float fill_diff = max(dot(normal, fill_dir), 0.0) * 0.22;

    vec3 view_dir = normalize(view_pos - frag_pos);
    vec3 half_dir = normalize(l_dir + view_dir);
    float s_pow = max(eff_shine, 2.0);
    float spec = pow(max(dot(normal, half_dir), 0.0), s_pow) * eff_spec * sun_vis;

    float p = clamp(peace_ratio, 0.0, 1.0);
    float hemi = normal.y * 0.5 + 0.5;
    vec3 hemi_chaos = mix(vec3(0.16, 0.13, 0.24), vec3(0.32, 0.27, 0.42), hemi);
    vec3 hemi_peace = mix(vec3(0.30, 0.22, 0.26), vec3(0.48, 0.45, 0.50), hemi);
    vec3 hemi_col = mix(hemi_chaos, hemi_peace, p) * mix(0.76, 1.0, sun_vis);
    vec3 ambient = hemi_col * albedo;
    float sun_k = mix(0.66, 0.92, p);
    float fill_k = mix(0.58, 0.80, p);
    vec3 diffuse = (diff * sun_k + fill_diff * fill_k) * light_color * albedo;
    vec3 spec_tint = (pbr_atlas_mode > 0.5 && eff_spec > 0.40) ? mix(vec3(1.0), albedo * 1.35, 0.45) : vec3(1.0);
    vec3 specular = spec * light_color * spec_tint;

    float rim_base = (pbr_atlas_mode > 0.5) ? (0.24 + fresnel_rim) : (0.14 + fresnel_rim);
    float rim = pow(1.0 - max(dot(normal, view_dir), 0.0), 2.8) * rim_base * mix(0.45, 1.0, sun_vis);
    vec3 rim_col = mix(vec3(0.64, 0.40, 0.84), vec3(0.62, 0.82, 1.0), p);
    ambient += rim * rim_col * mix(albedo, vec3(1.0), 0.30);

    int count = min(num_lights, 24);
    for (int i = 0; i < count; ++i)
    {
        vec3 lp = light_positions[i].xyz;
        float lr = max(light_positions[i].w, 0.1);
        vec3 to_l = lp - frag_pos;
        float dist2 = dot(to_l, to_l);
        if (dist2 < lr * lr)
        {
            float dist = sqrt(max(dist2, 0.00001));
            vec3 l_vec = to_l / dist;
            float t = 1.0 - dist / lr;
            float atten = t * t * light_colors[i].w;
            float p_diff = max(dot(normal, l_vec), 0.0);
            vec3 p_half = normalize(l_vec + view_dir);
            float p_spec = pow(max(dot(normal, p_half), 0.0), s_pow) * eff_spec;
            diffuse += p_diff * atten * light_colors[i].rgb * albedo;
            specular += p_spec * atten * light_colors[i].rgb * spec_tint;
        }
    }

    vec3 emissive = emissive_color * emissive_strength + atlas_self_glow;
    vec3 raw_lit = ambient + diffuse + specular;
    vec3 lit = raw_lit / (vec3(1.0) + max(raw_lit - vec3(0.78), vec3(0.0)) * 0.65) + emissive;
    float cam_dist = length(view_pos - frag_pos);
    float fog = clamp((cam_dist - 58.0) / 105.0, 0.0, 0.45) * fog_factor;
    vec3 fog_color = mix(vec3(0.18, 0.14, 0.26), vec3(0.48, 0.68, 0.86), p);
    final_color = vec4(mix(lit, fog_color, fog), out_alpha * opacity);
}
