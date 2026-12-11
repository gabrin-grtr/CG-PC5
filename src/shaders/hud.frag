#version 330 core

in vec2 frag_uv;
uniform sampler2D hud_tex;
out vec4 final_color;

void main()
{
    final_color = texture(hud_tex, frag_uv);
}
