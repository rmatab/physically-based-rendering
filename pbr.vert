#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in vec3 aTangent;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat3 normalMatrix; // precomputed transpose(inverse(model)) on CPU

out vec3 WorldPos;
out vec2 TexCoords;
// TBN columns passed to fragment shader for normal mapping
out vec3 T;
out vec3 B;
out vec3 N;

void main() {
    WorldPos   = vec3(model * vec4(aPos, 1.0));
    TexCoords  = aUV;

    vec3 n = normalize(normalMatrix * aNormal);
    vec3 t = normalize(normalMatrix * aTangent);
    t = normalize(t - dot(t, n) * n); // Gram-Schmidt re-orthogonalise
    vec3 b = cross(n, t);

    T = t;
    B = b;
    N = n;

    gl_Position = projection * view * vec4(WorldPos, 1.0);
}
