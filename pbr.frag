#version 330 core

in vec3 WorldPos;
in vec2 TexCoords;
in vec3 T;
in vec3 B;
in vec3 N;

uniform sampler2D texAlbedo;
uniform sampler2D texNormal;
uniform sampler2D texMetallic;
uniform sampler2D texRoughness;

uniform vec3 camPos;

uniform vec3 lightPosition;
uniform vec3 lightColor;

out vec4 FragColor;

const float PI = 3.14159265359;

// ── GGX Normal Distribution Function ────────────────────────────────────────
float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a    = roughness * roughness;
    float a2   = a * a;
    float NdotH  = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom  = NdotH2 * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

// ── Smith's Schlick-GGX Geometry Function ────────────────────────────────────
float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return GeometrySchlickGGX(NdotV, roughness)
         * GeometrySchlickGGX(NdotL, roughness);
}

// ── Fresnel-Schlick Approximation ────────────────────────────────────────────
vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void main() {
    // ── Sample textures ───────────────────────────────────────────────────────
    vec3  albedo    = texture(texAlbedo,    TexCoords).rgb;
    float metallic  = texture(texMetallic,  TexCoords).r;
    float roughness = texture(texRoughness, TexCoords).r;

    // Decode tangent-space normal and transform to world space via TBN
    vec3 tangentNormal = texture(texNormal, TexCoords).rgb * 2.0 - 1.0;
    mat3 TBN = mat3(normalize(T), normalize(B), normalize(N));
    vec3 norm = normalize(TBN * tangentNormal);

    vec3 V  = normalize(camPos - WorldPos);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);

    // ── Single point light ────────────────────────────────────────────────────
    vec3 Lo = vec3(0.0);
    {
        vec3  L        = normalize(lightPosition - WorldPos);
        vec3  H        = normalize(V + L);
        float dist     = length(lightPosition - WorldPos);
        float atten    = 1.0 / (dist * dist);
        vec3  radiance = lightColor * atten;

        float NDF = DistributionGGX(norm, H, roughness);
        float G   = GeometrySmith(norm, V, L, roughness);
        vec3  F   = FresnelSchlick(max(dot(H, V), 0.0), F0);

        vec3  kS        = F;
        vec3  kD        = (vec3(1.0) - kS) * (1.0 - metallic);
        vec3  numerator = NDF * G * F;
        float denom     = 4.0 * max(dot(norm, V), 0.0) * max(dot(norm, L), 0.0) + 0.0001;
        vec3  specular  = numerator / denom;

        float NdotL = max(dot(norm, L), 0.0);
        Lo += (kD * albedo / PI + specular) * radiance * NdotL;
    }

    vec3 ambient = vec3(0.03) * albedo;
    vec3 color   = ambient + Lo;

    // Reinhard tone mapping + gamma correction
    color = color / (color + vec3(1.0));
    color = pow(color, vec3(1.0 / 2.2));

    FragColor = vec4(color, 1.0);
}
