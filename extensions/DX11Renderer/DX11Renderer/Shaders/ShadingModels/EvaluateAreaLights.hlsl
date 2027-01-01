// Area light evaluation
// ------------------------------------------------------------------------------------------------
// Copyright (C) Bifrost. See AUTHORS.txt for authors.
//
// This program is open source and distributed under the New BSD License.
// See LICENSE.txt for more detail.
// ------------------------------------------------------------------------------------------------

#ifndef _DX11_RENDERER_SHADERS_SHADING_MODELS_AREA_LIGHT_EVALUATION_H_
#define _DX11_RENDERER_SHADERS_SHADING_MODELS_AREA_LIGHT_EVALUATION_H_

#include <BSDFs/Diffuse.hlsl>
#include <BSDFs/GGX.hlsl>
#include <ShadingModels/IShadingModel.hlsl>
#include <LightSources.hlsl>
#include <LtcAreaLight.hlsl>
#include <Utils.hlsl>

namespace ShadingModels {

//-----------------------------------------------------------------------------
// Sphere light BRDF approximations.
//-----------------------------------------------------------------------------

float3 evaluate_sphere_light_lambert(SphereLight light, float3 wo, float3 tint, float ambient_visibility) {
    // Scale ambient visibility.
    Cone light_sphere_cap = light.get_sphere_cap();

    // Use the spherical cap of a sphere light to scale ambient visibility.
    // The rationale is that a large light needs AO to effectively occlude the light,
    // while a small light source can rely on shadowmaps or other means of direct sampling.
    float solidangle_of_light = solidangle(light_sphere_cap);
    float solidangle_percentage = inverse_lerp(0, TWO_PI, solidangle_of_light);
    float scaled_ambient_visibility = lerp(1.0, ambient_visibility, solidangle_percentage);

    // Evaluate Lambert lighting.
    CentroidAndSolidangle centroid_and_solidangle = centroid_and_solidangle_on_hemisphere(light_sphere_cap);
    float light_radiance_scale = centroid_and_solidangle.solidangle / solidangle(light_sphere_cap);
    float3 lambert_f = tint * BSDFs::Lambert::evaluate();
    float3 light_contribution = light.emitted_radiance() * centroid_and_solidangle.centroid_direction.z * light_radiance_scale * scaled_ambient_visibility;
    return lambert_f * light_contribution;
}

// GGX sphere light evaluation by most representative point, heavily inspired by Real Shading in Unreal Engine 4.
// For UE4 reference see the function AreaLightSpecular() in DeferredLightingCommon.usf. (15/1 -2018)
float3 evaluate_sphere_light_GGX(SphereLight light, float3 wo, float3 specularity, float ggx_alpha, float ambient_visibility) {
    // Closest point on sphere to ray. Equation 11 in Real Shading in Unreal Engine 4, 2013.
    float3 peak_reflection = BSDFs::GGX::approx_off_specular_peak(ggx_alpha, wo);
    float3 closest_point_on_ray = dot(light.position, peak_reflection) * peak_reflection;
    float3 center_to_ray = closest_point_on_ray - light.position;
    float3 most_representative_point = light.position + center_to_ray * saturate(light.radius * reciprocal_length(center_to_ray));
    float3 wi = normalize(most_representative_point);

    // Return no contribution if lit from the backside.
    // Due to floating point precision this can happen even if the light is not found to be on the backside.
    if (wi.z <= 0.0f)
        return float3(0, 0, 0);

    float specular_ambient_visibility = BSDFs::GGX::scaled_ambient_visibility(ggx_alpha, ambient_visibility);

    // Limit GGX alpha as nearly specular surfaces produce artifacts.
    ggx_alpha = max(0.002, ggx_alpha);

    float cos_theta_i = wi.z;
    float sin_theta_squared = pow2(light.radius) / dot(most_representative_point, most_representative_point);
    float a2 = pow2(ggx_alpha);
    float area_light_normalization_term = a2 / (a2 + sin_theta_squared / (cos_theta_i * 3.6 + 0.4));

    return BSDFs::GGX::evaluate(ggx_alpha, specularity, wo, wi) * cos_theta_i * light.emitted_radiance() * area_light_normalization_term * specular_ambient_visibility;
}

//-----------------------------------------------------------------------------
// Area light evaluation with linearly transformed cosine material approximations.
//-----------------------------------------------------------------------------

// Approximate the overlapping region between two disk by a another disk.
// The approximation returns a disk with the same area as the overlapping region and a center inside the overlapping region.
// The input disks are assumed to be in the same plane, but the orientation of the plane is not important for the computation.
float4 approximate_disk_overlap_by_disk(float3 disk_center1, float radius1, float3 disk_center2, float radius2) {
    float distance_between_centers = length(disk_center1 - disk_center2);
    float r1 = radius1;
    float r2 = radius2;

    float no_overlap_distance = r1 + r2;
    float full_overlap_distance = abs(r1 - r2);
    if (distance_between_centers >= no_overlap_distance)
        return float4(0, 0, 0, 0);
    else if (distance_between_centers <= full_overlap_distance) {
        // One disk is completely contained within the other.
        return r1 < r2 ? float4(disk_center1, r1) : float4(disk_center2, r2);
    } else {
        // Compute area of the partial overlap.
        // https://mathworld.wolfram.com/Circle-CircleIntersection.html
        float d = distance_between_centers;

        // Distances to the radical line
        float d1 = (pow2(d) + pow2(r1) - pow2(r2)) / (2.0 * d);
        float d2 = d - d1;

        float segment1 = pow2(r1) * acos(clamp(d1 / r1, -1, 1));
        float segment2 = pow2(r2) * acos(clamp(d2 / r2, -1, 1));
        float triangle_area = 0.5f * safe_sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2));

        float overlap_area = segment1 + segment2 - triangle_area;

        // Approximate overlapping area by a disk with radius that yields the same surface area.
        float overlap_radius = safe_sqrt(overlap_area * RECIP_PI);

        // Approximate the centroid of the two disks' overlap by interpolating the position at fully overlapping and no overlap,
        // thus creating a smooth transition from one state to the other.
        // The fully overlapping state starts when the smallest disk is inside the biggest and touches the side of it.
        // The end centroid of the happens when the smallest disk has exited the biggest and is barely touching the side of it anymore.
        float t = inverse_lerp(full_overlap_distance, no_overlap_distance, distance_between_centers);
        float3 full_overlap_center;
        float3 no_overlap_edge_position;
        if (r1 < r2) {
            float3 direction_from_big_to_small_center = (disk_center1 - disk_center2) / d;
            full_overlap_center = disk_center2 + direction_from_big_to_small_center * (r2 - r1);
            no_overlap_edge_position = disk_center2 + direction_from_big_to_small_center * r2;
        } else {
            float3 direction_from_big_to_small_center = (disk_center2 - disk_center1) / d;
            full_overlap_center = disk_center1 + direction_from_big_to_small_center * (r1 - r2);
            no_overlap_edge_position = disk_center1 + direction_from_big_to_small_center * r1;
        }
        float3 approx_overlap_centroid = lerp(full_overlap_center, no_overlap_edge_position, t);

        return float4(approx_overlap_centroid, overlap_radius);
    }
}

// Evaluates an area light and scales it by the BSDF.
float3 evaluate_area_light(LightData light, ShadingModels::BsdfLtcStack bsdf_ltcs, float3 world_wo, float3 world_position, float3 world_normal) {
#pragma warning (disable: 4000) // Disable warning about uninitialized variable. The compiler won't tell which variable it is and it's a false positive.
    if (light.is_spot_light() || light.is_sphere_light()) {
        // Adjust sphere light power to account for the two-sided disk having half the surface area of the sphere.
        float3 forward = light.is_spot_light() ? light.spot_direction() : normalize(light.sphere_position() - world_position);
        float3x3 light_coordinate_system = create_TBN(forward);

        float3 disk_center = light.is_spot_light() ? light.spot_position() : light.sphere_position();
        float disk_radius = light.is_spot_light() ? light.spot_radius() : light.sphere_radius();

        if (light.is_spot_light() && light.spot_cos_cutoff_angle() > 0.0) {
            // Approximate the intensity of the spot light be estimating the part of the light that can illuminate the surface.
            // Project cone with spot light angle from lit position to light source's plane, yielding a disk in the plane that can illuminate the lit position.
            // Compute the area overlap between the cone's projected disk and the light source disk.
            // The light's surface is replaced by a disk with center inside the overlap and a radius representing the area of the overlap.

            float3 direction_to_center = disk_center - world_position;
            float signed_distance_to_plane = dot(direction_to_center, light.spot_direction());
            float3 projected_center = world_position + light.spot_direction() * signed_distance_to_plane;
            float cos_cutoff_angle = light.spot_cos_cutoff_angle();
            float sin_cutoff_angle = safe_sqrt(1 - pow2(cos_cutoff_angle));
            float projected_cone_radius = abs(signed_distance_to_plane) * sin_cutoff_angle / cos_cutoff_angle;

            float4 overlap_approximation = approximate_disk_overlap_by_disk(disk_center, disk_radius, projected_center, projected_cone_radius);
            disk_center = overlap_approximation.xyz;
            disk_radius = overlap_approximation.w;

            // If the lit position is outside the spot light cone, then the disk radius is zero and we can early out.
            if (disk_radius == 0.0)
                return float3(0, 0, 0);
        }

        float3 disk_control_points[3] = {
            disk_control_points[0] = disk_center,
            disk_control_points[1] = disk_radius * light_coordinate_system[0], // light tangent
            disk_control_points[2] = disk_radius * light_coordinate_system[1] }; // light bitangent

        float3 reflectance = float3(0, 0, 0);
#pragma warning (disable: 3557) // Disable warning about potential loop unrolling. For some materials the count will be a constant, for others it will be a variable.
        for (int bsdf_index = 0; bsdf_index < bsdf_ltcs.count; ++bsdf_index) {
            ShadingModels::BsdfLtc bsdf_ltc = bsdf_ltcs.bsdfs[bsdf_index];
            reflectance += bsdf_ltc.tint * LtcAreaLight::evaluate_disk_light(bsdf_ltc.shading_to_ltc, world_wo, world_position, world_normal, disk_control_points, true);
        }
#pragma warning (enable: 3557)
        float3 emitted_radiance = light.is_spot_light() ? light.spot_emitted_radiance() : light.sphere_emitted_radiance();
        return reflectance * emitted_radiance;
    }
#pragma warning (enable: 4000)

    // Red error radiance to indicate unsupported light source.
    return float3(1, 0, 0.5);
}

} // NS ShadingModels

#endif // _DX11_RENDERER_SHADERS_SHADING_MODELS_AREA_LIGHT_EVALUATION_H_