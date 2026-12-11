// Bifrost disk light for shading.
// ---------------------------------------------------------------------------
// Copyright (C) Bifrost. See AUTHORS.txt for authors.
//
// This program is open source and distributed under the New BSD License.
// See LICENSE.txt for more detail.
// ---------------------------------------------------------------------------

#ifndef _BIFROST_ASSETS_SHADING_LIGHTSOURCES_DISK_LIGHT_H_
#define _BIFROST_ASSETS_SHADING_LIGHTSOURCES_DISK_LIGHT_H_

#include <Bifrost/Assets/Shading/LightSources/SphereLight.h>
#include <Bifrost/Assets/Shading/Constants.h>
#include <Bifrost/Assets/Shading/Utils.h>
#include <Bifrost/Math/Distributions.h>
#include <Bifrost/Math/Disk.h>

#ifndef GPU_COMPILATION
#include <Bifrost/Assets/Shading/LightSources/LtcAreaLight.h>
#include <sstream>
#endif

namespace Bifrost::Assets::Shading::LightSources {

struct DiskLight {
private:
    Math::Disk m_surface;
    Math::RGB m_power;
    float m_cos_cutoff_angle;
    float m_surface_area;
    bool m_is_two_sided;

public:

    // A minimally enforced cutoff angle to avoid infinite power and delta light sampling.
    _inline_all_archs_ constexpr float cos_min_cutoff_angle() { return 0.98f; };

    DiskLight() = default;
    DiskLight(Math::Disk surface, Math::RGB power, bool is_two_sided = false, float cos_cutoff_angle = 0)
        : m_surface(surface), m_power(power), m_surface_area(surface.get_surface_area()), m_is_two_sided(is_two_sided),
          m_cos_cutoff_angle(fminf(cos_min_cutoff_angle(), cos_cutoff_angle)) {}
    DiskLight(Math::Vector3f position, Math::Vector3f normal, Math::RGB power, bool is_two_sided = false, float cos_cutoff_angle = 0)
        : m_surface(Math::Disk(position, 0, normal)), m_power(power), m_surface_area(0.0f), m_is_two_sided(is_two_sided),
        m_cos_cutoff_angle(fminf(cos_min_cutoff_angle(), cos_cutoff_angle)) {}

    static DiskLight approximate_sphere_light(SphereLight sphere_light, Math::Vector3f lit_position) {
        auto disk_light_power = sphere_light.get_power() * 0.5f; // Adjust power to account for the twosided disk having half the surface area of the sphere.
        auto surface_normal = normalize(lit_position - sphere_light.get_position());
        auto surface = Math::Disk(sphere_light.get_position(), sphere_light.get_radius(), surface_normal);
        return DiskLight(surface, disk_light_power, true);
    }

    _inline_all_archs_ bool is_delta_light() const {
        // True if the disk has no surface area.
        return m_surface_area == 0;
    }

    _inline_all_archs_ Math::Disk get_surface() const { return m_surface; }
    _inline_all_archs_ Math::Vector3f get_normal() const { return m_surface.normal; }
    _inline_all_archs_ float get_cos_cutoff_angle() const { return m_cos_cutoff_angle; }
    _inline_all_archs_ bool is_two_sided() const { return m_is_two_sided; }
    _inline_all_archs_ bool is_spot_light() const { return m_cos_cutoff_angle > 0.0f; }

    _inline_all_archs_ Math::RGB get_power() const { return m_power; }
    _inline_all_archs_ Math::RGB get_emitted_radiance() const {
        // Convert power of area light to emitted radiance
        // See PBRT v4 end of chapter 12.4. Power = Pi * (twoSided ? 2 : 1) * area * emitted_radiance
        float area_scale = m_is_two_sided ? 2.0f : 1.0f;
        Math::RGB emitted_radiance = m_power / (PIf * area_scale * m_surface_area);

        // Scale emitted radiance by the maximal allowed cutoff angle.
        emitted_radiance /= 1 - Math::pow2(m_cos_cutoff_angle);
        return emitted_radiance;
    }

    _inline_all_archs_ LightSample sample_radiance(Math::Vector3f lit_position, Math::Vector2f random_sample) const {
        using namespace Bifrost::Math;

        // Check if the point is behind the light source.
        Vector3f direction_to_center = m_surface.center - lit_position;
        float signed_distance_to_plane = dot(direction_to_center, m_surface.normal);
        bool lit_position_in_plane = signed_distance_to_plane == 0.0f;
        bool lit_position_behind = signed_distance_to_plane >= 0.0f;
        if (lit_position_in_plane || (!m_is_two_sided && lit_position_behind))
            return LightSample::none();

        LightSample light_sample;
        if (is_delta_light()) {
            light_sample.direction_to_light = direction_to_center;
            light_sample.distance = magnitude(light_sample.direction_to_light);
            light_sample.direction_to_light /= light_sample.distance;
            float abs_cos_theta_light = abs(dot(light_sample.direction_to_light, m_surface.normal));
            light_sample.radiance = m_power * abs_cos_theta_light / (PIf * pow2(light_sample.distance));
            light_sample.PDF = MonteCarlo::PDF::delta_dirac(1);
        } else {
            // Sample the disk.
            auto disk_sample = Distributions::Disk::sample_solid_angle(lit_position, m_surface.center, m_surface.radius, m_surface.normal, random_sample);

            light_sample.distance = magnitude(disk_sample.direction);
            light_sample.direction_to_light = disk_sample.direction / light_sample.distance;
            light_sample.PDF = disk_sample.PDF;

            if (isinf(light_sample.PDF.value()))
                // Lit position is in the plane spanned by the disk.
                return LightSample::none();

            // Compute radiance.
            Math::RGB emitted_power = m_power / (PIf * m_surface_area);
            light_sample.radiance = emitted_power;
        }

        // Check if the direction to the position is outside of the cutoff angle
        float cos_light_angle = dot(light_sample.direction_to_light, m_surface.normal);
        if (abs(cos_light_angle) < m_cos_cutoff_angle)
            return LightSample::none();

        // Account for light being distributed across both sides.
        light_sample.radiance *= m_is_two_sided ? 0.5f : 1.0f;

        // Account for power preservation when part of the light is cut off.
        light_sample.radiance /= 1 - pow2(m_cos_cutoff_angle);

        // Decrement the shadow ray distance by one ULP. This should avoid self intersections,
        // as it's the same intersection test that is used in the intersection program.
        light_sample.distance = nextafterf(light_sample.distance, 0.0f);

        return light_sample;
    }

    _inline_all_archs_ Math::MonteCarlo::PDF pdf(Math::Vector3f lit_position, Math::Vector3f direction_to_light) const {
        using namespace Bifrost::Math;

        // Check if the point is behind the light source.
        float signed_distance_to_plane = dot(direction_to_light, m_surface.normal);
        bool lit_position_behind = signed_distance_to_plane >= 0.0f;
        if (!m_is_two_sided && lit_position_behind)
            return Math::MonteCarlo::PDF::invalid();

        // Check if the direction to the position is outside of the cutoff angle
        float cos_light_angle = dot(direction_to_light, m_surface.normal);
        if (abs(cos_light_angle) < m_cos_cutoff_angle)
            return Math::MonteCarlo::PDF::invalid();

        if (is_delta_light())
            return Math::MonteCarlo::PDF::delta_dirac(0);
        else
            return Distributions::Disk::solid_angle_PDF(lit_position, direction_to_light, m_surface.center, m_surface.radius, m_surface.normal);
    }

    _inline_all_archs_ LightResponse evaluate_with_PDF(Math::Vector3f lit_position, Math::Vector3f direction_to_light) const {
        auto PDF = pdf(lit_position, direction_to_light);
        if (PDF.invalid_or_delta_dirac())
            return { Math::RGB::black(), PDF };

        return { get_emitted_radiance(), PDF };
    }

#ifndef GPU_COMPILATION
    _inline_all_archs_ Math::RGB evaluate(Math::IsotropicLTC ltc_bsdf_model, Math::Vector3f wo, Math::Vector3f lit_position, Math::Vector3f lit_surface_normal) const {
        using namespace Bifrost::Math;

        // Reject points behind the light here, early in the pipeline, and avoid the transformations in the evaluation code.
        Vector3f direction_to_center = m_surface.center - lit_position;
        float signed_distance_to_plane = dot(direction_to_center, m_surface.normal);
        bool lit_position_in_plane = signed_distance_to_plane == 0.0f;
        bool lit_position_behind = signed_distance_to_plane >= 0.0f;
        if (lit_position_in_plane || (!m_is_two_sided && lit_position_behind))
            return RGB::black();

        if (is_delta_light()) {
            float distance_to_light_squared = magnitude_squared(direction_to_center);
            Vector3f direction_to_light = direction_to_center / sqrt(distance_to_light_squared);
            float abs_cos_theta_light = abs(dot(direction_to_light, m_surface.normal));

            // Check if the direction to the position is outside of the cutoff angle
            float cos_light_angle = dot(direction_to_light, m_surface.normal);
            if (abs(cos_light_angle) < m_cos_cutoff_angle)
                return RGB::black();

            RGB radiance = m_power * abs_cos_theta_light / (PIf * distance_to_light_squared);
            radiance *= m_is_two_sided ? 0.5f : 1.0f;

            // Scale emitted radiance by the maximal allowed cutoff angle.
            radiance /= 1 - Math::pow2(m_cos_cutoff_angle);

            Matrix3x3f world_to_shading = LtcAreaLight::ltc_shading_space(wo, lit_surface_normal);
            return radiance * ltc_bsdf_model.evaluate(world_to_shading * direction_to_light);
        }

        // Compute reduction in light contribution if the light is a spotlight.
        Disk disk_surface = m_surface;
        if (is_spot_light()) {
            // Approximate the intensity of the spot light be estimating the part of the light that can illuminate the surface.
            // Project cone with spot light angle from lit position to light source's plane, yielding a disk in the plane that can illuminate the lit position.
            // Compute the area overlap between the cone's projected disk and the light source disk.
            // The light's surface is replaced by a disk with center inside the overlap and a radius representing the area of the overlap.

            Vector3f projected_center = lit_position + m_surface.normal * signed_distance_to_plane;
            float sin_cutoff_angle = safe_sqrt(1 - pow2(m_cos_cutoff_angle));
            float projected_cone_radius = abs(signed_distance_to_plane) * sin_cutoff_angle / m_cos_cutoff_angle;

            // Compute overlap between m_surface disk and projected disk.
            // https://mathworld.wolfram.com/Circle-CircleIntersection.html
            float distance_between_centers = magnitude(projected_center - m_surface.center);
            float r1 = m_surface.radius;
            float r2 = projected_cone_radius;

            if (distance_between_centers >= r1 + r2)
                // The disks don't overlap, so the lit position can't be reached by the light.
                return RGB::black();
            else if (distance_between_centers <= abs(r1 - r2)) {
                // One disk is completely contained within the other.
                if (projected_cone_radius < m_surface.radius)
                    disk_surface = Disk(projected_center, projected_cone_radius, m_surface.normal);
            } else {
                // Compute area of the partial overlap.
                float d = distance_between_centers;
                float d1 = (pow2(d) + pow2(r1) - pow2(r2)) / (2.0f * d); // Distance from m_surface's center to the radical line.
                float d2 = d - d1;                                       // Distance from the projected disk's center to the radical line.

                float segment1 = pow2(r1) * acos(clamp(d1 / r1, -1.0f, 1.0f));
                float segment2 = pow2(r2) * acos(clamp(d2 / r2, -1.0f, 1.0f));
                float triangle_area = 0.5f * safe_sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2));

                float overlap_area = segment1 + segment2 - triangle_area;

                // Approximate overlapping area by a disk with radius that yields the same surface area.
                float overlap_radius = sqrt(overlap_area * RECIP_PIf);

                // Approximate centroid over disk overlap as point on the radical line.
                Vector3f overlap_centroid = lerp(m_surface.center, projected_center, d1 / d);

                disk_surface = Disk(overlap_centroid, overlap_radius, m_surface.normal);
            }
        }

        auto disk_control_points = LtcAreaLight::DiskControlPoints(disk_surface);
        float disk_light_integral = LtcAreaLight::evaluate_disk_light(ltc_bsdf_model, wo, lit_position, lit_surface_normal, disk_control_points, true);
        return get_emitted_radiance() * disk_light_integral;
    }

    _inline_all_archs_ Math::RGB evaluate_radiance(Math::Vector3f wo, Math::Vector3f lit_position, Math::Vector3f lit_surface_normal) const {
        Math::RGB lambertian_reflectance = evaluate(Math::IsotropicLTC::identity(), wo, lit_position, lit_surface_normal);
        // Multiply by PI to remove the effect of the lambertian surface and get radiance
        return lambertian_reflectance * PIf;
    }
#endif

#ifndef GPU_COMPILATION
    inline std::string to_string() const {
        std::ostringstream out;
        out << "[DiskLight: surface: " << m_surface.to_string() << ", power: " << m_power << "]";
        return out.str();
    }
#endif
};

} // NS Bifrost::Assets::Shading::LightSources

#endif // _BIFROST_ASSETS_SHADING_LIGHTSOURCES_DISK_LIGHT_H_