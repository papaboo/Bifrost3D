// Test Bifrost plane.
// ---------------------------------------------------------------------------
// Copyright (C) Bifrost. See AUTHORS.txt for authors.
//
// This program is open source and distributed under the New BSD License.
// See LICENSE.txt for more detail.
// ---------------------------------------------------------------------------

#ifndef _BIFROST_MATH_PLANE_TEST_H_
#define _BIFROST_MATH_PLANE_TEST_H_

#include <Bifrost/Math/Plane.h>

#include <gtest/gtest.h>

namespace Bifrost::Math {

GTEST_TEST(Math_Plane, signed_distance_to_point) {

    Vector3f plane_point = Vector3f(0, 1, 3);
    Vector3f plane_normal = normalize(Vector3f(4, 0, 5));
    Plane plane = Plane::from_point_normal(plane_point, plane_normal);

    Vector3f tangent, bitangent;
    compute_tangents(plane_normal, tangent, bitangent);

    for (float expected_distance : { -3, 1 }) {
        // Offset plane point along normal.
        Vector3f point = plane_point + plane_normal * expected_distance;
        float actual_distance_to_point = plane.signed_distance_to_point(point);
        EXPECT_FLOAT_EQ(expected_distance, actual_distance_to_point);

        // Offset tested point along tangent to plane, maintaining the same distance.
        point += tangent;
        actual_distance_to_point = plane.signed_distance_to_point(point);
        EXPECT_FLOAT_EQ(expected_distance, actual_distance_to_point);
    }
}

GTEST_TEST(Math_Plane, project_point_to_plane) {
    Vector3f plane_point = Vector3f(0, 1, 3);
    Vector3f plane_normal = normalize(Vector3f(4, 0, 5));
    Plane plane = Plane::from_point_normal(plane_point, plane_normal);

    Vector3f tangent, bitangent;
    compute_tangents(plane_normal, tangent, bitangent);

    for (float expected_distance : { -3, 1 }) {
        for (Vector3f expected_point : { plane_point, plane_point + tangent }) {

            // Offset plane point along normal yields original point when projected back.
            Vector3f tested_point = expected_point + plane_normal * expected_distance;

            Vector3f projected_point = plane.project_point_to_plane(tested_point);
            EXPECT_VECTOR3F_EQ(expected_point, projected_point);

            projected_point = Plane::project_point_to_plane(tested_point, plane_point, plane_normal);
            EXPECT_VECTOR3F_EQ(expected_point, projected_point);
        }
    }
}

} // NS Bifrost::Math

#endif // _BIFROST_MATH_PLANE_TEST_H_
