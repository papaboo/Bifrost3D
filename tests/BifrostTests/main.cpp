// Bifrost unit tests.
// ---------------------------------------------------------------------------
// Copyright (C) Bifrost. See AUTHORS.txt for authors.
//
// This program is open source and distributed under the New BSD License.
// See LICENSE.txt for more detail.
// ---------------------------------------------------------------------------

#include <gtest/gtest.h>

#include <Assets/Shading/BSDFs/BurleySSSTest.h>
#include <Assets/Shading/BSDFs/BurleyTest.h>
#include <Assets/Shading/BSDFs/GGXTest.h>
#include <Assets/Shading/BSDFs/LambertTest.h>
#include <Assets/Shading/BSDFs/OrenNayarTest.h>
#include <Assets/Shading/LightSources/AreaLightsTest.h>
#include <Assets/Shading/LightSources/DirectionalLightTest.h>
#include <Assets/Shading/LightSources/DiskLightTest.h>
#include <Assets/Shading/LightSources/DiskLightLTCTest.h>
#include <Assets/Shading/LightSources/SphereLightTest.h>
#include <Assets/Shading/LightSources/TriangleLightTest.h>
#include <Assets/Shading/LightSources/TriangleLightLTCTest.h>
#include <Assets/Shading/ShadingModels/DefaultShadingTest.h>
#include <Assets/Shading/ShadingModels/DefaultShadingLTCTest.h>
#include <Assets/Shading/FittingsTest.h>
#include <Assets/Shading/ThinSheetTest.h>
#include <Assets/Shading/UtilsTest.h>
#include <Assets/ImageTest.h>
#include <Assets/InfiniteAreaLightTest.h>
#include <Assets/MaterialTest.h>
#include <Assets/MediaTest.h>
#include <Assets/MeshTest.h>
#include <Assets/MeshModelTest.h>
#include <Assets/TextureTest.h>

#include <Core/ArrayTest.h>
#include <Core/BitmaskTest.h>
#include <Core/UniqueIDGeneratorTest.h>

#include <Input/KeyboardTest.h>

#include <Math/ColorTest.h>
#include <Math/Distribution1DTest.h>
#include <Math/Distribution2DTest.h>
#include <Math/FixedPointTypesTest.h>
#include <Math/ImageSamplingTest.h>
#include <Math/IntersectTest.h>
#include <Math/LineTest.h>
#include <Math/LTCTest.h>
#include <Math/MatrixTest.h>
#include <Math/OctahedralNormalTest.h>
#include <Math/PlaneTest.h>
#include <Math/QuaternionTest.h>
#include <Math/RNGTest.h>
#include <Math/StatisticsTest.h>
#include <Math/TransformTest.h>
#include <Math/TriangleTest.h>
#include <Math/TypeTraitsTest.h>
#include <Math/UtilsTest.h>

#include <Scene/CameraTest.h>
#include <Scene/LightSourceTest.h>
#include <Scene/SceneNodeTest.h>
#include <Scene/SceneRootTest.h>
#include <Scene/TransformTest.h>

// NOTE
// To run a subset of test cases use a filter, e.g '--gtest_filter=*Distribution2D*'.
int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
