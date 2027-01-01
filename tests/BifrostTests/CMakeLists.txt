set(PROJECT_NAME "BifrostTests")

set(SRCS 
  Expects.h
  main.cpp
)

set(ASSETS_SRCS
  Assets/ImageTest.h
  Assets/InfiniteAreaLightTest.h
  Assets/MaterialTest.h
  Assets/MediaTest.h
  Assets/MeshModelTest.h
  Assets/MeshTest.h
  Assets/TextureTest.h
)

set(ASSETS_SHADING_SRCS
  Assets/Shading/BSDFTestUtils.h
  Assets/Shading/FittingsTest.h
  Assets/Shading/ThinSheetTest.h
    Assets/Shading/UtilsTest.h
)

set(ASSETS_SHADING_BSDFS_SRCS
  Assets/Shading/BSDFs/BurleySSSTest.h
  Assets/Shading/BSDFs/BurleyTest.h
  Assets/Shading/BSDFs/GGXTest.h
  Assets/Shading/BSDFs/LambertTest.h
  Assets/Shading/BSDFs/OrenNayarTest.h
)
set(ASSETS_SHADING_LIGHTSOURCES_SRCS
  Assets/Shading/LightSources/AreaLightsTest.h
  Assets/Shading/LightSources/DirectionalLightTest.h
  Assets/Shading/LightSources/DiskLightTest.h
  Assets/Shading/LightSources/DiskLightLTCTest.h
  Assets/Shading/LightSources/LightTestUtils.h
  Assets/Shading/LightSources/SphereLightTest.h
  Assets/Shading/LightSources/TriangleLightTest.h
  Assets/Shading/LightSources/TriangleLightLTCTest.h
)

set(ASSETS_SHADING_SHADINGMODELS_SRCS
  Assets/Shading/ShadingModels/DefaultShadingTest.h
  Assets/Shading/ShadingModels/DefaultShadingLTCTest.h
)

set(CORE_SRCS
  Core/ArrayTest.h
  Core/BitmaskTest.h
  Core/UniqueIDGeneratorTest.h
)

set(INPUT_SRCS
  Input/KeyboardTest.h
)

set(MATH_SRCS
  Math/ColorTest.h
  Math/Distribution1DTest.h
  Math/Distribution2DTest.h
  Math/FixedPointTypesTest.h
  Math/ImageSamplingTest.h
  Math/IntersectTest.h
  Math/LineTest.h
  Math/LTCTest.h
  Math/MatrixTest.h
  Math/OctahedralNormalTest.h
  Math/PlaneTest.h
  Math/QuaternionTest.h
  Math/RNGTest.h
  Math/StatisticsTest.h
  Math/TransformTest.h
  Math/TriangleTest.h
  Math/TypeTraitsTest.h
  Math/UtilsTest.h
)

set(SCENE_SRCS
  Scene/CameraTest.h
  Scene/LightSourceTest.h
  Scene/SceneNodeTest.h
  Scene/SceneRootTest.h
  Scene/TransformTest.h
)

add_executable(${PROJECT_NAME}
               ${SRCS}
               ${ASSETS_SRCS}
               ${ASSETS_SHADING_SRCS}
               ${ASSETS_SHADING_BSDFS_SRCS}
               ${ASSETS_SHADING_LIGHTSOURCES_SRCS}
               ${ASSETS_SHADING_SHADINGMODELS_SRCS}
               ${CORE_SRCS}
               ${INPUT_SRCS}
               ${MATH_SRCS}
               ${SCENE_SRCS})
target_include_directories(${PROJECT_NAME} PRIVATE .)
target_link_libraries(${PROJECT_NAME} gtest Bifrost)

source_group("" FILES ${SRCS})
source_group("Assets" FILES ${ASSETS_SRCS})
source_group("Assets\\Shading" FILES ${ASSETS_SHADING_SRCS})
source_group("Assets\\Shading\\BSDFs" FILES ${ASSETS_SHADING_BSDFS_SRCS})
source_group("Assets\\Shading\\LightSources" FILES ${ASSETS_SHADING_LIGHTSOURCES_SRCS})
source_group("Assets\\Shading\\ShadingModels" FILES ${ASSETS_SHADING_SHADINGMODELS_SRCS})
source_group("Core" FILES ${CORE_SRCS})
source_group("Input" FILES ${INPUT_SRCS})
source_group("Math" FILES ${MATH_SRCS})
source_group("Scene" FILES ${SCENE_SRCS})

set_target_properties(${PROJECT_NAME} PROPERTIES
  FOLDER "Tests"
)