set(target_name moer_scripting)

set(moer_runtime_scripting_dir ${moer_runtime_dir}/scripting)

file(GLOB_RECURSE scripting_headers CONFIGURE_DEPENDS "*.h")
file(GLOB_RECURSE scripting_sources CONFIGURE_DEPENDS "*.cpp")

source_group(TREE ${CMAKE_CURRENT_SOURCE_DIR} FILES ${scripting_headers} ${scripting_sources})

add_library(${target_name} SHARED ${scripting_headers} ${scripting_sources})
add_library(Moer::scripting ALIAS ${target_name})

target_compile_definitions(${target_name} PRIVATE SCRIPTING_MODULE_SHARED_LIB)

# pybind11 expands this translation unit into enough COMDAT sections to exceed
# COFF's default section-count limit in Debug builds. Keep the larger object
# format scoped to the scripting module instead of enabling it project-wide.
if (MSVC)
    target_compile_options(${target_name} PRIVATE /bigobj)
endif()

# The bundled Python runtime is a release build. In a clang-cl Debug build,
# pybind11 temporarily removes _DEBUG while including Python.h; with some
# MSVC STL/UCRT combinations this leaves the debug STL assertion path without
# a declaration for _invalid_parameter. Use the STL's supported abort fallback
# for this module only. It does not change container layout or Python's ABI.
if (MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_definitions(${target_name} PRIVATE
        _STL_CALL_ABORT_INSTEAD_OF_INVALID_PARAMETER
    )
endif()

set_target_properties(${target_name} PROPERTIES FOLDER "runtime")

target_include_directories(${target_name}
    PUBLIC $<BUILD_INTERFACE:${moer_runtime_dir}>
)

target_link_libraries(${target_name}
    PUBLIC Moer::Core
    PRIVATE Moer::Render
    PRIVATE EnTT::EnTT
    PUBLIC pybind11::headers
    PUBLIC python312_embed
)
