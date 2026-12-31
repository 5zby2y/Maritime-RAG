cmake_minimum_required(VERSION 3.24)
project(opens100_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(OPENS100_SOURCE_DIR "D:/OpenS100-skia" CACHE PATH "Path to OpenS100-skia source tree")
if(NOT EXISTS "${OPENS100_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "OpenS100-skia source tree not found at: ${OPENS100_SOURCE_DIR}")
endif()

# Only build the headless dataset & coverage modules needed for Maritime-RAG integration
set(OPENS100_BUILD_GEOMETRY ON CACHE BOOL "" FORCE)
set(OPENS100_BUILD_FEATURECATALOG ON CACHE BOOL "" FORCE)
set(OPENS100_BUILD_PORTRAYALCATALOGUE ON CACHE BOOL "" FORCE)
set(OPENS100_BUILD_COVERAGE ON CACHE BOOL "" FORCE)
set(OPENS100_BUILD_DATASET ON CACHE BOOL "" FORCE)
set(OPENS100_BUILD_SYSTEMDATABASE OFF CACHE BOOL "" FORCE)
set(OPENS100_BUILD_LUASCRIPTING OFF CACHE BOOL "" FORCE)
set(OPENS100_BUILD_PORTRAYAL OFF CACHE BOOL "" FORCE)
set(OPENS100_BUILD_RENDER_SKIA OFF CACHE BOOL "" FORCE)

add_subdirectory("${OPENS100_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/opens100_sub" EXCLUDE_FROM_ALL)

add_executable(opens100_bridge main.cpp)
target_link_libraries(opens100_bridge PRIVATE
    opens100::dataset
    opens100::coverage
    opens100::featurecatalog
    opens100::geometry
    opens100::latlon
)
target_compile_definitions(opens100_bridge PRIVATE
    GISLIBRARY_MODEL_ONLY
    _CRT_SECURE_NO_WARNINGS
    NOMINMAX
)

if(MSVC)
    target_compile_options(opens100_bridge PRIVATE /utf-8 /W3)
endif()

# Copy runtime DLLs next to opens100_bridge.exe when built against a shared vcpkg prefix
set(OPENS100_RUNTIME_BIN_DIR "" CACHE PATH "Optional vcpkg bin directory containing runtime DLLs")
if(WIN32 AND OPENS100_RUNTIME_BIN_DIR AND EXISTS "${OPENS100_RUNTIME_BIN_DIR}")
    file(GLOB _runtime_dlls "${OPENS100_RUNTIME_BIN_DIR}/*.dll")
    foreach(_dll IN LISTS _runtime_dlls)
        add_custom_command(TARGET opens100_bridge POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:opens100_bridge>"
            COMMENT "Copying runtime DLL ${_dll}"
        )
    endforeach()
endif()
