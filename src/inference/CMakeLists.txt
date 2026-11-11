# Discover and install all header files
file(GLOB installable_headers CONFIGURE_DEPENDS "*.h")

# Get the relative path from the root
file(RELATIVE_PATH relative_path_from_root ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

# Remove the 'src/' prefix from the relative path if it exists
string(REPLACE "src/" "" relative_path_without_src ${relative_path_from_root})

# Add src files to library
set(SRC_PATTERN "*.cpp" "*.cu")
file(GLOB srcLibFiles_local CONFIGURE_DEPENDS ${SRC_PATTERN})
list(FILTER srcLibFiles_local EXCLUDE REGEX "\\.ptx\\.cu$")

# Add directories
add_subdirectory(onnx_runtime)
add_subdirectory(tensorrt)

get_filename_component(CURRENT_FOLDER_NAME ${CMAKE_CURRENT_SOURCE_DIR} NAME)
message(STATUS "${CURRENT_FOLDER_NAME} src files found: ${srcLibFiles_local}")

# Set global # Export list of src files to parent scope
set(srcLibFiles ${srcLibFiles} ${srcLibFiles_local} PARENT_SCOPE)

# Install the header files to the relative path
install(FILES ${installable_headers} DESTINATION include/${project_name}/${relative_path_without_src})
