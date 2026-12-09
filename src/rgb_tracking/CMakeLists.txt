cmake_minimum_required(VERSION 3.8)
project(rgb_tracking)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/ObjectTracking.action"
  DEPENDENCIES geometry_msgs
)

# rosidl installs the Python package for the generated interfaces. Add the
# runtime modules to the same directory without registering a second package.
ament_get_python_install_dir(PYTHON_DIR)
install(FILES rgb_tracking/config.py rgb_tracking/motion.py rgb_tracking/vision.py
  DESTINATION ${PYTHON_DIR}/${PROJECT_NAME}
)
install(PROGRAMS rgb_tracking/node.py DESTINATION lib/${PROJECT_NAME} RENAME object_tracking)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

ament_export_dependencies(rosidl_default_runtime)
ament_package()
