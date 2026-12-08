cmake_minimum_required(VERSION 3.8)
project(fr3_isaac)

find_package(ament_cmake REQUIRED)

install(PROGRAMS scripts/fr3_node.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME fr3_node
)
install(FILES scripts/follow_target.py scripts/realsense_camera_mount.py scripts/tabletop_physics.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config sim
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE
)
install(FILES README.md DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING AND IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(fr3_tests tests)
endif()

ament_package()
